# Rapide: Scaling GPU Physics Without Softening Joints

*A block-sparse solver for rigid-body dynamics in maximal coordinates*

*Technical report draft · 20 December 2026*

## Abstract

Maximal coordinates simplify closed-chain modeling but require a coupled constraint solve at every timestep. We exploit the block sparsity of the constraint matrix to parallelize elimination on GPUs, making maximal-coordinate simulation competitive with specialized articulated solvers.

We present Rapide, a GPU simulator that represents each rigid body by its pose and twist. Rapide derives a parallel elimination schedule from the joint graph and reuses each world's joint factorization across contacts. We evaluate mixed-precision joint elimination with double-precision residuals in systems with and without frictional contact.

Our 13 workloads combine robot families from Steel’s benchmarks with custom closed-chain mechanisms. On NVIDIA H100, Rapide’s geometric mean speedup over Steel 0.4.0 was 1.31× at 4,096 worlds and 1.13× at 32,768. The largest gains at 4,096 worlds were for two arms carrying a shared payload (1.80×) and the Unitree G1 in stance (1.60×). Steel led in aggregate on L4 and RTX PRO 6000.

![Joint coupling patterns for a serial arm, a quadruped, a bimanual grasp and an inline-four cranktrain](figures/structure.png)

*Figure 1. Each diagonal block represents one joint. Off-diagonal blocks couple joints sharing a moving body, adjacent in model order (teal) or farther apart (orange). Block widths reflect constraint counts.*

## Motivation

The joint graph fixes the sparsity pattern while the coefficients vary with pose. A serial arm couples adjacent joints, a quadruped couples limbs through its base, and a shared payload closes a kinematic chain between two arms.

Our hypothesis is that parallel elimination within a mechanism and reuse of its sparse schedule across worlds can deliver competitive GPU throughput without adding joint compliance.

## Table of contents

- [1. Parallel sparse elimination](#1--parallel-sparse-elimination)
- [2. Mixed-precision iterative refinement](#2--mixed-precision-iterative-refinement)
- [3. Joint elimination in frictional contact](#3--joint-elimination-in-frictional-contact)
- [4. Numerical accuracy and joint drift](#4--numerical-accuracy-and-joint-drift)
- [5. Benchmark results](#5--benchmark-results)
- [6. Ablation studies and discussion](#6--ablation-studies-and-discussion)
- [A. Measurement protocol and evidence](#a--measurement-protocol-and-evidence)

---

# 1 | Parallel sparse elimination

A revolute joint contributes five constraint rows, three for pivot coincidence and two for axis alignment. For example, on a Unitree G1, 23 hinges yield 115 rows. Only 71 of the 529 possible joint blocks can be nonzero before factorization.

## The impulse equation

Let $J$ denote the constraint Jacobian, $M$ the block-diagonal mass matrix, $v^*$ the predicted twist vector and $u$ the stabilized velocity target. The constraint matrix $W$ and right-hand side $b$ define the system for the joint impulses $\lambda$ and the corrected twists $v^+$.

$$
\begin{aligned}
W &= J M^{-1} J^{T} \\
b &= u - J v^{*} \\
W \lambda &= b \\
v^{+} &= v^{*} + M^{-1} J^{T} \lambda
\end{aligned}
\tag{1}
$$

Rows couple directly only through a shared moving body. At setup, Rapide records these incidences and reserves storage for fill introduced by elimination. At each step it recomputes the geometry and reuses each angular response to inverse inertia across row pairs.

## Finding independent pivots

A minimum-degree ordering limits fill. Pivots can share an elimination wave only if their affected row sets are disjoint. This includes destination rows, since independent limbs can still update the same torso diagonal.

![Serial and parallel elimination depth by mechanism](figures/waves.png)

*Figure 2. Scalar pivots and elimination waves for the five tree models [1]. Each wave groups up to four independent pivots. The number of updates per wave varies with the graph.*

## Mapping the schedule to CUDA

One warp per world distributes each wave across 32 lanes and traverses the schedule in reverse for substitution. For eligible five-row hinge panels, the mixed solver keeps intermediate values in registers through five pivots. At junctions the solver resumes the general sparse schedule.

---

# 2 | Mixed-precision iterative refinement

A small residual for a rounded system need not imply a small residual for the original equations. We evaluate the unscaled residual from the original Jacobian and body inertias, avoiding a second full-precision matrix on eligible hinge batches [2].

## Joint-only systems

**Initial solve.** Rapide computes the geometry and right-hand side in double precision (FP64). A diagonal scaling $S$ normalizes positive diagonal entries of $W$ to unity in $S W S$. The mixed solver uses single precision (FP32) for factorization and substitution, and for matrix assembly on eligible hinge batches.

**Refinement.** One correction step reuses the FP32 factors to solve for $x$. Residual evaluation and accumulation of the impulse correction use FP64.

$$
\begin{aligned}
r &= b - J (M^{-1} J^{T} \lambda) \\
(S W S) x &\approx S r \\
\lambda &\leftarrow \lambda + S x
\end{aligned}
\tag{2}
$$

**Acceptance criterion.** After refinement, the maximum absolute FP64 residual must be at most 10⁻⁸ across all rows, including skipped pivots. The inline-four cranktrain, for example, has rank 53 but must satisfy all 65 equations.

![Batch latency against the number of rejected worlds](figures/retries.png)

*Figure 3. A controlled four-bar experiment on L4 [3]. Each group shows the time for one synchronized step of 4,096 worlds. Near-singular starts force a known number of retries. For one rejection, local recovery avoids almost all the cost of repeating the batch.*

## Selective FP64 recovery

The solver queues the indices of rejected worlds on the GPU and repeats only those solves in FP64. For systems assembled in FP32, the recovery kernel reconstructs the matrix from the retained FP64 geometry. Rapide commits the batch only after every world satisfies the acceptance criteria.

In the four-bar experiment, we varied the number of mechanisms initialized near a singular configuration [3]. With one rejection among 4,096 worlds, selective recovery reduced batch latency from 502 to 269 µs. Both policies incur similar costs when every world requires recovery.

---

# 3 | Joint elimination in frictional contact

Each frictional point contributes three rows. Joint elimination leaves 12 rows for four contacts on ANYmal C and 24 for eight contacts on either Unitree humanoid [4].

## Eliminating the bilateral constraints

Let $A$ and $C$ denote the scaled joint and contact blocks, $B$ their coupling, and $b$ and $c$ the scaled right-hand sides. For full-rank $A$, one factorization yields both $y = A^{-1} b$ and $X = A^{-1} B$. The Schur complement and reduced right-hand side are

$$
\begin{aligned}
C' &= C - B^{T} X \\
c' &= c - B^{T} y
\end{aligned}
\tag{3}
$$

The alternating direction method of multipliers (ADMM) solves the reduced friction problem. In scaled coordinates, contact impulses $\lambda_c$ determine joint impulses $\lambda_j$ through

$$
\lambda_{j} = y - X \lambda_{c}
\tag{4}
$$

If $A$ is rank deficient or the response exceeds available workspace, ADMM operates on the full system. Each contact retains its own friction cone in both formulations.

**Mixed-precision extension.** On RTX PRO 6000, FP32 joint elimination estimates impulse increments. ADMM, joint recovery and residual evaluation use FP64. Rejected worlds repeat the solve in FP64. Only ANYmal C qualified in this suite [9]. Table 3 uses the earlier FP64 baseline.

![Per-step peak iterations for H1 landings before and after the contact changes](figures/landing.png)

*Figure 4. Peak ADMM iterations across 4,096 H1 landings from distinct heights [4]. In the first 100 of 200 steps, the two runs share an initial spike but differ during load transfer after impact.*

## Convergence across synchronized worlds

During steps 15 through 70, fewer than 0.2% of world-steps exceeded 200 iterations, yet 46 of 56 batches contained a world exceeding 1,000. We initialize sticking impulses from prior loads and temporarily adjust the ADMM penalty when load redistribution stalls.

Over 200 steps, this strategy reduced the number of batches exceeding 1,000 iterations from 53 to five. The maximum remained at 1,689 iterations.

---

# 4 | Numerical accuracy and joint drift

A joint can satisfy its velocity equations at every step and still drift apart. We use three tests to distinguish solver error, geometric drift and disagreement with a reference trajectory.

## Velocity residuals and CPU agreement

Across 37.27 million joint-only mixed-precision world-steps [2], the physical residual stayed below 4.51 × 10⁻¹² against a 10⁻⁸ limit. No world needed an FP64 retry. In a 250-step replay of four models, GPU states and impulses agreed with the FP64 CPU solver at every step, even when the hinges drifted apart.

## Finite-step hinge closure

A rotating point moves on an arc. Matching its velocity to the other side of a hinge matches the tangent at the start of a step. Over a finite interval the two arcs can separate. The CPU and GPU reproduced the same drift on the fixed-base G1 arms.

For grounded hinge trees, we augment the stabilization target with a curvature estimate $K$. Given timestep $h$, pose error $\phi$ and stabilization factor $\beta$, the modified target is

$$
u = -\frac{\beta}{h} \phi - \frac{h}{2} K
\tag{5}
$$

The translational component of $K$ is the difference in centripetal acceleration between anchors, each of the form ω × (ω × r) for pivot offset r. The angular component accounts for composition of rotations. The modified target requires one rigid impulse solve [5].

| G1 arms update | β | First failed step | Peak angular error |
| --- | ---: | ---: | ---: |
| Standard | 0.2 | 138 | 5.028 mrad |
| Standard | 1.0 | 199 | 1.012 mrad |
| Curvature | 0.2 | 475 | 0.231 mrad |
| Curvature | 1.0 | None in 1,000 | 0.050 mrad |

*Table 1. One-second CPU sweep at 1 ms. A failure occurs when a constrained component exceeds 0.1 mm or 0.1 mrad. Curvature at β = 1 also passed every step on L4 and RTX PRO 6000. Floating systems, loops and contact steps retain the original update.*

## Trajectory error relative to a fine-step reference

In a passive FR3 replay [6], Steel’s peak anchor gap was 0.52 µm over one second, versus 24.14 µm for Rapide mixed. Over the first 500 ms, Rapide had lower root-mean-square link-position error against a fine-step reference (0.89 versus 1.38 mm).

Over the full second, RMS position error increased to 42.68 mm for Rapide and 155.61 mm for Steel. Rapide’s angular closure error reached 0.342 mrad, exceeding the 0.1 mrad limit. The reversal in ranking between anchor separation and trajectory error illustrates why we report both metrics. The reference is a numerical solution of the same idealized model.

---

# 5 | Benchmark results

**On H100, Rapide led Steel 0.4.0 on 13 of 13 workloads at 4,096 worlds and 9 of 13 at 32,768.** At these two batch sizes, the geometric mean throughput ratios across all 13 cases were 1.31× and 1.13× on H100, 0.80× and 0.57× on RTX PRO 6000, and 0.59× and 0.84× on L4.

## Joint-only stepping

On H100 at 4,096 worlds the bimanual payload reached 17.20 million world-steps/s versus 9.55 million for Steel. At 16,384 worlds the joint-only mean was near parity. At 32,768 worlds, Steel led on FR3 and the inline-four. All pairs met the tight 50-step limits [2, 7].

| GPU | Worlds | Rapide | Steel | Ratio | Rapide faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 | 4,096 | 19.36 | 15.27 | 1.27× | 7 of 7 |
| H100 | 16,384 | 26.19 | 26.47 | 0.99× | 1 of 7 |
| H100 | 32,768 | 27.63 | 24.09 | 1.15× | 5 of 7 |
| RTX PRO 6000 | 4,096 | 19.58 | 20.32 | 0.96× | 1 of 7 |
| RTX PRO 6000 | 16,384 | 24.53 | 34.92 | 0.70× | 0 of 7 |
| RTX PRO 6000 | 32,768 | 25.21 | 36.32 | 0.69× | 0 of 7 |
| L4 | 4,096 | 5.88 | 8.81 | 0.67× | 0 of 7 |
| L4 | 16,384 | 5.67 | 6.73 | 0.84× | 1 of 7 |
| L4 | 32,768 | 5.72 | 5.30 | 1.08× | 5 of 7 |

*Table 2. Geometric means in millions of synchronized world-steps per second. Ratios divide Rapide throughput by Steel throughput. The H100 run used an earlier build. The later FP32 hinge assembly runs only on L4 and RTX PRO 6000.*

## Foot support and landing

G1, H1 and ANYmal C each start in support or land obliquely. The timer includes collision detection. The contact comparisons use the standard endpoint limits [8]. At 32,768 worlds on H100, Steel led on both ANYmal C cases. Rapide led on all four humanoid cases.

| GPU | Worlds | Rapide | Steel | Ratio | Rapide faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 | 4,096 | 6.34 | 4.67 | 1.36× | 6 of 6 |
| H100 | 32,768 | 8.01 | 7.18 | 1.11× | 4 of 6 |
| RTX PRO 6000 | 4,096 | 4.26 | 6.54 | 0.65× | 0 of 6 |
| RTX PRO 6000 | 32,768 | 4.72 | 10.47 | 0.45× | 0 of 6 |
| L4 | 4,096 | 1.13 | 2.21 | 0.51× | 0 of 6 |
| L4 | 32,768 | 1.14 | 1.81 | 0.63× | 0 of 6 |

*Table 3. Units and aggregation follow Table 2. Both tables use the fastest compatible presets measured under the specified checks. Only four of six H100 contact pairs at 4,096 worlds also met the tighter joint-suite limits.*

---

# 6 | Ablation studies and discussion

We hypothesize that independent branches permit more concurrent eliminations than a serial chain. We compare two FP64 builds at fixed settings on all seven joint-only models [1].

## Effect of mechanism topology

The four branched trees gained 42% to 48% in throughput. The serial FR3 gained 6%, consistent with its single pivot per wave. The two closed chains gained 16% to 18% despite their different rank profiles.

| L4 at 4,096 worlds | Rows | Rank | Solve time, ms | Throughput gain |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 35 | 35 | 0.500 to 0.454 | +6.4% |
| ANYmal C | 60 | 60 | 1.032 to 0.588 | +43.6% |
| G1 arms | 70 | 70 | 1.132 to 0.629 | +45.0% |
| H1 | 95 | 95 | 1.571 to 0.876 | +42.4% |
| G1 | 115 | 115 | 2.118 to 1.148 | +48.1% |
| Bimanual payload | 76 | 76 | 1.128 to 0.768 | +17.8% |
| Inline-four | 65 | 53 | 1.066 to 0.755 | +16.1% |

*Table 4. Solve times come from a separate CUDA event replay. Gains use synchronized full steps. Changes in memory access also contributed to the observed gains, including on the serial arm.*

The bimanual payload illustrates the distinction between total speedup and the contribution of one optimization. Each wrist connects to the same 1 kg load through a spherical joint. Parallel elimination increased throughput by 17.8% in the paired L4 experiment. The 1.80× H100 result compares complete engines and includes differences in the treatment of loop closure.

## Reuse across stages and worlds

On L4 and RTX PRO 6000, concurrent CUDA streams reuse temporary storage across groups of worlds. For example, at 32,768 worlds with eight contacts on the Unitree G1, grouping reduced RTX matrix and factor storage from 9.43 GiB to 1.18 GiB. H100 was faster using the full batch [8].

In the joint-only solver, assembly and residual evaluation share one Jacobian. Integration reuses the body velocity increments from the final FP64 residual evaluation, stored in the matrix buffer.

At 32,768 worlds these changes increased throughput by 11.0% on RTX PRO 6000 and 7.5% on L4 across four eligible mechanisms [2]. On RTX, fusing row and matrix assembly reduced assembly time but extended concurrent solves. The best fused variant in the second sweep reduced full-step throughput by 5.6%.

## Conclusion

A fixed joint graph exposes parallel work within a mechanism and across replicated worlds. The effect depends on the graph, the GPU and the distribution of contact solve times. The H100 results establish a throughput advantage across the matched suite at two batch sizes. Evaluating sustained motion under feedback control remains an open problem, particularly where accurate velocity solves coexist with finite-step drift.

---

# A | Measurement protocol and evidence

## Timing and comparison

We use robot families from Steel’s benchmarks with Newton Assets models and custom workloads, including a bimanual payload and an inline-four cranktrain [10]. We time one mechanism per batch on the same GPU for each pair. After ten warmup steps, we reset before each of three 50-step trials at 1 ms. Throughput is 50 times the world count divided by median wall time, including per-step synchronization. Setup, transfers, profiling, rendering and control are excluded.

We select the fastest passing Steel preset, then the fastest compatible Rapide preset at 10⁻⁸ solver tolerances. The suite ratio is the geometric mean of 13 per-task throughput ratios from Tables 2 and 3, with equal weight for each task. The suites use separate builds and endpoint limits. Rapide uses a dedicated sphere-plane detector and Steel uses Newton collision detection.

| Endpoint criterion at 50 ms | Joint-only | Foot contact |
| --- | ---: | ---: |
| Anchor separation in each engine | 0.05 mm | 0.10 mm |
| Penetration in each engine | N/A | 0.10 mm |
| Inter-engine link displacement | 0.05 mm | 0.50 mm |
| Inter-engine orientation difference | 0.50 mrad | 5.00 mrad |

*Table A1. We compare every moving link in eight sampled worlds. Landing trials repeat eight heights. These limits apply to the benchmark tables. The longer replays in Section 4 measure errors throughout the trajectory.*

## Experiment records

Paths are relative to `.notes/validation/`. The paired studies use CUDA 12.8.1, Steel 0.4.0 and Warp 1.20.0.

[1] [**Parallel elimination.**](../validation/branches-l4/) `branches-l4/` compares `0939b08` and `630c203`. Figure 1 uses `examples/models/robots.hpp` and its model files.

[2] [**Jacobian reuse.**](../validation/hinge-jacobian/protocol.md) `hinge-jacobian/` compares `8dc3720` and `b6dd3e3`. See `tight.csv`, `speedup.csv` and `experiments.csv` for L4 and RTX PRO 6000 Blackwell.

[3] [**Recovery.**](../validation/per-world-l4/retry.csv) `per-world-l4/retry.csv` varies near-singular starts. Each plotted time averages four paired median times. See `joint-retry/retry.cpp` for the fixture.

[4] [**Contact.**](../validation/forward-paths-l4/) `forward-paths-l4/baseline-steps.csv` and `steps.csv` give the H1 traces. The coupled equations and friction checks are specified in `docs/design.md` at repository root.

[5] [**Hinge geometry.**](../validation/hinge-projection/protocol.md) `hinge-projection/rollout.csv` and `protocol.md` document the CPU sweep and 4,099-world GPU replays of the update in `53b3e00`.

[6] [**Trajectory.**](../validation/fr3-accuracy/protocol.md) `fr3-accuracy/summary.csv` reports RMS over seven links, eight starts and all elapsed steps. The reference uses FP64 joint coordinates and fourth-order Runge-Kutta at 0.0625 ms.

[7] [**H100 joints.**](../validation/hinge-refinement/protocol.md) `hinge-refinement/tight.csv`, paired run of `1ae2d33`. Table 2 predates the curvature update. The longer rollouts in Section 4 were measured separately.

[8] [**Foot comparisons.**](../validation/contact-throughput/protocol.md) `contact-throughput/best.csv`, confirmation runs of `c85ec65`. The Steel presets cover the fastest passing settings from an earlier, broader sweep. See `contact-throughput/protocol.md`.

[9] [**Mixed contact elimination.**](../validation/mixed-contact-rtx/protocol.md) `mixed-contact-rtx/protocol.md` describes the incremental solve in `c0fcbdd` and eligibility on RTX PRO 6000.

[10] [**Workload selection.**](../validation/homogeneous-steel/protocol.md) `homogeneous-steel/protocol.md` distinguishes these matched trials from Skild’s published suites. Model provenance is in `examples/models/robots/SOURCES.md`.
