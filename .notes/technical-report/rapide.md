# Rapide: Scaling GPU Physics Without Softening Joints

*A block-sparse solver for rigid-body dynamics in maximal coordinates*

*Technical report draft · 20 December 2026*

## Abstract

Maximal coordinates simplify the representation of closed kinematic chains but require a coupled constraint solve at every timestep. We investigate whether block sparsity exposes sufficient GPU parallelism to make this formulation competitive with specialized articulated solvers.

We present Rapide, a GPU simulator that represents each rigid body by its pose and twist. Rapide derives a parallel elimination schedule from the joint graph and reuses each world's joint factorization across contacts. For joint-only systems, we evaluate mixed-precision iterative refinement at the same residual tolerance as the double-precision solver.

Parallel elimination increased full-step throughput by 48% for the G1 humanoid and 6% for a serial arm. On NVIDIA H100, Rapide outperformed Steel 0.4.0 on all 13 workloads at 4,096 worlds and on 9 of 13 at 32,768 worlds. Longer rollouts revealed finite-step hinge drift despite small velocity residuals.

![G1 body graph and the corresponding joint block matrix](figures/structure.png)

*Figure 1. The G1 humanoid. Each edge joins two bodies at a hinge. Each colored square marks a possible coupling between two groups of five rows. Blocks far from the diagonal connect the limbs through the pelvis and torso. The graph stays fixed as the robot moves.*

## Motivation

Two arms grasping a common payload form a closed kinematic chain. In maximal coordinates, each grasp contributes constraints between the hand and the payload. Both grasps enter the same system of equations without requiring a choice of which joint closes the loop.

The joint graph determines the structural sparsity of this system, while the current configuration determines its coefficients. We hypothesize that branched mechanisms admit more concurrent eliminations than serial chains. Section 6 tests this prediction.

---

# 1 | Parallel sparse elimination

Each of G1’s 23 hinges has five equations. Three match the pivot points and two align the axes, leaving the hinge free to rotate. Of the 529 possible five-by-five blocks in its 115-row system, only 71 can be nonzero before factorization (Figure 1).

## The impulse equation

Let J be the constraint Jacobian, M the block-diagonal mass matrix, v* the predicted velocity and u the stabilized target. We solve for impulse p and update the velocity to v⁺.

> W = J M⁻¹ Jᵀ       W p = b       b = u − J v*       v⁺ = v* + M⁻¹ Jᵀ p

Two rows can couple directly only through a moving body they share. The solver records these incidences once. At each step it transforms the moment arms and axes, computes each angular response to inverse inertia once, and reuses it for every relevant pair. The plan also reserves space for fill, the new entries that elimination can create.

## Finding independent pivots

At setup, the solver computes a minimum-degree ordering to limit fill. It schedules pivots in the same wave only if their sets of affected rows are disjoint. This condition includes all destination rows because two otherwise independent limb eliminations can update the same torso diagonal.

![Serial and parallel elimination depth by mechanism](figures/waves.png)

*Figure 2. Scalar pivots and scheduled waves for five joint graphs [1]. Each wave contains up to four independent pivots. The wave count measures dependency depth under this schedule. The cost of a wave depends on the number of updates.*

## Mapping the schedule to CUDA

One warp of 32 GPU threads handles a world on the sparse path. Lanes share the updates of a wave, then traverse the schedule in reverse for substitution. Where a hinge has a single neighboring five-row block with the required layout, the mixed solver holds the panel in registers through five pivots. At a junction it resumes the general sparse schedule. The same planner handles models with loops.

---

# 2 | Mixed-precision iterative refinement

Rounding the constraint matrix perturbs the linear system. A small residual for the perturbed system does not imply a small residual for the original equations. We therefore evaluate the residual using the original Jacobian and body inertias. For eligible hinge batches, this avoids storing a second matrix in double precision [2].

## Factorization and residual evaluation

**Initial solve.** Rapide computes the constraint geometry and right-hand side in double precision (FP64). The diagonal scaling matrix S contains the reciprocal square roots of the positive diagonal entries of W. The mixed solver factors the scaled system and performs triangular substitution in single precision (FP32). Eligible hinge batches also use FP32 for matrix assembly.

**Refinement.** Projecting the induced body velocity changes onto the constraint rows yields the unscaled residual r in FP64. One correction step reuses the FP32 factors and accumulates the impulse update in FP64.

> r = b − J (M⁻¹ Jᵀ p)       (S W S) x ≈ S r       p ← p + S x

**Acceptance criterion.** The maximum absolute component of the recomputed FP64 residual must be at most 10⁻⁸ in these experiments. The criterion applies to all rows, including those associated with skipped pivots. In the rank-53 inline-four system, for example, all 65 equations constrain acceptance despite the nonuniqueness of the impulse vector.

![Batch latency against the number of rejected worlds](figures/retries.png)

*Figure 3. A controlled four-bar experiment on L4 [3]. Each group shows the time for one synchronized step of 4,096 worlds. Near-singular starts force a known number of retries. For one rejection, local recovery avoids almost all the cost of repeating the batch.*

## Selective FP64 recovery

The solver queues the indices of rejected worlds on the GPU and repeats only those solves in FP64. For systems assembled in FP32, the recovery kernel reconstructs the matrix from the retained FP64 geometry. Rapide commits the batch only after every world satisfies the acceptance criteria.

---

# 3 | Joint elimination in frictional contact

Each foot contact contributes a normal and two tangents. Eight points bring G1 from 115 to 139 rows. Factoring the joint block once per world and step leaves just 24 contact rows for the iterative solver [4].

## Eliminating the bilateral constraints

Write A for the scaled joint block, B for joint-contact coupling, C for the contact block, and b and c for the respective right-hand sides. Solving against b and the columns of B gives the free response y and contact responses X.

> A y = b       A X = B       C′ = C − Bᵀ X       c′ = c − Bᵀ y

The alternating direction method of multipliers (ADMM) solves the contact problem with the Schur complement C′ and right-hand side c′. Given contact impulses q, the joint impulses are y − X q in scaled coordinates. Acceptance requires convergence of the original coupled equations and friction residuals. If the joint block is rank deficient or the response system exceeds the available workspace, ADMM operates on the full system.

When the contact columns touch only two ankle hinges, ten basis responses span all 24 columns. The solver combines them with each point’s coefficients. Each point retains its own friction cone, so loads can still shift across the sole.

![Per-step peak iterations for H1 landings before and after the contact changes](figures/landing.png)

*Figure 4. Peak ADMM iterations across 4,096 H1 landings from distinct heights [4]. In the first 100 of 200 steps, the two runs share an initial spike but differ during load transfer after impact.*

## Convergence across synchronized worlds

During steps 15 through 70, fewer than 0.2% of baseline world-steps required over 200 iterations. However, 46 of the 56 synchronized batches contained a world requiring over 1,000. We use the previous load distribution to initialize sticking impulses and temporarily adjust the ADMM penalty when load redistribution stalls. The convergence criteria apply to all active contacts.

Over 200 steps, the number of batches exceeding 1,000 iterations fell from 53 to five. The maximum remained at 1,689 iterations. The reduction in runtime thus coincided with fewer prolonged solves during load transfer, with no reduction in the worst-case iteration count.

---

# 4 | Numerical accuracy and joint drift

A joint can satisfy its velocity equations at every step and still drift apart. We use three tests to distinguish solver error, geometric drift and disagreement with a reference trajectory.

## Velocity residuals and CPU agreement

Across 37.27 million mixed-precision world-steps [2], the physical residual stayed below 4.51 × 10⁻¹² against a 10⁻⁸ limit. No world needed an FP64 retry. In a 250-step replay of four models, GPU states and impulses agreed with the FP64 CPU solver at every step, even when the hinges drifted apart.

## Finite-step hinge closure

A rotating point moves on an arc. Matching its velocity to the other side of a hinge matches the tangent at the start of a step. Over a finite interval the two arcs can separate. The CPU and GPU reproduced the same drift on the fixed-base G1 arms.

For grounded hinge trees we add an estimate of the curvature to the target velocity. With step h, pose error φ and stabilization factor β, the target becomes u = −β φ / h − h K / 2. The translational part of K is the difference between the two centripetal accelerations, each of the form ω × (ω × r) for pivot offset r. The angular part accounts for composition of the two rotations. This changes the impulse while retaining one rigid solve [5].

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

**On H100, Rapide achieved higher throughput than Steel 0.4.0 on all 13 workloads at 4,096 worlds and 9 of 13 at 32,768 worlds.** At 32,768 worlds, the geometric mean throughput advantage was 15% for joints and 11% for foot contacts, compared with 27% and 36% at 4,096 worlds.

## Joint-only stepping

At 32,768 worlds on H100, Rapide led on ANYmal C, G1 arms, H1, G1 and the bimanual payload. Steel led on FR3 and the inline-four. At 16,384 worlds the mean was near parity, with Steel ahead in six cases. All pairs met the tight 50-step limits [2, 7].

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

To isolate the effect of parallel elimination, we compare two Rapide builds at fixed solver settings. The serial FR3 provides a control for improvements unrelated to concurrent pivots.

## Effect of mechanism topology

The strongest contrast is between a single arm and a full humanoid. The FR3 chain has no simultaneous pivots under this ordering. G1 can advance up to four independent branches at once. In a paired FP64 experiment the G1 solve interval nearly halved. The reduction in full-step time was smaller because prediction, assembly and integration still ran [1].

| L4 at 4,096 worlds | Pivots | Waves | Solve time, ms | Throughput gain |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 35 | 35 | 0.500 to 0.454 | +6.4% |
| ANYmal C | 60 | 30 | 1.032 to 0.588 | +43.6% |
| G1 arms | 70 | 35 | 1.132 to 0.629 | +45.0% |
| H1 | 95 | 45 | 1.571 to 0.876 | +42.4% |
| G1 | 115 | 50 | 2.118 to 1.148 | +48.1% |

*Table 4. The parallel kernel also changed data access. The FR3 gain illustrates that some benefit is independent of branch parallelism. Solve times come from a separate CUDA event replay. Gains use synchronized full steps.*

## Reuse across stages and worlds

On L4 and RTX PRO 6000, large batches can run in groups on concurrent CUDA streams. Each stream recycles temporary storage while each world retains its own state. For 32,768 G1 worlds with eight contacts, the matrix and factor buffers shrink from 9.43 GiB to 1.18 GiB on RTX. H100 was faster using the full batch [8].

In the joint-only solver, matrix assembly and residual evaluation share one Jacobian. The final FP64 residual evaluation produces the body velocity increments required for integration. Reusing the matrix buffer for these increments eliminates a second evaluation of the body response.

At 32,768 worlds these two joint-only changes increased throughput by 11.0% on RTX PRO 6000 and 7.5% on L4 across four eligible mechanisms [2]. On RTX, fusing row and matrix assembly reduced assembly time but increased the duration of concurrent solves. The fastest fused variant in the second sweep reduced full-step throughput by 5.6%.

## Conclusion

Maximal coordinates expose useful parallelism when independent constraints can advance together and many worlds share a graph. The benefit depends on branch structure, memory traffic and the slowest contact solve. The next test of this result is sustained motion with changing contacts and feedback control, measuring both trajectory error and throughput over the same interval.

---

# A | Measurement protocol and evidence

## Timing and comparison

Each world-step advances one copy of a mechanism by 1 ms. After ten warmup steps, both engines reset for each of three 50-step trials. We divide the world count times 50 by the median elapsed seconds, synchronizing after every step. Setup, initial and final transfers, compilation, profiling, rendering and control are outside the timer. Each engine pair ran on the same GPU allocation. Each batch repeats one mechanism. Short trials do not establish sustained throughput.

For each task we choose the fastest Steel preset in a passing pair, then the fastest compatible Rapide preset. Rapide retains its 10⁻⁸ solver tolerances. The engines have different internal convergence criteria. The tables give every task equal weight in the geometric mean. Rapide detects sole spheres against a plane with a dedicated kernel. Steel uses Newton collision detection. Neither suite covers self-collision or general mesh collision.

| Endpoint criterion at 50 ms | Joint-only | Foot contact |
| --- | ---: | ---: |
| Anchor separation in each engine | 0.05 mm | 0.10 mm |
| Penetration in each engine | N/A | 0.10 mm |
| Inter-engine link displacement | 0.05 mm | 0.50 mm |
| Inter-engine orientation difference | 0.50 mrad | 5.00 mrad |

*Table A1. We compare every moving link in eight sampled worlds. Landing trials repeat eight heights. These limits apply to the benchmark tables. The longer replays in Section 4 measure errors throughout the trajectory.*

## Experiment records

Paths start at `.notes/validation/` unless specified. The paired suites use CUDA 12.8.1 Release builds and Steel 0.4.0 with its pinned Newton revision and Warp 1.20.0.

[1] [**Parallel elimination.**](../validation/branches-l4/) `branches-l4/` compares `0939b08` with `630c203`. See `baseline.csv` and `parallel.csv`. Figure 1 uses `examples/models/robots/g1.txt` in the repository.

[2] [**Jacobian reuse.**](../validation/hinge-jacobian/protocol.md) `hinge-jacobian/` compares `8dc3720` and `b6dd3e3`. See `tight.csv`, `speedup.csv` and `experiments.csv`. The grouped FP32 assembly applies to four larger hinge models on L4 and RTX PRO 6000 Blackwell. Contact uses FP64.

[3] [**Recovery.**](../validation/per-world-l4/retry.csv) `per-world-l4/retry.csv` varies near-singular starts. Each plotted time averages four paired median times. See `joint-retry/retry.cpp` for the fixture.

[4] [**Contact.**](../validation/forward-paths-l4/) `forward-paths-l4/baseline-steps.csv` and `steps.csv` give the H1 traces. The coupled equations and friction checks are specified in `docs/design.md` at repository root.

[5] [**Hinge geometry.**](../validation/hinge-projection/protocol.md) `hinge-projection/rollout.csv` and `protocol.md` document the CPU sweep and 4,099-world GPU replays of the update in `53b3e00`.

[6] [**Trajectory.**](../validation/fr3-accuracy/protocol.md) `fr3-accuracy/summary.csv` reports RMS over seven links, eight starts and all elapsed steps. The reference uses FP64 joint coordinates and fourth-order Runge-Kutta at 0.0625 ms.

[7] [**H100 joints.**](../validation/hinge-refinement/protocol.md) `hinge-refinement/tight.csv`, paired run of `1ae2d33`. Table 2 predates the curvature update. The longer rollouts in Section 4 were measured separately.

[8] [**Foot comparisons.**](../validation/contact-throughput/protocol.md) `contact-throughput/best.csv`, confirmation runs of `c85ec65`. The Steel presets cover the fastest passing settings from an earlier, broader sweep. See `contact-throughput/protocol.md`.
