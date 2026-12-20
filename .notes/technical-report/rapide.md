# Rapide: Scaling GPU Physics Without Softening Joints

*A block-sparse solver for rigid-body dynamics in maximal coordinates*

*Technical report draft · 20 December 2026*

## Abstract

An impulse at either wrist of a humanoid can move its torso. How much work on the two arms can a GPU perform in parallel? We hypothesize that block sparsity lets maximal-coordinate solvers compete with specialized articulated solvers on large batches of mechanisms.

We present Rapide, a GPU simulator that exploits this sparsity to solve rigid joint constraints in parallel. Rapide tracks each body's pose and twist, schedules independent eliminations from the joint graph and reuses each world's joint factorization across contacts. Even when it estimates impulses in single precision, it checks the original equations in double precision.

Parallel elimination raised full-step throughput by 48% for G1 and 6% for a serial arm. On NVIDIA H100, Rapide outperformed Steel 0.4.0 on all 13 workloads at 4,096 worlds and on 9 of 13 at 32,768 worlds. Longer rollouts exposed hinge drift even when the velocity solve passed.

![G1 body graph and the corresponding joint block matrix](figures/structure.png)

*Figure 1. The G1 humanoid. Each edge joins two bodies at a hinge. Each colored square marks a possible coupling between two groups of five rows. Blocks far from the diagonal connect the limbs through the pelvis and torso. The graph stays fixed as the robot moves.*

## Why keep maximal coordinates?

When two hands grasp one payload, the arms form a closed chain. Rapide adds a body for the payload and equations for each grasp. No joint needs special treatment to close the loop. The cost is solving those equations at every step.

The joint graph fixes the pattern of possible interactions. Motion changes their strength. If the graph determines how many eliminations can overlap, a branched robot should gain more than a serial arm. Section 6 tests that prediction.

---

# 1 | From a joint graph to parallel work

Each of G1’s 23 hinges has five equations. Three match the pivot points and two align the axes, leaving the hinge free to rotate. Of the 529 possible five-by-five blocks in its 115-row system, only 71 can be nonzero before factorization (Figure 1).

## The impulse equation

Let J be the constraint Jacobian, M the block-diagonal mass matrix, v* the predicted velocity and u the stabilized target. We solve for impulse p and update the velocity to v⁺.

> W = J M⁻¹ Jᵀ       W p = b       b = u − J v*       v⁺ = v* + M⁻¹ Jᵀ p

Two rows can couple directly only through a moving body they share. The solver records these incidences once. At each step it transforms the moment arms and axes, computes each angular response to inverse inertia once, and reuses it for every relevant pair. The plan also reserves space for fill, the new entries that elimination can create.

## Finding independent pivots

At setup, a minimum-degree ordering limits fill. For every pivot, the planner records all rows it will touch. Pivots can share a wave only if their sets are disjoint, including destination rows. Two limbs may have no direct coupling and still update the same torso diagonal, so scheduling by limb name alone would be unsafe.

![Serial and parallel elimination depth by mechanism](figures/waves.png)

*Figure 2. Scalar pivots and scheduled waves for five joint graphs [1]. Each wave contains up to four independent pivots. The wave count measures dependency depth under this schedule. The cost of a wave depends on the number of updates.*

## Mapping the schedule to CUDA

One warp of 32 GPU threads handles a world on the sparse path. Lanes share the updates of a wave, then traverse the schedule in reverse for substitution. Where a hinge has a single neighboring five-row block with the required layout, the mixed solver holds the panel in registers through five pivots. At a junction it resumes the general sparse schedule. The same planner handles models with loops.

---

# 2 | Mixed precision with a physical check

A small residual computed from rounded coefficients can hide an error in the original equations. For large hinge batches, Rapide factors a rounded matrix and evaluates the result directly on the bodies. This checks every joint without storing a second, full-precision matrix [2].

## One correction, two evaluations

**Estimate.** Form the geometry and right-hand side in double precision (FP64). Scale each row and column by the reciprocal square root of its diagonal entry when positive. On eligible hinge batches, assemble, factor and solve the scaled system in single precision (FP32). Accumulate the resulting physical impulses in FP64.

**Correct.** Apply the trial impulses to the bodies in FP64. Project those velocity changes back onto the constraint rows to obtain the unscaled residual r. For diagonal scaling S, one refinement step reuses the factors.

> r = b − J (M⁻¹ Jᵀ p)       (S W S) x ≈ S r       p ← p + S x

**Verify.** Recompute the residual after correction. Every component must meet the velocity tolerance, including rows whose pivots were skipped. This matters for redundant loops. The inline-four fixture has 65 rows and rank 53. Different impulses can produce the same body motion. Checking the original equations permits redundant rows without adding joint compliance.

![Batch latency against the number of rejected worlds](figures/retries.png)

*Figure 3. A controlled four-bar experiment on L4 [3]. Each group shows the time for one synchronized step of 4,096 worlds. Near-singular starts force a known number of retries. For one rejection, local recovery avoids almost all the cost of repeating the batch.*

## Local recovery, one batch commit

When a difficult configuration causes a failed check, the affected world appends its index to a GPU queue. Only queued systems repeat the solve in FP64. On the optimized hinge path the retry reconstructs its matrix from the retained geometry. Each group writes candidate states separately. If any world still fails after the permitted retries, the whole batch retains its previous state and time.

---

# 3 | Reusing the joint solve for contact

Each foot contact contributes a normal and two tangents. Eight points bring G1 from 115 to 139 rows. Factoring the joint block once per world and step leaves just 24 contact rows for the iterative solver [4].

## Eliminating the bilateral constraints

Write A for the scaled joint block, B for joint-contact coupling, C for the contact block, and b and c for the respective right-hand sides. Solving against b and the columns of B gives the free response y and contact responses X.

> A y = b       A X = B       C′ = C − Bᵀ X       c′ = c − Bᵀ y

The alternating direction method of multipliers (ADMM) solves the contact problem with the Schur complement C′ and right-hand side c′. Given contact impulses q, the joint impulses are y − X q in scaled coordinates. Rapide then checks the original coupled equations and friction conditions. A deficient joint factor or an oversized response system selects the full ADMM solve.

When the contact columns touch only two ankle hinges, ten basis responses span all 24 columns. The solver combines them with each point’s coefficients. Each point retains its own friction cone, so loads can still shift across the sole.

![Per-step peak iterations for H1 landings before and after the contact changes](figures/landing.png)

*Figure 4. Peak ADMM iterations across 4,096 H1 landings from distinct heights [4]. In the first 100 of 200 steps, the two runs share an initial spike but differ during load transfer after impact.*

## Why the slowest world matters

During steps 15 through 70, fewer than 0.2% of baseline world-steps needed over 200 iterations. Yet 46 of the 56 synchronized batches contained a world needing over 1,000. The solver now uses prior load to predict sticking and briefly adjusts the ADMM penalty when redistribution stalls. A prediction only initializes further iterations. All current points participate in the final checks.

Over 200 steps the number of batches exceeding 1,000 iterations fell from 53 to five. The peak stayed at 1,689. Counting slow batches explained the improvement that the single worst case missed.

---

# 4 | What a small residual guarantees

A joint can satisfy its velocity equations at every step and still drift apart. We use three tests to distinguish solver error, geometric drift and disagreement with a reference trajectory.

## Does the GPU solve the intended equations?

Across 37.27 million mixed-precision world-steps [2], the physical residual stayed below 4.51 × 10⁻¹² against a 10⁻⁸ limit. No world needed an FP64 retry. In a 250-step replay of four models, GPU states and impulses agreed with the FP64 CPU solver at every step, even when the hinges drifted apart.

## Do the hinges stay closed?

A rotating point moves on an arc. Matching its velocity to the other side of a hinge matches the tangent at the start of a step. Over a finite interval the two arcs can separate. The CPU and GPU reproduced the same drift on the fixed-base G1 arms.

For grounded hinge trees we add an estimate of the curvature to the target velocity. With step h, pose error φ and stabilization factor β, the target becomes u = −β φ / h − h K / 2. The translational part of K is the difference between the two centripetal accelerations, each of the form ω × (ω × r) for pivot offset r. The angular part accounts for composition of the two rotations. This changes the impulse while retaining one rigid solve [5].

| G1 arms update | β | First failed step | Peak angular error |
| --- | ---: | ---: | ---: |
| Standard | 0.2 | 138 | 5.028 mrad |
| Standard | 1.0 | 199 | 1.012 mrad |
| Curvature | 0.2 | 475 | 0.231 mrad |
| Curvature | 1.0 | None in 1,000 | 0.050 mrad |

*Table 1. One-second CPU sweep at 1 ms. A failure occurs when a constrained component exceeds 0.1 mm or 0.1 mrad. Curvature at β = 1 also passed every step on L4 and RTX PRO 6000. Floating systems, loops and contact steps retain the original update.*

## Does the motion follow a reference?

In a passive FR3 replay [6], Steel’s peak anchor gap was 0.52 µm over one second, versus 24.14 µm for Rapide mixed. Over the first 500 ms, Rapide had lower root-mean-square link-position error against a fine-step reference (0.89 versus 1.38 mm).

Both trajectories diverged substantially later. The FR3 angular closure error reached 0.342 mrad in Rapide, above the 0.1 mrad limit. The reference measures agreement with a finer simulation of the same ideal model. A tightly closed hinge can still rotate through the wrong angle.

---

# 5 | Benchmark results

**On H100, Rapide beat Steel 0.4.0 in all 13 cases at 4,096 worlds and 9 of 13 at 32,768 worlds.** At 32,768 worlds, Rapide’s geometric mean throughput lead was 15% for joints and 11% for foot contacts, compared with 27% and 36% at 4,096 worlds.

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

# 6 | Which changes made the difference?

Comparisons with another engine measure an entire implementation. To test the hypothesis about sparse structure, we compare Rapide builds with fixed settings, then look for a mechanism that should gain little from the same change.

## Branching predicts where parallelism helps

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

In the joint-only solver, assembly and verification share one Jacobian. The last FP64 check computes each body’s velocity change. Integration reads that result from the space previously occupied by the matrix.

At 32,768 worlds these two joint-only changes increased throughput by 11.0% on RTX PRO 6000 and 7.5% on L4 across four eligible mechanisms [2]. Fusing row and matrix assembly looked promising in isolation. On RTX it shortened those intervals while overlapping solves took longer. Even the best fused variant in the second sweep lost 5.6% on full-step throughput.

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
