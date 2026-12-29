# Does eliminating joints before contact ADMM pay for itself?

**Results, 29 December 2026.** [Protocol and findings](../validation/contact-newton/protocol.md) · [Paired timings](../validation/contact-newton/ratios.csv) · [Live runs](../validation/contact-newton/live-ratios.csv). Both paths passed all 72 matched pairs. Elimination was faster in every pair. Selective correction improved completion on the H1 grid and reduced the cost of hard sliding steps. Two accepted solutions sometimes disagreed on which foot stuck. Section 7 of the [report](rapide.md) gives the results. The original design follows.

**Experiment plan, 29 December 2026.** Based on `59ac84a`. This isolates a choice inside Rapide’s maximal solver. The [articulated walk](device-control.md) uses a different solver and needs its own timing breakdown.

## Hypothesis

When the number of joint rows exceeds the number of loaded contact rows, factoring the joint block once per step can reduce the cost of repeated ADMM iterations enough to pay for assembling the contact response and recovering joint impulses. The advantage may vanish when a warm start already solves contact cheaply.

For example, passive G1 with eight frictional points has 115 joint rows and 24 contact rows. The full system has 139 rows. Elimination leaves 24 rows in the iteration, while the original 139 still need checking. In the [earlier H100 profile](../validation/contact-throughput/shares.csv) at 4,096 worlds in stance, assembly and elimination accounted for 60.1% of summed stage time and ADMM for 11.3%. That profile only measured the reduced path. It cannot establish the saving.

## First paired run

1. Build one Release binary on H100 at the default 224 constraint rows. Use 4,096 worlds, the [foot fixtures](../validation/contact-throughput/protocol.md), G1 support and oblique landing. Include a steady loaded step and a touchdown step with positive normal impulse. Add ANYmal C and H1 to test a smaller system and harder load transfer. Repeat the primary pair on RTX PRO 6000 to check the hardware crossover.
2. Add a paired mode to [the foot benchmark](../../examples/gpu_foot_benchmark.cpp). Its existing `no_elimination` setting is a stall diagnostic. In [ContactSolverOptions](../../rapide/gpu/contacts.hpp) set `eliminate_joints=false` for full ADMM and `true` for condensation. Keep `mixed_elimination=false`, `warm_start=false` and `sticking_predictor=false` in both arms for the primary FP64 comparison. Use the assembled maximal solver, passive hinges and no effort limits.
3. Replay identical saved poses, twists, external loads, ordered contact arrays, gaps, friction and active counts in both arms. Reset before each replay outside the timer. Use a 1 ms step, Coulomb friction, both Baumgarte factors 0.01, both tolerances $10^{-8}$ and a 2,000 iteration budget. Pair each arm at starting penalties 0.03 and 1. Record penalty changes. Never loosen a tolerance after rejection to obtain a time.
4. Verify dispatch per world and step with `ContactSolveReport::eliminated_joints`. Log row counts, actual precision, retries, failure status and iteration counts. Report any full-system fallbacks separately. A request for elimination does not guarantee that the [kernel](../../rapide/gpu/contact_kernels.cu) used it. The joint-only payload and rank-deficient cranktrain are controls for the joint solver. Neither is a positive example of contact reduction without adding contact.

## Separate joint elimination from Newton correction

The reduced path can call `refine_grazing` and `refine_sliding` after joint elimination. The full path cannot. For the primary comparison, disable both corrections in the benchmark build and verify zero attempts. Match the penalty schedule and restart budget across arms. Repeat with the deployed settings and report that comparison separately.

To isolate the correction itself, hold the reduced matrix, right-hand side and initial impulse fixed. Compare ADMM alone, Newton from the initial impulse and ADMM with selective Newton correction. Use the same physical acceptance checks in every arm. Include the [seven H1 impacts](../validation/transfer-rtx/protocol.md#denser-height-grid), [sliding supports](../validation/long-rollout-rtx/protocol.md#newton-correction-on-sliding-supports) and ordinary steps where the correction stays idle. Use the full height grid for confirmation after choosing settings on the pilot cases.

Report ADMM iterations, Newton residual evaluations, shift attempts, refactorizations and failures separately. Measure synchronized wall time, including failed attempts, and the slowest batch. The [archived trials](../validation/transfer-rtx/heights.csv) establish completion at the tested budget. They do not time all three algorithms.

## Timing and decision

Warm each arm for ten steps. Alternate which arm runs first over at least five paired trials on each of two fresh allocations per GPU. Time unprofiled synchronized steps. For each allocation report median full time divided by median reduced time and the absolute difference in milliseconds per batch. Use a separate CUDA event replay to split assembly, joint factorization, response construction, ADMM, recovery and validation, and integration. Split combined stages with extra instrumentation if necessary. Record peak workspace. Overlapping event times need not sum to wall time.

Check original joint residuals, feasibility, complementarity, friction and impulse consensus. Compare recovered link velocities and net impulses. For multiple valid load distributions report per-foot differences as diagnostics. If either arm rejects a step, report the failure and exclude that pair from speed ratios. Preserve both arms’ attempt times and all failure counts.

Repeat as a secondary test with warm starts and live detection over the [standard 50-step trials](rapide.md#timing-and-comparison). Reset from the same initial state and apply the published endpoint checks. Different trajectories and predictor eligibility can now affect timing. Report this as the deployed path comparison, separately from fixed-state results.

Support the hypothesis for a case only if the reduced arm is faster on both allocations at matched settings and passes the same physical checks. Publish reversals and sensitivity to penalty. Archive build revision, GPU, inputs, all trial timings, step diagnostics, stage traces and exclusions under `.notes/validation/joint-elimination/`. A win against full ADMM does not quantify the gap to Steel.
