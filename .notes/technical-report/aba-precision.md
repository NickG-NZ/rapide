# Single-precision articulated solves with double-precision state

29 December 2026 · `f12789a` · [Protocol](../validation/aba-precision/protocol.md) ·
[Walks](../validation/aba-precision/walks.csv) · [Holds](../validation/aba-precision/holds.csv) ·
[Contact accuracy follow-up](contact-accuracy.md) · [Derivation in Appendix B](rapide.md#b--controlling-roundoff-in-articulated-joints)

**The experimental FP32 solve improved sustained ANYmal walking throughput
including control by 43% on RTX PRO 6000 and 10% on H100 at a matched
1e-4 acceptance tolerance.** Both FP32 walks completed at that setting.
Tighter tolerances rejected steps on both GPUs. Keep FP64 as the default
and use it as the reference for accuracy studies.

## Fresh RTX PRO 6000 comparison

On a [separate shared allocation](../validation/aba-precision/paired/summary.csv)
the FP32 path achieved **31% higher sustained throughput than Steel 8**
and **45% higher than MuJoCo Warp 100/50** including control. Both Rapide
paths used 1e-4. The Newton engines used their previous iteration budgets
and explicit sphere–plane collision pairs. Each engine ran its own 10,000-step
trajectory using the same policy. The rows follow execution order.

| Engine | Physics (M world-steps/s) | With control (M world-steps/s) | Mean travel (m) | Mean absolute speed error (m/s) |
| --- | ---: | ---: | ---: | ---: |
| Rapide FP64 | 9.582 | 9.234 | 7.775 | 0.0514 |
| Steel 8 | 10.553 | 10.201 | 7.773 | 0.0516 |
| Rapide FP32 | 14.038 | **13.356** | 7.774 | 0.0516 |
| MuJoCo Warp 100/50 | 9.527 | 9.238 | 7.725 | 0.0501 |

These are steps 501–10,000. All four walks completed with no sampled falls.
Including first use inside the timed loop, the respective combined rates
were 3.552M, 7.390M, 11.869M and 8.525M. The [order check](device-control.md)
showed a strong first-use effect on this GPU. This single comparison
measures the task at the stated settings. The solvers have different
contact models and stopping criteria, and equal accuracy is unproven.

## Walking with the same GPU controller

The [existing GPU policy](device-control.md) ran at 50 Hz with 4,096
environments and 10,000 physics steps per configuration. Values below
are million world-steps/s over steps 501–10,000. Physics includes collision
and step synchronization. Combined adds observations, inference and setting
targets. All completed walks had zero falls at the 100-step checkpoints.

| Solver | Acceptance tolerance | H100 physics | H100 combined | RTX physics | RTX combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP64 | 1e-8 | 17.227 | 14.929 | 9.072 | 8.743 |
| FP64 | 1e-5 | 17.424 | 15.057 | 9.349 | 9.039 |
| FP64 | 1e-4 | 17.728 | 15.355 | 9.418 | 9.067 |
| FP32 | 1e-4 | 19.865 | 16.841 | 13.650 | 12.947 |

At 1e-4, FP32 mean forward travel was 7.773 m on H100 and 7.774 m on RTX.
The FP64 reference at 1e-8 traveled 7.777 m on each. Sustained mean absolute
speed error was between 0.051 and 0.052 m/s in every completed walk.
These averages describe a task, not a bound on per-link trajectory error.

The solver changes precision for articulated factors and velocities,
contact response assembly, cached contact iterations and recovery.
It retains FP64 poses, prediction, geometry, integration and independent
physical checks. It also halves the size of the main articulated scratch
records. A faster RTX solve is consistent with a precision-sensitive
workload. Timing alone cannot separate arithmetic, memory traffic,
occupancy and iteration changes.

## Failure boundaries and numerical conditioning

At 1e-5, FP32 completed all short holds but rejected a walking step in
3,721–3,740 on H100 and 9,901–9,920 on RTX. Complementarity residuals
were 1.03229e-5 and 1.10553e-5. H100 exhausted 2,000 sweeps. RTX reached
the final check after three. At 1e-8 both FP32 walks rejected in the first
20 steps. A short run can therefore give a misleading impression of
stability. The failed trajectories have no throughput score.

The [first FP32 attempt](../validation/aba-precision/before/walks.csv)
also failed at 1e-4. We removed the component of the stabilization bias
along the free joint direction before narrowing to FP32. In exact arithmetic
the available joint velocities stay the same. This avoids canceling large
opposite velocities at bent joints. A [20-step hold](../validation/aba-precision/probe.log)
that previously failed at step 9 passed at the same 1e-5 tolerance with
a maximum joint angle difference of 1.19e-7 rad against FP64 at 1e-8.
The [research note](articulated-research-questions.md) records the open
questions about prior work.

## Driven holds

Median million world-steps/s over three 50-step trials at 1e-4, with
4,096 worlds and no policy. The largest final body-origin difference
relative to the FP64 1e-8 reference was 0.00553 mm or less over the eight
measured target patterns. FR3 has no contacts. H1 is sensitive to the
contact solution path, so its speedup should be checked on a driven
trajectory before extrapolating.

| Robot | H100 FP64 | H100 FP32 | RTX FP64 | RTX FP32 |
| --- | ---: | ---: | ---: | ---: |
| FR3 | 50.325 | 51.346 | 20.467 | 23.406 |
| ANYmal C | 15.705 | 17.912 | 8.589 | 12.822 |
| H1 | 4.728 | 6.657 | 2.172 | 6.263 |
| G1 | 10.710 | 12.326 | 5.262 | 8.242 |
