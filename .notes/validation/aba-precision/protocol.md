# Precision in the articulated CUDA solver

29 December 2026 · [Report](../../technical-report/aba-precision.md) ·
[Walk results](walks.csv) · [Holds](holds.csv) ·
[Research questions](../../technical-report/articulated-research-questions.md)

## Experiment

The two modes share the same algorithm and model. `Articulated` is still
the default in the Python controller. C++ `Auto` is unchanged. The opt-in
`ArticulatedFP32` specializes the recursive spatial factors, root inversion,
independent speeds, contact responses, cached CG, PGS and redistribution,
and recovery on float. The per-body factor workspace and compact contact
tile use half the bytes. This is a mixed-precision simulation. The original
body state, force prediction, joint geometry, drive inputs, contact frame,
stored impulse history, independent physical checks and pose integration
use FP64. There is no automatic retry in another precision.

We kept the requested acceptance tolerance separate from the internal
stopping criterion. FP32 cached iterations aim at 0.5 times that tolerance
to leave reconstruction headroom. FP64 retains 0.999. The small block
determinant and sliding root tests use a relative threshold of 1e-6 in
FP32 and 1e-12 in FP64. The same original velocity equations and physical
contact checks must pass in both modes. Rejection leaves the batch at its
last committed step. Speed comparisons therefore include changes in
iteration count and execution path, not solely differences in arithmetic
throughput.

The first implementation rounded the original affine joint bias to
float. A large component along a joint's free direction could then cancel
against its recovered speed. In a standing ANYmal knee with 0.8 rad
flexion, 0.2 stabilization and a 1 ms step, the spurious component has
magnitude 160 rad/s. Its FP32 spacing is 1.53e-5 rad/s. The second
implementation subtracts a multiple of the joint motion direction in
FP64 before narrowing the bias and computing the implicit drive term.
For a hinge the coefficient is the angular projection, for a slider the
linear projection. The whole twist shifts. The affine space of allowed
velocities is unchanged in exact arithmetic.

The [first hold probe](before/probe.log) and [corrected probe](probe.log)
apply a 0.01 rad offset from stance for 20 steps in 17 worlds. The initial
FP32 attempt at 1e-5 rejected step 9. The probe checks that all observed
tensors survive rejection unchanged. Each successful row reports maximum
absolute differences against FP64 at 1e-8 in the order joint angle, joint
speed, body origin, xyzw quaternion, linear velocity and angular velocity.
[GPU tests](tests.log) separately exercise the matrix-free, compact and
warp contact paths on driven G1 against a host FP64 reference.
The [first probe](https://modal.com/apps/nick-3/main/ap-M52X1JrmjeokwPCGKQL3Lj),
[corrected probe](https://modal.com/apps/nick-3/main/ap-5LEGm8lW26nO6qjKj8Xsbr)
and [regression suite](https://modal.com/apps/nick-3/main/ap-AxmyNfkeBWniCpneHFGIa0)
ran on H100. In the hold harness the separate analytical rotor sanity
check accepts absolute angular-rate error below 1e-6 for FP32 and 1e-8
for FP64. This check is outside the solver and timing loop.

## Workloads

Each GPU ran the same six configurations in this order, one process per
workload and configuration, sequentially on one allocation.

1. FP64 at 1e-8
2. FP32 at 1e-5
3. FP64 at 1e-5
4. FP32 at 1e-8
5. FP64 at 1e-4
6. FP32 at 1e-4

[H100](https://modal.com/apps/nick-3/main/ap-VF2ykxeyNlrwwdHGmOzvZN)
and [RTX PRO 6000](https://modal.com/apps/nick-3/main/ap-ki6dkmSMPxMDuq6BZ3v2Cx)
ran the corrected implementation. The [first H100 run](https://modal.com/apps/nick-3/main/ap-k4j6G75yTMLgh2ixFcRDhq)
and [first RTX run](https://modal.com/apps/nick-3/main/ap-OEO06mGvCIzND7QxrFSpS1)
are archived under [before](before/walks.csv). The FP32 walks there failed
at every requested tolerance. For a controlled source comparison remove
only the FP32 bias shift in `StepT::factor_chain` to reproduce the first
implementation. GPU clocks, host load and ordering are not controlled
across allocations.

* [Holds](../../../tools/driven/run.cpp) use the [existing 50-step protocol](../driven-h100/protocol.md)
  in 4,096 worlds on FR3, ANYmal C, H1 and G1, passive and driven.
  Each rate is the median of three trials with ten warmup steps and reset.
  Endpoint displacements are the largest Euclidean body-origin differences
  across the eight target patterns relative to that allocation's FP64 1e-8
  run. The archived compressed poses also include quaternions. The raw
  hold columns are model, worlds, driven flag, penalty (unused), three
  rates, endpoint depth, anchor gap, mean contact count, tracking RMS,
  mean last-step PGS sweeps and status.
* [ANYmal walks](../../../tools/driven/device_walk.py) use the [50 Hz GPU policy](../device-control/protocol.md)
  in 4,096 worlds for 10,000 steps. Physics and combined rates exclude
  steps 1 through 500. Full rates include startup inside the timed loop.
  Each solver follows its own live trajectory. Initial targets are checked
  against the earlier CPU policy. The diagnostics sample every 100 steps.
  Truncated runs receive no throughput score. Failure logs identify the
  20-step interval containing the first rejected step.

## Competitor comparison

A [fresh RTX allocation](https://modal.com/apps/nick-3/main/ap-rkjeau3L7robkrykNba0lN)
ran FP64, Steel 8, FP32 and MuJoCo Warp 100/50 sequentially. Both Rapide
entries used 1e-4. The same [walking protocol](../device-control/protocol.md)
and [pinned Newton revisions](paired/rtx/revisions.txt) were used for
the other engines. The [summary](paired/summary.csv) reports the same
three timing windows as the earlier study. Solver budgets differ across
engines. This is a task-level comparison for this scene and these settings.
It does not measure equal solver residuals or equal contact accuracy.

## Reproduce

Run the five paid jobs from the worktree root. The last two commands regenerate
the summaries from the saved data without a GPU. Append `/before` to the
directory passed to `analyze_precision.py` to process the first implementation.

```sh
uv run --locked --group modal python -m modal run -m tools.modal_aba_precision::test
uv run --locked --group modal python -m modal run -m tools.modal_aba_precision::probe
uv run --locked --group modal python -m modal run -m tools.modal_aba_precision::run --gpu h100
uv run --locked --group modal python -m modal run -m tools.modal_aba_precision::run --gpu rtx
uv run --locked --group modal python -m modal run -m tools.modal_aba_precision::paired
python3 tools/driven/analyze_precision.py .notes/validation/aba-precision
python3 tools/driven/analyze_walk.py .notes/validation/aba-precision/paired --devices rtx --engines aba64 steel8 aba32 mjw100 --reference-log .notes/validation/aba-walk/h100/aba.log
```
