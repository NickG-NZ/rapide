# Sparse mixed precision, 19 December 2026

[Performance summary](../../performance.md) · [Selected pairs](best.csv) ·
[All preset pairs](pairs.csv) · [Fixed-setting comparisons](precision.csv)

## Scope and timing

We tested the seven joint-only mechanisms above 32 rows from the
[previous paired study](../closed-loops/protocol.md). Each batch repeats
one model, with eight distinct initial conditions. The number of
independent worlds is fixed at 4,096 per GPU for comparisons against
Steel. Contact, collision detection, policy evaluation and rendering
are outside this study. The inline-four uses prescribed piston loads.
The payload bridges both arms through ball joints.

Rapide uses the Release CUDA build of `b1a01ed` targeting SM89 and SM80.
Steel 0.4.0 runs through Skild Newton at
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b` with Warp 1.20.0. Both engines
ran sequentially on the same [L4](paired/l4/gpu.txt) or
[A100](paired/a100/gpu.txt). These are local workloads and GPUs.
Skild's [published hardware](https://skild.ai/blogs/loops-of-steel)
was an RTX PRO 6000 Blackwell.

A measurement is the median of three reset trials of 50 steps at 1 ms.
Rapide used ten warmup steps before the trials and Steel used ten before
each trial. Divide 204,800 by the median wall seconds. This includes
per-step synchronization. Resets, compilation, downloads and diagnostics
are outside timing. Rapide reruns with CUDA events for the stage columns,
then reports their mean per step. For mixed runs the maximum residual
and retry count cover a separate 50-step replay. FP64 benchmark residuals
are from the last timed step.

## Two comparisons

* [Precision](precision.csv) holds joint stabilization at 0.2 and the physical
  tolerance at 1e-8. In execution order at 4,096, we measured current
  default, current tuned FP64, mixed, previous tuned FP64 (`3a6eb71`),
  mixed, current tuned FP64 and previous tuned FP64. The second mixed and
  tuned runs and both previous controls are the `repeat-*` files. Use the
  median of the two readings per configuration and model. At 16,384
  we ran one measurement each of current tuned FP64 and mixed, after
  Steel. These [scaling runs](scale/) have no paired Steel result.
* [Steel](best.csv) uses the first measurements of default, tuned and
  mixed on Rapide. Steel tried default and tuned on trees and eight more
  loop settings, as in the previous study. We selected the fastest
  passing Steel configuration and then the fastest compatible Rapide
  preset per mechanism and GPU. Every selected pair also contains the
  fastest Rapide setting among passing pairs. Short timings vary between
  runs. On A100 the two tuned G1 measurements were 7.46M and 6.31M
  world-steps/s. Small margins should be treated as ties. Geometric
  means weight each of the seven mechanisms equally.

Both Rapide presets used for the fixed-setting comparison preserve the
same maximal-coordinate equations. MixedDirect scales the FP64 matrix,
factors and substitutes in FP32, evaluates the original physical residual
in FP64, solves one correction with the saved factor and accumulates
impulses in FP64. Its scaled pivot threshold has a floor of 1e-4.
Skipped pivots can change the reported rank. Every original physical
row must pass in FP64. Only failing worlds retry with SparseDirect.
A terminal failure rolls back the whole step, with no dense Eigen retry.

## Checks

The native benchmark checks every final link against the CPU maximal
solver within 1e-8 for position, orientation, velocity and angular
velocity. The mixed replay additionally checks rank and the maximum
physical residual on every step. These mechanisms include the 65-row
rank-53 cranktrain and the 115-row G1. The cross-engine comparison
checks final anchor gaps within 0.1 mm and agreement of all sampled links
within 0.5 mm and 5 mrad. The tight column uses 0.05 mm for both distances
and 0.5 mrad. These endpoint checks do not establish equal impulse
distributions or long-term accuracy.

On [L4](paired/l4/test_cuda.txt) and [A100](paired/a100/test_cuda.txt),
47 CUDA, 14 packing and 3 robot-model tests passed. Cases cover
128-row dense graphs, moving sliders, net body impulses on redundant
loops, alternating contact and joint-only steps, and a batch of 1,031
worlds with 687 deliberate rejections. Disabling retries aborts the
step. A later unloaded step checks that the queue is cleared. On a
separate L4, Compute Sanitizer found [no memory errors](sanitizer/memcheck.txt)
in six selected cases and [no shared-memory races](sanitizer/racecheck.txt)
in two. Both reports give the exact test filters.

## Reproduction

Run the paired benchmark and compare the selected configurations.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu L4 --worlds 4096
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu A100 --worlds 4096
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --all-pairs > build/pairs.csv
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --best > build/best.csv
```

Substitute `.notes/validation/sparse-mixed/paired` for
`build/homogeneous/sparse` to recompute the tables from the archived
measurements and compressed poses. The Modal study runs the three current
Rapide presets and Steel. To add fixed-setting repeats, use
`build/Release/gpu_robot_benchmark poses.csv 4096 tuned` or `mixed`
in the order above on the same GPU. Change the batch size to 16384
for the scaling check.

## L4 development experiments

The [experiment folders](experiments/) keep the raw CSVs and poses.
Each run used a separate allocation with its own controls. The first
number after 4096 is execution order. The last number is the variant.

* `pilot-l4` compares the first mixed implementation with FP64.
* `early-l4` skips correction if the first residual passes 1e-8. It
  failed CPU trajectory checks on Franka and G1 and two CUDA cases.
  The partial CSV omits the failed models. The final solver always
  applies one correction.
* `residual-l4` covers the pilot (0), an FP64 matrix copy in shared
  memory (1), unrolling residuals by eight (2), early exit at 1e-10
  and 1e-9 (3 and 4) and combining the copy with unrolling (5).
* `reuse-l4` compares the pilot (0) with reusing scale storage for
  the FP64 impulse, using one, two, four and eight lanes per row
  (1 through 4). Two lanes performed best overall among these variants.
* `packed-l4` repeats the two-lane control (2) at both ends. The
  interleaved layouts use one or two lanes per row (3 and 4), then
  sort the entries by slot (5 and 6). The final layout follows variant
  3, keeping summation order and serving one row per lane. Its indices
  use two 16-bit fields. The coupled FP64 solver reads the same plan.
