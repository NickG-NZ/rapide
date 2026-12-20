# Sparse substitution and paired Steel runs on 19 December 2026

[Performance summary](../../performance.md) · [Selected pairs](best.csv) ·
[All pairs](pairs.csv) · [Fixed-setting gains](speedup.csv) · [Solve phases](phases.csv)

## What the rates mean

One world-step advances one copy of a mechanism by 1 ms. Each batch contains
4,096 or 16,384 copies of the same mechanism with eight distinct starts or
loads. We tested five trees from [Newton Assets](../../../examples/models/robots/SOURCES.md),
two G1 arms carrying a common 1 kg load, and an inline-four with a prescribed
piston force. These are the seven 35–115 row cases from the
[previous mixed study](../sparse-mixed/protocol.md). They exercise rigid
joints without collisions, contacts, controllers or rendering. The cranktrain
has 65 equations and rank 53. It has no combustion model.

[Skild's loop benchmarks](https://skild.ai/blogs/loops-of-steel) use a
single RTX PRO 6000 Blackwell and report peak world-frames/s at a
batch size selected per solver and mechanism, with a 1/60 s frame and
task-specific accuracy targets. The article leaves the board edition
unspecified. Here we hold the batch size fixed and compare both engines
on the same allocated GPU with our models and checks. This measures
the gap on Rapide's workloads. See the [list of Skild tasks](../homogeneous-steel/protocol.md)
for the difference in coverage.

* [RTX PRO 6000 Blackwell Server Edition](paired/rtx-pro-6000/device.txt)
  is the target for the Steel comparison. [L4](paired/l4/device.txt)
  remains the lower-power control. A100 testing is paused.
* Rapide `3338d99` used Release CUDA 12.8.1 with native SM89 and SM120 code.
  The control is the solver at `4f881e3`. The Modal validation script
  also targets SM80 for compatibility.
* [Steel 0.4.0](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
  uses Skild Newton at `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`,
  Warp 1.20.0 and NumPy 2.5.5. The [harness](../../../examples/newton_contacts/steel_homogeneous.py)
  runs FP32 and replays one CUDA graph per step.

## Controls and accuracy

Each measurement uses the median wall time of three trials of 50 steps,
resetting before every trial. The engines warm up for ten steps, once
per Rapide preset and before every Steel trial. Divide the world count
times 50 by elapsed seconds. This includes synchronization after each
step. Initialization, JIT, uploading, resetting, diagnostics and readback
are outside the timings. The two engines run sequentially on one
allocation per GPU. Each GPU runs both sizes in ascending order.

1. Rapide runs default FP64, tuned FP64 and mixed. The two latter
   settings use Baumgarte factor 0.2. The default is 0.01. All use
   a physical velocity tolerance of 1e-8. MixedDirect keeps FP64
   state, assembly, residuals and integration, with FP32 factorization
   and substitution. It applies one refinement and checks every
   original row, including skipped pivots. A failing world retries
   individually in FP64. Auto still selects FP64.
2. At 4,096 we then run previous mixed, previous tuned, new mixed and
   previous mixed in that order. At 16,384 we run previous mixed and
   previous tuned once each. The [FP64 controls](fp64.csv) compare the
   single tuned reading for each build.
   The extra readings are the numbered `repeat-*` files. For the
   [fixed-setting comparison](speedup.csv) take the median of the
   mixed throughput readings for each build, size, device and model.
   Solve times come from separate CUDA event replays. Solve saving
   is one minus new over old time. Solve share divides the new solve
   time by the sum of row, matrix, solve and integration times.
3. Steel runs default and tuned for each model. Tuned uses kinematics
   reuse and one iteration, with a sparse direct closure solve at
   relative compliance 1e-4 for loops. The two loops also use the
   [eight additional presets](../closed-loops/protocol.md). The
   [cross-engine comparison](best.csv) takes only the primary readings
   of each preset. It selects the fastest Steel configuration with a
   passing pair, then the fastest compatible Rapide configuration.
   Geometric means weight each mechanism equally. A few percent in
   either direction can reflect run-to-run variation in these short trials.

The [native benchmark](../../../examples/gpu_robot_benchmark.cpp) checks
final positions, orientations, linear and angular velocities of every
body in every world against CPU maximal coordinates within 1e-8. The
mixed diagnostic replay checks expected rank, physical residual and
retry status on every step. The [cross-engine checks](../../../tools/compare_homogeneous.py)
use the final link poses for all eight starts. Require anchor gaps no
larger than 0.1 mm in each engine and cross-engine agreement within
0.5 mm and 5 mrad. The tight test uses 0.05 mm for both distances
and 0.5 mrad. These are shared outcome checks. They do not establish
equal solver tolerances, impulse distributions or long-term drift.

The [summary](summary.csv) reports fractional throughput gains over
the control and ratios to Steel. The tight comparison repeats the
same preset selection under the smaller endpoint limits. The
[stage table](stages.csv) uses the primary measurement for each
selected pair. It compares the sum of row construction, matrix
assembly and integration with Steel's entire wall time per step.
The two times come from separate measurements. The difference is
an estimate of the work remaining even with an instantaneous solve.

## Profiling

For each sparse pivot we precompute the diagonal slot, row, column
length and the first two neighboring rows for each of eight lanes.
Four independent columns fit in a wave. The resulting extra storage
is 256 bytes per wave for the shared model plan, or 12,800 bytes for
G1's 50 waves. Each lane reads its next group of records together.
Numerical updates still execute one wave at a time. The ordinary
neighbor list handles entries beyond the first 16 off-diagonal slots.
There is no model-name dispatch or new limit on joint or contact rows.

[Before](profile/before.patch) and [after](profile/after.patch) are
temporary instrumentation patches for the control and optimized source
respectively. Each `prof-stages.csv` records 50 successive steps per
model in `prof.csv` order, at 4,096 worlds. The first three columns
give the number of rows, coefficient slots including fill, and waves.
The next eight columns are mean per-world elapsed SM cycles on lane
zero between clock samples, including stalls and synchronization.

* Load and scale, factor with first forward elimination, then back
  substitution and unscaling.
* First physical residual, forward substitution for the correction,
  then back substitution and correction accumulation.
* Final physical residual and report.

[Phase shares](phases.csv) divide each phase sum across 50 steps by
the sum of all eight. Substitution combines the two back passes and
the correction forward pass. These probes can change instruction
scheduling. The copy to the host inflates the instrumented solve
times in `prof.csv`. All speed claims use separate uninstrumented
builds and the [paired data](paired/).

## Development experiments

The [pilot folders](experiments/) contain independent sweeps at 4,096
worlds and paired runs at both batch sizes. In each sweep the first
number is execution order and the suffix identifies the variant.
Each sweep brackets its variants with control readings.
Use the mean of both control rates for each mechanism. The
[PTX smoke test](experiments/ptx-check.csv) predates the native SM120 build.

* [sub](experiments/sub/) stores one to four targets per lane separately
  from the column. Two had the best average performance on L4.
* [vec](experiments/vec/) packs the addresses into an eight-byte record.
  Variants 1–4 prefetch one, two, four or eight waves with two targets
  per lane. Variant 5 uses four waves and three targets.
* [cache](experiments/cache/) tests eight and sixteen waves, then eight
  with four doubles of Jacobian stride padding, reverse world order,
  or both. The small differences did not justify either layout change.
* [Absolute end offsets](experiments/absolute-end/best.csv) tested
  a typed record with a 16-bit end offset. Its [same-allocation controls](experiments/absolute-end/speedup.csv)
  showed 8.6% higher mixed throughput on RTX PRO 6000 and 5.0% on L4
  at 4,096 worlds. The [intermediate profile](profile/absolute-end/)
  uses that record.
* [layout](experiments/layout/) compares the absolute offset (`init`)
  with checking the relative column length (1), an invalid target byte
  (2) or a separate branch for long columns (3). The two length-based
  checks were essentially tied on RTX PRO 6000. Variant 1 removes the
  extra branch and keeps the bound check independent of the diagonal
  address.
* [Eight waves](experiments/eight/paired/) uses the new length check
  for both precisions. At 4,096 worlds this gained 14.9% in mixed
  throughput on RTX PRO 6000 but only 2.2% on L4. In tuned FP64 on
  RTX PRO 6000, FR3 fell from 18.09M to 13.49M world-steps/s.
* [L4 mixed sweep](experiments/unroll/) tried groups of 2, 4, 5, 6,
  7, 8, 10 and 12 waves. Four waves gave the best geometric mean.
  A [paired L4 run](experiments/four/paired/) with four waves in
  both precisions verified the mixed gain. FP64 still regressed on FR3.
* [FP64 sweeps](experiments/double/) tested one to eight waves on
  both GPUs. `current` uses eight waves. Seven waves recovered the
  FR3 loss on RTX PRO 6000 and three kept L4 closest to the control
  on FR3 while helping both humanoids. The final code uses 4/3 on SM89
  and 8/7 elsewhere for FP32/FP64. Only SM89 and SM120 were measured.

## Verification and reproduction

All [23 local CTest targets](local-ctest.txt) passed.
All 47 CUDA, 15 packing and 3 robot-model cases passed on
[L4](paired/l4/test_cuda.txt) and
[RTX PRO 6000](paired/rtx-pro-6000/test_cuda.txt). A new moving hub
exercises wide columns and partial groups against the CPU solver.
The tests include mixed and FP64 solves, retries and rollback.
Compute Sanitizer on L4 reported zero memory errors in
[seven cases](profile/after/l4/memcheck.txt), zero shared-memory
hazards in [three](profile/after/l4/racecheck.txt) and zero
synchronization errors in [five](profile/after/l4/synccheck.txt).
Those checks used the ordinary test executable. Only the separate
phase benchmark included the clock instrumentation.

Across 28 primary mixed diagnostic replays,
14,336,000 world-steps needed no retries. The maximum CPU state
error was 1.42e-12 and the maximum physical residual was 1.08e-12. The old and new executables agreed at CSV precision on
rank, maximum residual, state error, joint gap and angular error
for each fixed-setting comparison. The model set does not exercise
every conditioning or failure case. Dedicated CUDA tests force
rejection and verify the FP64 retry and rollback behavior.

To regenerate the three Rapide presets and Steel sweeps, run from
the repository root with Modal configured.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu RTX-PRO-6000 --worlds 4096,16384
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu L4 --worlds 4096,16384
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --best > build/best.csv
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --all-pairs > build/pairs.csv
```

Substitute `.notes/validation/sparse-substitution/paired` in the last
two commands to use the archived data. To reproduce the same-device
controls, build the previous executable at `4f881e3` and add invocations
of `gpu_robot_benchmark poses.csv 4096 mixed` or `tuned` in the order
above before starting Steel. Change the count to 16384 for the second
batch. For internal phases, apply the corresponding patch to each
revision and redirect the 4,096-world mixed benchmark's standard
error stream to `prof-stages.csv`.
