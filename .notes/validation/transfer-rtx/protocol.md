# Changes in support during frictional contact on RTX PRO 6000

[Performance notes](../../performance.md) · [Predictor](../../gpu-admm.md) ·
[Paired measurements](speedup.csv) · [Stages](stages.csv) · [Repeat](repeat.csv) ·
[200-step cases](stress.csv) · [Iteration counts](tail.csv) · [Impulses](impulses.csv) ·
[Dense grid](heights.csv) · [Cost of the correction](correction.csv) ·
[First Steel sweep](best.csv) · [Final sweep](final/best.csv) ·
[Every final pair](final/pairs.csv) · [Final summary](final/summary.csv)

## What stalled

The [previous mixed solver](../compact-mixed-rtx/protocol.md) passed
the physical residual tests but was slow during oblique H1 landings.
Two different events made the friction solve expensive.

* A sole point enters the 1 mm detection band before it carries load.
  In world zero, steps 7 and 8 already had eight contacts and zero
  impulses. On step 9 the old predictor reused the empty set. It spent
  141 ADMM iterations finding the impact impulse.
* In the same world, eight points were still loaded at step 118 with
  mixed elimination. With FP64 only five carried weight by step 80.
  Removing every point predicted to require tension at once can leave
  too few points supporting the foot. The remaining points have to
  transfer load again. On steps 119 and 120 the previous mixed solver
  needed 136 and 428 iterations.

The [new predictor](../../../rapide/gpu/contact_kernels.cu) tries all
points if the previous set was unloaded and at least one reduced
normal RHS is positive. When a sticking estimate requires tension,
remove just the most negative scaled normal and its two tangents.
Recompute the other loads before removing any other point. Bound
the predictor at eight attempts. A failed guess still has the usual
fallback. Every detected point participates in ADMM and physical
verification. There are no changes to the joint equations, friction
cones, 1e-8 tolerances, iteration budget, mixed eligibility or contact
capacity. The rule applies to reduced friction systems in one warp.
It uses no robot names or foot geometry.

## Pilot experiments

The [trial archive](pilots.csv.gz) and [median rates](pilots-summary.csv)
use separate RTX allocations for each experiment. Run names have a
sequence number followed by the mode. Compare within an experiment.
The reported ADMM iteration count excludes predictor factorizations
and any rejected mixed attempt. Wall time includes both.

* `pressure` (eight heights) and `stress` (4,096 heights) varied the
  starting estimate and the compact mixed Schur matrix. Mode 7 used
  90% of the last impulse with a 3e-6 shift. Mode 40 increased the
  raw contact block by one part per million before subtracting the
  joint response, with a 1e-9 shift toward zero. Both improved the
  eight-height test and slowed the diverse batch. Neither was kept.
* `active` and `astress` compare rules for predicted tension. Mode
  4 allowed eight attempts but still released all tensile points at
  once. Mode 5 released the most negative point first. Mode 6 used
  the first zero crossing from the last impulse. In the eight-height
  test, extra attempts alone left the mean at 5.16 iterations. Mode 5
  reduced it to 2.30. With distinct heights, throughput rose from
  2.26 to 2.74 million world-steps/s.
* `impact` tests that rule with the empty-set change. Mode 0 is the
  prior build's behavior, mode 4 releases one point at a time, mode 1
  changes just the empty set in the regular pass, and mode 13 combines
  both rules in both passes. The combination reduced the distinct-height
  mean from 5.25 to 1.30 and the retry fraction from 5.51% to 3.44%.
* `group` varies the number of worlds per group and concurrent streams
  on ANYmal C at 32,768 worlds. For mode m, the group size is
  128 × floor(m / 10) and the stream count is m modulo 10. Mode 48
  is the production schedule. Mode 68 reached 9.68 million on landing
  versus 9.28 for the bracketing controls. See the follow-up below.
* `graph` tests capturing the dynamics launches after the first step
  with a separate CUDA graph for each buffer swap. Mode 0 replays the
  production schedule. Collision detection and status synchronization
  stay outside capture. At 4,096 worlds ANYmal C landing improved from
  7.73 to 8.18 million. At 32,768 it went from 9.23 to 9.15 million.
  The `small` trial allocated the warp factor according to reserved rows
  with an odd pitch based on active rows. It also failed to improve
  throughput at 32,768. We dropped the graph and smaller factor.

## Regression checks

Mode 13 still used the ordinary 1% warm-start screen. The
[sideways landing](diagnostic/unfiltered.txt) at −0.4 rad failed at
step 9 with both penalties. This was a sliding impact. The
[original](diagnostic/impact-0.txt) and [single-release](diagnostic/impact-4.txt)
solvers finished that step in 1,184 and 1,085 iterations for penalties
1 and 0.03. The [combined trial](diagnostic/impact-13.txt) exhausted
2,000 with both settings. On a matching layout with zero previous
load, the final version only accepts an initial projection within
both physical consensus and dual-change bounds. A poor guess gives
way to the ordinary solver.

The [new test](../../../test/test_cuda_contacts.cpp) reproduces the
mixed load transfer at 4,096 worlds with the benchmark detector. It
limits only this test to 256 iterations per step. The previous build
failed the cap. At step 128 the first combined trial differed from
FP64 by up to 6.54e-8 m, 7.03e-7 rad, 2.80e-6 m/s and 2.12e-5 rad/s.
A single 2e-6 threshold for all four quantities was too tight for
velocity and loose for pose. The test bounds accumulated differences
at 1e-7 m, 1e-6 rad, 5e-6 m/s and 5e-5 rad/s respectively, and checks
that the contacts remain present with only a subset carrying load.
The existing per-step residual tests are unchanged.

## Benchmark setup

Use the [previous protocol](../compact-mixed-rtx/protocol.md#measurement)
with homogeneous systems on one RTX PRO 6000 Blackwell Server Edition
per allocation. Both engines use a 1 ms timestep and friction 0.6.
Rapide includes specialized sphere–plane detection, dynamics and
synchronization. Steel uses Newton collision detection. There is no
controller, rendering or general whole-body collision. Rates count
world-steps per second. The models, solver accuracy checks and presets
are unchanged. The 50-step comparisons use the standard joint bias
factor 0.01. For 200 steps the factor is 0.2 to limit position drift.

* On the [paired allocation](paired) compare `8fb2c86` and the new build
  in that order and then in reverse. Warm up ten steps, take the median
  of three reset 50-step trials at penalty 0.03 for each invocation and
  average each build's two median rates. Profiled stage times sum
  overlapping streams and cannot be added to estimate wall time.
* The [long tests](stress.csv) use three reset trials per case.
  The paired allocation includes `0e5febe` as `original` (FP64 on
  the humanoids), `8fb2c86` as `previous`, and the candidate as `new`.
  The repeat allocation toggles mixed elimination on the candidate.
  All 4,096-height runs preserve the same first eight initial states.
* The [reference allocation](reference/rtx-pro-6000) repeats the prior
  and new tuned runs, then runs the new defaults and eight Steel v0.4.0
  presets from Newton revision `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`.
  The [comparison script](../../../tools/compare_homogeneous.py) selects
  the fastest passing Steel preset and compatible Rapide preset for
  each case. The geometric mean weights each of the six cases equally.
  A passing pose comparison does not establish identical contact loads.

## Results for d0a97e8

The [57 CUDA cases](paired/cuda.txt) and [23 CPU tests](ctest.txt)
passed. On the 50-step runs all H1 landing world-steps reported one
iteration. At 32,768 worlds the ADMM stage fell by 47%. Timings
include the predictor, which still does a factorization and solves
when there is a sticking estimate. G1 landing slowed by 1.8% in the
paired comparison, even though it also needed only one iteration.
The maximum sampled final position difference from `8fb2c86` on
any of the six cases was 2.66e-10 m at both sizes.

In the 4,096-height diagnostic replay world zero still carried weight
on all eight points through step 118. It switched to five at step 119.
The accepted solve took one iteration each on steps 9, 119 and 120,
all after an FP64 retry. Across the full grid, the count over 100
iterations in steps 0–19 fell from 4,195 to 217 and in steps 20–199
from 8,348 to 230. Over 200 steps this translated to a 24.9% gain
in the paired runs and 25.9% on the second allocation. On the
second allocation the new mixed solver beat the new FP64 solver by
3.5% on the 4,096-height H1 test and 17.5% on eight heights.

The [history](history.csv.gz) includes all steps for the original
eight worlds, with scaled-back normal impulses, plus every solve that
exceeded 20 iterations in the other worlds. `flow/trial` and
`flow/double` use the prior code with and without mixed elimination.
`fixedref/mixed` and `fixedref/fp64` use `d0a97e8`. Only counts above
20 iterations are complete across the full grid. The [impulse
comparison](impulses.csv) uses the [earlier FP64 humanoid traces](../assembly-friction-rtx/trace-new.csv.gz)
and the [new 50-step traces](trace-new.csv.gz). Both contain all three
components for the same 14,480 point observations.

## Denser height grid

The 32,768-world 50-step runs repeat eight heights. The new 200-step
stress test also tried 32,768 distinct heights. This changes the
encountered impacts. It subdivides each 0.2 mm interval into 4,096
parts using the same formula as the 4,096-height run.

Both [mixed](diagnostic/cap-mixed.txt) and [forced FP64](diagnostic/cap-fp64.txt)
failed at world 5,768 in `d0a97e8`. The corresponding large CSVs have
headers only. An untimed 24-step replay with a diagnostic cap of
10,000 exposed seven worlds above 2,000 iterations at penalty 0.03
and three at penalty 1. The worst took 4,738 at penalty 0.03. The
prior build `8fb2c86` showed the same seven and the same peak.
No failed timing is included in any throughput result.

The [diagnostic data](grazing.csv.gz) and [summary](grazing-summary.csv)
record experiments on that problem. `completed` only indicates whether
a trial reached its last diagnostic step at the extended cap. Failed
trials have an error row. Ignore partial counts from these runs. The
first four groups use the full 32,768-height grid over 24 steps.
For `prior` and `peak`, modes 0 and 1 are penalties 0.03 and 1 on
`8fb2c86` and `d0a97e8` respectively. The extra `peak` modes try
0.0001, 0.001, 0.1 and 0.01 in order. All other sweeps start at 0.03
except `which`, which uses 1.

* `graze` varies the two penalties of the 25-step redistribution
  and consensus phases. Low bits 0–7 select 1e-4, 3e-5, 1e-5, 3e-6,
  1e-6, 3e-4, 1e-3 and 3e-3. Bits 256, 512 and 1024 change the high
  penalty from 0.1 to 0.03, 0.3 and 1. Bits 16 and 32 raise the
  secant limit to 100 and 1,000. Bits 64 and 128 relax the near-linear
  drift detector from 1e-12 to 1e-8 and 1e-4.
* `late` changes the high penalty after 600 iterations. Bit 128
  postpones the change to 1,000. Low values 0–10 choose 0.1, 0.125,
  0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1 and 2. Bit 16 raises
  the secant limit to 100. Mode 19 left just one world over budget,
  but that solve still needed 3,547 iterations. Other variants tried
  over-relaxation or a lower redistribution penalty.
* Subsequent pilots use a 4,096-world subset for 17 steps. Five of
  the eight original height bands sample 512 consecutive offsets
  centered on the hard impacts. The other three keep the original
  4,096-height sampling. The pilot control reproduces all seven
  over-budget solves and the same 4,738 peak. `multi` tried a
  two-direction least-squares extrapolation using four successive
  cycle samples. `cycles` shortened each phase from 25 iterations
  to 2–20 after 600 iterations. Neither fixed every stall.
* `polish` and `which` test a local Newton correction. Low bits 0–3
  select projection scales 0.1, 0.01, 1 and 0.001. Bits 4 and 8 select
  a diagonal shift of 1e-7 and 1e-11 respectively in place of 1e-9.
  Bit 16 had no effect. Bit 32 starts corrections at 300 instead of
  600. Bit 64 retries every 100 iterations instead of every 300.
  Mode 32 fixed the 0.03 sweep but still failed at penalty 1 on
  [world 5,776](diagnostic/initial-default.txt) and in the
  [expanded regression test](diagnostic/initial-newton.txt).
  Mode 65 passed both pilot grids and the [20-world test](diagnostic/selected-newton.txt).

## Verification on the full grid

The [correction](../../gpu-admm.md#local-correction-for-grazing-impacts)
in `768b866` uses mode 65 in the ordinary FP64 warp path. It only runs when a
reduced Coulomb contact problem is still in the grazing cycle after
600 iterations. The mixed attempt is unchanged. Reported iterations
count ADMM iterations, excluding up to 12 local equation evaluations
per correction attempt. Wall time includes all attempts. The 2,000
ADMM limit and all five acceptance tests remain in force.

The [final trials](heights.csv) completed three 200-step runs for
each configuration on the same RTX allocation. Every trial at
32,768 distinct heights completed 6,553,600 world-steps. At penalty
0.03 the mixed and FP64 results were 4.74 and 4.25 million
world-steps/s, a gain of 11.5%. Both peaked at 1,501 iterations.
At penalty 1 the mixed solver reached 4.79 million and peaked at
1,401. At 4,096 heights and penalty 0.03 the mixed solver reached
3.00 million and peaked at 801. All reported residuals were at most
1e-8. This stress test only measures Rapide.

The [CUDA suite](confirm/cuda.txt) passed all 57 cases, including
the seven difficult heights at both penalties. The 200-step regression
test also verifies joint closure and continued contact on both feet.
Both CUDA 12.8 and CUDA 13.1 Compute Sanitizer rejected the RTX
device. The [13.1 logs](checks) show the underlying test passing
and the tool exiting with an error. Memory, synchronization and
race checks are inconclusive.

The [paired 50-step runs](correction.csv) compare `d0a97e8` with
`768b866`. No case reached iteration 600. All sampled poses and
reported residuals, iterations, retries and joint gaps matched.
Across all six cases the geometric mean changed by −2.3% at 4,096
and +0.4% at 32,768. The largest loss was 4.9% on ANYmal C landing at
4,096. In the [final repeat](final/speedup.csv) at that size, with
the same execution path, the difference was −0.5%. The uncertainty
on the smaller batch is material.

## Small contact systems at 32,768 worlds

In `regroup` we repeated modes 48 and 68 on `768b866` in the order
ABBA BAAB. At eight streams the larger groups reduced launches
per stage from 64 to 43. The average of four median rates improved
from 9.56 to 9.90 million on ANYmal C landing (+3.5%) and from
9.80 to 9.88 million on support (+0.8%).

`920d108` uses groups of 768 for SM 12.0 batches of at least
32,768 worlds with a 20-row serial section, at most 12 reserved
contact rows and at most 72 rows in total. This uses 6,144 scratch
slots instead of 4,096, about 182 MiB extra at stride 72. The number
of available contacts is unchanged. Growing the reservation past
either row limit reverts to 512 after the allocation succeeds.

The [schedule comparison](schedule.csv) ran `768b866` and `920d108`
in both orders. ANYmal C improved by 4.1% on landing and 0.9% on
support. All six cases produced the same sampled poses and solver
statistics. The [CUDA tests](schedule/cuda.txt) also passed. After
each timed ANYmal C scenario a temporary harness copied the device
contacts into a buffer with one extra slot per world. It stepped the
profiled simulator once with that pitch and again with the original
pitch. Both runs returned success for every world.

## Final Steel comparison

The [last allocation](final/reference/rtx-pro-6000) compared
`d0a97e8` (`control`, `previous`) with `920d108` (`tuned`, `repeat`)
in that order then in reverse, using the unmodified benchmark. It
also ran the final defaults and all eight Steel presets on the same
device. The [paired change](final/speedup.csv) averages both orders.
The [Steel selection](final/best.csv) uses the first tuned invocation
and the defaults as candidates, as in the first sweep. The two
rightmost columns of [the summary](final/summary.csv) compare the
two Rapide builds over both orders and over the first order alone.

## Reproduction

From the repository root, regenerate the tables from the archives
or request a fresh 50-step comparison on Modal with the commands below.

```sh
uv run --locked --group viewer python .notes/validation/transfer-rtx/report.py
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
```

On the RTX host with the Release CUDA targets built, run the
ordinary tests, the 200-step benchmarks and a larger contact manifold.

```sh
build/Release/test_cuda
build/Release/gpu_foot_benchmark --extended .03 4096
build/Release/gpu_foot_benchmark --distinct-heights .03 4096
build/Release/gpu_foot_benchmark --distinct-heights .03 32768
build/Release/gpu_foot_benchmark --distinct-heights 1 32768
build/Release/gpu_foot_benchmark --manifold 32 64 4096
```

The forced FP64 runs used a temporary benchmark override setting
`options.mixed_elimination = false`. The diagnostic sweeps, history,
impulse traces and buffer growth checks used temporary instrumentation.
The standard timing commands above do not enable it.
