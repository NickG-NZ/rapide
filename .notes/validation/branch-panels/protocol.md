# Register elimination on independent branches, 19 December 2026

[Performance summary](../../performance.md) · [Model coverage](layout.csv) ·
[Fixed mixed settings](speedup.csv) · [All preset pairs](pairs.csv) ·
[Shared endpoint limits](best.csv) · [Tighter limits](tight.csv)

## What ran

The comparison uses the [paired assembly protocol](../paired-assembly/protocol.md)
with Rapide `1b9c251` and the control executable from `f502349`. Both
use CUDA 12.8.1 Release, native SM89 and SM120. We ran both builds
and Steel 0.4.0 sequentially on a single allocation per GPU. Hardware
details are in the [RTX PRO 6000](paired/rtx-pro-6000/device.txt) and
[L4](paired/l4/device.txt) folders. Steel uses Skild Newton at
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and NumPy 2.5.5.

Each batch repeats one mechanism at 4,096 or 16,384 worlds with eight
distinct loads or starts. The five trees, bimanual payload and prescribed
inline-four cranktrain cover 35–115 joint rows. There are no contacts,
controllers, heterogeneous batches or rendering in this experiment.
One world-step advances one mechanism by 1 ms. Time three trials of 50
steps per preset and take median elapsed wall time. Warm up for ten
steps per Rapide preset and per Steel trial. Synchronize after each step.
Exclude setup, transfers of starting states and results, compilation
and diagnostic replays from timing.

1. Run Rapide default FP64, tuned FP64, and mixed. Default Baumgarte
   factor is 0.01, tuned and mixed use 0.2. All retain the 1e-8 velocity
   tolerance. MixedDirect uses FP32 factors and substitutions, one
   correction, FP64 state, assembly, physical residual and integration.
   The nominal default solver stays in FP64.
2. At 4,096 run previous mixed, previous tuned, new mixed and previous
   mixed. At 16,384 only run the first two controls. Each numbered
   `repeat-*` file records one of these extra results. Compare median
   readings within each build at each fixed preset. A gain is the new
   rate divided by the old rate minus one. A time saving is one minus
   the new time divided by the old time. [Mixed](speedup.csv) and
   [tuned FP64](fp64.csv) use these definitions. [Assembly](assembly.csv)
   also includes endpoint differences from the original mixed executable.
3. Run Steel FP32 default, tuned, and the extra
   [loop configurations](../closed-loops/protocol.md). The comparison
   uses each engine's primary readings. Select the fastest passing
   Steel preset first, then the fastest compatible Rapide preset.
   Aggregate per-model ratios by geometric mean. The [summary](summary.csv)
   also shows default against default and results after tightening
   the endpoint limits. Small differences can change sign in short trials.

The [comparison](../../../tools/compare_homogeneous.py) checks poses
of all links for the eight starts at the final step. Both engines must
close the joint anchors within 0.1 mm. Position and orientation differences
must be at most 0.5 mm and 5 mrad. The tight criteria are 0.05 mm for
both distances and 0.5 mrad for orientation. The engines have different
constraint formulations. These common outcome checks say nothing about
equality of joint impulses or long-horizon stability.

The [stage breakdown](stages.csv) uses separate event replays of the
primary Rapide presets. Rows include prediction and the right-hand side.
The matrix stage includes scaling. Solve includes the first elimination,
substitutions, refinement and final residual checks. Integration applies
the impulses and advances the state. The sum excluding solve estimates
what would remain with an instantaneous linear solver. Compare cautiously
with Steel's wall time per step because these are separate measurements.

## Branch detection and numerical work

The [planner](../../../rapide/gpu/sparse_plan.hpp) searches from the first
wave of the existing minimum-degree schedule. A group spans five waves and
up to four branches. Each active branch must remove five consecutive rows
against one other five-row block. The ten rows are already disjoint across
branches in the first wave. The planner verifies the exact slots for
the two triangles and the 5×5 block between them. The first incomplete
or incompatible group ends the optimization. This works on a prefix
of a looped mechanism, with the coupled or irregular remainder left to
the original pivot schedule.

The [kernel](../../../rapide/gpu/sparse_branch.cuh) keeps the five rows
of a panel in registers in five lanes. Each lane owns one row of each
triangle and one row of the connecting block. Shuffles exchange pivot
values and multipliers. The warp writes back updated columns and the
neighbor's Schur complement, synchronizing once per five pivots. It uses
the same panels during the two reverse solves and the forward correction.
Reverse substitution sums the external and internal terms in a different
order, so rounding can differ. FP64 residual checks cover every original
row, including dependent ones, and rejected worlds retry in FP64.

For G1 the [schedule](layout.csv) covers 18 panels, 90 of 115 rows.
Five groups require 160 bytes of descriptors per model, shared by all
worlds. There is no extra per-world allocation. Physical matrix assembly
still completes before factorization. The [overlap trials](experiments/overlap/)
below explain why the production version retains that boundary.

## Development measurements

[Raw CSVs](experiments/) and [aggregate pilot results](pilots.csv)
preserve the rejected experiments. File names use execution order and
variant number. The previous executable ran before and after each series.
For each model, compare against the mean of those two control readings.
All pilots use mixed precision at 4,096 worlds unless indicated.

* **overlap** assembled the entries required by the first pivots,
  including future diagonals receiving updates. One warp eliminated
  those pivots while the remaining warps assembled the disjoint
  remainder. The hundreds digit specifies completing the solve in
  the same block (1) or saving the partially reduced FP32 system for
  a second kernel (2). The tens digit gives threads in multiples of
  64, and the units digit counts groups of five waves to eliminate
  early. The FP64 entries remained available for residuals and retries.
  Here the solve event covers both assembly and solve, so compare
  combined time. The fastest variants lost 4.1% on RTX and 6.4% on L4.
* **chain** tested register operations with the original assembly
  kernel. Variant bits 1, 2 and 4 enable panel factorization, forward
  and back substitution respectively. Variant 0 keeps the ordinary
  path in the pilot executable. [chain16](experiments/chain16/) repeats
  the leading variants at 16,384. Using all three operations gained
  6.8% on RTX and 7.8% on L4 at that size. At 4,096 the same choice
  slowed several small RTX cases.
* **tune** compressed each panel into eight bytes by encoding the
  neighbor's column length and the number of intervening rows. The
  units digit retains the chain flags. The remaining digits control
  waves of substitution indices read ahead, with zero selecting the
  prior eight. Four waves gained 9.5% on RTX. The next
  [integrated build](experiments/initial/) used 93 registers on
  Blackwell and lost 5.7% at 4,096 despite the shorter lookahead.
* **reduce** varied lookahead in the units digit. Variants 2–4 advanced
  the tail pointers, 12–14 advanced the starting wave instead. Variants
  24 and 34 tested ceilings of 80 and 72 registers, with 33 reducing
  lookahead to three. The 80-register version gained 8.8%. See the
  [uncapped allocation](experiments/reduce/rtx-pro-6000/original.txt)
  and [pilot resources](experiments/reduce/rtx-pro-6000/resources.txt).
  The final code uses a separate branch kernel with an 80-register
  limit on SM120 only and four waves of lookahead. Its
  [resource report](paired/rtx-pro-6000/registers-final.txt) shows
  77 registers for SM120 and 94 for SM89. The two sections of each
  binary resource report are SM89 then SM120.

## Correctness and limits

All [23 local suites](local-ctest.txt) passed. Both GPUs passed 48 CUDA
cases with 711,853 assertions, 16 packing cases and three robot model
cases. See [RTX tests](paired/rtx-pro-6000/test_cuda.txt) and
[L4 tests](paired/l4/test_cuda.txt). Tests compare impulses and states
to the CPU, check rank and net impulse for the redundant cranktrain,
and deliberately skip a pivot inside a chain. Only the loaded world
requires an FP64 retry. With fallback disabled the entire step rolls back.

[Independent host checks](check_plans.cpp) generated 512 graphs each of
four kinds, namely randomly numbered chains, trees, trees with a closing
edge and graphs with mixed three-, five- and six-row blocks. They verified
each predicted slot against the full symmetric slot map and disjoint row
sets within each group. The [run](check_plans.csv) covered 18,058 active
panels. It checks indexing, distinct from simulating the corresponding
physical mechanisms.

L4 Compute Sanitizer found zero errors in [eight memory cases](sanitizer/l4/memcheck.txt)
and zero errors or hazards in five cases each under
[racecheck](sanitizer/l4/racecheck.txt), [synccheck](sanitizer/l4/synccheck.txt)
and [initcheck](sanitizer/l4/initcheck.txt). On the Modal RTX PRO 6000
allocation the sanitizer reported an unsupported device with the
[CUDA 12.8](sanitizer/rtx-pro-6000/12.8/memcheck.txt),
[13.1](sanitizer/rtx-pro-6000/13.1/memcheck.txt) and
[13.5](sanitizer/rtx-pro-6000/13.5/memcheck.txt) packages. Treat all
RTX sanitizer output as inconclusive. The ordinary tests and paired
benchmarks ran separately.

## Reproduction

The [previous protocol](../paired-assembly/protocol.md) gives the Modal
commands and the expected file names. Use `1b9c251` for the new executable,
`f502349` for the control, and the order above. Use the following commands
from the repository root to regenerate the cross-engine tables from the
saved pose and timing files.

```sh
uv run --locked --group viewer python tools/compare_homogeneous.py .notes/validation/branch-panels/paired --best > build/best.csv
uv run --locked --group viewer python tools/compare_homogeneous.py .notes/validation/branch-panels/paired --all-pairs > build/pairs.csv
```

To reproduce the rejected early-elimination experiment, apply
[the pilot patch](experiments/overlap/early.patch) with
`git apply --unidiff-zero` to `f502349` and rebuild the CUDA benchmark.
For example, run `VARIANT=242 build/Release/gpu_robot_benchmark poses.csv 4096 mixed`.
Only use the recorded variants, as the experiment expects a valid CUDA
block size. The production solver has no environment variable or runtime
switch for these experiments. For the host graph check, compile
`check_plans.cpp` with C++20, the repository root and Eigen on the include
path, and assertions enabled.
