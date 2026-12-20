# Sparse joint assembly and Steel comparison on 19 December 2026

[Performance notes](../../performance.md) · [Summary](summary.csv) ·
[Per-model assembly costs](assembly.csv) · [All preset pairs](pairs.csv) ·
[Selected pairs](best.csv) · [Tighter checks](tight.csv)

## Scope and controls

Rapide `653f923` and the previous executable from `4b8102e` ran on the
same [RTX PRO 6000 Blackwell Server Edition](paired/rtx-pro-6000/device.txt)
or [L4](paired/l4/device.txt) as Steel 0.4.0. The Newton commit was
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, with Warp 1.20.0.
Both Rapide builds used Release CUDA 12.8.1 with native SM89 and SM120
code. The [previous comparison](../sparse-substitution/protocol.md)
describes the same workload, solver settings and timing boundaries.

Each batch repeats one mechanism with eight different loads or initial
conditions. There are five trees, a shared payload and an inline-four
cranktrain with a prescribed piston force. The cranktrain has rank 53
with 65 rows. All seven use rigid joints, with no contact, controller or
rendering work. These are local comparisons at fixed batch sizes. One
world-step advances a mechanism by 1 ms.

Each GPU ran 4,096 worlds followed by 16,384. Every result is based on
the median wall time for three trials of 50 steps, resetting between
trials. Rapide warms up for ten steps per preset and Steel for ten
steps per trial. Each engine synchronizes each step. Initialization,
compilation, uploads, diagnostic replays and downloads are untimed.

1. Run Rapide default, tuned and mixed. Default uses FP64 with a
   Baumgarte factor of 0.01. Tuned and mixed use 0.2. Mixed uses FP32
   for factorization and substitution with FP64 state, assembly,
   refinement residuals and integration. The physical tolerance stays
   at 1e-8 with selective FP64 retry. Auto still uses FP64.
2. Run previous mixed, previous tuned, new mixed and previous mixed at
   4,096. At 16,384 run only the first two controls. The numbered
   `repeat-*` CSVs record these extra runs. [Mixed speedup](speedup.csv)
   and [tuned FP64 speedup](fp64.csv) compare median rates per build
   and model. Stage comparisons also use the median per build. A time
   saving is one minus new divided by old. The reported aggregate saving
   is one minus the geometric mean of those time ratios.
3. Run Steel default and tuned FP32, including the extra
   [loop presets](../closed-loops/protocol.md) for the payload and engine.
   Steel replays one CUDA graph per step. Use only the primary Rapide
   readings for the cross-engine comparison. Select the fastest Steel
   preset with a passing pair, then the fastest compatible Rapide preset.
   Aggregate the seven ratios with equal weight via geometric mean.

The [comparison tool](../../../tools/compare_homogeneous.py) checks final
anchor gaps within 0.1 mm for both engines and end poses for every link in
all eight starts within 0.5 mm and 5 mrad of each other. The tighter test
uses 0.05 mm for both distances and 0.5 mrad for orientation. These limits
compare outcomes over 50 steps. Neither the impulse distribution nor
longer-term drift follows from those endpoints.

[Stage times](stages.csv) come from separate CUDA event replays for the
selected Rapide preset. Rows include velocity prediction, Jacobian and
right-hand side. Matrix includes the physical matrix and scaling. Solve
includes factorization, substitution, refinement and checks. The final
stage applies impulses and advances the state. Subtracting Steel wall time
from the sum of rows, matrix and integration estimates the cost remaining
if the entire solve were free. Profiling and wall times can differ.

## Kernel experiments

[Raw pilot results](experiments/) and [pilot comparisons](pilots.csv)
use mixed precision and 4,096 worlds. For each series the old binary ran
before and after the variants on the same GPU. Each mechanism's reference
is the arithmetic mean of those two rates. Each file stem records the
execution order followed by the variant number or `base`. Each series
compares a separate change against the same source revision. Do not add
the gains together. Results within a few percent can vary between runs.

* **fuse** combined Jacobian rows and matrix assembly in one block per
  world. Variants 0–2 used one thread per joint. Variants 3–5 delegated
  the global Jacobian stores to row threads. Variants 6–8 recomputed
  geometry per row. Each trio used 128, 192, then 256 threads. The
  fastest lost 15.1% of throughput. The row event only measures
  prediction here. The matrix event includes both fused stages.
* **matrix** assembled physical entries with 128, 256, 384 or 512 threads
  per world in variants 0–3. Variants 4–7 paired worlds at 384, 512,
  512 or 768 threads per block. Variant 6 assigned adjacent lanes to the
  same coefficient in neighboring worlds and gained 3.4%.
* **group** shared model inverse masses across two worlds in variants
  0–3 or four in 4–8. Shared angular data remained grouped by world.
  The pitches were fixed at 128, equal to the row count, or rounded
  up to an odd number. Thread counts were 512, 256, 384, 512 and
  512, 512, 512, 768, 1024 respectively. Four worlds with 768 threads
  gained 3.9% but used more shared memory.
* **inter** interleaved angular data and responses by world. Variants
  0–3 used two worlds and 256, 384, 512 or 640 threads. Variants 4–5
  grouped output lanes by world at 384 or 512 threads. Variants 6–7
  used four worlds with 512 or 768 threads. Variant 2 gained 4.0% on
  RTX and 2.0% on L4. The final implementation keeps the 128-row
  capacity and masks the unused lanes in odd batches.
* **rows** specialized hinge-only joint rows. All seven used known
  translation axes. Bits 1, 2 and 4 of the variant respectively skip
  the zero rotation term, simplify the angular cross product and select
  linear velocity components directly. Variant 7 gained 2.8% overall.
* **prefetch** fetched one more FP32 factor update per lane than the
  variant number. Four records in variant 3 gained 1.4% on RTX. SM120
  uses this shorter group for FP32. Other architectures and FP64 retain
  seven. Remaining updates always run in the tail loop.

Pairing changes access patterns, leaving the logical payload unchanged.
For example, G1 has 115 hinge rows with six FP64 angular components each.
Writing those components and reading them back for matrix assembly moves
11,040 bytes per world, or 172.5 MiB per step at 16,384 worlds. Writing
945 FP64 matrix entries and reading each once adds 236.25 MiB. These
are array sizes for the specified passes, excluding any later reads,
transaction overhead and cache effects. They are not measured DRAM traffic.

## Validation and reproduction

All [23 local test suites](local-ctest.txt) passed. The full GPU runs
passed 47 CUDA cases with 707,150 assertions on both
[RTX](paired/rtx-pro-6000/test_cuda.txt) and [L4](paired/l4/test_cuda.txt).
Both also passed the packing and robot model suites. L4 Compute Sanitizer
reported zero errors in [memcheck](sanitizer/memcheck.txt) across seven
cases, and zero errors or hazards in [racecheck](sanitizer/racecheck.txt),
[synccheck](sanitizer/synccheck.txt) and [initcheck](sanitizer/initcheck.txt)
across three cases each.

The 33-world regression compares both members of multiple pairs and the
unpaired last world to the CPU. The original test rotated the links
without rotating their centers of mass, which opened the hub joints.
CPU state upload projects these gaps away and GPU upload preserves the
input. The previous and new executables gave the same four impulse
failures on those inconsistent starts. The corrected fixture rotates
every COM along with its link, verifies the starting constraint norm
below 1e-12 and keeps the 1e-8 impulse bound.

To rerun the primary measurements with Modal configured, use the repository
root at `653f923`. The same-device previous-build controls require the
additional invocations described above. Use the previous
`gpu_robot_benchmark` executable from `4b8102e`, with a separate output
file for the poses and `mixed` or `tuned` as its last argument. Keep the
first previous mixed endpoints as `control-poses.csv`.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu RTX-PRO-6000 --worlds 4096,16384
uv run --locked --group modal modal run -m tools.modal_homogeneous --study sparse --gpu L4 --worlds 4096,16384
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --best > build/best.csv
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --all-pairs > build/pairs.csv
```

Substitute `.notes/validation/paired-assembly/paired` in the last two
commands to read the archived runs. Each folder includes the GPU model,
test reports, primary timing CSVs, extra controls and losslessly compressed
poses. For the tight comparison, filter the full table on `tight` before
applying the same Steel-first ordering.

## Is one FP32 pass sufficient?

A separate [instrumented RTX run](refinement/gpu.txt) recorded the peak
absolute physical residual across every original constraint just before
the correction. The first eight worlds cover every distinct start. The
[raw observations](refinement/residual.csv) contain 50 steps for each
start, with the row count uniquely identifying the model. The run always
applied the correction, so later samples begin from refined trajectories.
The [instrumented timings](refinement/results.csv) include diagnostic
overhead and are excluded from the speed comparison.

[Only 1,222 of 2,800 samples](refinement/summary.csv) met 1e-8 on the
first pass. ANYmal C and H1 passed all 400 samples each. G1 passed
390, Franka 32 and the remaining three mechanisms zero. Only 30 samples
met 1e-10. Passing a single residual check also leaves open the question
of accuracy after repeated steps. A previous
[L4 early-exit experiment](../sparse-mixed/experiments/early-l4/4096-0-mixed.txt)
failed the CPU trajectory check on Franka and G1. Retain one correction
and the final FP64 validation for every mixed solve.

To reproduce the probe, apply [the instrumentation](refinement/instrument.patch)
with `git apply --unidiff-zero` in a working copy at `653f923`. Rebuild
the benchmark, run `gpu_robot_benchmark poses.csv 4096 mixed` and separate
the lines starting with `first,` from the usual CSV. The remaining fields
on those lines are row count, world number and absolute residual.
