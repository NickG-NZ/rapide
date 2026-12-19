# GPU defaults and contact scaling, 2026-12-19

## Paired measurements

The [default results](defaults.csv) compare the previous Rapide defaults
at `f38c983`, the solver in `d0a0dcf` and Steel 0.4.0. See the
[full comparison](comparison.csv) for the preset sweep and endpoint errors.
Each GPU ran all three binaries sequentially in one Modal allocation.
We built Rapide in CUDA Release mode for SM80 and SM89. We saved the old
binaries before rebuilding with the changes. Steel used the same Newton
revision `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0
and NumPy 2.5.5 as the [previous study](../homogeneous-steel/protocol.md).

For each group we ran the new Rapide presets, the baseline default and
then Steel. Each batch repeated one model in 4,096 worlds. We used 10
warmup steps and three 50-step trials from reset at 1 ms per step. We
divide 204,800 by median stepping seconds. For the four-bar, use
`wall_ms` or `stepping_world_steps_per_second`. Its roundtrip column
also includes state transfers. We time through host return, including
per-step synchronization. The foot timings include collision detection.
They exclude policy execution, transfers, setup, JIT and profiling.
Each task has equal weight in the geometric means. Individual timing
ratios can change with GPU allocation, clocks and launch overhead.

The [raw files](paired/) include the old `baseline-default.csv` in
each task directory. The following commands reproduce the current
Rapide and Steel measurements and recheck the archived pose samples.

```sh
modal run -m tools.modal_homogeneous --gpu L4 --worlds 4096 --output-dir build/recheck
modal run -m tools.modal_homogeneous --gpu A100 --worlds 4096 --output-dir build/recheck
python tools/compare_homogeneous.py build/recheck > build/recheck.csv
python tools/compare_homogeneous.py .notes/validation/gpu-defaults/paired > build/archived.csv
```

To reproduce the baseline, build the same three executables at `f38c983`
and run `gpu_joint_benchmark 4096 default`, `gpu_robot_benchmark poses.csv
4096 default` and `gpu_foot_benchmark poses.csv 4096 default`.
The old and new joint-only paths above 32 joint rows both use SparseDirect.
Do not attribute timing movement on those seven cases to the new solver.

The raw default comparison includes every case regardless of endpoint
agreement. Rapide now selects Direct through 32 rows and uses contact
warm starts. The initial penalty remains 1. The common output comparison
uses the previous primary sweep's selections, fixed across both GPUs.

| Cases | Rapide | Steel |
| --- | --- | --- |
| Five joint-only trees, four-bar and cranktrain | tuned | tuned |
| Two arms with a shared payload | default | default |
| G1 and ANYmal C support and landing | tuned | i12 |
| H1 support and landing | tuned | i32 |

The tuned foot preset uses penalty 0.03 and both tolerances at 1e-8.
Steel's i12 and i32 use stabilization 0.01, kinematics reuse and 12 or
32 iterations. We did not repeat the finer iteration sweep from the
previous report. These preset choices and GPU allocations differ from
that follow-up. Steel's iteration budget has no one-to-one conversion
to an impulse or physical residual tolerance.

For the standard check we require final anchor gaps and foot penetrations
at most 0.1 mm, and maximum link disagreement at most 0.5 mm and 5 mrad.
The four-bar uses the analytic check. See the previous protocol for the
sampled poses and detailed thresholds. Agreement over 50 ms cannot
establish which solver is more accurate, verify individual impulses or
predict behavior over a long trajectory. The same specialized sphere-plane
collision and passive fixtures are used here as in the prior study.

## Choosing the defaults

[Calibration runs](calibration/) used the old binary sources with the
[benchmark patch](calibration/benchmark.patch) applied at `f38c983`.
We set `MASS` to 0.1, 1, 10 and 100, `RHO` to 1 or 0.03, and `WARM`
to 0 or 1. Multiplication by the same factor preserves the relative
mass distribution and scales the inertia tensors. All 16 combinations
passed six eight-world, 50-step probes (`--probe 0.03`, overridden by
the environment). Only mass factor 1 was timed at 4,096 worlds on L4.
The probe files have zero wall times by design.

| Initial penalty | Warm start | G1 support | G1 landing | ANYmal C support | ANYmal C landing | H1 support | H1 landing |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Off | 0.496 | 0.569 | 0.588 | 0.688 | 0.181 | 0.220 |
| 1 | On | 0.894 | 0.938 | 1.567 | 1.626 | 0.920 | 0.872 |
| 0.03 | Off | 0.720 | 0.749 | 1.146 | 1.218 | 0.255 | 0.303 |
| 0.03 | On | 0.898 | 0.920 | 1.606 | 1.650 | 0.942 | 0.905 |

Units are millions of world-steps/s. Warm starts produced most of the
speedup. Reducing the penalty with warm starts changed G1 landing by
−2% and H1 landing by +4%. We retained 1 because these support and
landing tasks provide little evidence about a global penalty for other
contact regimes. Rescaling all masses together leaves mass ratios
unchanged and provides limited information about ill-conditioned systems.

## Contact stress cases

Run these commands on each GPU with the updated Release build.

```sh
build/Release/gpu_foot_benchmark --extended 1
build/Release/gpu_foot_benchmark --distinct-heights 1
build/Release/gpu_foot_benchmark --manifold 8 1 4096
build/Release/gpu_foot_benchmark --manifold 11 1 4096
build/Release/gpu_foot_benchmark --manifold 16 1 4096
build/Release/gpu_foot_benchmark --manifold 32 1 4096
build/Release/gpu_foot_benchmark --manifold 32 32 4096
```

The [L4](stress/l4/) and [A100](stress/a100/) stress runs used separate
allocations from the paired runs. The 200-step cases use joint stabilization
0.2, initial penalty 1 and warm starts. The standard and manifold runs use
joint stabilization 0.01. The manifold trials add evenly spaced spheres
on the long edges of G1's soles. The mixed case samples 32 points in 128
worlds and eight in the remaining 3,968. Dense worlds are indices divisible
by 32, so they all use the first landing height. The final mean count was
8.75. The support and landing rows in the CSV include the mean over worlds
at the final step. The replay verifies the solver path, residuals and
active row count in every world on every step. It checks final closure
in the first eight worlds, or all worlds for distinct heights.

[Scalar tile trials](scalar/) used the same wide warm starts and shared
Cholesky factor but no compact hinge basis, grouped substitution or cached
single-body responses above 32 contact rows. These ran on different
allocations from the final stress trials. For G1 support at 11 points,
L4 elimination fell from 7.61 to 1.90 ms and A100 from 2.64 to 0.63 ms.
At 32 points it fell from 14.92 to 9.65 ms and 5.44 to 3.23 ms.
The initial grouped implementation skipped the serial tail for a wide
tile. The 32-point test caught the factor failure. The checked version
passes the same plan, including serial pivots, to every tile.

## Validation and limits

Both GPUs passed the 45 CUDA, 13 packing and three robot-model cases.
The [boundary rerun](boundary/) includes the additional 224-row and
225-row assertions. The CUDA cases exercise changing contact endpoints,
a tangent pair spanning tiles, switching between reduced and full ADMM,
rank deficiency, rollback, opt-out from warm starts and per-world retries
for small joint systems. The tiled tests compare to CPU ADMM and check
the last loaded impulse and all unloaded impulses at 32, 33, 64, 65,
96 and 97 frictionless points.

The separate [duplicate-row probe](boundary/duplicates.inc) concentrates
inactive rows on one body to stress convergence. To reproduce it, append
the probe to a temporary copy of `test/test_cuda_contacts.cpp`, rebuild
`test_cuda` and run it with the filter `'[pressure]'`. The standard
suite ran separately with that probe excluded. Only this diagnostic
raises the CPU and GPU budget to 20,000. On both GPUs 96 rows took 2,234
iterations and 97 rows took 4,905. Both exceed the default 2,000 limit.
The 97-row case also changes the endpoint of the unloaded contacts.
The regular test distributes unloaded contacts across several links
to check the tile boundary within the normal budget. No failed solve
is accepted or used as a throughput sample.

## A100 variation in the joint-only runs

In the primary comparison the new FR3, ANYmal C, G1 arms and H1 runs
were 18–19% slower than the old runs. Even the assembly and integration
stage timings changed together. The seven models in this executable
all use the same SparseDirect algorithm in both builds. Contact work
is absent, and none can select the new small Direct default.

We repeated `gpu_robot_benchmark poses.csv 4096 default` on two fresh
A100 allocations. We kept the original timings in the main comparison.

* In the [first repeat](order/), the order was old, new, new, old, new,
  old. Six of seven model medians differed by less than 1%. G1 was 6.32
  million steps/s on the new build versus 7.43 million on the old build.
  The same runs sampled NVIDIA clocks every 200 ms. Samples include
  both 1,155 and 1,410 MHz. They are too coarse to assign a clock rate
  to each 50-step window.
* In the [second repeat](replicate/), we ran new, old, old, new four times
  without polling clocks. Six of seven models differed by less than 0.2%.
  G1 reached 5.90 versus 7.18 million steps/s. Five of eight new and
  two of eight old runs were in the slower group. Each build reached
  about 7.18 million steps/s in its faster runs.

These are medians across processes of the three-trial medians. We cannot
infer a specific cause from a change in how often the two speeds occur.

We also ran a [sustained G1 comparison](sustained/) on a fresh A100
with the same [harness change](sustained/sustain.patch) applied to both
builds. Each process ran G1 only, using ten untimed 50-step windows
and 60 consecutive timed 50-step windows, always with 4,096 worlds.
Each window restored the same initial state outside the clock. We took
the median of three groups of 20 windows, averaging the wall times
within each group, and then the median throughput across four processes
per build. The order was new, old, old, new, repeated twice. The files
ending in `-windows.csv` contain individual 50-step times in ms.

The old build sustained 7.221 million world-steps/s, the new one 7.215
million (0.999×). All eight process results fell between 7.21 and 7.23
million. The large difference in the short runs did not persist under
sustained load. We retain the original paired numbers for comparison
against Steel because it ran with the original timing protocol.
