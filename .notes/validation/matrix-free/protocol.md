# Matrix-free residual checks and 32,768-world scaling, 19 December 2026

[Performance notes](../../performance.md) · [Full-step summary](summary.csv) ·
[Best passing pairs](best.csv) · [All 180 pairs](pairs.csv) ·
[Stage timings](stages.csv) · [Prototype comparison](pilots.csv)

## Paired throughput

Rapide `3468c03` extends the explicit world-count sweep through 32,768
for all seven mechanisms. The solver is unchanged from `1b9c251`. We
reused the [branch benchmark](../branch-panels/protocol.md) CUDA 12.8.1
Release image with native SM89 and SM120 code, rebuilt the benchmark
and kept a copy of the executable before compiling any prototypes.
We used Skild's [Steel 0.4.0 dependency](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml),
Newton `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b` with Warp 1.20.0
and NumPy 2.5.5.

Each engine ran sequentially on the same [RTX PRO 6000 Blackwell Server
Edition](paired/rtx-pro-6000/device.txt) or [L4](paired/l4/device.txt).
We tested five trees, a bimanual payload and an inline-four with
prescribed crank motion, each in its own homogeneous batch. The worlds
cycle through eight initial conditions or loads. These tests exclude
controllers, contacts, collision detection and rendering. No A100 runs.

Each trial starts from reset and advances 50 steps at 1 ms, with
synchronization after every step. We warmed Rapide up for ten steps
per preset and Steel for ten per trial. Use the median wall time over
three trials. Divide 1,638,400 world-steps by that time in seconds.
Initialization, transfers, compilation and diagnostic replays are
outside the timed loop. Absolute timings at 4,096 and 16,384 in the
[prior series](../branch-panels/best.csv) came from separate allocations.

Rapide default uses FP64 with Baumgarte factor 0.01. Tuned FP64 and
mixed use 0.2. The mixed path keeps FP64 state and assembly, FP32
factorization and substitution, one correction, FP64 residual checks
and individual FP64 retries. All retain the 1e-8 physical tolerance.
Steel runs FP32 defaults, tuned settings and the additional [closure
settings](../closed-loops/protocol.md) on both loops. Solver parameters
do not have a one-to-one mapping. We compare endpoint quality.

For each of the eight starts, check every moving link's final pose.
Require anchor gaps at most 0.1 mm in both engines, inter-engine position
differences at most 0.5 mm and angular differences at most 5 mrad.
Tight limits are 0.05 mm for both distances and 0.5 mrad for orientation.
Select the fastest passing Steel preset first, then the fastest
compatible Rapide preset. Tightening the criteria selects the same 14
pairs. The summary uses equal-weight geometric means of per-model
ratios. A single triplet per preset gives limited precision on close
results. Endpoint agreement does not establish matching impulses across
engines or long-term stability.

The [stage table](stages.csv) is in ms per full batch step. Each Rapide
stage is averaged over a separate 50-step CUDA event replay. Rows include
prediction, Jacobian and right-hand side. Matrix includes scaling. Solve
includes factorization, substitution, correction and acceptance. Integration
applies impulses and advances bodies. Stage shares are arithmetic means of
the seven within-model fractions. Excluding solve sums the other three
stages and gives an estimate for comparison with Steel wall time.

Reproduce the primary run and selections from the repository root.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu RTX-PRO-6000 --study sparse --worlds 32768
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu L4 --study sparse --worlds 32768
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --best
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/sparse --all-pairs
```

Replace the input directory in the last two commands with
`.notes/validation/matrix-free/paired` to recompute the archived pairs.
The pose CSVs are gzip-compressed losslessly.

## What the prototype measured

Both FP64 passes evaluate the original equations, including skipped
pivots. The first gives the residual for a correction. The second
checks the resulting impulses against the existing physical tolerance.
For the matrix-free variants only these residual evaluations use
`J (M⁻¹ (Jᵀ p)) − b`. Each body gathers its incident impulses, applies
the inverse mass and inertia and shares its velocity change with the
row threads. The direct solver still needs the matrix to factor it.

Instead of storing the full physical matrix, the prototype assembles
in FP64 and writes scaled FP32 entries. It reserves the existing FP64
allocation to rebuild physical entries on demand for a rejected world.
It does not reduce the reserved memory. Several variants add scratch
storage. Dispatch is limited to the mixed branch kernel with at most
64 bodies and fewer than 1,600 slots. All seven cases qualify. The
prototype leaves contact solves alone.

| Mode | Change from the current mixed solver |
| --- | --- |
| base | Unmodified solver executable |
| 0 | Original arithmetic in the experimental build |
| 1 | Compute the residual through bodies using the existing Jacobian layout |
| 2 | Copy those Jacobians into shared memory before both residual passes |
| 3 | Store a world-contiguous Jacobian copy during assembly, then stage it in shared memory |
| 7 | Read the world-contiguous copy directly in both passes |
| 4 | Store both physical FP64 and scaled FP32 matrices and read the former for residuals |
| 5 | Cache the original FP64 matrix in shared memory |
| 6 | Store a scaled FP64 matrix and undo scaling in the residual calculation |

The [experimental patch](experiments/probe.patch) records the measured
code for a disposable checkout of `3468c03`. Use
`git apply --unidiff-zero .notes/validation/matrix-free/experiments/probe.patch`
after saving an unmodified benchmark binary. Rebuild the CUDA library
and benchmark, set `VARIANT` to a numeric mode and run
`gpu_robot_benchmark poses.csv 32768 mixed`. An earlier exploratory
build had a shared-memory offset error. It was discarded and both
sweeps were run from scratch after correction.

[4,096](experiments/4096) and [32,768](experiments/32768) have their
own allocations per GPU. Filenames give run order followed by mode.
The [model changes](changes.csv) compare each mode against the arithmetic
mean of the two bracketing base readings on that allocation. Average the
two mode 7 triplets at 32,768 in the same way. The [pilot table](pilots.csv)
uses geometric means of ratios across models, minus one. Positive rate
changes are faster. Positive assembly plus solve time changes are slower.
Compute time changes on the sum of the two stages. These controls are
independent of the paired Steel sweep.

## Numerical checks

For every timed run, compare the final body positions, orientations,
velocities and angular velocities in every world with the corresponding
CPU solution. For mixed solves, replay all 50 steps and check every
rank and physical residual, including the 65-row engine with rank 53.
Across the primary 32,768-world mixed replays, all 22,937,600 world-steps
used the first attempt. The largest final CPU state error was 1.52e-12
and the largest physical residual was 1.06e-12.

We also built [accuracy.cpp](accuracy.cpp) in place of the robot
benchmark in the patched image, using nine worlds to exercise an odd
batch with eight distinct starts. At every step compare every impulse
component against mode 0, and every body's state against a CPU maximal
rollout. The [L4](accuracy-l4.csv) and [RTX](accuracy-rtx-pro-6000.csv)
reports include all eight modes. Over matrix-free modes 1, 2, 3 and 7,
maximum impulse difference was 4.07e-13, CPU state error at most 2.16e-12
and residual at most 1.17e-12. All expected ranks held. The [L4 CUDA
suite](cuda/l4) passed 48 cases in each of modes 1 through 7. The
[local CPU tests](local-ctest.txt) passed 23 of 23.

## Second L4 allocation

The [repeat](repeat.csv) ran Steel first, then Rapide, on a different
[L4](repeat/l4/device.txt) at 32,768 followed by 16,384 on the same GPU.
Use mixed Rapide and compare the two G1 Steel presets plus the primary
winning payload preset `reuse1`. The Rapide executable timed the complete
suite while Steel reran only these two models. All six pairs passed the
tight checks. Keep this separate from the primary comparison.

G1 rose from 66.9% to 85.2% of the faster Steel reading. Rapide went
from 2.60 to 2.58 million world-steps/s and Steel from 3.89 to 3.03.
The payload rose from 86.1% to 102.4%. Rapide went from 3.64 to 3.59
and Steel from 4.23 to 3.51. The small 32,768 payload lead persisted
when reversing engine order. The difference is small enough to treat
this case as near parity.
