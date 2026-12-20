# Contact and friction throughput, 20 December 2026

[Performance notes](../../performance.md) · [Aggregate results](summary.csv) ·
[Selected pairs](best.csv) · [All pairs](pairs.csv) ·
[Fixed-preset changes](speedup.csv) · [Stage shares](shares.csv) ·
[Dense contacts](wide.csv)

## Reproducing the comparison

Run the following once per GPU. Substitute `L4` or `H100` in the first
command for those devices. The H100 request pins that GPU. The second
command compares all completed runs in the output directory. The third
regenerates the tables in this directory from the archived trials.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
uv run --locked --group viewer python tools/compare_homogeneous.py --best build/homogeneous/friction
uv run --locked --group viewer python .notes/validation/contact-throughput/report.py
```

The [benchmark runner](../../../tools/modal_homogeneous.py) builds
Rapide in Release mode. The measurements used CUDA 12.8.1 targeting
SM89, SM90 and SM120. The reference uses the Newton fork pinned by
[Steel v0.4.0](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml).
The [installed versions](checks_l4/versions.txt) include Newton commit
`4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and NumPy 2.5.5.
Device files accompany each run. These are our paired measurements.

* [Baseline](baseline) used Rapide as of `8111b33`. We measured Steel
  defaults, `reuse12`, and 4, 8, 12, 16, 24 and 32 iterations with
  kinematics reuse, restitution disabled and Baumgarte 0.01. The
  `reuse12` preset keeps Steel's Baumgarte default. The new friction
  study uses this full grid. Neither Rapide preset relaxes tolerances.
* [Confirmation](confirm) kept the previous native binary as
  `rapide-control` and rebuilt the changed sources in the same image.
  The comparison uses the grouped solver in `c85ec65`. In each GPU
  allocation we ran 4,096 then 32,768 worlds. At each size we ran the
  control at penalty 0.03, the new solver at 0.03 and 1, then Steel.
  We repeated Steel defaults and `reuse12` on every robot, plus `i12`
  for G1, `i8` for ANYmal C, and `i12` and `i24` for H1. This subset
  covers the fastest passing presets from the baseline sweep. The
  broader sweep and confirmation used separate allocations. For change
  versus the previous Rapide use the same-allocation control.
* [Wide contacts](wide) isolates the subsequent change in `f125cb0`
  against the grouped build. The standard foot comparison uses at most
  24 contact rows, below the threshold for this second change.
  [Verification](verify) repeats the final CUDA tests and the 4,096-world
  tuned preset. The RTX run also exercises the new friction study grid.
  [Pilot trials](pilots.csv.gz) are separate from the headline numbers.

## Physics, clocks and acceptance

The [Rapide benchmark](../../../examples/gpu_foot_benchmark.cpp) and
[Steel benchmark](../../../examples/newton_contacts/steel_homogeneous.py)
use one floating robot model per batch. G1 and H1 have four spheres per
foot, ANYmal C has one per foot. All use friction 0.6 on a flat plane.
Support starts at rest. Landing starts 3.0–4.4 mm above that position,
with 0.12 m/s horizontal and −0.25 m/s vertical velocity. The eight
landing heights repeat. There are no controllers, visual rendering,
self-collisions, terrain or full-body falls. Rapide uses a dedicated
[sphere–plane detector](../../../examples/foot_collision.cu) on GPU
with a 1 mm margin. Steel uses Newton's explicit collision pipeline
with 0.5 mm gap per shape and contact reduction off.

Both clocks include contact detection, solving, integration and host
synchronization every 1 ms step. Steel replays captured CUDA graphs.
Rapide submits native kernels. Warm up ten steps, reset before each
timed rollout, then measure three trials of 50 steps. Steel warms up
each trial and Rapide warms up once per preset. Exclude setup, compilation,
reset and diagnostic replays. Divide worlds times 50 by median wall
seconds. Aggregate the six rates or ratios by geometric mean. Support
and landing each have one vote per model. The three trials describe
short-run performance and do not establish sustained training speed.

Both Rapide presets use FP64, a joint and contact Baumgarte factor of
0.01, warm starts, Coulomb friction, a 2,000 iteration cap and 1e-8
physical and impulse tolerances. The initial ADMM penalty is 1 by
default or 0.03 when tuned. Rapide checks the original physical
equations after joint recovery. The diagnostic replay checks every
world at every step. Joint closure is checked on sampled links at the
endpoint. Final minimum foot gaps cover all worlds.

The [comparison](../../../tools/compare_homogeneous.py) checks all
moving links in eight sampled worlds after 50 ms. Require joint anchor
gaps and penetration at most 0.1 mm in each engine, position difference
at most 0.5 mm and angular difference at most 5 mrad. For each case
choose the fastest passing Steel preset, then the fastest compatible
Rapide preset. The tighter flag uses 0.05 mm for all distances and
0.5 mrad for rotation. Agreement at one endpoint does not establish
an identical friction law, equal iteration error or long-term ground
truth. The default ratio includes all six cases, including failures.

## Working set and scheduling

Contact grouping is internal to sparse models above 32 joint rows
with at least 4,096 worlds and up to 65,535 bodies. The group size
does not depend on the robot's identity.

| Device capability | Worlds | Worlds per group | Streams |
| --- | ---: | ---: | ---: |
| SM89 | ≥4,096 | 512 | 2 |
| SM120 | 4,096–8,191 | 2,048 | 2 |
| SM120 | ≥8,192 | 1,024 | 4 |
| Other, including SM90 | All | Full batch | 1 |

The 8,192 crossover is a scheduling choice between the measured
4,096 and 32,768 sizes. The policy will also apply to unmeasured
hardware with the same compute capability. A stream reuses its scratch
slice only after integration. State and force fields keep their
full-batch strides. Reports, previous impulses and contact inputs use
the original world index. Failures remain set across groups. All
streams join before the host checks status and commits the batch.

For 32,768 G1 worlds with capacity eight, the matrix and factor need
`2 × 8 × (115 + 3 × 8)² × scratch_worlds` bytes. This gives 9.434 GiB
at full size, 1.179 GiB with 4,096 slots and 0.295 GiB with 1,024
slots. These figures cover only those two buffers. The per-world row
budget remains 224 with up to 96 rows in the reduced contact solver.
A rank-deficient joint block or an oversized reduced problem can still
use full ADMM within the existing overall budget.

The stage shares use the single-stream tuned baseline. The profiler
adds per-group durations when streams overlap. Their sum can exceed
wall time. Use unprofiled trials to compare throughput.

## Kernel experiments and stress tests

In the pilot archive, `groups` and `large` label each run by group
size and stream count. Zero denotes a full-batch control. In `faster`,
0 denotes the old binary and 1 the isolated branch factorization,
contact storage and report changes. In `extra`, 0 is the grouped build
and 1 adds paired FP64 matrix assembly, another 12-row factor and
unrolled substitutions. The second number distinguishes repetitions.
The extra combination gave about 1–2% overall at 4,096 worlds. We left
it out pending isolated larger runs.

The [stress comparison](stress) uses RTX PRO 6000, 4,096 worlds and
the previous and grouped builds. The [longer runs](confirm/rtx-pro-6000)
use the grouped build. The 200-step runs use joint Baumgarte 0.2 to
control finite-step drift. The distinct H1 landing checks all 4,096
different starting heights and reaches 1,689 iterations at the peak.
That leaves little headroom under the cap.

```sh
build/Release/gpu_foot_benchmark --extended .03
build/Release/gpu_foot_benchmark --distinct-heights .03
build/Release/gpu_foot_benchmark --manifold 32 64 4096
build/Release/gpu_foot_benchmark --manifold 32 1 4096
```

The wide comparison also runs 12 and 21 points in every world. The
second argument after the point count is the interval between dense
worlds. The other worlds keep eight points. The harness adds distinct
G1 sole samples. All wide runs use the default penalty. Each one tests
support and landing. All 24 cases matched the grouped build's recorded
physical diagnostics, mean iteration counts and peaks at CSV precision.
These runs do not include Steel.

[Local tests](ctest.txt) cover 23 targets. All 52 CUDA tests passed on
each GPU, including a failed group followed by scratch reuse and a
partial final group. The CUDA 12.8.1 sanitizer did not support the
RTX allocation. L4 ran the four targeted CUDA tests under
[memcheck](verify/l4/memcheck.txt), [initcheck](verify/l4/initcheck.txt)
and [synccheck](verify/l4/synccheck.txt).
