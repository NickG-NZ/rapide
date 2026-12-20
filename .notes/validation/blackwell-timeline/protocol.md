# Blackwell kernel timelines and stage timings, 19 December 2026

[Results](../../performance.md) · [Full steps and traces](summary.csv) ·
[Scaling](scaling.csv) · [Endpoint checks](endpoints.csv) ·
[Per-step intervals](intervals.csv) · [Rapide overlap](rapide-overlap.csv) ·
[Steel kernels](steel-kernels.csv) · [Stage tests](stages.csv)

## Comparison

We reused the [world groups build](../world-groups/protocol.md) of Rapide
`ce50ef8` with CUDA 12.8.1 Release targeting SM120. Steel 0.4.0 used
Newton `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`, Warp 1.20.0 and
NumPy 2.5.5. All paired runs shared one [RTX PRO 6000 Blackwell Server
Edition](paired/device.txt) on Modal. We ran Rapide first and then Steel.
Within each engine we measured 4,096 then 32,768 worlds, in the order
G1, Franka FR3, inline-four and bimanual payload. Each engine, model and
batch size used a fresh process. These homogeneous batches repeat eight
starts or loads with rigid joints and no collisions or contacts.

* Rapide used MixedDirect with Baumgarte 0.2, FP64 state and physical
  matrix, FP32 factorization and substitution, one refinement, 1e-8
  physical tolerance and per-world FP64 fallback. At 4,096 it ran two
  2,048-world groups except FR3, which stayed on a single stream with
  all 4,096 worlds. At 32,768 it used two groups per stream on eight
  streams, for 16 groups of 2,048 worlds.
* Steel used FP32 and one iteration with kinematic reuse. We kept the
  same presets at both sizes, `tuned` on FR3 and G1, `reuse1` on the
  payload and `eps0.001` on the inline-four. This last choice fixes the
  sparse direct closure setting at 1e-3 for both batches. The prior
  fastest passing setting at 4,096 was 3e-4. Steel can still select
  different kernels internally as the batch grows.
* Each untraced timing is the median wall time of three trials divided
  by 50 steps. Each step advances 1 ms with host synchronization. Rapide
  warmed up for ten steps per case and Steel for ten steps per trial.
  Reset after warmup and between trials. Steel replayed captured CUDA
  graphs. Setup, compilation, transfers of poses and diagnostic replays
  are outside the timing. Rates use worlds divided by wall seconds per
  step. Aggregate rates and ratios use equal-weight geometric means.
* A separate fourth rollout recorded the GPU traces. Rapide checked rank,
  residual and final state against the CPU reference for every world on
  that replay. Maximum state difference was 1.52e-12 and maximum residual
  was 3.26e-13 or less. The blank retry and stage columns are unmeasured.
  Steel checked that the traced final body poses exactly matched trial
  three. Using [the existing comparison](../../../tools/compare_homogeneous.py),
  all eight pairs passed the 0.05 mm limits on anchor gaps and position
  differences and the 0.5 mrad angular difference limit over all moving
  links in the eight sampled worlds. The largest position difference was
  0.0178 mm and the largest angle difference was 0.1132 mrad. These are
  endpoint comparisons across different solvers and tolerances.

[Raw results](paired/) use one directory per size and model. Each engine
has a timing CSV, a compressed pose CSV and a compressed activity CSV.
The [analysis](analyze.py) also checks the earlier [seven-model pairs](../world-groups/pairs.csv)
with the same fixed presets, including `tuned` for the other three trees.

## Reading the traces

The [collector](probes/timeline.cpp) uses CUPTI concurrent kernel, memcpy
and memset activities. A dropped record fails the run. All timestamps are
in ns. The host `step` markers are for reference only. We sorted GPU
kernels by start time, split into 50 equal repetitions and verified the
same stream and kernel counts in each repetition, with strict separation
between the last kernel end and the next step's first kernel. The figures
use the 44 complete intervals starting at zero-based steps 5 through 48.
Step 49 supplies the last boundary. We omit the first five for startup.

* A period runs from one step's first kernel start to the next. We merge
  intervals on each stream, then sweep all edges to count distinct streams.
  Kernel coverage is time with any kernel divided by period. Inside gaps
  fall between the first start and last end. Between-step gaps comprise the
  rest of the period. Gaps can include copies, clears, synchronization and
  CPU work. Coverage does not measure occupancy or arithmetic utilization.
* Overlap fraction is the share of covered time with at least two streams
  active. Mean concurrency is summed per-stream coverage divided by the
  union. Durations are arithmetic means and shares use sums over the 44
  periods. [Rapide stage combinations](rapide-overlap.csv) are mutually
  exclusive. For example, `matrix_solve_us` counts time with both present
  and no other phase. Solve includes the FP64 retry kernel. Other includes
  prediction, Jacobian and RHS construction, and impulse application.
* Steel used one kernel stream. Some neighboring CUPTI timestamps on the
  same stream overlap by up to 1.248 µs across all recorded runs. For
  [per-kernel costs](steel-kernels.csv) we split that overlap equally
  between the neighbors, then check that the total equals the union.
  We group the `memcpy` and `pgs_solve_mf_gs` name variants within their
  respective families. Raw traces retain exact names. Short kernels have
  a mean duration per launch of at most 5 µs at 4,096 worlds. The threshold
  is descriptive. For each kernel we subtract one eighth of its 32,768
  time from its 4,096 time. A negative result means higher cost per world.
* The traces include measurement overhead. For example, at 4,096 G1
  worlds Steel averaged 304.1 µs per traced interval against 266.5 µs
  untraced. Use untraced wall time for speed comparisons. Any comparison
  of the change in kernel duration with the change in wall time is
  approximate.

![G1 streams normalized to 4,096 worlds. Rapide overlaps eight streams at 32,768 and Steel uses one.](g1.png)

Each example is the step closest to the median first-to-last kernel span
in its trace. The two engines ran separately. Labels give the span from
first kernel start to last kernel end, divided by eight for 32,768 worlds.
The figure omits the gap between steps.

## Fixed-input tests

A [separate GPU allocation](freeze-device.txt) used the same model inputs
and mixed settings. The [test binary](probes/frozen.cpp) holds current
state and loads fixed. It reads candidate outputs without committing.
Each mask starts from a priming call with all required arrays populated.
For the masks that skip prediction we prime without integrating. Every
group starts at a multiple of eight, so reused workspace contains the
same problem even on streams that serve two groups.

We measured three rounds, forward, reverse, forward. Each round included
two full controls, with three warmups followed by 50 timed calls per mask.
[Stage savings](stages.csv) are one minus the median of three masked
times divided by the median of six controls. [All 288 trials](frozen.csv)
checked rank, tolerance, fallback status and impulses for every world
after timing. All impulse differences were zero. All trials with
integration also matched the reference state exactly. A blank state
difference indicates that integration was disabled.

The mask bits omit row assembly (1), matrix assembly (2), the full solve
including the retry kernel (4), impulse application and integration (8),
or prediction (16). Bit 32 disables fallback. The solve includes
factorization, substitution, refinement and both residual evaluations.
Removing a stage changes overlap and reuse. Individual savings cannot be
added or assumed achievable on an evolving simulation.

## Memory and reproducibility

Nsight Compute [2025.1.1](probes/ncu.txt) and [2026.4.1](probes/new-ncu.txt)
failed to initialize hardware profiling on driver 620.70.10 with
`LibraryNotLoaded`. We obtained no hardware counters. The [array sizes](traffic.csv)
from [the planner](probes/traffic.cpp) are logical FP64 bytes. Jacobian
and matrix bytes are per world. Write/read counts each array once in
each direction. Residual bytes count two reads of each original matrix
term across the two passes. Working set includes those arrays and the
RHS, scale and impulse vectors for one hypothetical 2,048-world group.
These figures exclude other storage, repeated plan loads, transactions
and cache effects. G1's 945 slots include any fill.

Run from the repository root with NumPy and optionally Pillow for the
figure. The figure uses Arial or DejaVu Sans.

```sh
d=.notes/validation/blackwell-timeline
python3 "$d/analyze.py"
python3 "$d/figure.py"
c++ -O2 -std=c++20 -I. -isystem "$EIGEN_INCLUDE_DIR" "$d/probes/traffic.cpp" -o /tmp/rapide-volumes
/tmp/rapide-volumes
```

For new GPU captures use two independent disposable checkouts of
`ce50ef8` with the [same build](../world-groups/protocol.md). Paths below
refer to the archived probes by absolute path in `$PROBES`.

1. For paired timing, run `git apply --unidiff-zero "$PROBES/capture.patch"`.
   Compile the collector on Linux with
   `g++ -std=c++17 -O3 -shared -fPIC "$PROBES/timeline.cpp" -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcupti -o /tmp/trace.so`.
   Rebuild the Release `gpu_robot_benchmark` target. Set `TRACE_RUN=1`
   and `CASE_NAME` to each model. Run `gpu_robot_benchmark poses.csv N mixed`
   and separately `python examples/newton_contacts/steel_homogeneous.py N CASE`
   using absolute executable and script paths in fresh directories. Append
   `_study` to the Steel case for payload and inline_four. Save Rapide
   stdout or Steel's `steel.csv`, the pose file and each `timeline.csv`.
2. For the fixed-input test in the second checkout apply
   `git apply --unidiff-zero "$PROBES/frozen.patch"`. Replace the benchmark
   source at `examples/gpu_robot_benchmark.cpp` with `$PROBES/frozen.cpp`.
   Rebuild the same target and run without arguments to obtain `frozen.csv`.
   Both patches are diagnostic only. Neither changes the shipped simulator.
