# Contact and friction on RTX PRO 6000, 20 December 2026

[Performance notes](../../performance.md) · [Summary](summary.csv) ·
[Fixed-penalty comparison](speedup.csv) · [Selected pairs](best.csv) ·
[All pairs](pairs.csv) · [Device and raw runs](paired/rtx-pro-6000)

## What changed

Rapide `57e4c04` keeps the FP64 joint elimination, Coulomb friction,
warm starts, physical residual checks and both 1e-8 tolerances. The
[CUDA changes](../../../rapide/gpu/contact_kernels.cu) use the sizes
of the joint and contact systems. There is no dispatch by robot name.

* Assembly and recovery use 96, 160 or 224 threads per world. The
  allocation must fit the entire manifold and leave room for the last
  warp to assemble the smaller contact sets independently of the joints.
  This keeps the 224-row overall limit and the 96-row reduced limit.
* Assembly marks the bodies at both ends of each contact. When
  integrating, bodies absent from that set skip the contact loop. Two
  body IDs sharing a bit still get exact endpoint checks. Lists over
  32 points use the full scan. The set costs four bytes per scratch world.
* The small solver adds a 12-row LDLᵀ variant and partially unrolls
  forward and backward substitution.
* Sparse contact batches on SM120 now use four streams of 1,024
  worlds at 4,096–8,191 worlds and eight streams of 512 above that.
  Both schedules retain 4,096 scratch slots. The crossover remains
  an interpolation. Only RTX PRO 6000 Blackwell Server Edition was
  measured here. The block, mask and small-solver changes are shared
  with other GPUs. The scheduling change is specific to SM120.

## Measurement

The [previous protocol](../contact-throughput/protocol.md) defines the
models, initialization, hardware timing and accuracy checks. We used
the same Release image, CUDA 12.8.1 and Steel v0.4.0 reference with the
pinned Newton fork at `4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`,
Warp 1.20.0 and NumPy 2.5.5. The old executable used the solver through
`f125cb0`. We saved it before rebuilding the changed sources.

One GPU ran 4,096 then 32,768 homogeneous worlds. At each size the
order was old at penalty 0.03 (`control`), new at 0.03 (`tuned`), new
at 1 (`default`), new at 0.03 (`repeat`), old at 0.03 (`previous`), then
all eight Steel presets. The six cases cover support and oblique landing
on a plane for G1, ANYmal C and H1. Each trial advances 50 steps of 1 ms
with friction 0.6. The clock includes detection, solution, integration
and synchronization each step. Rapide uses a dedicated sphere–plane
detector and Steel uses Newton collision detection. Rendering, control
and full-body falls are outside this test. These short trials do not
measure sustained training throughput.

Each rate uses the median of three timed trials after warmup. For the
code change, average both rates for each build at penalty 0.03 before
dividing. For Steel, use the first new run of each Rapide preset and
select the fastest passing Steel setting, then the fastest compatible
Rapide setting. This keeps repeat counts equal across presets. Take
geometric means across the six cases. The default ratio includes all
six cases, including failures. A passing pair has joint anchor gaps and
penetration at most 0.1 mm and differs by at most 0.5 mm and 5 mrad
on every moving link in eight sampled worlds at 50 ms. The tight test
uses 0.05 mm for all distances and 0.5 mrad. Agreement measures
endpoint motion and leaves open the accuracy of the friction forces.

The [report](report.py) verifies identical pose files and recorded
physics diagnostics across all four fixed-penalty runs at each size.
The diagnostic replay checks every world at every step. Endpoint
comparison uses the recorded sample. Do not infer bitwise equality
of all internal states from this test.

## Profiling and experiments

[CUDA events](events) come from a separate instrumented replay of the
previous solver with grouping disabled. Each file has six 50-step
blocks in G1, ANYmal C and H1 order, support then landing. Each entry
is elapsed milliseconds. [Time shares](phases.csv) discard the first
step of each case to exclude cold kernel loading, then normalize by
the total of the remaining measured times. These events exclude the
detector. Event durations recorded in grouped runs can overlap across
streams and cannot be added to estimate wall time.

At 32,768 worlds, ANYmal C spent 26–27% of this single-stream time
in prediction, joint rows, joint matrix and contact assembly, 14% in
joint factorization, 19–21% forming the response of the joints to
contacts, 17–20% in contact solves, 15–16% recovering joint impulses
and checking the physical equations, and 5% integrating. Reducing only
friction iterations would leave most of the work in place.

[Exploratory trials](pilots.csv.gz) are separate GPU allocations.
The run prefix orders executions within a size. In `sweep` (ANYmal C)
and `stream` (all models), the suffix gives worlds per group and stream
count. Zero means one full batch. The other experiments compare
`base` and `new` with the previous scheduling policy. `size` changes
block sizes and `mask` skips scans on untouched bodies. The register
factorization of 20- and 25-row serial joint sections (`triangle`)
lost throughput. Smaller shared-memory arrays in the 12- and 24-row
solvers (`small`) made little difference. We left both out. Each
pilot's sampled poses and diagnostics were checked against its first
run. Individual gains do not add independently.

## Reproduction

The first two commands reproduce the two-engine sweep using the current
build. The third regenerates the tables here from the archived timings,
pose files and CUDA events. A repeat of the fixed-penalty test also
needs the previous executable, run in the order given above with
`gpu_foot_benchmark poses.csv WORLDS tuned`.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --study friction --gpu RTX-PRO-6000 --worlds 4096,32768
uv run --locked --group viewer python tools/compare_homogeneous.py --best build/homogeneous/friction
uv run --locked --group viewer python .notes/validation/rtx-contacts/report.py
```

The [CUDA regression suite](paired/rtx-pro-6000/cuda.txt) passed all
53 cases, including body IDs that alias the same bit and a contact on
the 33rd point. The [local suite](ctest.txt) passed all 23 targets.
We also ran three Rapide checks at 4,096 worlds without Steel.

```sh
build/Release/gpu_foot_benchmark --manifold 32 64 4096
build/Release/gpu_foot_benchmark --distinct-heights .03
build/Release/gpu_foot_benchmark --extended .03
```

[G1 with extra contacts](paired/rtx-pro-6000/manifold.csv) uses 32
sole points every 64th world and eight elsewhere. The [six 200-step
cases](paired/rtx-pro-6000/extended.csv) and [4,096 distinct H1
landing heights](paired/rtx-pro-6000/heights.csv) use joint Baumgarte
0.2 to limit drift over the longer horizon. All three checks matched
the [previous recorded diagnostics](../contact-throughput/confirm/rtx-pro-6000)
at CSV precision. H1 still reached 1,689 iterations out of 2,000 on
the distinct-height test. The maximum physical residual was
9.99966e-9. Increasing contact diversity remains a convergence risk.
