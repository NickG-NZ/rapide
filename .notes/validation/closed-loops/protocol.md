# Fastest passing presets and closed-loop controls, 19 December 2026

[Performance summary](../../performance.md) · [Selected pairs](best.csv) ·
[Full sweep](pairs.csv) · [Sustained A100 results](sustained.csv)

## Paired runs

The 14 homogeneous tasks, inputs and endpoint checks follow the
[original paired protocol](../homogeneous-steel/protocol.md). The Rapide
changes are in `82a038c`. The two engines ran sequentially on the same
allocated [L4](paired/l4/gpu.txt) or [A100](paired/a100/gpu.txt) at 4,096
worlds. Rapide used Release CUDA builds for SM89 and SM80. Steel 0.4.0
used FP32 with [Skild Newton](paired/l4/newton.txt) and Warp 1.20.0.

Rapide warmed up for 10 steps per preset and Steel for 10 steps before
each trial. Both engines reset before timing each of three 50-step
trials. The step size was 1 ms. Divide 204,800
world-steps by median elapsed wall seconds. Times include per-step
synchronization and exclude initialization, upload, reset, compilation,
profiling and readback. For the four-bar use
`stepping_world_steps_per_second` because the roundtrip rate includes
transfers. Stage profiles and the mixed solver retry counters come from
separate replays.

The loops are a driven tilted four-bar, two arms connected through a
1 kg payload and a cranktrain under a prescribed piston load. There is
no combustion model. The six foot cases include support and oblique
landings for G1, H1 and ANYmal C. Rapide checks sole spheres against a
plane. Steel uses Newton collision detection. This comparison covers
neither falls with whole-body contact nor self-collision.

## Selection and accuracy

* Rapide ran default and tuned presets on all tasks. Joint stabilization
  is 0.01 and 0.2 respectively. On the four-bar, `mixed` uses the same
  stabilization as `tuned`, with FP32 factorization and substitutions,
  one refinement against the FP64 residual, and FP64 state and integration.
  The four-bar has 20 rows. Every other task exceeds the 32-row limit
  for MixedDirect. The larger loops use sparse FP64 solves.
* Steel ran default and tuned joint presets. The latter uses kinematics
  reuse and one iteration, with sparse direct closure at relative compliance
  1e-4 on loops. For loops we also tested iterative closure with reuse at
  1 and 12 iterations, direct closure with 12 iterations or without reuse,
  and direct compliance values of 1e-3, 3e-4, 3e-5 and 1e-5.
* For contacts Rapide also ran `relaxed`, the tuned warm start with both
  tolerances at 1e-5. Steel ran its default and `reuse12` plus 1, 2, 4,
  8, 12, 16, 20, 24, 32, 64 and 128 iterations with stabilization 0.01,
  reuse and zero restitution. H1 also ran 256 and 512 iterations.

At step 50 require at most 0.1 mm joint gap and penetration per engine,
0.5 mm cross-engine link displacement and 5 mrad angular difference.
Link checks cover all eight distinct robot inputs. Four-bar checks
instead bound closure and crank error by 0.1 mm and 0.1 mrad over 129
inputs using an independent reference. The `tight` column uses the
stricter thresholds in the original protocol. Passing these checks
does not establish equivalent impulses, accuracy over a long trajectory
or matching internal solver tolerances.

The 672 pairs reuse measurements across combinations. For each GPU
and task, exclude `relaxed` to retain Rapide's 1e-8 tolerances, then
choose the fastest Steel setting in any passing pair and the fastest
compatible Rapide setting. All 28 selected pairs also contain the fastest
eligible Rapide result among passing pairs. Geometric means weight each
task equally. Including `relaxed` changes the overall Rapide/Steel ratios
from 0.445 to 0.447 on L4 and 1.195 to 1.200 on A100. These are maxima
over the tested presets. Short timings can vary between allocations.

## Reproduce

Run from the repository root with Modal configured.

```sh
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu L4 --study best --worlds 4096
uv run --locked --group modal modal run -m tools.modal_homogeneous --gpu A100 --study best --worlds 4096
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/best --all-pairs > build/pairs.csv
uv run --locked --group viewer python tools/compare_homogeneous.py build/homogeneous/best --best > build/best.csv
```

To recompute the published CSVs without a GPU, replace
`build/homogeneous/best` with `.notes/validation/closed-loops/paired`.
The comparison tool reads the archived gzip pose samples directly.

## Fixed-preset controls

The `repeat-*` files under each GPU's `4096/robot` directory record
`gpu_robot_benchmark poses.csv 4096 tuned` in old, new, new, old order.
Compare the median of the two throughput readings per build. The old
build is `1c4bcb8`. The new build uses the packed Jacobian and reuses
angular responses. These controls isolate the implementation change
from preset selection.

| Model | L4 old → new, M world-steps/s | A100 old → new, M world-steps/s |
| --- | ---: | ---: |
| Inline-four | 2.236 → 3.274 | 7.121 → 10.248 |
| Payload | 2.014 → 3.069 | 6.697 → 9.932 |

The [pilot](pilot-l4/) precedes the final coverage additions. Independent
[L4](checks/l4/) and [A100](checks/a100/) checks include the final CUDA,
packing and robot model tests, all 62 passing on both devices. They also
repeat old and new tuned robot runs and tuned and mixed four-bar runs
at 4,096 and 16,384 worlds. At 16,384, inline-four throughput increased
from 2.14M to 3.19M on L4 and from 7.97M to 12.10M on A100. These runs
have no paired Steel timing. Use only paired measurements for ratios.
For example, A100 FP64 four-bar throughput was 41.03M independently
and 33.11M in the paired run at 4,096.

## Sustained A100 cross-check

The [timing patch](sustained.patch) applies to `82a038c` with
`git apply`. In a separate checkout, apply it and rebuild the Release
robot benchmark. Run the following in a fresh output directory on one
A100 with `ROOT` pointing to that checkout and the same Steel environment.

```sh
for preset in default tuned; do
  echo model,wall_ms > "windows-$preset.csv"
  "$ROOT/build/Release/gpu_robot_benchmark" "rapide-$preset-poses.csv" 4096 "$preset" > "rapide-$preset.csv" 2>> "windows-$preset.csv"
done
/opt/steel/bin/python "$ROOT/examples/newton_contacts/steel_homogeneous.py" 4096 g1 payload_study inline_four_study
```

Each engine warms up for ten 50-step windows then times 60 windows
of 50 steps, totaling 12,288,000 timed world-steps per preset and
model. Reset outside each window to preserve the same endpoint test.
Use the median of three consecutive groups' mean window times, with
20 windows per group. All six pairs passed. The summary keeps the
short-run preset choices for both engines. The [raw windows](sustained/a100/4096/robot/)
are in milliseconds. The first column of `windows-steel.csv` identifies
G1, payload and inline-four by body counts of 24, 16 and 10 respectively.
