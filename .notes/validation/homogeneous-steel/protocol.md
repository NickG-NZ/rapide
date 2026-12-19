# Homogeneous Steel comparison, 19 December 2026

One mechanism is repeated in each batch. The two engines run sequentially
on the same allocated GPU for a given comparison. The batch size is held
fixed. The experiment measures the performance of Rapide at `23af5ad`
with [benchmark-only changes](../../../tools/modal_homogeneous.py)
(committed as `407cd8a`) and [Steel v0.4.0](https://github.com/skild-ai/steel/tree/v0.4.0)
(tag `9c406d2`, [examples pin](https://github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml)
`skild-ai/newton@4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b`,
Warp 1.20.0, NumPy 2.5.5). Rapide targets SM80 and SM89 with CUDA
12.8.1 in Release mode. See the primary [L4](l4/gpu.txt) and
[A100](a100/gpu.txt) device records. The [Steel harness](../../../examples/newton_contacts/steel_homogeneous.py)
constructs each replicated model from a single definition.

## What Skild measured

[The launch article, Figure 4](https://skild.ai/blogs/steel) compares
physics throughput on RTX PRO 6000 Blackwell, selecting the best batch
for each engine and using Steel's kinematics reuse option. Its 20 chart
labels break down as follows.

| Family | Variants | Count |
| --- | --- | ---: |
| Control | Cartpole and Ant | 2 |
| Humanoids and bipeds | Humanoid in two modes, G1 on flat and rough terrain, H1 on flat terrain, Cassie on rough terrain | 6 |
| Quadrupeds | ANYmal D on flat and rough terrain | 2 |
| Reaching | UR10 and Franka, with a second Franka operational-space controller | 3 |
| Object handling | Franka lifting and reorientation, Allegro turning a cube, Kuka with an Allegro hand lifting and reorienting with and without RGB | 7 |

[Loops of Steel, Figures 4 and 13](https://skild.ai/blogs/loops-of-steel)
ranks peak world-frames/s at mechanism-specific accuracy targets. A frame
can span multiple substeps. The chart lists another 20 mechanisms.

| Family | Mechanisms |
| --- | --- |
| Legged systems | Cassie, DR legs, LeRobot legs, AgiBot A3 and X1 ankles, LimX Luna |
| Linkages and manipulators | Five-bar, Jansen leg, Stewart platform, scissor lift, delta robot, dual-arm closed chain, double-wishbone suspension |
| Walking machines | Strandbeest alone and with heavy blocks |
| Expanding structures | Hoberman flower, sphere, and thrown sphere |
| Heads | Reachy Mini head and ToddlerBot neck |

The article also measures SMPL-X and an arm with a cable, each airborne
and grounded. This gives us concrete next workloads. It does not make
the numbers in our CSV files reproductions of Skild's peak results.

## Matched workloads

* Five [Newton Assets extracts](../../../examples/models/robots/SOURCES.md)
  exercise gravity and nonzero initial joint velocities on a Franka FR3,
  G1 dual arm, ANYmal C, H1 and 23-DOF G1. No drives, limits or geometry.
* A tilted four-bar receives crank torque. A shared 1 kg load bridges
  two G1 wrists with ball joints. The four-cylinder cranktrain uses a
  prescribed load at one piston. There is no combustion or gas model.
  Both engines apply the same forces. Steel uses a prismatic tree joint
  for each piston and closes the loop at its wrist pin.
* Three of the same robots use foot spheres against flat ground, with support
  and oblique touchdown from eight heights. These are short passive runs.
  There are four spheres on ANYmal C and eight each on G1 and H1.
  Rapide uses a dedicated sphere-plane detector. Steel runs Newton's
  explicit collision pipeline. Each timing includes its own collision work.
  There is no gait controller, all-body collision, self-collision, clutter,
  manipulation with frictional grasping, falling over or rendering.

## Timing and quality

Each trial starts from the initial state, after compilation and warmup.
We use 10 warmup steps and the median of three 50-step trials, with 1 ms
per step. Throughput equals worlds times 50 divided by the wall seconds.
The time covers stepping through host return and includes per-step device
synchronization. It excludes state upload, reset, observation, rewards,
JIT and readback. Steel replays one CUDA graph per step in FP32.
Rapide uses native CUDA in FP64. Profiling runs separately. For foot
contacts, Rapide's diagnostics and poses come from a separate replay of
the same initial conditions. The other pose samples are from the final
timed trial, copied after timing stops. For the
four-bar use stepping wall time, since its separate roundtrip column
also includes transfers.

| Label | Rapide | Steel |
| --- | --- | --- |
| default | Library defaults, including joint stabilization 0.01, contact penalty 1, cold starts, tolerances 1e-8 | Library defaults, including 12 iterations, stabilization 0.2, no kinematics reuse |
| tuned joints | Stabilization 0.2, direct four-bar, automatic sparse factorization above 32 rows | Reuse, one iteration, sparse direct closure on all three loops with relative compliance 1e-4 |
| tuned contacts | Stabilization 0.01, penalty 0.03, warm starts, tolerances 1e-8 | i12, i32, i64, i128 use stabilization 0.01, reuse, zero restitution and the indicated iteration budget |
| relaxed contacts | Same warm-start settings, both tolerances 1e-5 | Same set of iteration budgets |
| reuse12 | Compare with either warm-start preset | 12 iterations with reuse and zero restitution, retaining stabilization 0.2 |

A fixed number of projected iterations cannot be converted directly into
an ADMM residual tolerance. We check output agreement separately from
throughput. The paired checks use every link in the first eight worlds,
covering all distinct inputs for each robot. Compare authored link origins
and normalized, sign-invariant quaternions at step 50. Recompute Euclidean
hinge and ball anchor gaps and piston transverse displacement from these
poses with the same code for both engines. Use the deepest final foot
penetration over the full batch. The four-bar instead checks all 129
distinct starting conditions against an independent one-DOF integration.

| Endpoint test | Standard | Tight |
| --- | ---: | ---: |
| Max joint gap and foot penetration, each engine | 0.1 mm | 0.05 mm |
| Max link position disagreement between engines | 0.5 mm | 0.05 mm |
| Max link rotation disagreement between engines | 5 mrad | 0.5 mrad |
| Four-bar closure and crank error, each engine | 0.1 mm and 0.1 mrad | 0.05 mm and 0.05 mrad |

These are local screening thresholds. Agreement at one endpoint leaves
transient errors, impulse accuracy, energy drift and long-horizon accuracy
open. A failed check invalidates an accuracy-matched speed claim even if
timings are available. The four-bar angle column is the larger of the two
crank errors. The remaining angle entries are cross-engine differences.

## Reproduction

Run from the repository root with the Modal environment configured.

```sh
modal run -m tools.modal_homogeneous --gpu L4
modal run -m tools.modal_homogeneous --gpu A100
python tools/compare_homogeneous.py build/homogeneous > build/comparison.csv
```

The comparison tool also accepts this archive as its argument and reads
gzip-compressed pose samples directly. A missing timing is left blank.

## How the comparison tables select rows

The [main CSV](comparison.csv) reports the median throughput of each engine
and the ratio Rapide / Steel. Rows are joined on model, case and batch size.
We use these two views across the 14 cases.

* **Default** pairs both default solvers, including Rapide's automatic
  eigenvalue solve for small systems and Steel's iterative loop closure.
  Show raw speeds even on a missed endpoint check and mark the miss.
* **Screened** uses the established tuned joint settings on the five trees,
  four-bar and cranktrain. Keep both defaults on the shared payload because
  the sparse direct configuration missed the pose check. Use Rapide's warm
  starts at 1e-8 for all foot cases. Use the smallest Steel iteration count
  in the primary sweep that passed with stabilization set to 0.01, 12 on G1 and ANYmal C, 32 on H1. The choice is the same across
  both GPUs and all primary sizes. All 14 entries pass the standard screen.
  H1 landing and support and G1 landing miss the tight screen in this view.

The overall comparison uses a geometric mean of 14 per-task ratios,
including six foot-contact cases. Throughput on this
workload mix says little about another distribution of scenes. A 65,536-world
run covers only G1 with no collisions and is excluded from these
means. The first sweep is a fixed comparison, with no claim that either
solver is at its fastest passing setting.

Two more studies use fresh Modal allocations and 4,096 worlds per case.
Reproduce each command with both `--gpu L4` and `--gpu A100`.

```sh
modal run -m tools.modal_homogeneous --gpu L4 --worlds 4096 --study joints
modal run -m tools.modal_homogeneous --gpu L4 --worlds 4096 --study contacts
python tools/compare_homogeneous.py build/homogeneous/repeat > build/repeat.csv
python tools/compare_homogeneous.py build/homogeneous/repeat-contact > build/contacts.csv
```

The [second joint run](repeat/comparison.csv) repeats all eight
non-contact cases and changes one option at a time for the payload.
The [second contact run](repeat-contact/comparison.csv) sweeps iterations
below and above 12 to test the sensitivity of the chosen budgets.
Both studies use the same simulation code as the initial runs. An
additional check at 128 worlds identified an assumption in the benchmark's
CPU reference loop that at least 129 worlds were available. The corrected
benchmark now checks up to 129 variants. Both presets passed at 128 after
the fix. No published size was affected. The GPU packing, CUDA and robot
model suites passed on L4, covering 13, 45 and 3 test cases respectively.
