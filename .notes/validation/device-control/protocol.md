# CUDA policy benchmark for ANYmal C

29 December 2026 · [Results](../../technical-report/device-control.md) ·
[Summary CSV](summary.csv) · [Original CPU policy walk](../aba-walk/protocol.md)

## What ran

The Rapide implementation is in `ca67c8e` on `codex/aba-walk-compare`.
The primary allocation pair preceded the packaging change that moved
fixture lookup from the source tree to the wheel's assets directory.
The repeat used the packaged fixture path. The solver, controller and
robot data were the same.

All engines used the same [PyTorch policy](../../../python/anymal_walk.py),
weights, stance, previous-action history, 12 joint position targets, PD
gains (150, 5), armature (0.06), four feet and eight velocity commands
as in the original walk. The fixture has 4,096 worlds on flat ground.
The simulation step is 1 ms. Every 20 steps a new FP32 action is computed
from each world's own state. PyTorch 2.8.0+cu128 ran in eager inference
mode with TF32 matrix multiplication disabled. No CPU policy, trajectory
replay or cached action sequence was used.

The [harness](../../../tools/driven/device_walk.py) calls Rapide's public
[Python interface](../../../python/rapide_cuda.py). Its CUDA kernel packs
body origins, orientations, origin velocities, world angular velocities
and authored joint coordinates and rates into fresh FP32 tensors. The
solver state and drive targets remain FP64. The two Newton solvers expose
device state and control via Warp tensor views. They supply native joint
coordinates and rates. The adapter converts world COM velocities into
body-origin velocities using the rotated COM offsets. For every engine,
the network sees base-frame linear and angular velocities, projected
gravity, commands, joint deviations and velocities, and its own last
action. The 96 initial position targets per engine agree with the
[CPU reference](../aba-walk/h100/aba.log) to within 2e-7 rad. Later
trajectories can diverge. This does not establish identical contact
accuracy, force histories or convergence.

Rapide uses ABA/PGS and its sphere-plane detector. Both Newton solvers
reuse the [original scene and graph setup](../../../examples/newton_contacts/walk_compare.py)
with Newton collision, Warp 1.20.0 and explicit pairs. Steel uses the
0.4.0 fork at `4616e85` with augmented drives, kinematics reuse and 8 or
12 iterations. MuJoCo Warp 4.1.0 through Newton `31c3d9b` uses elliptic
cones and 100/50 or 10/10 iteration and line-search limits. The latter
reported line-search warnings and is secondary. See the
[host run](../aba-walk/protocol.md) for geometry and solver parameters.
Neither Newton configuration measures a standalone native simulator
with a separate collision pipeline.

## Measurement

[H100](https://modal.com/apps/nick-3/main/ap-HW8stYtXg3N9eJcShTWFDP)
and [RTX PRO 6000](https://modal.com/apps/nick-3/main/ap-7kd0QKrRNwkWG4a7Q5jLbD)
each ran ABA, MuJoCo Warp 10/10, Steel 8, MuJoCo Warp 100/50 and Steel 12
sequentially in separate processes on one allocation. Each engine executed
one continuous 10,000-step walk. A fresh [RTX order check](https://modal.com/apps/nick-3/main/ap-612x0ujfGSZHXLRHPlKspD)
ran Steel 8, MuJoCo Warp 100/50 and ABA in that order.

* The control timer includes state access, feature construction, inference
  and target application through synchronization. Rapide reads a four-byte
  target validation flag. Newton waits for the PyTorch target write.
* Physics includes collision and a synchronization per physics step.
  The timer wraps 20 steps. Rapide loops in C++, Newton replays captured
  graphs in Python. These rates describe the tested integrations.
* The combined rate divides world-steps by the sum of those two timers.
  Loading, scene setup, graph capture and diagnostic sampling are excluded.
  First use of CUDA and network kernels inside the loop counts toward the
  full-window times. Sustained rates use steps 501 through 10,000, identical
  to the CPU-policy comparison.
* Every 100 steps a checkpoint checks state finiteness, travel, mean absolute
  base-frame speed error, minimum upright component, falls and deepest sphere
  overlap. A fall is a base COM below 0.3 m or upright component below 0.7.
  These sampled checks can miss brief events. Small depths near zero reflect
  FP32 coordinate precision. Neither diagnostics nor initial-action logging
  is included in the performance timers.

## Reproduce

From the worktree root, recompute the tables without a GPU.

```sh
out=.notes/validation/device-control
ref=.notes/validation/aba-walk/h100/aba.log
python3 tools/driven/analyze_walk.py "$out" --reference-log "$ref"
python3 tools/driven/analyze_walk.py "$out/repeat" --reference-log "$ref" --devices rtx --engines steel8 mjw100 aba
```

These commands submit paid Modal jobs and replace the corresponding results.

```sh
uv run --locked --group modal python -m modal run -m tools.modal_device_control::test
uv run --locked --group modal python -m modal run -m tools.modal_device_control::wheel
uv run --locked --group modal python -m modal run -m tools.modal_device_control::walk --gpu h100
uv run --locked --group modal python -m modal run -m tools.modal_device_control::walk --gpu rtx
uv run --locked --group modal python -m modal run -m tools.modal_device_control::walk --gpu rtx --engines steel8,mjw100,aba --repeat
```

The [native suite and Python tests](tests.log) on
[H100](https://modal.com/apps/nick-3/main/ap-HddE5FuXpa4GplgsWNxHXs)
cover device and host
target parity, model ordering, independently controlled worlds, invalid
inputs and custom controller use on a nondefault stream. The
[wheel check](wheel-tests.log) on a separate
[H100](https://modal.com/apps/nick-3/main/ap-13QJMWzHb4wqnqkIWDJBJF)
imports the installed module with Python's
isolated mode, including the standing robot fixture.
