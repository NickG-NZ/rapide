# Closed-loop ANYmal C benchmark

28 December 2026 · [Results](../../technical-report/aba-walk.md) ·
[Aggregates](summary.csv) · [Controller implementation](../../../tools/driven/walk.cpp)

## Workload

The GPU solver and model are from `ef1e706` on the hybrid branch. The policy
weights, policy interface and configurable sphere-plane detection threshold
are from `d6d52d1`. The controller is the ANYmal C velocity policy from
Newton Assets `aec0b5b`, exported with [this script](../../../tools/export_policy.py).
The [license](../../../examples/models/robots/anymal_c_policy.LICENSE)
accompanies the weights. The experiment extends the existing maximal
walking test to the articulated solver and two Newton solvers.

All engines start at rest in the same bent-knee stance over a plane.
Four foot spheres on 13 bodies use a 5 mm detection margin and friction
0.75. The 12 hinges have uncapped PD drives with stiffness 150 N m/rad,
damping 5 N m s/rad and 0.06 kg m² armature. Each of 4,096 worlds runs
10,000 steps of 1 ms. Forward commands span 0.4 through 1.1 m/s in steps
of 0.1. There are 512 copies per command. Every 20 steps each engine
evaluates the same C++ network on its own live states, including its
previous action. The Newton adapter converts body origin poses and
world COM twists to Rapide's state convention. The analysis checks that
all 96 initial targets agree within 1e-5 rad.

* **Rapide** uses FP64 velocity ABA, cached contact response, a sticking
  predictor and PGS on the four-point manifold. It uses the default
  1e-8 contact tolerance, a 2,000 iteration budget and stabilization 0.2.
* **Steel** uses the 0.4.0 Newton fork at `4616e85`, augmented drives,
  kinematics reuse, zero restitution, Baumgarte 0.2 and either eight or
  twelve solver iterations.
* **MuJoCo Warp** uses version 4.1.0 through Newton `31c3d9b` on CUDA.
  The two configurations use elliptic cones and iteration/line search
  limits of 10/10 and 100/50. It uses MuJoCo's soft contacts. Both Newton
  engines use Warp 1.20.0, FP32 states, explicit sphere-plane collision
  pairs from Newton and CUDA graph replay. This measures MuJoCo Warp
  through Newton with external contacts. Native MuJoCo collision and
  a standalone MuJoCo Warp harness are outside the comparison.

## Measurement

[RTX PRO 6000 Blackwell Server Edition](https://modal.com/apps/nick-3/main/ap-BJLeqXRlvXq1elfCyL38Ea)
and [H100 80GB HBM3](https://modal.com/apps/nick-3/main/ap-mPRyzDiG9J7feiDHdAtsBQ)
each ran all engines sequentially on one allocation in the order ABA,
MuJoCo Warp 10, Steel 8, MuJoCo Warp 100, Steel 12. Each entry represents
one continuous walk. Host CPU performance and engine order can affect results.

The [first RTX allocation](https://modal.com/apps/nick-3/main/ap-ulvOG70XsHqbGsRMxkYiG3)
is archived in [rtx-pilot](rtx-pilot/). Both MuJoCo Warp cases exited
before stepping because the version logger queried `mujoco` instead of
the installed `mujoco-core` distribution. After correcting the lookup,
all five engines ran again on the RTX allocation above. The pilot's
ABA, Steel 8 and Steel 12 sustained rates were 9.15M, 10.51M and 9.83M
world-steps/s. The summary uses only the complete allocations.

Timing uses synchronized wall time per physics step including collision.
The controller timer includes state download, observation assembly, CPU
inference and target upload. The combined rate divides world-steps by
the sum of both timers. Setup, graph capture, JIT compilation of the
Newton graphs and diagnostics are excluded. The 500–10,000 window drops
the first 0.5 seconds from all engines to reduce startup effects. The
0–2,000 and 0–10,000 windows include the first steps. ABA can incur
first-use CUDA costs in those windows.

Every 100 steps the benchmark checks all worlds, recording mean forward
displacement of the base origin, mean absolute forward speed error in
the base frame, minimum vertical component of the base up vector, fall
count and maximum sphere penetration. A fall means an up component below
0.7 or a base COM height below 0.3 m. These checkpoints cannot detect all
transients. The CSV timing columns are cumulative seconds. The summary
reports peak sampled penetration in millimeters. This benchmark measures
task completion and tracking. It does not impose the short hold study's
endpoint agreement criteria. It has no effort limits, self-collision,
uneven terrain or full-body collision.

## Reproduce

To regenerate the tables from the tracked CSVs and logs, run

```sh
python3 tools/driven/analyze_walk.py .notes/validation/aba-walk
```

To collect new measurements on two paid Modal allocations, run

```sh
RAPIDE_DRIVEN_GPU=RTX-PRO-6000 uv run --locked --group modal modal run -m tools.modal_walk_compare::main --output-dir build/walk/rtx
RAPIDE_DRIVEN_GPU='H100!' uv run --locked --group modal modal run -m tools.modal_walk_compare::main --output-dir build/walk/h100
python3 tools/driven/analyze_walk.py build/walk
```
