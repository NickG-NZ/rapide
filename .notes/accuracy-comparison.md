# Accuracy against Newton's Steel, MuJoCo and Kamino solvers

2026-12-20. Rapide at `d256cfc` plus the harness in `tools/accuracy/` and
`examples/accuracy_rollout.cpp`. Newton at `31c3d9b` (the pin in
`pyproject.toml`), Warp 1.20.0, MuJoCo Warp 4.1.0. All engines ran on the same
Modal L4 for each scenario, 8 worlds, 1 ms steps. Rapide used the CUDA
`BatchSimulator`. Raw tables and plots are in
[validation/accuracy](validation/accuracy).

## Summary

1. **Where Rapide accepts a step, it is the most accurate of the four engines.**
   Free-flight momentum is exact to 1e-11, energy drifts 0.003% in 1 s
   (Steel 8%), a sliding block stops within 0.0006 mm of the analytic
   distance, and penetration stays below 0.001 mm.
2. **Rapide's trajectories match Kamino's more closely than any other pair of
   engines.** After a 3 s shove-and-fall of the G1, links are a median 2.9 mm
   from Kamino and 3.4 mm from Steel. Steel and Kamino differ by 4.7 mm.
   MuJoCo's soft contact puts it 90 mm from all three.
3. **Rapide rejects steps the other engines get through.** At the benchmark
   settings (tolerance 1e-8, 2,000 iterations, penalty 0.03) the contact ADMM
   fails to converge and rolls back the batch in 11 of 18 ground-contact
   scenarios: every G1 and H1 drop, fall, collapse and gait. Steel, MuJoCo and
   Kamino complete all 18. One stalled world stops all worlds.
4. **This is not a matter of iteration count.** Ten times more iterations
   leave the residuals unchanged. Rapide needs tolerance 1e-3 to finish all 18
   without retries. Kamino, also ADMM with exact Coulomb friction, meets 1e-8
   on 98.4% to 100% of world-steps in the same scenes in 18 to 116 mean
   iterations.
5. **A per-step fallback fixes completion without losing accuracy.** Retrying
   only a rejected step at 10 times the tolerance, up to 1e-2, completes all
   18 scenarios. Results in items 1 and 2 use this configuration.

The performance comparisons to date use 50-step passive support and landing.
They do not exercise the cases in item 3.

## Scenarios

`tools/accuracy/scenarios.py` writes one text file per scenario. Both rollouts
read it, so initial states, gains and collision geometry are shared. The
controller is explicit PD on hinge angles measured from link poses, applied as
equal and opposite body torques, so no engine's own drive model is involved.
Collision is the fixtures' foot spheres plus one sphere per link at its COM,
against a plane with friction 0.6. There are no joint limits or self-collision.

| Scenario | Robots | What happens |
| --- | --- | --- |
| tumble | G1, H1, ANYmal C | Unactuated free flight with joint speeds and root spin, 1 s |
| stand | G1, H1, ANYmal C | PD holds a balanced stance for 2 s |
| drop | G1, H1, ANYmal C | Dropped from 5 to 40 cm with 0.3 m/s forward speed, 1.5 s |
| fall | G1, H1, ANYmal C | Shoved at the torso with 0.6 to 0.95 body weights for 0.2 s, 3 s |
| collapse | G1, H1, ANYmal C | Drives at 2% stiffness, the robot crumples, 3 s |
| walk | G1, H1, ANYmal C | Open-loop stepping or trot pattern for 4 s. The bipeds take a few steps and fall |
| brick slide, push, drop | 2 kg block | Stopping distance, stick/slip threshold and resting pose with analytic answers |

Every metric is computed from recorded link poses and twists by
`tools/accuracy/compare.py`, with the same code for every engine.

## Completion

Simulated seconds reached before a rejected step, or `ok`. Rapide columns are
the contact tolerance with exact Coulomb friction and no retry. "Fallback"
retries a rejected step at 10 times the tolerance up to 1e-2, and shows the
number of steps that needed it.

| Scenario | 1e-8 | 1e-6 | 1e-5 | 1e-4 | 1e-3 | Fallback | Steel, MuJoCo, Kamino |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ANYmal C stand, drop, fall | ok | ok | ok | ok | ok | ok | ok |
| ANYmal C collapse | 0.51 | 0.51 | 0.51 | 0.63 | ok | ok, 84 steps | ok |
| ANYmal C walk | 0.92 | 0.92 | 0.92 | 0.92 | ok | ok, 81 | ok |
| G1 stand | ok | ok | ok | ok | ok | ok | ok |
| G1 drop | 0.10 | 0.10 | 0.10 | 0.33 | ok | ok, 48 | ok |
| G1 fall | 0.26 | 0.23 | 0.23 | ok | ok | ok, 8 | ok |
| G1 collapse | 0.02 | 0.02 | 0.50 | 0.75 | ok | ok, 744 | ok |
| G1 walk | 0.01 | 0.27 | 0.27 | 0.27 | ok | ok, 80 | ok |
| H1 stand | ok | ok | ok | ok | ok | ok | ok |
| H1 drop | 0.29 | 0.58 | ok | ok | ok | ok, 14 | ok |
| H1 fall | 0.24 | 0.24 | 0.72 | ok | ok | ok, 261 | ok |
| H1 collapse | 0.01 | 0.28 | 1.08 | 1.59 | ok | ok, 1,694 | ok |
| H1 walk | 0.01 | 2.93 | 0.66 | ok | ok | ok, 7 | ok |
| Brick slide, push | ok | ok | ok | ok | ok | ok | ok |
| Brick drop | 0.19 | 0.29 | ok | ok | ok | ok, 11 | ok |
| Completed of 18 | 7 | 7 | 9 | 12 | 18 | 18 | 18 |

Other settings tried at 1e-8, none of which changed the count of 7: the
library defaults (Baumgarte 0.01, penalty 1), and 20,000 iterations. The
convex-cone friction model completes 8 at 1e-8, 13 at 1e-6, 15 at 1e-5, 17 at
1e-4 and 18 at 1e-3. The CPU maximal backend stalls in the same scenarios.
See [completion.csv](validation/accuracy/completion.csv).

## Checks with a known answer

Rapide strict is tolerance 1e-8. Rapide 1e-3 is the loosest tolerance that
completes everything without retries.

| Check | Rapide strict | Rapide 1e-3 | Steel 32 | Steel 12 | MuJoCo | Kamino |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 free flight, angular momentum drift | 0.0015% | n/a | 4.7% | 4.7% | 0.06% | 0.0012% |
| G1 free flight, internal energy drift | 0.003% | n/a | 7.9% | 7.9% | 0.08% | 0.02% |
| G1 free flight, COM error | 2.5e-11 mm | n/a | 0.59 mm | 0.59 mm | 0.05 mm | 0.003 mm |
| Block stopping distance error | 0.0006 mm | 0.001 mm | 0.084 mm | 0.084 mm | 0.66 mm | 0.003 mm |
| Block creep below the friction limit, 1 s | 2e-8 mm | 0.95 mm | 5e-5 mm | 5e-4 mm | 0.32 mm | 3e-4 mm |
| Block slide distance error above the limit | 2e-9% | 1.5% | 0.02% | 0.16% | 0.67% | 0.0002% |
| Block rest height error after a drop | 9e-6 mm | 0.002 mm | 3e-5 mm | 2e-5 mm | 0.11 mm | 0.001 mm |
| G1 stand, support force error | 0.048% | 0.048% | 0.048% | 0.046% | 0.021% | 0.048% |
| G1 stand, largest penetration | 8e-9 mm | 0.005 mm | 0.002 mm | 0.03 mm | 1.3 mm | 0.0003 mm |
| G1 fall, largest penetration | 0.0003 mm | 0.005 mm | 0.03 mm | 0.38 mm | 32 mm | 0.02 mm |
| G1 fall, largest joint separation | 0.63 mm | 0.64 mm | 0.0004 mm | 0.0005 mm | 0.0004 mm | 1.3 mm |

Free-flight figures are over 1 s with the joint-only `step`. The G1 stand
support error is the same in every hard-contact engine because the robot is
still swaying. The "Rapide strict" column for the G1 fall uses the fallback
run, since the strict run stops at 0.26 s.

Two things to note for Rapide:

* **Tolerance 1e-3 is not a free fix.** It costs 0.95 mm of creep on a block
  that should stick and 1.5% of sliding distance. That is worse than Steel and
  Kamino. The fallback keeps strict accuracy because only stalled steps loosen.
* **Joint drift reaches 0.6 mm in falls** with joint Baumgarte 0.2 (2 mm in
  the H1 collapse). Steel and MuJoCo use reduced coordinates and stay below
  0.001 mm. Kamino, also maximal, reaches 1.3 mm (12 mm in the H1 collapse).
  The H1 collapse also shows 2.7 mm of penetration in Rapide against 0.03 mm
  for Kamino. This was not investigated.

See [invariants.csv](validation/accuracy/invariants.csv).

## Agreement between engines

Median over 8 worlds of the mean distance between corresponding link origins,
in mm. Rapide is the fallback configuration.

| Scenario, time | Rapide–Kamino | Rapide–Steel | Steel–Kamino | Any–MuJoCo |
| --- | ---: | ---: | ---: | ---: |
| G1 stand, 2 s | 0.013 | 0.05 | 0.04 | 5.5 |
| G1 drop, 1.5 s | 1.6 | 2.8 | 3.0 | 103 |
| G1 fall, 1 s | 2.6 | 3.1 | 4.2 | 90 |
| G1 fall, 3 s | 2.9 | 3.4 | 4.7 | 93 |
| G1 walk, 1 s | 5.5 | 23 | 18 | 45 |
| H1 fall, 3 s | 3.3 | 5.4 | 5.7 | 92 |
| H1 walk, 1 s | 4.9 | 9.8 | 5.9 | 430 |
| H1 collapse, 1 s | 38 | 32 | 23 | 200 |
| ANYmal C fall, 3 s | 0.03 | 0.05 | 0.05 | 25 |
| ANYmal C walk, 1 s | 0.66 | 4.4 | 3.8 | 57 |
| ANYmal C walk, 4 s | 46 | 193 | 184 | 660 |

![G1 shoved over](validation/accuracy/plots/g1_fall.png)

Rapide and Kamino both solve hard contact with exact Coulomb friction, and
they agree to a few millimetres through impacts and settling. Steel is
slightly further from both. Its 12- and 32-iteration runs differ from each
other by 1 to 3 mm in the same scenes, so the Rapide–Steel distance is at the
level of Steel's own iteration sensitivity. MuJoCo's default soft contact
sinks the 5 mm foot spheres by 20 to 40 mm and diverges within 0.3 s. Gaits and
the limp collapses are chaotic after the first second, so their later numbers
describe sensitivity, not error. See [pairs.csv](validation/accuracy/pairs.csv)
and the [plots](validation/accuracy/plots).

## Tolerances compared

| | Rapide | Kamino | Steel | MuJoCo |
| --- | --- | --- | --- | --- |
| Method | ADMM, FP64 | Proximal ADMM, FP32 | Projected Gauss–Seidel, FP32 | Newton on a convex soft-contact cost |
| Friction | Exact Coulomb (de Saxcé) or convex cone | Exact Coulomb (de Saxcé) | Disk at the current normal impulse | Soft cone |
| Tolerance | 1e-8 absolute | 1e-6 absolute | None | 1e-8 on cost improvement |
| Checked | Consensus, impulse change, cone feasibility, complementarity, friction natural map | Consensus and change in constraint velocity | Nothing | Cost decrease |
| Iterations | 2,000 | 200 | 12 by default | 100 |
| If not converged | Reject the step and roll back every world | Use the last iterate | Use the last iterate | Use the last iterate |

Rapide is alone in rejecting a step. Its 1e-8 m/s velocity tolerance is also
below what the FP32 engines can represent at ordinary speeds.

Kamino reports its residuals per world-step
([kamino-status.txt](validation/accuracy/kamino-status.txt), CPU runs):

| Scenario | Tolerance | Converged | Mean iterations | Largest accepted residual |
| --- | --- | ---: | ---: | ---: |
| G1 drop | 1e-6, 200 it. | 99.58% | 37 | 7e-3 |
| G1 drop | 1e-8, 2,000 it. | 99.76% | 65 | 3e-6 |
| Brick drop | 1e-8, 2,000 it. | 99.89% | 18 | 1e-6 |
| ANYmal C fall | 1e-8, 2,000 it. | 99.94% | 62 | 4e-7 |
| G1 stand | 1e-8, 2,000 it. | 100% | 35 | 1e-8 |
| H1 fall | 1e-6, 200 it. | 99.90% | 43 | 3e-3 |
| H1 fall | 1e-8, 2,000 it. | 98.43% | 116 | 1e-5 |
| G1 walk | 1e-8, 2,000 it. | 99.74% | 66 | 1e-6 |

So a peer ADMM reaches 1e-8 in 18 to 116 mean iterations on 98.4% or more of
the steps in scenes where Rapide stalls, and it occasionally carries on with a residual as
large as 7e-3 at its defaults. Kamino's two criteria are weaker than Rapide's
five, so the 1e-8 figures are not identical tests.

## Why Rapide stalls

`validation/accuracy/stall` holds two contact problems captured from the CPU
backend at the step it rejected, with a NumPy port of
`rapide/maximal/admm.hpp` (`admm.py`) to replay them.

**Block drop, 4 sliding contacts on one body (12 rows, rank 6).**

* With the adaptive penalty the exact-Coulomb iteration sits at 5e-7 from
  iteration 200 to 20,000. Residual balancing raised the penalty from 0.03 to
  0.48, and the iteration no longer makes progress there.
* A fixed penalty of 0.03 converges to 1e-13, in 2,549 iterations.
* The convex cone converges to 1e-8 in 114 iterations.
* Kamino's 1e-6 would have accepted the stalled iterate at iteration 21.

**G1 drop, 115 joint rows and 4 contacts (condition number 3e6).**

* With every row penalized, as in the CPU full-system solve, exact Coulomb
  does not converge. The residual is still 3e-2 after 6,000 iterations.
* Solving the joint rows exactly and penalizing only the contact rows, as
  Kamino does by default, converges to 1e-13. It meets Rapide's own five
  criteria at 1e-8 in 1,378 iterations and Kamino's two in 860.
* The convex cone with all rows penalized needs 1,737 iterations for 1e-8.

The GPU path already eliminates joints before the contact ADMM, yet it stalls
in the same scenarios with residuals from 1e-7 to 1e-4. Those problems were not
captured. The GPU loop layers several scheduled penalty changes on residual
balancing (`contact_kernels.cu`, after line 920), tuned on the foot benchmarks.

Differences from Kamino's PADMM worth testing, most likely first:

1. Accept the last iterate, per world, when the iteration limit is reached
   and a looser physical bound holds. Report it instead of rolling back.
2. Measure the dual residual as a change in constraint velocity. Impulses on
   redundant contacts are not unique, and Rapide requires them to stop moving.
3. A fixed penalty with Nesterov acceleration and restart, in place of
   residual balancing and the scheduled changes.
4. Capture stalled GPU problems (reduced system, penalty history) for replay,
   as done here for the CPU.

## Limits of this study

* Sphere-on-plane contact only. No meshes, self-collision, joint limits,
  restitution, rough terrain or closed loops with contact.
* Eight worlds per scenario and 1 ms steps. No timestep refinement was run, so
  cross-engine distance is not separated from each engine's own step-size
  error. Quarter-step scenario files can be generated with `--dt 0.00025`.
* The gaits are open-loop. No trained policy was used.
* MuJoCo ran with Newton's default contact softness and an elliptic cone.
  Stiffer `solref` settings were not tried.
* Kamino's residual statistics come from CPU runs. Its trajectories come from
  the GPU.
* The fallback lives in the harness, not the library. Up to 1,694 of 3,000
  steps used it in one scenario (the H1 collapse), each paying for the failed attempts first.

## Reproducing

```bash
uv venv build/newton-venv --python 3.12
uv pip install --python build/newton-venv/bin/python \
  "newton[sim] @ git+https://github.com/newton-physics/newton.git@31c3d9bbfee3068c5315f74d7f3b11084db5fd22" \
  warp-lang==1.20.0 "numpy<3" matplotlib
build/newton-venv/bin/python tools/accuracy/scenarios.py build/accuracy/scenarios
uv run --locked --group modal modal run -m tools.accuracy.modal_accuracy \
  --scenarios build/accuracy/scenarios --output build/accuracy/gpu \
  --engines "rapide,rapide:0.2:0.2:0.03:1e-8:2000:1e-2:coulomb,steel,steel:12,mujoco,kamino"
build/newton-venv/bin/python tools/accuracy/compare.py build/accuracy/scenarios build/accuracy/gpu --output build/accuracy/report
build/newton-venv/bin/python tools/accuracy/plot.py build/accuracy/scenarios build/accuracy/gpu \
  --output build/accuracy/report/plots --rapide rapide-0.2-0.2-0.03-1e-8-2000-1e-2-coulomb
```

A Rapide engine is `rapide:joint_baumgarte:contact_baumgarte:penalty:tolerance:iterations:fallback:coulomb|convex`.
`accuracy_rollout` runs the same scenarios on the CPU maximal backend.
