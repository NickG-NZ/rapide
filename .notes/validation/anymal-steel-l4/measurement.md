# ANYmal C on one L4

[Paired run](https://modal.com/apps/nick-3/main/ap-qn04B6q91vaUE74dOiM2Tb),
2026-12-20. Rapide solver code at 2692286 and the Steel 0.4.0 Newton
[revision](newton.txt) used by the repository's
[homogeneous study](../homogeneous-steel/protocol.md), with Warp 1.20.0
and NumPy 2.5.5. Both programs ran sequentially on the same L4. This is
a test of the passive ANYmal C asset in this repository. It has no actuator
controller, self-collision or terrain beyond a horizontal plane.

## Reproduce

```sh
uv run --locked --group modal modal run -m tools.modal_anymal
uv run --locked --group newton-prototype python tools/compare_anymal.py build/anymal-steel
```

Both engines use 4,096 replicas, 1 ms steps, 0.6 Coulomb friction and
0.01 stabilization, with wall time through synchronization after each
step. State upload, resets, JIT, warmup and downloads are outside timing.
Each solver runs in its own group. Steel uses FP32, graph replay, kinematics
reuse, restitution off and a fixed iteration count. Rapide uses FP64 with
1e-8 tolerances. Auto uses penalty 1. Tuned changes only the ADMM penalty
to 0.03. Both ADMM paths can warm start within a trajectory. ABA/PGS
starts each step with zero contact impulse.

* **One and four** replay the first step from rest, with the contact list
  generated before timing and solver history cleared on every trial. One
  retains only the left front foot sphere. Four uses all four spheres.
  Each has five warmups and 21 timed trials. These are isolated solver
  snapshots. The one-foot scene deliberately omits three touching feet.
* **Support and landing** use all four spheres. One warmup trajectory and
  five timed trajectories each start from reset and run 50 steps. Timings
  include contact detection every step. Rapide exports poses and runs its
  sphere-plane kernel. Steel uses Newton's explicit collision pipeline.
  Support starts from rest. Landing starts 3.0 to 4.4 mm above the support
  height across eight variants with horizontal speed 0.12 m/s and downward
  speed 0.25 m/s. Timings are per step averaged over each trajectory.

The [summary](summary.csv) reports medians and quartiles. The last-step
iteration column means the mean across worlds for Rapide and the configured
budget for Steel. All trials check final contact count and finite state.
The first timed trial records all 13 links in eight worlds, covering all
input variants. Link origin and sign-independent rotation differences
use ABA/PGS as a common comparison point. Closure uses the authored
joint frames. Penetration uses the worst final gap over all trials and
worlds. Endpoint agreement cannot establish accuracy throughout an impact.

For the first-step tests, the [analysis](../../../tools/compare_anymal.py)
forms a separate dense FP64 generalized mass matrix and point Jacobian
at the initial configuration. It solves for sticking, verifies strictly
compressive impulses inside each friction cone and checks point velocity
below 1e-12 m/s. Errors are maximum vector differences across the sampled
links versus this reference, in world COM linear and world angular velocity.
Velocities are more discriminating than poses after just one millisecond.
No fixed Steel budget is assumed equivalent to a Rapide tolerance.

## Results

Median milliseconds per 4,096-world step on [one L4](gpu.txt). The
[Rapide](rapide.csv) and [Steel](steel.csv) rows include individual
trials. The last column divides ABA/PGS time by Steel time.

| Workload | Auto | Tuned ADMM | ABA/PGS | Steel 12 | Steel speedup vs ABA/PGS |
| --- | ---: | ---: | ---: | ---: | ---: |
| One point, cold | 5.990 | 2.899 | 1.064 | 0.744 | 1.43× |
| Four points, cold | 7.165 | 3.544 | 4.332 | 1.080 | 4.01× |
| Support, 50 steps | 2.422 | 2.369 | 4.082 | 1.148 | 3.56× |
| Landing, 50 steps | 2.435 | 2.382 | 3.440 | 1.031 | 3.34× |

The earlier 5.59× gain reproduced at 5.63× against cold Auto. The one
point sticks in a single 3×3 block update. Default ADMM takes 64 iterations
and the tuned penalty reduces this to 14, leaving a 2.73× gain for ABA/PGS.
With all four points the tuned penalty already wins on the first step.
Both ADMM configurations finish each trajectory with one iteration on
the final step. ABA/PGS still needs 11 sweeps for support and an average
of 9.75 on landing at that point. Tuned ADMM is Rapide's fastest tested
option for both trajectories. Steel 12 is 2.06× and 2.31× faster than
tuned ADMM respectively.

Steel 12 was the fastest tested Steel budget to meet the repository's
[tight endpoint checks](../homogeneous-steel/protocol.md) on both
trajectories. Steel 4 had final penetration of 0.288 mm in support and
0.397 mm after landing, exceeding even the standard 0.1 mm limit.
Steel 12 and ABA/PGS differed in sampled link position by up to 4.25 µm
and 13.93 µm, and rotation by 0.016 and 0.057 mrad. Final anchor gaps
were below 0.24 µm for Steel 12 and 11.4 µm for ABA/PGS.

For one point, maximum COM velocity error versus the dense reference was
0.383 mm/s for Steel 12 and below 1e-12 m/s for ABA/PGS. For four points
the corresponding errors were 0.448 mm/s and 6.88e-9 m/s. None of the
larger Steel budgets removed that difference. This measures the whole
first-step implementation, including precision and contact construction.
It does not isolate convergence error. The throughput lead and the
first-step accuracy lead belong to different engines in these tests.

The compressed [Rapide](rapide-state.csv.gz) and [Steel](steel-state.csv.gz)
samples can be reanalyzed directly with
`python tools/compare_anymal.py .notes/validation/anymal-steel-l4`
in a NumPy environment.
