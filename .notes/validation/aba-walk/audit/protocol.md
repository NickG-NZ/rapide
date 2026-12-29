# ANYmal contact and host controller audit

28 December 2026 · [H100 run](https://modal.com/apps/nick-3/main/ap-30pjp2WKkQfrf8kiB69Trk)
· [Original walking benchmark](../../../technical-report/aba-walk.md)
· [Signed distances](gaps.csv) · [Host timings](profile.csv)

## Ground contact

This separate replay used eight worlds, one per speed command, with the
same policy, gains, geometry, 1 ms step and solver settings as the
[original walk](../protocol.md). Each engine ran 10,000 steps with
its own feedback. The detector activates within 5 mm. That distance
is a threshold for considering contacts, not the desired resting height.

After every step the [shared sampler](../../../../tools/driven/walk.cpp)
recorded the lowest of the four foot sphere bottoms relative to the plane
for each world. Negative means overlap. The peak depths below are the
negative part of the smallest signed distance in each window. The last
column counts world-steps in which the nearest foot was within 0.01 mm
of the plane on either side.

| Solver | Peak depth (mm) | Step of peak | Peak after step 500 (mm) | Within 0.01 mm |
| --- | ---: | ---: | ---: | ---: |
| Rapide ABA | 0 | — | 0 | 97.71% |
| Steel 8 | 1.651 | 31 | 0.290 | 94.52% |
| Steel 12 | 1.939 | 33 | 0.322 | 94.99% |
| Steel 64 | 1.619 | 28 | 0.315 | 95.29% |
| MuJoCo Warp 100/50 | 18.658 | 434 | 16.590 | 0.01% |

The deepest overlaps occurred for the 1.1 m/s command. At 8 Steel sweeps,
sampling this same replay every 100 steps would report 0.097 mm instead
of 1.651 mm. The earlier 4,096-world checkpoints sampled a different
batch. Do not transfer the exact peaks between batch sizes.

Rapide's [velocity bias and residual](../../../../rapide/gpu/articulated.hpp)
enforce unilateral normal response and Coulomb friction. The direct
sphere-plane detector supplies a signed distance. The local update
couples normal and tangent impulses and the solver checks recovered
velocities at 1e-8 before pose integration. That tolerance is not a
bound on subsequent penetration in meters.

In the [pinned Steel code](https://github.com/skild-ai/newton/blob/4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b/newton/_src/solvers/steel/solver_steel.py#L2899-L2916),
contact regularization is zero, compliance is off, and the default
friction update uses the current normal impulse to set the tangent disk.
Both solvers allow the positive gap to close within one step, use 0.2
penetration stabilization and use friction 0.75. More Steel sweeps did
not consistently reduce peak overlap in this test. These trajectories
do not isolate contact generation, velocity convergence, precision or
pose integration as the cause. A comparison of pre-integration residuals
and resulting gaps from identical states would separate these factors.

[MuJoCo's soft contact model](https://mujoco.readthedocs.io/en/stable/computation/index.html#soft-contact-model)
permits penetration under load. Contact settings determine the degree of
compliance. Enforcing a rigid floor more closely does not by itself
establish better force, slip or real-world gait accuracy.

## Host controller cost

Each profile ran 4,096 worlds for 2,000 steps on the same allocation.
The table reports ms per update over the last 75 policy updates after
500 steps. The order below is the execution order. Per-world clock reads
add some overhead. Physics is 20 steps per update and is timed separately.

| Run | Read and convert | Observations | Inference | Upload | Other | Total control | Physics |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ABA 1 | 11.17 | 3.67 | 19.21 | 0.26 | 0.61 | 34.91 | 4.58 |
| Steel 8 | 1.15 | 3.76 | 19.72 | 0.09 | 0.29 | 25.01 | 10.53 |
| ABA 2 | 11.27 | 3.67 | 19.21 | 0.31 | 0.65 | 35.10 | 4.56 |
| MuJoCo Warp 100/50 | 1.17 | 3.92 | 19.09 | 0.10 | 0.29 | 24.57 | 13.78 |
| ABA 3 | 11.52 | 3.63 | 19.19 | 0.30 | 0.63 | 35.27 | 4.56 |

Rapide's [state download](../../../../rapide/gpu/batch.cpp#L912)
allocates a packed buffer and copies 14 bodies including the static
world, each with 13 doubles, or 5.69 MiB per update. [Unpacking](../../../../rapide/gpu/packing.hpp#L109)
constructs and validates 4,096 states. The [Newton adapter](../../../../examples/newton_contacts/walk_compare.py)
copies 13 moving bodies with 13 floats each, or 2.64 MiB, and converts them
into reusable C++ states. Read and convert combines these costs. This
timing cannot attribute the difference to PCIe transfer alone. Other
includes target formatting, temporary destruction and timer overhead.

In the original H100 run, control took 54.97 ms for ABA and 31.70 ms
for Steel 8. The fresh run reproduces a smaller gap of about 10 ms,
mostly in state retrieval. It does not explain the entire earlier gap.
On the original RTX card the corresponding control times were 18.16 ms
and 18.11 ms. These are host-dependent measurements.

## Reproduce

Regenerate the two tables from the archived logs with

```sh
python3 tools/driven/analyze_audit.py .notes/validation/aba-walk/audit
```

Collect a fresh profile and geometry replay on one paid H100 with

```sh
RAPIDE_DRIVEN_GPU='H100!' uv run --locked --group modal modal run -m tools.modal_walk_compare::audit --output-dir build/walk-audit
python3 tools/driven/analyze_audit.py build/walk-audit
```
