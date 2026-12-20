# FR3 hinge alignment and trajectory accuracy, 20 December 2026

[Summary](summary.csv) · [Per start](starts.csv) · [Per step](steps.csv.gz) ·
[Pose samples](checkpoints.npz) · [Device](device.txt)

The 1 s FR3 test in the [hinge study](../hinge-projection/protocol.md)
checked closure and CPU/GPU agreement. It did not compare motion to
Steel. This replay measures both engines against the same numerical
reference. For one second of free passive motion with no contacts, the
tuned Steel preset held the hinge geometry more tightly, while Rapide's
mixed preset followed the reference link trajectories more closely.

| Preset | Peak anchor gap (µm) | Peak axis tilt (mrad) | RMS position (mm) | RMS orientation (rad) |
| --- | ---: | ---: | ---: | ---: |
| Rapide mixed, Curvature | 24.14 | 0.26836 | 42.68 | 0.455 |
| Rapide FP64, Projected | < 1e-8 | < 1e-8 | 19.76 | 0.439 |
| Steel 0.4.0 default | 0.518 | 0.000316 | 155.61 | 0.972 |
| Steel 0.4.0 tuned | 0.518 | 0.000285 | 155.61 | 0.972 |

All values cover the full interval. The high speeds late in this
uncontrolled rollout matter. In the first 500 ms, RMS link position
error was 0.889 mm for Rapide mixed and 1.378 mm for Steel tuned. The
corresponding orientation errors were 3.83 and 7.79 mrad. The ordering
of the one-second RMS position error held for each of the eight starts.
At one second, individual link orientation errors had reached nearly π
at some point in both engines. This is a sensitive fixture, and those
results should not be extrapolated to controlled robot tasks.

## Measurement

Each solver stepped 4,096 independent copies of the same FR3 fixture
at 1 ms on one RTX PRO 6000. Eight initial joint-speed patterns repeat.
We reset after warmup and read back the first eight worlds at every step
to cover each distinct start. No timings were collected. The same
authored link frames, normalized unit quaternions and FP64 geometry
calculations were used throughout. The full replay at step 50 matches
the previous archived poses to within 3e-8 m and 8e-8 rad.

- Anchor gap is the distance between the two pivot points. Axis tilt is
  the angle between the hinge axes in world space. This is different
  from the largest constrained component of the relative rotation log
  in the previous study, which was 0.342 mrad for Rapide mixed.
- Position error uses the distance between authored link origins.
  Orientation error is the shortest rotation to the corresponding
  reference frame. RMS averages squared errors equally over all seven
  links, eight starts and the steps after reset, then takes a square root.
  Rows in summary.csv are cumulative up through the specified millisecond.
  The zero row measures initialization only.
- The reference uses Rapide's separate FP64 articulated-body algorithm in
  joint coordinates with fourth-order Runge–Kutta at 0.0625 ms. Neither
  GPU solver supplies the reference trajectory. It is a numerical
  reference for the shared ideal model, not experimental ground truth.
  Halving the reference step from 0.125 to 0.0625 ms changed the worst
  link position by 0.0000353 mm and orientation by 0.00119 mrad.

## Reproduction

Run [reference.cpp](reference.cpp) linked with rapide, then
[rapide_replay.cpp](rapide_replay.cpp) linked with rapide_cuda from
`53b3e00`. Use the Steel 0.4.0 environment and its pinned Newton fork
from the previous benchmark. Put `examples/newton_contacts` on
PYTHONPATH and run [steel_replay.py](steel_replay.py) with
`examples/models/robots/fr3.txt` as the argument. Run
[analyze.py](analyze.py) with NumPy from the directory containing the
seven binary outputs. The archive contains per-step metrics and pose
snapshots at 0, 50, 250, 500, 750 and 1,000 ms. Pose arrays have axes
time, start, link and component, with xyz position followed by xyzw rotation.
