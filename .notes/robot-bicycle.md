# Robot bicycle implementation and validation

Historical serial-arm baseline; superseded by the [rearward four-bar revision](robot-bicycle-fourbar.md).

2026-12-03. Implements the agreed rigid 20-inch bicycle with a torso mass supported
above the saddle by a three-axis arm. Both 0.4 m links are 45 degrees from vertical
in neutral, with a 90-degree bend and the elbow forward. Default geometry and
mass parameters are engineering starting points, not measured hardware.

## Delivered

- `examples/models/robot_bike.hpp`: parameterized seven-body tree, six revolute
  joints, front-wheel free spin, steering/drive/three arm actuator interfaces,
  compliant tires, motor saturation, and passive compliant joint end stops.
- The upper link and its rigidly attached 45 kg torso use a combined COM and
  parallel-axis inertia, retaining all mass/inertia without an extra fixed joint.
- All six joints pack into 30 GPU bilateral rows, checked by the new test. The
  example itself runs CPU ABA with CPU tire and servo force evaluation.
- `robot_bike_rollout`: four-second neutral or smooth forward weight-transfer
  demonstration, telemetry CSV, and standard 3D Recording output.
- `docs/robot-bicycle.md`: model, actuator conventions, and reproduction commands.
- `tools/viewer/render_robot_bike.py`: neutral side/three-quarter preview from
  recorded visual geometry. Interactive HTML uses the existing Meshcat exporter.

## Validation

[Tests](validation/robot-bike/tests.txt): 55 assertions in five cases. Checks
neutral geometry, 20-inch tire diameter, wheelbase, joint compatibility, initial
rolling slip/support, composite mass/COM, torque saturation, internal wrench
balance, arm tracking, nonzero torso translation, positive tire support, and
opposite frame reaction under roll actuation. The free-flight momentum test uses
a 20 microsecond timestep: at 200 microseconds, first-order integration produced
approximately 4e-4 kg m/s linear-momentum error; the smaller step passes the
2e-4 tolerance without changing the force model.

[Related regression run](validation/robot-bike/regression.txt): robot_bike, ABA,
integration, backend, and GPU packing suites all passed.

Both neutral and maneuver recordings completed four seconds at dt=0.0005 s.
The maneuver advances at 2 m/s and smoothly commands +0.22 rad base pitch and
-0.10 rad elbow pitch, then returns to neutral. Observed torso forward excursion
is 0.0902 m; front load ranges 296.8–347.1 N and rear load 324.7–371.7 N. Maximum
absolute lean is below 1.5e-12 rad in this exactly symmetric planar demonstration.
That is a symmetry check, not evidence of balance stability.

Artifacts:

- [Geometry preview](validation/robot-bike/preview.png)
- [Weight-transfer telemetry](validation/robot-bike/weight-transfer.csv)
- [Neutral telemetry](validation/robot-bike/neutral.csv)
- [3D recording](validation/robot-bike/weight-transfer.json)

Local interactive playback: `build/robot-bike/robot-bike.html`. The exporter
validated and loaded 201 frames. Browser control was unavailable in this session;
visual inspection used the side/three-quarter PNG generated from the same poses.
The preview shows the intended rigid geometry, pronounced elbow bend, and small
wheels without clipped geometry or labels.

## Scope and next steps

- The reference servos are not a bicycle balance controller. No lateral external
  stabilization force is applied. A disturbed bicycle can fall; the rollout
  rejects excessive lean because frame-ground impact is not modeled.
- The arm's revolute travel limits are compliant stops, not hard-limit rows.
  Motor saturation does not cap passive end-stop reaction forces.
- Ground contact uses the existing compliant torus/plane tire model. No obstacle,
  self-collision, arm/frame collision, or Newton mesh hookup is included here.
- GPU model packing is covered, but GPU spring/servo/tire evaluation and a full
  GPU rollout of this robot remain future work. No GPU performance claim is made.
- Initial tire compression supports total weight, but initial front/rear load
  distribution settles dynamically; this is not a nonlinear equilibrium solve.
- Next controls work: lateral balance with steering and torso motion, then
  combined braking/cornering experiments and actuator/workspace tuning.
