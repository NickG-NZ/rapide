# Rearward four-bar torso revision

2026-12-03. Replaces the robot bicycle's two serial pitch joints with one driven
four-bar opening coordinate. The layout follows the user's desktop reference
(Screenshot 2026-12-03 at 4.33.03 PM): linkage reaching backward from the bicycle,
with an elevated torso. The photograph supplies layout intent, not calibrated
measurements. The separate lateral base-roll joint is retained as stated during
implementation; there is exactly one planar torso DOF.

## Geometry and implementation

- Input link 0.400 m; short torso coupler 0.120 m; synthesized follower about
  0.382 m. Fixed follower pivot about (-0.196, 0, -0.150) m from the input pivot.
- Input angle moves from 160 to 120 degrees from forward horizontal. Torso
  long axis moves monotonically from 20 to 75 degrees above horizontal.
- The coupler carries a 45 kg rigid torso. Its combined COM/inertia includes
  the coupler. The added 1.5 kg follower brings total bicycle mass to 69.5 kg.
- Four-bar closure uses four spatial revolute joints. Together with lateral
  roll, steering and wheel joints, the model has eight moving bodies and eight
  joints: 40 scalar rows of rank 37. Mobility is 48-37=11: six floating-base
  motions, steering, two wheel spins, lateral roll, and one opening coordinate.
- Opening gravity compensation differentiates the mass-weighted COM of the
  closed mechanism with respect to its driven input. Passive hinges receive no
  motor commands; the maximal solver supplies closure reactions.
- The rollout now uses the maximal backend; ABA cannot represent this loop.

## Validation

[Tests](validation/robot-bike-fourbar/tests.txt): 559 assertions in six cases.
A 101-configuration sweep checks closure, constant rank, rearward input geometry,
monotonic height/tilt, and the 75-degree endpoint. Existing internal-wrench,
actuator saturation, dynamic tracking, wheel support and roll-reaction checks
were updated for the four-bar topology.

[Regression run](validation/robot-bike-fourbar/regression.txt): robot_bike,
maximal, integration, backends and GPU packing suites all passed.

The four-second opening/closing rollout at dt=0.0005 s completed successfully:

- Maximum input opening 39.955 degrees; maximum torso tilt 74.819 degrees.
- Torso height above mount spans 0.196–0.520 m, about 32 cm of vertical travel.
- Front/rear tire loads remain positive throughout (minimum approximately
  115.6 N front and 420.1 N rear in the recorded samples).
- The symmetric run remains planar; this does not demonstrate autonomous balance.
- Neutral rollout also completes. Slight excursions beyond the nominal folded
  endpoint are possible because end stops are compliant, not hard constraints.

Artifacts: [folded preview](validation/robot-bike-fourbar/folded.png),
[raised preview](validation/robot-bike-fourbar/raised.png),
[telemetry](validation/robot-bike-fourbar/opening.csv),
[recording](validation/robot-bike-fourbar/opening.json), and
[neutral telemetry](validation/robot-bike-fourbar/neutral.csv).
Both previews were visually inspected; they use the simulation's body poses.
Interactive export: `build/robot-bike-fourbar/robot-bike.html` (201 frames).
Reproduction is maintained in `docs/robot-bicycle.md`.

## Remaining work

The four-bar has 40 rows, beyond the current GPU joint packer's 32-row capacity;
this model is validated on the CPU maximal solver, not as a GPU rollout. The
existing GPU ADMM total-row capacity does not remove that separate model limit.
GPU row-capacity work, GPU tire/servo evaluation, balance control, self-collision,
and frame/obstacle contacts remain separate tasks. No GPU backend changes or
README additions are included in this revision.
