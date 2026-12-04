# Rolling actuator-driven jump

2026-12-03. Four-bar bicycle rolls at 2 m/s, then commands rapid opening at t=1 s.
Opening target 0.62 rad, proportional gain 6000 N m/rad, derivative gain
150 N m s/rad. Existing 400 N m torque saturation is retained. Steering and roll
servos hold zero; drive servo maintains forward speed.

All motion is integrated by the CPU maximal solver using the existing tire
spring/damper/friction forces and equal-opposite actuator torques. No vertical
impulse, kinematic pose edits, or external lifting force is introduced. During
push-off the tires supply ground impulse; braking the rising mass lifts the
lighter chassis/wheels. The maximum observed input angle, 0.69054 rad, remains
below the 0.69813 rad upper end stop, so the hop does not rely on striking it.

## Physical verification

The rollout checks every integration step for simultaneous wheel clearance
above 1 mm, zero ground force while airborne, and subsequent contact on both
wheels. The clearance calculation uses the planar upright wheel geometry of
this demonstration. It is not a general tilted-wheel support function.

| Timestep | Time with both wheels >1 mm above ground | Peak minimum wheel clearance |
| --- | ---: | ---: |
| 0.5 ms | 0.178 s | 0.0406739 m |
| 0.25 ms | 0.178 s | 0.0406878 m |

Halving the timestep changes peak clearance by about 14 micrometres. Both runs
land on both wheels. In the 50 Hz telemetry, simultaneous flight occurs from
1.38 through 1.54 s; all corresponding tire forces are zero. Center-of-mass
vertical acceleration over that interval is -9.81 m/s². These checks support a
physical hop within this simplified tire/rigid-body model, not hardware validation.

## Artifacts

- [Video, 0.5x speed](validation/robot-bike-jump/robot-bike-jump.mp4)
- [Peak-flight image](validation/robot-bike-jump/robot-bike-jump.png)
- [Recording](validation/robot-bike-jump/jump.json)
- [Telemetry](validation/robot-bike-jump/jump.csv)
- [Half-timestep telemetry](validation/robot-bike-jump/refined.csv)
- [Verification](validation/robot-bike-jump/verification.txt)
- [Half-timestep verification](validation/robot-bike-jump/refined-verification.txt)

Video: 1600x1000 H.264, 25 fps, 8.04 seconds (201 recorded frames at half speed).
The tracking camera follows horizontal bike translation; world-space grid marks
show rolling progress. Green lines show wheel/ground gaps. The video and peak
frame are generated from the same recording and CSV, whose timestamps are checked.
The tire mesh is a geometric torus visualization; the physics computes compliant
contact forces, rather than deforming that mesh. No synthetic jump trajectory
is used by the renderer. Reproduction is in `docs/robot-bicycle.md`.
