# Robot bicycle with an articulated torso

The robot bicycle combines a rigid frame and fork, 20-inch wheels, steerable
front assembly, rear-wheel drive, and an actuated torso above the saddle.
Forward is +X, left is +Y, and up is +Z.

## Geometry and mass

| Parameter | Default |
| --- | ---: |
| Tire outer radius | 0.254 m |
| Wheelbase | 1.05 m |
| Steering axis | 20 degrees backward from vertical |
| Lower / upper arm length | 0.40 / 0.40 m |
| Neutral lower link | 45 degrees forward from vertical |
| Neutral upper link | 45 degrees backward from vertical |
| Neutral elbow bend | 90 degrees |
| Frame / fork mass | 12 / 2 kg |
| Each wheel | 1.5 kg |
| Roll carrier / lower link / upper link | 1 / 3 / 2 kg |
| Torso mass | 45 kg |
| Total mass | 68 kg |

The wheel radius is the modeled tire outer radius, rather than a rim bead-seat
measurement. `RobotBikeParameters` exposes wheel radius, wheelbase, link lengths,
body masses, and initial forward speed. Equal arm lengths place the torso center
directly above the mount in the neutral pose, approximately 0.566 m above it.

The torso is bolted to the upper link. Their combined body uses the mass-weighted
center of mass and parallel-axis inertia of both components. This gives seven
moving bodies and six revolute joints, with no suspension joints. The front
wheel rotates freely.

## Actuation

`RobotBike::actuators` uses the following order. Angular positions are deviations
from the neutral authored pose, in radians; efforts are in N m.

| Index | Joint | Travel | Motor torque limit |
| ---: | --- | --- | ---: |
| 0 | Steering | -0.65 to +0.65 | 35 |
| 1 | Rear-wheel drive | Continuous | 25 |
| 2 | Base roll | -0.55 to +0.55 | 180 |
| 3 | Base pitch | -0.60 to +0.60 | 220 |
| 4 | Elbow pitch | -0.65 to +0.85 | 180 |

`robot_bike_forces(bike, state, efforts)` applies saturated motor torques,
compliant joint end stops, and the two compliant-tire wrenches. End stops are
spring/damper forces beyond the travel endpoints; they are not hard kinematic
limits. Joint torques act equally and oppositely on their two connected bodies.

`robot_bike_control(bike, state, targets, speed)` is a reference servo. The four
position targets are steering, roll, pitch, and elbow; speed is in m/s. The arm
servos include gravitational compensation. The default ground is a horizontal
plane under standard 9.81 m/s² gravity. Moving the torso changes wheel loads and
produces reaction torques through the articulated dynamics.

## Run and inspect

After configuring the repository's CMake build:

```sh
uv run --locked cmake --build build/Release --target robot_bike_rollout test_robot_bike
build/Release/test_robot_bike
mkdir -p build/robot-bike
build/Release/robot_bike_rollout --record build/robot-bike/weight-transfer.json > build/robot-bike/weight-transfer.csv
uv run --locked --group viewer python tools/viewer/view_recording.py --recording build/robot-bike/weight-transfer.json --html build/robot-bike/robot-bike.html --export-only
```

Open the generated HTML and use the animation controls to play or scrub the
four-second maneuver. Add `--neutral` to the rollout command to hold the arm's
neutral targets instead. CSV output includes arm angles, torso displacement
relative to its mount, and front/rear vertical tire forces.

The demonstration starts at 2 m/s. Between 0.5 and 3.5 seconds it smoothly
commands base pitch up to +0.22 rad and elbow pitch down to -0.10 rad, then
returns to neutral. Steering and roll targets remain zero. Integration uses the
articulated-body backend at a 0.5 ms timestep.

Generate the neutral geometry preview from the same recording:

```sh
uv run --locked --group viewer python tools/viewer/render_robot_bike.py build/robot-bike/weight-transfer.json --output build/robot-bike/preview.png
```
