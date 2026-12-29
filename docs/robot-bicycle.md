# Robot bicycle with a four-bar torso

The robot bicycle has a rigid frame and fork, 20-inch wheels, steerable front
assembly, rear-wheel drive, and a torso supported by a rearward four-bar linkage.
Forward is +X, left is +Y, and up is +Z.

## Linkage motion

The four-bar has **one planar degree of freedom**. Its input and follower links
reach backward from a braced carrier near the steering head, above a low top tube. The torso is rigidly attached to
the short coupler, whose changing angle gives the torso its human-like rising
motion. A separate base-roll joint supplies left/right weight transfer.

| Parameter | Default |
| --- | ---: |
| Tire outer radius / wheelbase | 0.254 / 1.05 m |
| Steering axis | 20 degrees backward from vertical |
| Main linkage pivot | 0.22 m ahead of wheelbase midpoint, 0.48 m above axles |
| Top tube height above axles, rear → front | 0.26 → 0.30 m |
| Input link | 0.400 m |
| Follower link | Approximately 0.382 m |
| Coupler between moving pivots | 0.120 m |
| Input-link angle, folded → raised | 160 → 120 degrees from forward horizontal |
| Torso long-axis angle, folded → raised | 20 → 75 degrees above forward horizontal |
| Torso center above mount, folded → raised | Approximately 0.198 → 0.520 m |
| Carbon-frame mass | 3 kg |
| Bike and linkage, excluding torso | 15.5 kg |
| Torso mass | 25 kg |
| Total mass | 40.5 kg |

The follower pivot is approximately 0.196 m behind and 0.150 m below the input
pivot. This offset and the unequal link lengths make the torso rotate as it
rises; a parallelogram would preserve its orientation. The selected assembly
branch stays away from toggle positions throughout the commanded travel.

`RobotBikeParameters` exposes wheel radius, wheelbase, input/coupler lengths,
body masses and initial speed. The builder synthesizes the follower pivot and
length from the desired folded/raised poses and checks the assembly branch.
The wheel radius denotes the modeled tire outer radius, not a rim bead-seat size.

The eight moving bodies are the frame, fork, two wheels, roll carrier, input
link, follower, and combined coupler/torso. The latter uses a mass-weighted COM
and full parallel-axis inertia. Eight revolute joints close the mechanism;
the front wheel spins freely. The rear triangle is rigid unless the optional
rear suspension below is enabled.

## Actuation

`RobotBike::actuators` has four entries. Joint positions are deviations from the
folded pose in radians; efforts are in N m.

| Index | Joint | Travel | Motor torque limit |
| ---: | --- | --- | ---: |
| 0 | Steering | -0.65 to +0.65 | 35 |
| 1 | Rear-wheel drive | Continuous | 25 |
| 2 | Base roll | -0.55 to +0.55 | 180 |
| 3 | Four-bar input/opening | 0 to +0.6981 (40 degrees) | 400 |

Only the four-bar input is actuated in the sagittal plane. The other three
hinges are passive: their closure constraints determine torso pitch and height.

`robot_bike_forces(bike, state, efforts)` applies saturated motor torques,
compliant joint end stops, and tire wrenches. End stops are spring/damper forces,
not hard kinematic limits. Each motor applies equal-and-opposite joint torques.

`robot_bike_control(bike, state, targets, speed)` provides position servos for
steering, lateral roll and opening, plus a drive-speed servo. Its three position
targets use that order. Gravity compensation for opening differentiates the
closed linkage's potential energy, accounting for input, follower and torso
motion together. The default ground is horizontal with 9.81 m/s² gravity.

## Run and inspect

After configuring the repository's CMake build:

```sh
uv run --locked cmake --build build/Release --target robot_bike_rollout test_robot_bike
build/Release/test_robot_bike
mkdir -p build/robot-bike-fourbar
build/Release/robot_bike_rollout --record build/robot-bike-fourbar/opening.json > build/robot-bike-fourbar/opening.csv
uv run --locked --group viewer python tools/viewer/view_recording.py --recording build/robot-bike-fourbar/opening.json --html build/robot-bike-fourbar/robot-bike.html --export-only
```

Open the HTML and use the animation controls to play or scrub. The four-second
maneuver starts at 2 m/s, opens smoothly between 0.5 and 2 seconds, then folds
back by 3.5 seconds. Add `--neutral` to hold the folded configuration. Steering
and lateral roll targets remain zero. The closed loop uses the maximal backend
at a 0.5 ms timestep.

CSV output includes opening angle, torso tilt, torso displacement relative to
the mount, and front/rear tire loads. Render the folded and raised poses with:

```sh
uv run --locked --group viewer python tools/viewer/render_robot_bike.py build/robot-bike-fourbar/opening.json --output build/robot-bike-fourbar/folded.png
uv run --locked --group viewer python tools/viewer/render_robot_bike.py build/robot-bike-fourbar/opening.json --frame 100 --output build/robot-bike-fourbar/raised.png
```

## Rolling jump video

Use `--jump` for a rapid actuator-driven extension after one second of rolling.
The opening servo targets 0.63 rad with gains of 12000 N m/rad and
300 N m s/rad. This jump demonstration raises the opening motor limit to
450 N m; ordinary rollouts retain the 400 N m default. Once both wheels leave
the ground the target ramps back to zero over 0.3 s, folding the torso down
and drawing the bike up toward it. The rollout checks that
both wheels become airborne with zero ground force and subsequently land.

```sh
mkdir -p build/robot-bike-jump
build/Release/robot_bike_rollout --jump --record build/robot-bike-jump/jump.json > build/robot-bike-jump/jump.csv
uv run --locked --group viewer python tools/viewer/render_robot_jump.py build/robot-bike-jump/jump.json --telemetry build/robot-bike-jump/jump.csv --output build/robot-bike-jump/robot-bike-jump.mp4
```

The renderer requires `ffmpeg` on PATH. It produces an eight-second MP4 at half
speed, with side and three-quarter views, a ground grid, and actuator/clearance
readouts. It also saves a PNG at peak simultaneous wheel clearance. Geometry
comes from the recorded simulation poses. `--dt .00025` repeats the dynamics
with half the default timestep; recording remains at 50 samples per second.

## Rear suspension and step hop

<p align="center">
  <a href="media/robot-bike-step-hop.mp4">
    <img width="480" alt="The robot bicycle compresses its suspension, hops onto a 35 cm step, countersteers into a U-turn and hops back off" src="media/robot-bike-step-hop-turn.gif">
  </a>
</p>

`RobotBikeParameters::rear_suspension` replaces the rigid rear triangle with a
linkage-driven swingarm, adding a second closed loop to the model. The top tube
rises from the top of the seat tube to the four-bar's lower pivot, and a brace
joins the torso linkage mount to the head tube; a single down tube runs from the head tube to the motor
housing at the bottom bracket. The fork is telescopic: with
`RobotBikeParameters::front_suspension` the lower legs, carrying the front
wheel, slide on a prismatic joint along the steering axis against a preloaded
spring-damper (6 kN/m, 0.5 kN s/m, 10 cm travel with 2.5 cm static sag and
compliant stops at both ends); `--suspension` in the rollout enables both
ends. The base-roll joint turns the carrier about
its own line, sloping down and back from the torso mount at about 37°,
instead of about the horizontal x axis. Frame
geometry, wheelbase, wheel size and the four-bar torso are unchanged, and the
suspension parts take their mass from the frame, so the total stays 40.5 kg.

| Part | Frame coordinates (x, z) | Mass |
| --- | --- | ---: |
| Swingarm pivot / link pin / rear axle | (−0.10, −0.14) / (−0.24, −0.17) / (−0.525, −0.24) m | 0.9 kg |
| Rocker pivot / link pin / shock eye | (−0.13, −0.02) / (−0.23, 0.01) / (−0.03, 0.045) m | 0.2 kg |
| Link | swingarm pin to rocker pin | 0.1 kg |
| Shock mount in the motor housing | (0.00, −0.165) m | – |

The frame, swingarm, link and rocker form a four-bar loop with one degree of
freedom. As the axle rises the link turns the rocker, whose front arm
compresses a coil-over spring-damper (`RobotBike::shock`, 60 kN/m and
1.5 kN s/m) whose lower eye sits in the motor housing at the bottom bracket.
The rocker is a pair of plates either side of the seat tube. Its preload is computed from the
static rear load and the linkage leverage, so the bike settles at
`rear_sag` (2 cm) of wheel travel. Compliant stops limit the swingarm to
−0.06…+0.2 rad. `robot_swing_angle` reports the swingarm angle and the rollout
adds it and the shock length to the CSV.

`RobotBike::terrain` adds a step: flat ground for x below `edge` and a raised
top of `height` beyond it. `robot_tire_contact` gives each wheel the compliant
tire against the nearest feature (ground, step top, step face, or the plane
tangent to the step corner), so a wheel that clips the edge is pushed back
rather than passing through.

The hop onto a 35 cm step approaches at 3.5 m/s, then drives the opening
servo to 0.66 rad with a 1,050 N m motor limit. The push compresses the
suspension and both wheels leave the ground. The servo then folds the torso
back down over 0.3 s, which draws the bike up toward it in the air; the
front wheel lands on the step and the rear wheel clears the corner before
landing.

Once both wheels are down the bike makes a U-turn to the left. The heading
error to 180°, predicted 0.5 s ahead at the current yaw rate, sets a target
lean of up to 0.3 rad. `robot_balance_steering` tracks it: steering to
reach a lean the bike does not yet have first steers right, a countersteer
that tips the bike into the turn, then steers left into the lean to hold
it. The base-roll servo hangs the torso 0.45 rad into the turn and eases it
back upright over 0.8 s once the predicted heading error falls below 1.2
rad. The bike leans about 0.38 rad and turns on a radius of about 2.3 m.
Heading back with its front wheel 0.3 m from the edge, it hops off the step
with a smaller 0.3 rad push and lands on the ground below. The rollout fails
if any airborne wheel touches the step, if either hop does not lift both
wheels and land, or if the bike does not finish below the step heading
back.

```sh
mkdir -p build/robot-bike-step
build/Release/robot_bike_rollout --suspension --jump --jump-torque 1050 --jump-target .66 --speed 3.5 --step 5.25 .35 --duration 7.2 --record build/robot-bike-step/hop.json > build/robot-bike-step/hop.csv
uv run --locked --group viewer python tools/viewer/render_bike_hop.py build/robot-bike-step/hop.json --output build/robot-bike-step/hop.mp4 --gif build/robot-bike-step/hop.gif --start 0.6 --follow 0 --speed 1
```

`render_bike_hop.py` draws the recorded poses with a perspective tracking
camera, round tubes, knobby tires with spokes and disc rotors, a coil-over for
each recorded spring, a soft ground shadow and the step. `--follow` sets the
fraction of a turn the camera swings round by (0.5 by default; 0 keeps one
viewing direction). It requires `ffmpeg`.

