# Rear suspension and a hop onto a 35 cm step

2026-12-08. Adds an optional linkage rear suspension to the four-bar robot
bicycle and a step terrain, for the README video
(`docs/media/robot-bike-step-hop.*`). Reference: the user's screenshot of a
robot bicycle with a silver swingarm, orange rocker, coil-over shock and a
payload box on a two-link arm.

## Design choices

- Kept the existing kinematics: frame points, wheelbase, 20-inch wheels and
  the four-bar torso are unchanged. Only the rear triangle becomes a
  swingarm + link + rocker loop (second closed loop). Total mass unchanged
  (suspension parts taken from the 3 kg frame).
- Shock preload is computed from the static rear load and linkage leverage
  (virtual work over a small swingarm rotation), targeting 2 cm sag. Measured
  settled sag: 0.046 rad x 0.43 m = 2.0 cm.
- The shock was rerouted diagonally across the front triangle (rocker front arm
  to down tube) so it is visible in the side view; the first placement hid
  it behind the tube junction.
- Step contact: per wheel, nearest feature among ground, step top, step face
  and corner-tangent plane, fed to the existing compliant tire. Single contact
  per wheel; simultaneous ground + corner contact is not modeled.

- Frame simplified (2026-12-08): single top tube from head tube to seat-tube
  top, no down tube; torso mount on a post from the top tube braced to the
  head tube; thinner tubes (4 cm). Shock lower eye moved from the down tube
  to the motor housing at (0, -0.165); rocker drawn as twin plates either
  side of the seat tube. Rerun: airborne 0.577 s, peak clearance 0.440 m,
  peak swingarm 0.220 rad; same jump settings.
- Frame revised again (2026-12-08): the previous top tube was swung down to
  become the down tube (head tube to motor housing); the head-to-mount brace
  now continues from the mount down to the seat-tube top as the top tube;
  the mount post and the handlebar were removed. Visual-only change, hop
  result unchanged.
- Carrier (four-bar ground link on the hip-roll joint) drawn silver and
  thinner (3 cm) so it reads as linkage; the top tube now ends at the
  carrier's follower pivot instead of crossing it to the mount.
- Hip-roll and steering motors drawn as drums on their joint axes (roll
  axis X at the torso mount; steering axis raked 20 degrees at the head).
  Convention: a `bar` shorter than its width is a drum in
  `render_bike_hop.py`; the generic viewer still shows a box. Fork crown
  made silver so the steering drum stands out.
- Suspension variant: base-roll joint axis tilted from X to the carrier line
  (-follower_base, about 37 degrees down-back), with the hip-roll drum on it.
  Roll now couples some yaw; the planar hop is unchanged (0.440 m). The rigid
  variant keeps X. Rocker plates spread to y = +/-0.045 (pins +/-0.055) to
  clear the 4 cm seat tube.
- Fork drawn with legs parallel to the 20 degree steering axis, set forward
  by the 6.2 cm fork offset at the crown (the axle is ahead of the steering
  axis); the steering drum sits on the axis above the crown. Visual only.
- Down tube's front end raised 6 cm up the steering axis, into the steering
  drum. Visual only.
- Rocker plates looked like they passed through the seat and top tubes even
  at y = +/-0.045. Cause: the painter's sort uses face centroids, and the
  long side faces of the top tube sorted nearer than the rocker plate in
  front of them. Fixed by splitting tubes into <= 3 cm segments in
  `render_bike_hop.py` (render about 47 s for 131 frames). Plates also
  spread to y = +/-0.055, pins +/-0.065.
- Pivot cylinders (black, across the bike on Y) at the four-bar's four
  pivots (opening motor at the mount, follower ground pivot, both coupler
  pivots; the old knee box is gone) and at the swingarm main pivot and
  link eye. The renderer now draws every square-section bar as a cylinder
  (the swingarm pivot bar was 2.5x long, so it fell between the tube and
  drum rules and drew as a box); the motor housing became 0.10 x 0.09 to
  stay a box.
- Hip-roll drum moved forward along the roll axis (0.045 to 0.13 m from the
  mount) on a silver shaft, clear of the opening pivot. Visual only.
- Push rod's lower pivot moved forward out of the tyre, from (-0.30, -0.165)
  to (-0.24, -0.17); the rocker's link arm shortened to compensate, from
  (-0.27, 0.02) to (-0.23, 0.01). Chosen by eye, not computed. Rerun: airborne
  0.579 s, peak clearance 0.440 m, peak swingarm 0.217 rad (was 0.220), so
  leverage is close to unchanged.
- Front fork made a sprung prismatic joint (`front_suspension`; lowers 0.8 kg
  of the 2 kg fork, k 6000 N/m, c 500 N s/m, preload = front load / cos 20,
  travel 0.1 m, sag 0.025 m, 100 kN/m stops). Without a tuck the extended
  fork drops the front wheel 2.5 cm in the air and it clips the step edge.
- `--tuck`: opening target returns to 0 once both wheels leave the ground.
  With both: airborne 0.478 s, peak clearance 0.477 m, fork travel -0.025
  (top-out in the air) to +0.060 m on landing, opening ends at 0. Half dt:
  0.474 s / 0.4765 m.
- Tuck is now always on for --jump (flag removed) and ramps the opening
  target to 0 over 0.3 s after take-off instead of stepping it. Step hop:
  airborne 0.487 s, peak clearance 0.471 m. Rigid --jump: 0.606 s / 0.282 m
  (was 0.378 s / 0.167 m without the tuck).
- Left turn after landing on the step (only when --step is given): roll
  target ramps to -0.45 rad over 0.8 s starting 0.15 s after touch-down;
  steering target = -(3 lean + 0.6 lean rate) (`robot_balance_steering`).
  Holding steering at zero lets the bike fall; passive steering also falls.
  Steady state at 3.5 m/s: frame lean -0.055 rad, steer +0.15 rad, heading
  ~1 rad by 5 s. Negative roll (torso to the left) turns left. Rigid bike at
  2 m/s with the same roll nears the 0.65 rad steering limit, so the turn is
  limited to the step hop. Duration raised to 5 s; step visual widened to
  12 m; renderer camera now follows y and swings by half the heading, and
  draws clipped grids on the floor and step top.

## Hop tuning

Flat-ground hop height (min wheel clearance) with suspension, 2 m/s:

| opening torque limit | target 0.63 | target 0.69 |
|---:|---:|---:|
| 450 N m | 0.162 m | 0.182 m |
| 700 N m | 0.267 m | 0.300 m |
| 900 N m | 0.344 m | 0.384 m |
| 1200 N m | 0.493 m | 0.546 m |

With suspension the rigid bike's 450 N m hop grows from 6.4 cm to 16 cm: the
push compresses the shock, which returns energy on extension.

Clearing a step with both wheels needs both edge crossings inside the high
part of the arc; at 2 m/s the 1.05 m wheelbase makes that impossible for
35 cm. Searched speed x torque x step position on flat-ground trajectories
(corner distance minus tire radius). Chosen: 3.5 m/s, 1050 N m, target
0.66 rad (below the 0.698 rad stop), step 0.35 m at x = 5.25 m: predicted
edge margin 8.8 cm, peak clearance 0.44 m.

## Verification

- Rollout checks: zero contact force on every airborne step (including the
  step edge), landing on both wheels, rear axle beyond the edge at the end.
  Result: airborne 0.57 s, peak simultaneous clearance 0.442 m.
- Halving the timestep (0.5 -> 0.25 ms): max trajectory differences rear_z
  2.8 mm, front_z 0.4 mm, x 1.8 mm, swing angle 0.004 rad; peak clearance
  0.4387 vs 0.4389 m (before the final shock reroute; rerun after reroute
  gave 0.442 m at 0.5 ms).
- Peak swingarm compression 0.227 rad on push-off (bump stop engages at 0.2);
  landing compression ~0.13 rad.
- Tests: suspension variant closes, total mass unchanged, settles at 1.5-2.5
  cm sag; terrain feature selection.

## Slotted payload box (2026-12-14)

- The coupler bar ran into the payload box's center, and the input link's
  pivot sat 4 cm inside the box, so the input link visibly passed through the
  box, most obviously during the turn. The box now has a slot open at its
  rear and underside (x from the rear face to 0.28 in coupler coordinates,
  y within +/-0.075, z up to 0.032) and the coupler bar ends at the slot's
  front wall. Over the 0-40 degree opening range the input link leaves its
  pivot 40-135 degrees below the torso's long axis, so the slot clears it.
  Measured on the step-hop recording: no other visual enters the box; the
  input pivot drum comes within 2 mm of the slot ceiling.
- Visual only: inertia still uses the solid box, and the hop result is
  unchanged.
- The slotted box is four boxes of one colour. `render_bike_hop.py` joins
  same-coloured boxes on one body into one solid: tiles and trim on the
  surfaces where they meet are dropped. Box faces are now tiled (<= 4 cm) so
  the painter's sort stays right inside the slot, and the edge trim has a
  4 cm depth bias so face tiles beside an edge do not cover it.

## U-turn with countersteer and a hop back off (2026-12-15)

- Replaces the gentle left turn (frame lean ~0.055 rad, radius ~7 m) with a
  U-turn on the step and a second hop back off it.
- Steering tracks a target lean (`robot_balance_steering` gained
  `target_lean`): it steers away first, the countersteer (about -0.19 rad,
  heading dips -0.15 rad), then into the lean. Target lean comes from the
  heading error to pi, predicted 0.5 s ahead at the yaw rate, gain 0.3,
  saturated at 0.3 rad. Result: lean ~0.38 rad, radius ~2.3 m, heading
  past 2.6 rad within ~2.5 s of the turn starting but only within 0.2 rad
  of pi after ~4 s (slow final approach).
- Tuning history:
  - Balance gains (3, 0.6) with a 0.35 target let the lean overshoot to 0.53
    and fall; (5, 1.2) with a 0.3 target holds it.
  - Without the yaw-rate lookahead the heading overshot pi by ~0.8 rad.
  - Torso roll proportional to the target lean swung +/-0.4 rad and drove a
    heading oscillation. Without roll the turn was stable but wide (~4 m).
    Final: the torso hangs in (-0.45) and is released once, over 0.8 s, when
    the predicted error first drops below 1.2 rad.
  - Hopping off at full strength (0.66 rad) pitched the bike nose-down and
    flipped it over the front on landing; 0.3 rad lands cleanly (clearance
    0.28 m, airborne 0.42 s).
- Render uses `--follow 0` (fixed viewing direction): half-follow would look
  head-on at the hop off after a 180° turn, and full follow hides the lean.
- The step visual is now 40 m wide so the turn stays on it (the physics step
  is infinite in y).
- Box tiling made terrain boxes enormous (20 m step at 4 cm tiles); terrain
  boxes now pass `tile=np.inf`.

## Open items

- Front fork is still rigid (rendered telescopic only).
- Push-off engages the swingarm bump stop briefly; a stiffer spring or
  progressive leverage would avoid it.
- The hop pitches nose-down (rear wheel ~26 cm higher than front at the
  edge crossing); a pitch controller could level it.
