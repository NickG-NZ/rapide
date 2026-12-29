# Examples

Examples are standalone executables under `build/Release/`. Rigid-body
rollouts write CSV or summary diagnostics to stdout and, with `--record`,
a JSON recording for the [Meshcat viewer](#meshcat-playback). The
[cloth examples](#cloth-and-thin-shells) use a separate mesh renderer.
See [development.md](development.md#building) for build instructions.

## Four-bar linkage (closed loop)

`examples/models/four_bar.hpp` constructs a parallelogram with three moving bodies
and four hinges attached to a static chassis. Its 20 constraint rows have rank 17,
leaving one degree of freedom. The builder accepts an optional mounting pose.

```bash
./build/Release/four_bar_rollout > four_bar.csv
```

The ten-second rollout mounts the mechanism in the vertical XZ plane with the
chassis fixed at z = 0.8 m. A linear spring-damper connects the chassis at local
x = 1.5 m to the coupler center (500 N/m, 50 N s/m). Its rest length is the
initial attachment separation at angle 0.9 rad. Under gravity, it compresses
and the linkage sags and settles. Meshcat draws a yellow coil and telescoping damper. The hinges enforce planar motion; velocities
are not manually clamped. This is a linkage test without tires or ground contact.

CSV output includes angle, angular velocity, coupler position, chassis height,
spring length and compression, constraint errors, and rank. With
`L = sqrt(1.25 - cos(angle))`, equilibrium satisfies
`500 * (L_rest - L) * 0.5 * sin(angle) / L = 3 * 9.81 * cos(angle)`.
Tests check that balance, fixed-chassis and planar invariants, loop closure, and
the separate torque-driven mechanism's analytic motion and timestep convergence.

## Planar wheel and deforming tire

`wheel_rollout` drops a 12 kg wheel from a hub height of 0.47 m, initially moving
at 0.65 m/s without spin. The maximal solver evolves translation and rotation;
symmetric initial conditions and forces preserve the XZ plane without velocity
clamps. This is an upright flat-ground test, not a general planar joint or a
terrain collision implementation.

`rapide/contact/compliant_tire.hpp` supplies `Tire`: an elliptic torus with outer radius
0.35 m, inner radius 0.23 m, and width 0.14 m, centered at the COM with a local-Y
axle. It supports arbitrary wheel orientation and a world-space plane
`ground_normal.dot(point) = ground_height` (unit normal required).

The lowest torus support point determines compression. Its projection onto the
plane estimates the contact-patch center. The spring-damper (4000 N/m, 100 N s/m)
uses the normal velocity at this point. Tangential slip is resolved into wheel
forward and lateral directions on the ground plane. Independent
`longitudinal_slip_stiffness` and `lateral_slip_stiffness` coefficients (both
150 N s/m by default) give `Fx = -Cx * vx_slip`, `Fy = -Cy * vy_slip` before a
shared friction-circle limit of `0.8 * normal_force`. These use slip velocities,
not slip ratio or slip angle. At an exactly vertical axle, heading is undefined;
the projected local X axis provides a deterministic fallback. There is no rolling
resistance yet: pure rolling without slip generates no tangential force. All forces act at that estimated center, with torque `arm.cross(force)`.
Slip uses the same loaded arm, so upright rolling satisfies `vx = hub_height *
omega_y`. Contact force vanishes in the air and cannot pull the tire downward.
The example uses a 1 ms timestep; stiffness and mass constrain explicit integration.

```bash
./build/Release/wheel_rollout --camber 0.35 --record /tmp/wheel.json > /tmp/wheel.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/wheel.json --html /tmp/wheel.html --open
```

Omit `--camber` for the upright drop-and-roll test. Camber is an initial angle in
radians, not a constraint: a free tilted wheel can tip and move sideways. CSV
includes the estimated patch center, compression, slip speed, signed longitudinal
and lateral slip velocities, and their corresponding contact forces.

The rigid rim and spoke markers rotate with the body. Tire vertices use the same
elliptic torus dimensions as physics, are transformed into world coordinates,
and flatten toward the ground along its normal. A quintic smootherstep joins
flat and undeformed regions with zero slope and curvature mismatch. Its clearance
band shrinks with compression; airborne geometry is unchanged. An orange marker
shows the estimated force application point while touching the ground.

This is a single-point compliant contact approximation, not a pressure-centroid
integration or rubber material model. It has no camber thrust, sidewall bulging,
or rim bottom-out forces. Deep compression can collapse parts of the visual mesh;
it is intended for modest tire deflections. The legacy ABA tire is unchanged.

The six-second recording contains 301 samples at 50 Hz. Meshcat playback stores
one tire mesh per sample and switches visibility, supporting pause and scrubbing
in standalone HTML. Tire geometry is sampled rather than interpolated; storage
grows with recording length. Dynamic vertex updates are a future viewer optimization.

## Two-wheel bike

`bike_rollout` uses a 30 kg rigid frame, two 3 kg wheels, a 2 kg rear rocker,
and a 1.3 m wheelbase. The rear wheel spins on one end of the rocker; a single
Y-axis pivot attaches the rocker to the chassis. Its opposite arm compresses
a linear spring-damper against a chassis bracket (5000 N/m, 150 N s/m).
Preload supports the initial rear load, with a 0.55 m installed spring length.
The front wheel remains on a rigid fork and steering is fixed straight ahead.
The rocker is blue, chassis orange, and spring yellow in Meshcat.
It starts at 2 m/s forward with zero lateral and vertical velocity, lifted 0.15 m
above its loaded equilibrium position. Wheel spin is matched to the loaded
rolling radius. Gravity drops it onto the ground and the suspension absorbs the landing.
Tires use 10000 N/m normal stiffness, 200 N s/m normal damping, and 300 N s/m
longitudinal and lateral slip stiffness. All six body motions remain active.

```bash
./build/Release/bike_rollout --record /tmp/bike.json > /tmp/bike.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/bike.json --html /tmp/bike.html --open
```

There is no rider, steering response, balance controller, or suspension travel stop. The
three-second drop demo stays upright by symmetry, without lateral constraints.
A safety cutoff still stops playback if lean exceeds 0.7 rad.
Frame-ground collision is not modeled. CSV logs lateral tire slips/forces,
chassis motion, lean, joint position error, suspension angle, spring length,
and spring compression. A vertical-disturbance test verifies suspension travel
and damping back to equilibrium. The initial velocities can be
changed through `build_bike(forward_speed, lateral_speed, drop_height)`.


## Cloth and thin shells

The [shell simulator](deformable-shells.md#usage) runs on the CPU. After
a Release build, try a short hanging-sheet comparison. Spacing is in
metres. The second argument is the number of timesteps and the third is
the block-descent sweep budget per step.

```bash
./build/Release/cloth_hang 0.05 4 100
```

Compare the number of unconverged steps and the maximum force residual
in newtons. A low sweep budget can make the cloth appear softer. Small
differences can also lead to different folds, so trajectory separation
alone is a poor convergence test.

| Command in `build/Release/` | What it measures |
|---|---|
| `cloth_convergence 60 0.05` | Residual versus sweep count and CG tolerance from the same Newton state |
| `cloth_stability 100 0.05 0.1 inertial:0:1 previous:0.999:1` | Energy increases, residual and trajectory error over 0.1 s. Each block-descent case sets the initial guess, Chebyshev coefficient and substeps. |
| `cloth_patches 0.05 1 1 0.999 1e-5 100` | Patch sweeps and time with radius one, one overlap ring, a $10^{-5}$ N target and a 100-sweep cap |
| `cloth_multigrid 0.05 mg 2 1 1 1 2 1` | Two timed steps after one second of warmup, reusing the hierarchy |

For [`cloth_multigrid`](../examples/cloth_multigrid.cpp), choose `direct`,
`jacobi`, `mg` or `mg-patch` after the spacing. The remaining arguments are
patch radius, overlap, aggregate radius, smoothing steps, timed steps and
reuse (1 or 0). Only `mg-patch` uses the patch dimensions. For repeated
comparisons, set `CLOTH_STATE_CACHE` to a writable directory to save the
warmup positions and velocities. The filename depends only on spacing,
so use a new directory if the scene or solver changes. See
[Newton and Newton-CG](deformable-solvers.md) for the algorithms.

### Recording and rendering cloth

[`cloth_record`](../examples/cloth_record.cpp) writes triangle indices,
pins, vertex positions and diagnostics at 60 Hz over four seconds. It
accepts `hang`, `shake`, `drop` or `twist`. The following commands record
the same moving pins twice, then render both runs side by side. The
[renderer](../tools/viewer/render_cloth.py) needs FFmpeg with libx264
on the path and writes an MP4 plus a midpoint PNG.

```bash
mkdir -p build/recordings
./build/Release/cloth_record hang newton 1 build/recordings/free.json
./build/Release/cloth_record hang contact 1 build/recordings/contact.json
uv run --locked --group viewer python tools/viewer/render_cloth.py \
  build/recordings/free.json build/recordings/contact.json \
  --output build/recordings/hang.mp4
```

`newton` uses direct Newton without contact. `contact` enables the 3 mm
frictionless barrier. Both require a positive sweep argument but ignore
its value. `block` uses it as a sweep cap and accepts an optional
Chebyshev coefficient after the output path. The recorder allows
unconverged steps. Inspect `iterations` and `residual` in each frame
before using a recording as a numerical reference.

### Oxford hammock

The [three-second Oxford drop](media/oxford-hammock-drop.mp4) in the README
releases an upright 36 cm square above a 60 cm hammock held at four corners.
The 120 Hz solve uses 7.5 mm edges on the falling sheet and 15 mm edges
on the hammock. Both pieces share the following [woven material](deformable-shells.md#woven-materials).

| Input | Oxford replay value |
|---|---|
| Areal density | 1.76818 kg/m² |
| Warp and weft stiffness | 2904.55425 N/m each |
| Poisson ratio and independent shear modulus | 0.3 and 2904.55425 N/m |
| Bending stiffness | $4.77659 \times 10^{-5}$ N·m |
| Membrane damping time | 0 s |
| Still air density and drag coefficient | 1.2 kg/m³ and 4.8 |
| Added normal mass ratio and linear damping rate | 1 and 3 s⁻¹ |

The replay setup
combines GAUGE material inputs, air coefficients fitted to flings and an
assumed cloth sliding friction coefficient of 0.3. It uses an experimental
solver copy with a 3 mm barrier and a sparse Cholesky factorization from
Apple Accelerate. The standard `cloth_record drop contact` scene uses isotropic
cloth, coarser meshes, no air forces and frictionless contact.
The satin comparison also uses experimental per-sheet materials. These
drops illustrate sensitivity to the model and mesh. There is no matching
physical drop recording for an accuracy score.

### Measured cloth motion

[`benchmarks/gauge`](../benchmarks/gauge/) replays measured rod motion to test the
free cloth against motion capture. Build the optional `gauge_cloth` target
explicitly. The example below uses the Oxford air fit from trial 1 and
reports **trial 2** separately. The first command after the build uses
`curl` to cache just the selected motion files and task metadata.

```bash
uv run --locked cmake --build --preset conan-release --target gauge_cloth
uv run --locked --group viewer python benchmarks/gauge/fetch.py build/gauge \
  --task flinging --fabric oxford --trials 2
uv run --locked --group viewer python benchmarks/gauge/run.py build/gauge build/oxford \
  --task flinging --fabric oxford --trials 2 --measured-shear \
  --drag 4.8 --added-mass-ratio 1 --normal-damping-rate 3
uv run --locked --group viewer python benchmarks/gauge/report.py build/oxford --first-trial 2
```

`run.py` needs a fresh output directory for each configuration. It writes
one NumPy archive per trial and `trials.csv`. The report pools the squared
3D errors across free markers and frames and takes the square root, in
millimetres. `--first-trial 2` writes `summary-from-2.csv`. The measured
cloth markers are used to identify tracks and score predictions. Only
rod trajectories drive the simulation. Direct Newton first solves a
static equilibrium, then advances with prescribed edge motion and no
self-contact. By default four substeps per 30 Hz frame give 120 Hz,
and eight cells across 400 mm give a 50 mm mesh.

- `flinging` drives one edge and scores 63 markers from 0 through 6 s.
- `bending` drives two edges and scores 14 markers up to the first frame
  with a rod-center gap below 100 mm, excluding that frame. Change the task
  in both fetch and run commands.
- Without the optional flags, the replay uses isotropic stiffness and no
  air or membrane damping. `--measured-shear` supplies independent shear
  with equal warp and weft stiffnesses. `--membrane-damping-time` is in
  seconds. Use separate runs for fabrics with different air coefficients.

After building `gauge_cloth`, run the measurement and replay tests with
`uv run --locked --group viewer python -m unittest discover -s benchmarks/gauge`.

## Fine manipulation

The [manipulation example](../examples/manipulation.cpp) uses the CPU
articulated-body solver with hard contact and Coulomb friction. Run the two
scenes from the repository root after [configuring the build](development.md#building).

```bash
uv run --locked cmake --build --preset conan-release --target manipulation
./build/Release/manipulation pan > build/pan.csv
./build/Release/manipulation plug > build/plug.csv
```

Both commands write a CSV at 100 Hz. Each row gives the time in seconds, then
each body's origin in world coordinates (metres) and orientation as an
xyzw quaternion. Each run exits with an error if the object misses
its target or fails to return.

### Franka pan lift

The [FR3 replay](site/pan.mp4) uses joint drives to lower the gripper,
close the fingers, lift a 320 g pan and set it back on the work surface.
The pan is a free body. Two independently sprung contact points on each
finger resist the torque from the pan's offset center of mass. The arm
and hand receive gravity compensation. The pan carries its full weight.

### Ethernet insertion

In the [insertion replay](site/plug.mp4), a compliant drive pushes a
rigid plug toward a socket with 0.15 mm clearance on each side. The
drive starts the insertion 0.6 mm off center. The sloped entrance
corrects the alignment, and the back wall stops the plug 12 mm inside
the socket. The drive then withdraws it.

This example models the mechanical fit with contact points on the plug
and planes on the socket. The rendered jaws illustrate the drive.
The cable and latch are visual details.

## Peg insertion on CUDA

The [Python driver](../examples/contact_insertion.py) uses Newton to find
contacts between a round peg and a hole with 0.1 mm diametral clearance.
The [C++ solver](../examples/contact_insertion.cpp) advances the peg in each
world and returns the poses for the next collision query.

On an NVIDIA host, [configure CUDA](development.md#optional-cuda-backend)
and run one insertion case from the repository root.

```bash
uv run --locked cmake --build --preset conan-release --target contact_insertion
uv run --no-project --python 3.12 \
  --with 'newton[sim] @ git+https://github.com/newton-physics/newton.git@31c3d9bbfee3068c5315f74d7f3b11084db5fd22' \
  --with warp-lang==1.20.0 --with 'numpy<3' \
  python examples/contact_insertion.py ./build/Release/contact_insertion build/insertion peg insert
```

The final `RESULT` line reports how many worlds finished within 0.5 mm of
the target depth. The driver saves poses and solver diagnostics in a compressed
NumPy file under `build/insertion/`. Replace `peg insert` with `peg hold` to
measure drift under a sustained lateral load.

## Meshcat playback

The optional Python viewer displays the C++ solver's recorded body poses. Meshcat
provides the browser UI and timeline; Python is not used to simulate the linkage.

```bash
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --executable ./build/Release/four_bar_rollout --open
```

Open **Animations** in Meshcat to play, pause, or scrub. Drag to orbit and scroll
to zoom. Gray is the fixed chassis, blue the crank, orange the coupler, and green
the follower. Red and white spheres mark the two independently recorded sides of
each hinge, so misalignment is visible rather than corrected by the renderer.
The animation starts paused and covers ten seconds at 50 recorded frames/second.

To keep a recording and create a standalone HTML viewer:

```bash
./build/Release/four_bar_rollout --record /tmp/four_bar.json > /tmp/four_bar.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/four_bar.json --html /tmp/four_bar.html --export-only
```

The HTML embeds its viewer, geometry, and animation; open it without a running
simulation or viewer server. Live playback serves locally while the Python command
runs; Ctrl-C stops it. `--executable` uses a temporary recording automatically.

`rapide/visualization/recording.hpp` defines the small version-1 export format:
body names/COM offsets, box visuals, joint and spring attachment points, tire
dimensions, and uniformly sampled
COM poses with xyzw quaternions. The viewer subtracts COM offsets for authored-local
geometry. It does not infer body poses from joint angles. Rendering interpolates
between recorded samples; this is playback, not live control of the simulator.

Run the viewer integration checks after building the example:

```bash
RAPIDE_FOUR_BAR_EXECUTABLE=./build/Release/four_bar_rollout \
RAPIDE_WHEEL_EXECUTABLE=./build/Release/wheel_rollout \
  uv run --locked --group viewer python -m unittest discover -s tools/viewer -p 'test_*.py'
```

## Compound T: drop and horizontal push

`t_drop_rollout` uses two box colliders on one 5 kg rigid body. The default scene
drops it at an angle; `--push` starts it flat on frictionless hard ground and
applies a 5 N world-X force through its COM from 0.20 to 0.70 seconds. No torque
or horizontal velocity is prescribed. It accelerates at 1 m/s², then coasts at
0.5 m/s after the force is removed. Both scenes record two seconds at 100 fps
using a 1 ms simulation timestep.

```bash
./build/Release/t_drop_rollout --record build/recordings/t_push.json --push
```

This applies an external force directly; it is not a colliding pusher or a
frictional Push-T benchmark. The same recording can be loaded in the Meshcat viewer.

Use `--push-offset` instead of `--push` to apply the same world-X force to
a body-attached point at the stem end, authored coordinates (0, -0.3, 0).
The initial COM lever arm is 0.38 m and the initial yaw torque is 1.9 N m.
The application point rotates with the T, so the torque changes during the push.

Add `--friction 0.1` to either T push to enable Coulomb friction on its ground
contacts. Add `--convex` to explicitly select the convex cone approximation.
Omitting `--friction` retains the original frictionless recordings. For example:

```bash
./build/Release/t_drop_rollout --record build/recordings/t_friction.json --push-offset --friction 0.1
```

The offset T with `mu=0.1` converges in Coulomb mode with the default 20,000-iteration
limit. The convex approximation is slower on this redundant patch: use
`--convex --contact-iterations 100000` for this example. The default convex budget
can exhaust near t=1.004 s; failure is reported rather than silently accepted.
The two modes produce different trajectories because they use different contact laws.
