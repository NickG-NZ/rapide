# Cross-section loop tire

`rapide/contact/loop_tire.hpp` adds `LoopTire`, a reduced 3D deformation model
with a matching Coal adapter in `rapide/collision/loop_terrain.hpp`. It remains
separate from the existing analytic `Tire`. The earlier 2D `RingTire` prototype
is [archived](../rapide/zArchive/ring_tire).

## Geometry and state

The reference surface is an elliptical torus, with local Y as the axle. Its
outer radius, inner radius and width default to the same dimensions as the
existing tire: 0.35 m, 0.23 m and 0.14 m.

By default, 32 material stations around the wheel each carry a closed loop of
12 cross-section samples. Adjacent loops are connected into 768 triangles.
Each sample moves along its reference cross-section normal. Tread samples can
move radially; sidewall samples can move laterally. This is actual simulated
geometry, not an extrusion of the planar ring or a rendering deformation.

The inner sample of every loop is fixed to the rigid wheel. This is a simplified
inner seam, not a detailed two-bead rim attachment. `LoopTireState::compression`
stores 384 scalars, including the 32 fixed zeros; the QP has **352 free variables**.
Positive values indent the casing and negative values bulge outward. There are
no independent tire velocities or accelerations. The material indices rotate
with the wheel, and damping uses the previous accepted state.

## Energy model

The shape update minimizes a quadratic elastic energy plus backward-Euler
Rayleigh dissipation, subject to fixed-contact linear nonpenetration constraints.
The terms are:

- Foundation stiffness: lumped resistance from the inflated casing and rim.
- Circumferential coupling: spreads a deformation into neighboring loops.
- Cross-section coupling: spreads a deformation around each lateral loop.
- Section-area penalty: resists the first-order change in each loop's enclosed
  area. An inward tread displacement can therefore push sidewalls outward.

The area term is a cheap local hoop/pressure proxy, **not** a pressure–volume
law for the connected air cavity. It does not imply separate air chambers.
The reference shape represents the inflated equilibrium. There is no bending
term, explicit gas, in-plane shear motion, shell stress solve, or tire inertia.
Defaults illustrate behavior and are not calibrated material properties.

Stiffness and damping are integrated with angular quadrature in both directions.
The material parameters do not multiply with mesh resolution. The stiffness
factorization is sparse; contact uses the existing nonnegative ADMM QP solver.
The maximum nodal displacement is 25 mm by default; exceeding it throws.

## Contact

`LoopTerrain` accepts static convex Coal shapes, planes and halfspaces. Contact
is searched over **whole triangles**, including their interiors, so an obstacle
can be found even when it lies between both circumferential and lateral samples.
Nonconvex terrain must be decomposed into convex pieces.

A small sphere swept over each face gives the surface a 0.5 mm collision skin.
Coal supplies signed distances and normals. A constrained distance search on
the triangle supplies barycentric weights for the three node displacements.
Convex distance gradients provide a lower clearance bound, including search
error; finding penetration can terminate a search early because the shape
must then be retracted or corrected regardless of the exact deepest point.

The initial predictor is retracted just enough to clear
terrain before contact linearization. The adapter refreshes geometry and QPs,
retains active interior witnesses through flat-patch feature changes, and checks
remaining penetration. The damping history remains fixed during these geometry
iterations. Solver failure or an inaccessible contact throws explicitly.

The QP supplies nonnegative normal forces. Tangential forces use the same simple
linear slip/Coulomb cap idea as the ring model, applied after the QP. Slip
stiffness is per supplied contact, so tangential compliance is sampling-dependent.

## Use

```cpp
#include "rapide/collision/loop_terrain.hpp"

rapide::LoopTire tire;
rapide::LoopTireState history; // one per wheel; empty starts undeformed
rapide::collision::LoopTerrain terrain;
terrain.add(std::make_shared<coal::Box>(2, 2, .1), {{0, 0, -.05}});

// wheel is the current BodyState; dt is the accepted simulation timestep.
auto result = terrain.compute(tire, wheel, history, dt);
forces[wheel_id] = result.tire.wrench;
sim.step(dt, forces);
history = result.tire.state; // commit only after accepting the rigid-body step
```

The response includes actual surface-node deformation, world contact points,
normal forces, elastic energy and damping power. `tire.vertices(wheel, state)`
and `tire.triangles()` provide the mesh directly. Do not update history inside a
force callback that could be evaluated multiple times per accepted timestep.

## Examples and export

```bash
uv run --locked cmake --build --preset conan-release --target loop_tire_demo
mkdir -p build/loop-examples
./build/Release/loop_tire_demo edge > build/loop-examples/edge.json
./build/Release/loop_tire_demo ridge > build/loop-examples/ridge.json

# Requires Pillow and ffmpeg.
uv run --locked --group viewer python tools/viewer/render_loop_tire.py build/loop-examples/edge.json \
  --output build/loop-examples/edge.mp4
uv run --locked --group viewer python tools/viewer/render_loop_tire.py build/loop-examples/ridge.json \
  --output build/loop-examples/ridge.mp4
```

These are **controlled indentation/release** experiments: the wheel pose is
prescribed, and the tire deformation, contact forces and bulging are solved.
They are not free-running bike simulations. The renderer shows the actual 3D
surface and the actual bottom cross-section, saves a PNG preview, and exports
an OBJ of the most-indented frame. Orange indicates inward deformation; blue
indicates outward bulging. No deformation is exaggerated.

This model remains a small-deformation approximation with fixed displacement
directions. It has no self-contact, rim collision, wrinkling, or continuous
collision detection. A surface can still need refinement for sharp features and
rolling; timestep and resolution convergence require checking for each use.

## Prepared system and timestep experiments

`LoopTire` caches the free-node map, stiffness/damping matrices and sparse
factorization of `K + C/dt`. The cache is rebuilt automatically when the mesh,
dimensions, material parameters or timestep change. Pose, contact geometry and
history remain live inputs. Copies can share the immutable prepared system;
changing one copy's parameters replaces only its own cache. Use a separate
`LoopTire` instance per worker thread: lazy cache replacement on the same
instance is not synchronized. This adds no physical state variables.

A local ARM64 Release benchmark with the default 352 free variables measured
about 2.3–2.9 ms per wheel update at 1 kHz after caching, versus 3.4–3.8 ms before
caching in the quieter original run. At 100 Hz, settled flat, edge and ridge
contacts measured 2.4–2.6 ms/update. These include terrain queries and all geometry
iterations, exclude rendering, and are scene-dependent rather than worst-case
bounds. Two tires at 100 Hz would therefore consume about 0.5 CPU-seconds per
simulated second for these contacts.

The controlled examples accept a sample rate. A separate free-wheel example
runs a 12 kg wheel for two seconds and writes CSV diagnostics:

```bash
uv run --locked cmake --build --preset conan-release --target loop_tire_demo loop_tire_drop
./build/Release/loop_tire_demo edge 100 > build/loop-examples/edge-100hz.json
./build/Release/loop_tire_demo ridge 100 > build/loop-examples/ridge-100hz.json
./build/Release/loop_tire_drop 1000 > build/loop-examples/drop-1000hz.csv
./build/Release/loop_tire_drop 100 0 > build/loop-examples/drop-100hz-normal.csv
./build/Release/loop_tire_drop 100 .8 implicit > build/loop-examples/drop-100hz.csv
# Compare the original explicit friction update (fails around 1.26 s).
./build/Release/loop_tire_drop 100 .8 explicit > build/loop-examples/drop-100hz-explicit.csv
```

Both controlled examples pass at 100 Hz. The frictionless 100 Hz free drop
settles to about 0.339826 m axle height and 117.72 N reaction. With the original explicit
friction update, the 100 Hz free wheel develops rotational instability and
eventually fails contact retraction; the 1 kHz run completes. The new implicit
friction update completes the 100 Hz drop with the default friction coefficient. This comparison implicates
the explicit friction/body update, but does not establish stability for other
loads, rolling speeds or terrain. The existing default timestep is unchanged.
Even early in the drop, the 100 Hz default-friction peak reaction was about
428 N versus 371 N at 1 kHz, despite similar peak indentation (16.93 vs 16.81 mm).
A coarser step changes impact accuracy as well as cost.


## Implicit free-wheel friction

`rapide/contact/implicit_loop_friction.hpp` provides an opt-in free-body step.
The drop example now selects it by default; `LoopTire::compute` retains its
original explicit friction behavior for compatibility. No persistent physical
state is added.

After the normal deformation solve, freeze its contact points, normals, normal
loads and deformation velocities. Predict body velocity from gravity, external
loads and the normal tire wrench, including gyroscopic bias. Solve all loaded
contacts' tangential impulses together:

```text
minimize  0.5 pᵀ [J M⁻¹ Jᵀ + I/(dt*c)] p + slip_freeᵀ p
subject to ||p_i||₂ <= dt * mu * N_i
```

Here `c` is `slip_stiffness`; slip includes the solved tire deformation velocity
and the terrain surface velocity. This is capped viscous friction evaluated at
the end-of-step body velocity. It preserves our existing regularized friction
law, rather than introducing ideal static sticking. The quadratic objective
with circular disk constraints is solved by ADMM with a dense factorization and
a checked projected optimality residual. Unloaded contacts are omitted.

```cpp
#include "rapide/contact/implicit_loop_friction.hpp"

auto normal = terrain.compute(tire, wheel, history, dt);
auto implicit = rapide::implicit_loop_friction(
    tire, sim.model().bodies[wheel_id], wheel,
    normal.tire, normal.contacts, dt, external_wrench, sim.gravity);
forces[wheel_id].force = external_wrench.force + implicit.wrench.force;
forces[wheel_id].torque = external_wrench.torque + implicit.wrench.torque;
sim.step(dt, forces);
history = normal.tire.state;
```

The returned wrench **replaces** `normal.tire.wrench`; do not add both. Pass the
same external loads and gravity to the predictor and actual body step. The
predictor matches the maximal backend's free-body velocity update.

This first implementation supports an independent free wheel against prescribed
terrain. A jointed bike needs the joint-constrained mass response and shared
contact solve; independently applying this helper to its wheels would not be
fully implicit. Normal body/deformation coupling and contact geometry also
remain staggered, so this does not guarantee 100 Hz stability for arbitrary
impacts or obstacles. Coarse-step impact accuracy still needs checking.

`loop_tire_drop [hz=100] [friction=0.8] [implicit|explicit] [speed=0]` also accepts
an initial forward velocity to test slip and rotation. CSV output reports the
pre-step pose/velocity and tire reaction, and times both deformation and friction.

Local Release results with default friction (`mu=0.8`): the implicit 100 Hz
vertical drop completes two seconds and settles to 0.339826 m height and
117.72 N reaction, with angular speed about 1.3e-9 rad/s at the last sample.
An initial 0.1 m/s forward-slip case also completes two seconds without the
explicit update's instability; it is still moving at the end. Mean tire plus
friction time was 2.31 ms/update for the vertical drop and 2.40 ms with initial
slip (about 0.46–0.48 CPU-seconds per simulated second for two independent
wheels). These are short-run checks, not a general rolling stability guarantee.

## Full-suspension bicycle descending stairs

[Watch the rendered demo](media/suspension-stairs.mp4) ·
[Preview](media/suspension-stairs.png)

`suspension_stairs` builds a separate bicycle with a closed four-bar rear
linkage, a spring/damper shock, a telescopic spring/damper front fork, two
`LoopTire` wheels, and fixed steering. All bodies move in 3D; there is no planar
constraint or pose reset. The rear axle has a bounded speed-regulating drive/
brake torque. Total dynamic mass is 32.5 kg; the 22 kg frame represents the
chassis and carried load. These illustrative parameters are not calibrated to
a commercial bicycle.

A PD stabilizer applies a world-lateral force at a point 0.4 m above the frame
COM. It reacts to lean, roll rate, lateral position and lateral velocity. The
force is capped at 120 N; it acts through the rigid-body dynamics and produces
its roll moment through its lever arm. It is an external balancing assist,
not a simulated rider or steering controller. The initial lean is 0.015 rad.

The demo uses the existing explicit tire-force path at **2000 Hz (0.5 ms)**,
with the maximal solver enforcing the whole linkage. It does not apply the
independent-wheel implicit helper to a jointed bicycle. Offline runtime is
preferred over taking a coarser step or approximating the joint mass response.

```bash
uv run --locked cmake --build --preset conan-release --target suspension_stairs
mkdir -p build/suspension-stairs
./build/Release/suspension_stairs 2000 6 \
  > build/suspension-stairs/recording.json
uv run --locked --group viewer python tools/viewer/render_suspension_stairs.py \
  build/suspension-stairs/recording.json \
  --output build/suspension-stairs/stair-descent.mp4
```

The renderer requires Pillow and ffmpeg. It displays the recorded rigid-body
poses, actual deforming tire meshes and controller force, with no procedural
wheel motion or exaggerated deformation. The default 0.5× playback makes six
seconds of simulation into a 12-second video; `--speed 1` uses real-time playback.

The checked six-step run (450 mm treads, 80 mm descents) finishes with both
wheels on the lower landing. Recorded maximum lean is 0.86°, lateral-controller
force 11.8 N, tire indentation 19.13 mm, contact residual penetration 0.0233 mm,
and joint-position error below 1e-9 m. Front travel spans 25.1 mm and rear shock
length spans 41.2 mm. The initial correction accounts for the maximum lean and
controller force. Frame/rim collisions, mechanical travel stops and a rider are
not modeled; the successful run stays within the tire's deformation limit.
