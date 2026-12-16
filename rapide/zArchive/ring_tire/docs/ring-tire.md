> Archived 2D prototype. Enable `RAPIDE_BUILD_ARCHIVED_RING_TIRE=ON`
> before building these examples. Source files now live under `rapide/zArchive/ring_tire/`.
> Use [LoopTire](../../../../docs/loop-tire.md) for the current 3D model.

# Experimental radial ring tire

`rapide/contact/ring_tire.hpp` provides `RingTire`, independently of the existing
`Tire` in `compliant_tire.hpp`. Both headers can be included together. The core
model has no Coal dependency and does not change the existing examples. The
separate `rapide/collision/ring_terrain.hpp` adapter uses Coal for static terrain.

The wheel remains a rigid body. A massless ring in its local XZ plane carries
signed inward displacements at material nodes, which rotate with the wheel.
Positive displacement compresses the tire; negative displacement expands it.
Its energy is

```
E = 1/2 integral [radial_stiffness * u² + tension * (du/dtheta)²] dtheta
```

The analogous Rayleigh dissipation uses `radial_damping` and `tension_damping`.
Radial stiffness approximates pressure and sidewalls together; tension spreads
indentation around the circumference. There is no explicit air volume, shell
bending, widthwise deformation, or tire inertia. Coefficients are defined per
radian and discretized with angular quadrature, so refining the ring does not
multiply the stiffness. Defaults are illustrative, not measured tire parameters.

For timestep `dt`, the model minimizes
`E(u) + (u - old)^T C (u - old) / (2 dt)` subject to linearized nonpenetration.
A small positive-definite system and the existing simulator ADMM QP solver
produce the shape and nonnegative contact reactions. Damping therefore cannot create
adhesive contact. Excess deformation or failure to converge throws instead of
silently returning a clipped tire. The rim still needs its own collision handling
if bottoming out is to be simulated.

## Calling the model

```cpp
#include "rapide/contact/ring_tire.hpp"

rapide::RingTire tire;
rapide::RingTireState history; // empty means initially undeformed; one per wheel
rapide::BodyState wheel;
wheel.pose.position.z() = .33;
const double dt = .001;
const auto contacts = tire.plane_contacts(wheel);
const auto response = tire.compute(wheel, history, contacts, dt);
// Apply response.wrench to the wheel (world force and torque about the COM).
// After accepting this timestep:
history = response.state;
```

`compute` is pure with respect to history. When using a simulator force callback,
keep the previous history fixed during every evaluation of one timestep, and
commit the chosen response only once after accepting the step. Reset history
when restarting or teleporting a wheel. The shape update is implicit; coupling
its returned wrench to an explicitly stepped rigid body still needs an adequately
small timestep. This is not a coupled implicit wheel/contact integrator.

`response.state.compression` supplies the full ring shape for rendering;
`response.points` and `normal_forces` correspond to the supplied contacts.
`elastic_energy` and `damping_power` are diagnostics. Friction opposes tangential
surface velocity with a linear slip law capped at `friction * normal_force`.
The slip stiffness is per supplied contact, so tangential compliance can depend
on contact sampling. It does not yet implement the existing tire's separate
longitudinal and lateral slip coefficients.

## Geometry-based terrain contacts

`collision::RingTerrain` accepts static convex Coal geometry and poses through `add`.
Its `compute(tire, wheel, history, dt)` queries the **deformed** ring, builds a
fixed-contact QP, and refreshes the geometry until the displacement change and
remaining penetration are below `shape_tolerance` (50 micrometers by default).
The predicted shape is first retracted just enough to clear terrain before
linearization, avoiding inaccessible exit directions from already-penetrated
corners. The previous timestep's history stays fixed during these outer iterations.
Failure to converge throws; it never silently accepts the last iterate.

The collision profile is a closed polyline with a 1 mm capsule skin. The skin
adds 1 mm to the undeformed profile's outer radius. Each segment is a sphere
swept along its centerline. The adapter queries
Coal's sphere-to-terrain signed distance at the endpoints and searches for an
interior minimum when the endpoint derivatives bracket one. The derivative
is the terrain normal dotted with the segment direction. This detects edges
between nodes without relying on thin-capsule EPA penetration queries. Coal
supplies the signed distances and normals for both face and sharp-edge contact.
No center-to-corner direction or infinite tread-plane rule is used. The adapter
removes duplicate endpoint constraints, persists interior contact witnesses
within each timestep, and maps witness locations to the two adjacent radial
variables using their actual endpoint directions.

A small query padding is removed from the returned gap; it is not additional
physical tire thickness. Proximity queries cover the permitted deformation
range so a temporarily separated contact is not lost during shape iteration.
The algorithm is a sequence of local convex QPs, not a globally convex terrain
solve. Friction remains a post-solve force law. The QP reuses the existing contact
ADMM implementation with separate force-splitting tolerance (0.01 N) and gap/
complementarity tolerance (1e-6). The existing hard-contact solver's default
convergence behavior is unchanged.

```cpp
#include "rapide/collision/ring_terrain.hpp"

rapide::collision::RingTerrain terrain;
terrain.add(std::make_shared<coal::Box>(2, 2, 1), {{0, 0, -.5}});
auto result = terrain.compute(tire, wheel, history, dt);
// Apply result.tire.wrench, advance the rigid-body simulation, then commit:
history = result.tire.state;
```

The lower-level `RingTireContact` API is still available. Its normal points out
of terrain and its gap refers to the undeformed profile. With `segment=true`,
the angle selects a segment and interpolation weight; each endpoint moves along
its own material radius. Otherwise it retains the original interpolated-radial
point convention. `offset` supports a frozen collision-skin offset.

## Runnable examples

Build with Coal enabled, then run:

```bash
uv run --locked cmake --build --preset conan-release --target ring_tire_rollout
mkdir -p build/ring-examples
./build/Release/ring_tire_rollout drop > build/ring-examples/drop.csv
./build/Release/ring_tire_rollout step > build/ring-examples/step.csv
./build/Release/ring_tire_rollout stairs > build/ring-examples/stairs.csv
```

`drop` drops a 12 kg wheel; `step` rolls it off a 10 cm ledge; `stairs` runs the
existing suspended bike down six steps with 8 cm risers and 45 cm treads. All
use a 0.5 ms timestep. The example applies forces explicitly and commits history
once after each successful step. CSV samples at 50 Hz include actual deformed
vertices, forces, compression, geometry-iteration count, and residual penetration.

An optional side-view video renderer uses Pillow and ffmpeg:

```bash
uv run --locked --group viewer python rapide/zArchive/ring_tire/tools/viewer/render_ring_rollout.py build/ring-examples/stairs.csv \
  --scene stairs --output build/ring-examples/stairs.mp4
```

It draws the simulated tire nodes and body poses, not a visual-only deformation.
A PNG preview is saved alongside the video.

## Limits

This remains a small-deformation side-profile approximation with lumped pressure,
not a widthwise tire surface. The current terrain adapter is static and uses
discrete collision detection, not CCD. Fast motion can tunnel; thin obstacles,
complex meshes, other timesteps, and tire parameters need their own validation.
Meshes must be decomposed into convex pieces before using this adapter.
The 64-segment profile can introduce discretization ripple while rolling.
Sharp corners need not produce tangent-continuous shapes. Rim contact and
bottoming out are not modeled; exceeding the deformation limit throws.

Validate load/deflection and indentation width against the desired tire behavior
before using it for quantitative impact predictions.
