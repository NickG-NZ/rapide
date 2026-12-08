# CPU backend limitations and validation status

Moved from `docs/design.md` on 2026-12-08: implementation limits, performance
caveats and validation status of the CPU backends, kept out of the public
design reference.

## Not implemented

- Joint limits, restitution and autodiff through the public simulator (ABA
  keeps scalar-templated spatial algebra internally, but the facade uses
  doubles).
- Continuous collision detection for rigid bodies: contact is discrete. Near
  contacts get a gap/timestep velocity allowance, but fast objects can tunnel
  through thin geometry. (The deformable shell simulator has its own CCD.)
- Ball joints in ABA (maximal only); hard-contact callbacks in ABA.
- Separate static/dynamic friction coefficients, material mixing rules, and
  rolling or torsional friction rows. Tangential impulses at separated contact
  points can nevertheless resist spin.
- Persistent manifold matching and warm starts. Box-box and convex-mesh pairs,
  and swept-sphere-inflated shapes, use Coal's ordinary contact output.
- The compliant Coal contact (`add_compliant_forces`) has regularized sliding
  friction only: no static sticking or persistent multi-point manifold.
- Revolute springs wrap to [-pi, pi]; multi-turn springs need an unwrapped
  coordinate maintained by the caller.
- Kamino's recovery times, speed caps and compliant rows are not part of the
  Baumgarte mode.

## Accuracy caveats

- Position projection is a local assembly method; singular linkage positions
  and inconsistent constraints can fail assembly. The orientation residual
  uses a principal rotation log with a chart boundary at pi.
- Explicit force integration and projection are first order; projection is not
  energy-preserving.
- Baumgarte recovery velocities can inject energy, especially with large
  factors or deep penetration, and do not guarantee exact closure or
  nonpenetration after each step. Contacts first encountered after
  integration are handled on the next step.
- The convex-cone friction model can introduce artificial normal separation
  during sliding.
- The cylinder end-cap manifold's finite polygon approximates the support
  disk, so tipping very near its circular boundary is approximate.
- Compliant contacts permit penetration and need a timestep suited to their
  stiffness and mass. Do not apply penalty forces and hard constraints to the
  same contact.
- Redundant constraints can have nonunique reactions even when motion is
  unique.

## Performance characteristics

The maximal backend uses dense constraint matrices and allocates workspace
during solves. Its cost depends on body and constraint counts, contact manifold
size, and the iterations needed for contact convergence and pose projection.
Jacobians and numerical rank can change with configuration; contact counts can
change each step. It is intended for small mechanisms and does not guarantee a
bounded step time or allocation-free execution. The Baumgarte mode removes
repeated projection solves, but its velocity solve still uses dense CPU
matrices and factorization.

## Collision validation status

The manifold tests include a T-shaped rigid body assembled from two or four
adjacent rectangular prisms, using summed mass and COM inertia. They check
eccentric static loading, duplicate seam contacts, an angled drop, and all
prism vertices against the ground. The resting patches have 8 or 16 normal
rows with rank three. A separate test collides three dynamic boxes without any
environment collider and checks momentum, energy, and separation. Box-box
contacts still use Coal's ordinary output.

Position correction preserves each body's linear and total angular momentum,
including compensation for orbital momentum when translating the COM.
Rotational integration still introduces some error in the angled T drop; see
[the angular-momentum investigation](yaw-drift.md). Frictionless contacts do
not damp yaw; frictional contacts can resist it through tangential impulses.
These regression tests do not establish full Push-T validation with a moving
pusher.
