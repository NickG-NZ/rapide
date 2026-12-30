# Simulator design

How the shared model, simulator, and backends fit together. For runnable demos see
[examples.md](examples.md); for building see [development.md](development.md); for
cloth and thin shells see [deformable shells](deformable-shells.md) and
[their solvers](deformable-solvers.md).

## Shared simulator and model

Author a `rapide::Model` with `rapide::ModelBuilder`, then choose a backend in
`rapide::Simulator`. Both backends return the same COM body-state representation,
keep body/joint IDs stable, and accept the same world forces and COM torques.
`SimulationBackend` in `rapide/backend.hpp` defines setup, state access, state
assignment, and advancement. A custom implementation can be supplied to the
simulator as a `std::unique_ptr<SimulationBackend>`.

`Backend::Maximal` supports joint graphs with loops. `Backend::ABA` rejects loops
(including multiple attachments back to static ground), supports fixed/revolute/
prismatic joints, and automatically creates floating roots for unanchored trees.
Ball joints require maximal. ABA compiles its own `TreeData` and
`JointState`; these are internal numerical representations, not another authored
model. ABA setup and `set_state` require consistent joint positions/velocities;
maximal can assemble nearby states by constraint projection.

Backend setup is in `rapide/aba/backend.hpp` and `rapide/maximal/backend.hpp`.
The common interface and examples use `rapide/simulator.hpp`.
Bodies are independent of joints. Add all bodies, then connect any pair with a
joint; a loop needs no tree-cutting or special loop joint.

```cpp
#include "rapide/simulator.hpp"

using namespace rapide;
ModelBuilder builder;  // Body 0 is static world.
auto link = builder.add_body("pendulum", 1.0, Mat3::Identity(), {{0.5, 0, 0}});
builder.add_joint(JointType::Revolute, 0, link, {}, {{-0.5, 0, 0}});
Simulator sim(builder.build(), Backend::Maximal); // Or Backend::ABA for this tree.
sim.gravity = {0, -9.81, 0};
sim.step(0.001);
```

`add_body` accepts the authored body-origin pose and an optional local COM offset.
Runtime poses locate the **COM in world coordinates**; orientation maps body axes
to world axes. The six velocity components are `[omega_body; v_com_world]`.
Inertia is constant in body axes, about the COM. External forces and COM torques
are world-expressed. Joint frames and force attachment points use the authored
body coordinates, and revolute/prismatic axes are frame-local +Z.

`Simulator::step(dt, forces)` holds those forces constant over the step. Alternatively,
`set_force_callback` evaluates forces from the current model and state. Helpers in
`rapide/model/forces.hpp` apply point springs, joint efforts, and scalar joint springs. Revolute
spring coordinates are wrapped to [-pi, pi]. `set_joint_effort(id, effort)` and
`add_joint_spring(id, stiffness, damping, rest)` add persistent scalar actuation
and springs to `step(dt)`. The explicit `step(dt, forces)` overload uses exactly
the supplied body forces. In the shared model, `nv` is the size of the packed
body-velocity vector; ABA's smaller generalized-coordinate dimensions are internal.

### Maximal solver sequencing

See the [maximal solver README](../rapide/maximal/README.md) for loop diagrams,
coordinate conventions, and the mathematical derivation.

By default, each maximal step predicts unconstrained velocity, solves constraint
impulses, integrates poses, then projects position and velocity. An optional
Baumgarte mode corrects drift in the initial velocity solve instead, as described
below. The solve uses mass-scaled
constraint rows and complete orthogonal decomposition, accommodating redundant rows
without silently softening joints. Initial configurations are assembled through the
same projection. `set_state` and `step` leave the simulator unchanged on failure.

For maximal, `report()` exposes numerical rank, row count, projection iterations, and maximum
position, orientation, and velocity residuals. `constraint_impulses` come from the
pre-integration velocity solve; `projection_impulses` are separate post-integration
joint corrections. With hard contacts, these may also transmit newly detected impacts;
normal and tangential contact impulses, geometry, and friction residuals are in
`contact` and `contact_projection`. Redundant constraints can have nonunique
reactions. Residual tolerances are per component; angular residuals are in radians.

ABA eliminates joint constraints in coordinates and does not report projection
impulses or row diagnostics.

The maximal orientation residual uses a principal rotation logarithm. Position
projection is a local assembly method: supply a reasonable initial configuration.

### Optional Baumgarte stabilization

Select velocity-level drift correction for maximal timesteps with:

```cpp
SolverOptions options;
options.stabilization = ConstraintStabilization::Baumgarte;
options.baumgarte_joint_factor = 0.01;
options.baumgarte_contact_factor = 0.01;
Simulator sim(model, options);
```

`ConstraintStabilization::Projection` is the default. Both factors must be finite
and lie in `[0, 1]`; zero disables the corresponding positional recovery, while
one requests full linearized recovery within a step. ABA enforces its tree joints in
coordinates. It always uses the contact factor for velocity-level recovery,
independent of the maximal stabilization setting.

For a joint residual `phi`, the velocity solve targets
`J * v_next = -baumgarte_joint_factor * phi / dt`. This applies to both linear and
angular joint rows. For a signed contact gap `g` (negative in penetration), the
normal velocity bias is:

```text
bias = (max(g - position_tolerance, 0)
        + baumgarte_contact_factor * min(g + position_tolerance, 0)) / dt
```

Normal complementarity uses `J_normal * v_next + bias`. Penetration recovery is
relaxed, but positive gaps keep their full closing-velocity allowance. Friction
uses the Coulomb or convex-cone velocity solver and adds no tangential position
bias. Contacts first encountered after integration are handled on the next step,
so choose collision margins and the timestep together.

A Baumgarte timestep performs one coupled velocity solve and integrates once.
It skips position projection, backtracking, post-integration impact solving, and
final velocity reprojection. Construction, `set_state`, and contact-callback
installation still use exact assembly; no timestep is available for a recovery
bias during those operations. Nonfinite states and failed solves still throw
without committing state or advancing time.

`position_error`, `orientation_error`, `velocity_error`, `penetration_error`, and
`contact_velocity_error` describe the final state and can exceed projection
tolerances. `stabilization_error` measures the biased joint equality and normal
inequality residuals at the pre-integration solve; it must meet
`velocity_tolerance`. `rank` describes that solve. `projection_iterations` is
zero, and projection/impact impulse reports are empty. `constraint_impulses` and
`contact` contain the single velocity solve's impulses.

The hard-row bias follows Kamino's `_constraint_recovery_parameters`,
`_build_free_velocity_bias_joint_kinematics`, and `_build_free_velocity_bias_contacts`
in [dual.py at Newton commit 4430544](https://github.com/newton-physics/newton/blob/4430544f8a334879c1e601f16d57ffceda64bc8b/newton/_src/solvers/kamino/_src/dynamics/dual.py).
Its [configuration](https://github.com/newton-physics/newton/blob/4430544f8a334879c1e601f16d57ffceda64bc8b/newton/_src/solvers/kamino/config.py)
also defaults the joint and contact fractions to `0.01`. Rapide uses its position
tolerance for the contact dead zone.

### Joints

`rapide/model/joint.hpp` owns `JointType`, the physical `Joint` definition
(body pair and attachment frames), and ABA's `JointCoordinates<S>` variant.
The authored model stores shared `Joint` objects. Its `JointConstraints` helper
in `maximal/constraints.hpp` supplies linear/angular row counts for assembly.
ABA retains typed Free/Fixed/Revolute/Prismatic coordinate operations and exposes
classification through `joint_type()`. Maximal supports Ball, Fixed, Revolute,
and Prismatic constraints; free bodies need no joint.

### Coal collision adapter

Link `rapide_collision` and include `rapide/collision/coal.hpp` to use the selected
collision backend. `rapide::collision::World` owns geometry and a dynamic AABB tree.
Attach a Coal primitive or convex geometry to a body with `add(body, geometry, pose)`.
Static ground can be a `coal::Halfspace` attached to body 0. Queries update shape
transforms from the supplied shared body state; they do not integrate or solve dynamics.

By default, same-body, fixed-cluster, neighboring-cluster, and static-static pairs
are filtered. `include`/`exclude` change the body-pair policy; same-body and
static-static pairs remain excluded. A `World` is mutable and cannot be shared by
concurrent queries; separate worlds can be used for independent simulations.

Contacts contain body/collider IDs, authored-local witness points, a world midpoint,
an A-to-B world normal, and a signed gap (negative penetration). Coal 3.0.4 is the
tested API. `add_compliant_forces` adds equal-and-opposite penalty forces at the
contact midpoint with regularized sliding friction. Stiffness/damping are per
contact.

### Hard contact and friction

`Simulator::set_contact_callback` installs a geometry query for either CPU backend.
Use `world.hard_contacts(state, margin, mu)` to obtain Coal contacts within the
requested margin with friction coefficient `mu`. The coefficient defaults to zero
(frictionless); set each returned `HardContact::friction` separately when contacts
need different coefficients. Both backends query current and integrated states.
Maximal also queries position-correction trial states. The callback must leave
simulation state unchanged.

In maximal coordinates, joint multipliers are free and contact normal impulses
are nonnegative. Scaled ADMM solves the coupled dynamics and complementarity
without adding a penalty spring or physical compliance. With friction, each contact also has two tangential
impulses bounded by a circular Coulomb cone. The default
`SolverOptions::friction_model = FrictionModel::Coulomb` supports sticking and
sliding using a de Saxce correction. `FrictionModel::ConvexCone` explicitly selects
a convex relaxation that can introduce artificial normal separation during sliding.
The direct joint solve remains in use when there are no contacts or finite effort bounds. Position projection corrects penetration and joint error
together using normal contact rows, without tangential position constraints.
Installing a callback and assigning state also assemble contact constraints.

`ContactReport::impulses` contains normal impulses; `tangent_impulses` contains
world-space tangential impulses on body B, and `friction_error` measures the
selected friction law's residual.

Near contacts use a gap/time-step velocity allowance. Choose a query margin that
covers the expected closing distance in one step, including rotation. A point
outside the margin can cross the surface before the next query. Neither CPU
backend performs continuous collision detection. Do not apply penalty forces
and hard constraints to the same contact; tire spring-damper forces are a separate,
intentionally compliant model.

Hard-contact queries build analytic manifolds for boxes and cylinders against
infinite halfspaces or two-sided planes. Boxes supply vertices within the margin
(normally four for a resting face); cylinders supply the two side-contact endpoints
or an eight-point rim for a nearly flat end cap. Every point retains its own signed
gap and normal constraint. An exact lowest rim point is also included for a tilted
cap when it differs from the samples. Transforms, authored COM offsets, and either
collider ordering are supported.

Other pairs (including box-box and convex meshes), and shapes with swept-sphere
inflation, use Coal's contact output. `World::contacts` returns the raw Coal
contacts for the penalty-force path, preserving its per-contact stiffness.

See the [hard-contact derivation](../rapide/maximal/README.md#8-hard-contact)
and [Coulomb friction formulation](../rapide/maximal/README.md#circular-coulomb-friction-and-the-convex-alternative)
for equations, diagnostics, defaults, and usage examples.

### CPU articulated contact and drives

Select `Backend::ABA` for a tree of fixed, revolute and prismatic joints.
The same contact callback, `set_joint_drive`, force and state APIs work on
both CPU backends. The walking examples accept a final `--aba` argument.

```sh
./build/Release/anymal_walk 5 0.001 1 80 --aba
./build/Release/h1_walk 5 0.001 0.5 0 2 limited --aba
```

Installing a contact query or assigning a compatible state validates the
geometry, reports initial penetration and clears solver history. ABA resolves
contacts on the next step. It never projects the initial pose. Supply a
nonpenetrating initial state when immediate separation matters.

ABA factors the articulated inertia once per drive active set and applies
those factors to contact loads. It builds a dense contact mobility matrix
`J M_eff^-1 Jᵀ`. The matrix grows with the contacts. There is no GPU row
limit. The velocity bias includes the gap allowance and contact recovery
above. ABA also estimates how far each material witness curves inward by
advancing the current joint speeds for one step and subtracting the linear
prediction. It ignores outward curvature because the contact point can
change as a surface rolls. This estimate cannot prevent every post-step
penetration. Inspect `penetration_error` and `contact_velocity_error` at the
integrated pose separately from the pre-integration `stabilization_error`.

For Coulomb friction, ABA tries a sticking prediction on multi-point
supports and uses projected Gauss–Seidel (PGS) with the same three-component
contact update as CUDA. Frictionless contacts use scalar updates. When those
sweeps stall, a coupled contact-space ADMM solve uses the remaining
`max_contact_iterations` budget. The convex cone friction model uses the
coupled path directly. ABA checks the contact law again using velocities
from forward kinematics. The report separates `contact.solver.pgs_sweeps`
and `contact.solver.coupled_iterations` across drive solves. A successful
sticking prediction can require zero sweeps.

Implicit servos add `armature + dt * (damping + dt * stiffness)` to each
driven joint's inertia pivot. Saturated servos keep the armature term and
apply bounded effort. ABA revisits the bounds after the contact solve.
If the bounds fail to settle within `drive_limit_passes` additional solves,
or the contact solve fails, the step throws without advancing time or state.
`contact_warm_start` and `contact_newton` apply to both CPU backends.

### CPU maximal contact dispatch

By default, `MaximalContactSolver::Automatic` factors the scaled bilateral
block in double precision. For an eligible system, it constructs the Schur
complement, iterates over the contact rows, and recovers the joint and drive
impulses. Before accepting, it checks the original coupled equations. Dependent
joint rows or failed recovery select the dense solve. The CPU path has no CUDA
block-size limit.

The velocity solve screens the last committed contact impulses in the current
frames and can predict a sticking support. For difficult Coulomb solves it
tries a local Newton correction at iteration 25 for up to 32 contact rows, then
every 100 iterations from 200. The grazing schedule delays those later
attempts until 600. A correction must pass an ordinary ADMM iteration and all
physical checks. The convex cone model skips this correction. A rejected
iteration pass can retry from zero with residual balancing.
`max_contact_iterations` applies to each pass.

For effort-limited drives, the solver holds saturated servo impulses at their
bounds, recomputes the coupled motion and releases any bound that no longer
applies. Armature impulses remain free. After `drive_limit_passes` extra
solves, unsettled bounds go to coupled ADMM at `drive_limit_penalty` (0.03
by default). Assigning state or replacing the contact callback resets history.

To reproduce the cold coupled reference, set the solver before construction.

```cpp
rapide::SolverOptions options;
options.contact_solver = rapide::MaximalContactSolver::DenseADMM;
rapide::Simulator simulator(model, options);
```

For comparisons in automatic mode, `contact_warm_start = false` disables
reuse of contact and drive history. `contact_newton = false` disables the
Newton correction. The low-level `maximal::solve_contact_admm` function
always uses the dense reference algorithm. Neither choice changes the
stabilization setting.

Inspect `simulator.report().contact.solver` for elimination, warm-start and
sticking prediction flags, Newton attempts and corrections, cold restarts,
drive solves and dense fallback. `contact.iterations` counts ADMM work across
the passes of that solve, including rejected trials. Post-step projection
has its own `contact_projection` report.

## GPU backend

`rapide/gpu/` steps many independent worlds of one model in parallel. The
[batched GPU API](development.md#batched-gpu-api) covers usage. Each world's
joint and contact solve runs on the device. The GPU reports failure
before the host commits the candidate states and diagnostics.

### Joint solve

Each step predicts velocities and assembles joint errors and Jacobians on the
GPU. Joint rows share body rotation matrices for transforming moment arms
to world coordinates and constraint axes back to body coordinates. The
orientation error and inverse left Jacobian share the half-angle from the
relative quaternion. A series expansion handles small rotations.

The solver forms `W = J M^-1 J^T`. Diagonal scaling gives `A = S W S`, where
`S[i] = 1/sqrt(W[i,i])` for positive diagonal entries. The right-hand side is
`b = -J v_predicted - baumgarte_factor * phi / dt`.

For up to 32 rows, `Auto` uses FP64 Direct and retries rejected worlds
with Eigen by default. Eigen uses cuSOLVER's batched Jacobi symmetric
eigendecomposition in double precision. It retains eigenvalues above
`rank_threshold * largest_eigenvalue` when computing `p = S A^+ S b`. This
handles redundant rows without adding compliance.

From 33 through 128 rows, `Auto` selects `SparseDirect`. Two scalar
rows can couple only if they share a moving body. At setup, the host
uses this graph to choose a minimum-degree elimination order and plan
the extra entries created during factorization. It then schedules waves
of up to four independent pivots. Each pivot touches its own row and the
remaining rows in its factor column. Pivots that touch any common row
stay in order, including when two limbs both update a torso diagonal.
All worlds reuse the schedule.

Each step recomputes the numerical coefficients from the current poses.
One warp per world takes the pivot reciprocals together, then distributes
the matrix and right-hand side updates across all lanes. In reverse
order, four groups of eight lanes perform back substitution for the
independent columns. SparseDirect uses FP64 throughout. Its factor and
right-hand side use shared memory when they fit and device scratch space
for denser graphs. The solver sets impulses for skipped pivots to zero
and checks every physical row. The plan interleaves the terms of 32
successive rows so adjacent lanes read adjacent indices while preserving
each row's summation order. It omits fill entries from the residual.
A rejected FP64 sparse solve rolls back the batch.

For triangular solves the planner stores one eight-byte record per lane
per wave, shared by every world. Each record gives the pivot, column
bounds and the first two neighboring rows assigned to that lane. This
covers the first 16 off-diagonal entries per column. Wider columns
continue through the packed pair list. The general kernel reads eight waves
together in FP32 and seven in FP64. SM89 uses four and three respectively.
The warp executes the numerical updates in order and synchronizes after
every wave, including in the last partial group.

The smaller PCG and direct kernels use one lane per row of `A`. PCG applies
conjugate gradients to the diagonally scaled system. Direct uses symmetric
elimination in model order and sets the impulse of each skipped pivot to
zero. This can distribute impulses differently among redundant rows. For 20
rows, the model's moving body connections determine whether elimination can
skip blocks outside a block tridiagonal pattern of four 5×5 blocks.

For four revolute joints with the full block tridiagonal pattern, Direct and
MixedDirect store just the 135 distinct coefficients of each of `W` and `A`.
These modes and SparseDirect use one CUDA thread per row to apply each
body's inverse inertia to its angular Jacobian vector. Each thread computes
the diagonal scale from these products and shares the products with the
block assembling the matrix. The sparse plan records the contributing
endpoints for each entry, including a sign for the translation term.
Fill entries start at zero.

For sparse joint-only solves, one block assembles two independent worlds.
Adjacent threads read the same Jacobian component in neighboring worlds
and share the model's inverse masses. Each world has its own angular
products, directions, scales and physical matrix. An unpaired last world
uses the same kernel with its unused lanes masked. The coupled contact
path assembles one world per block and applies its scales during assembly.

Each row stores the two angular triples with adjacent worlds contiguous
for each component. For hinge-only models the translation axes follow
from row order and their dot products are known at setup. In the sparse
joint-only path each hinge moment uses just two rotation rows because
the cross product with a basis axis has one zero component. For other sparse
models the endpoints have opposite linear directions, so one additional
triple suffices. The solver computes dot products with the current directions
to handle prismatic joints whose frames rotate. The sparse impulse update
visits only incident rows or hinges for each moving body. The four-hinge
kernel retains the physical coefficients in the warp for checking the
solution. An eigen retry recovers the linear axes from row order and
rebuilds the dense matrix in the same allocation.

MixedDirect uses FP32 factors and a pivot cutoff of
`max(rank_threshold, 1e-4)`. After the first back substitution it computes
`r = b - W p` in FP64, reuses the factors to solve `A x = S r` in FP32 and
accumulates `p += S x` in FP64. Every solver must satisfy the original
unscaled equation `max(abs(W p - b)) <= velocity_tolerance`, including
discarded rows.

Above 32 rows MixedDirect follows the same sparse schedule as SparseDirect.
The FP32 factor and right-hand side fit in shared memory even for a full
128-row triangle. After scaling the matrix, the warp reuses the shared
scale vector to accumulate impulses in FP64. The first right-hand side
passes through elimination with the matrix. To solve for the correction,
the warp traverses the saved columns in forward order, updating disjoint
neighbor rows within each wave, then performs back substitution again.
Rejected worlds repeat the solve with SparseDirect using the original
FP64 inputs. There is no dense eigendecomposition for these systems.

The mixed solver groups the first waves into five-row panels when each
branch has exactly one five-row neighbor. The planner checks the packed
locations of both triangles and the block connecting them. Up to four
independent panels run together. Within each eight-lane group, five lanes
hold one row each of these blocks in registers. They exchange pivot values
and right-hand sides directly, then write the factors and the updated
neighbor block to shared memory. Branches synchronize after five pivots.
The first incompatible group ends this optimization. The remaining waves
use the ordinary sparse schedule with four waves of index lookahead.
Substitution traverses the same panels in forward or reverse order.
The original FP64 matrix remains available for residual checks and retries.

For large joint-only batches on SM89 and SM120, sparse MixedDirect can
split the worlds into groups and schedule them round-robin on concurrent
streams. Each stream reuses a separate slice of the Jacobian, matrix,
right-hand side, scale and impulse buffers. State and forces keep their
full-batch strides. Each group writes its own range of candidate states
and reports, even when the final group has fewer worlds. Contact steps
still use the full workspace.

With retries enabled, each rejected warp appends its group-local world index
to a device queue with one atomic increment. MixedDirect queues the
appropriate FP64 kernel on the same stream. The warps read the rejection
count on the GPU and solve only the listed systems, using the original
matrices, scales and right-hand sides. An empty queue skips all FP64
solves. Each sparse stream resets its own queue length between groups
while retaining any terminal failures. For small systems the first
queue borrows cuSOLVER’s idle status array. Direct
and PCG write their rejections to a separate preallocated queue that
survives the eigendecomposition.

The primary stream waits for the other streams' completion events.
The host reads all outstanding rejection counts and integration statuses
together. Only a retry through Eigen requires another host synchronization.
For that retry the host passes the rejection count to cuSOLVER. The GPU
rebuilds just those dense matrices at the start of the existing buffer.
Both reconstruction kernels read eigenvectors, eigenvalues and status by
packed slot, then use the corresponding original world for the Jacobian,
right-hand side, scales, impulses and report. The host never needs the
list of world indices.

Impulse application runs on the same stream as the solve and returns before
changing any predicted velocity if the stream has outstanding rejections.
Each successful group integrates its worlds once using the accepted
impulses. The host commits all groups together. Failed validation after
the last permitted solver or nonfinite integration leaves the committed
state, time and diagnostics unchanged. Integration failure never triggers
a solve.

Corrected velocities `v_predicted + M^-1 J^T p` drive semi-implicit integration
and angular-velocity transport. Baumgarte stabilization corrects position drift
at the velocity level instead of projecting positions. Start batches from
assembled poses and compatible velocities, or use the CPU maximal backend to
assemble them before upload. Attachment offsets, COM conventions, rotating prismatic axes, and the
principal-log orientation chart match the CPU implementation.

The eigendecomposition uses cuSOLVER's
[`cusolverDnDsyevjBatched`](https://docs.nvidia.com/cuda/archive/12.8.1/cusolver/index.html).
Row and matrix assembly and body updates are parallel kernels. Impulse
reconstruction and residual checks run either one thread or one warp per world;
the warp variant spreads rows and spectral coefficients over 32 lanes and
combines them with warp shuffles and votes, without cross-warp synchronization.

### Contact solve

`step_with_contacts` assembles the joint and contact rows of the scaled
Delassus matrix. A frictionless world uses one normal row per contact.
If any point has friction, all points use one normal and two tangents.
The same joint stabilization and [normal bias](#optional-baumgarte-stabilization)
apply whether the solver eliminates the joints or retains the full system.

Write the joint block as `A`, the coupling as `B`, the contact block as
`C` and the right-hand sides as `b` and `c`. Sparse elimination factors
`A` once and solves for `y = A⁻¹ b` and `X = A⁻¹ B`. The contact solver
then works with `C − Bᵀ X` and `c − Bᵀ y`. For contact impulse `p`,
the joint impulse is `y − X p` in the scaled system. The solver checks the
original physical equations, including the friction law, after recovery.
No compliance is added to the joints.

The reduced path shares prediction, joint row assembly, sparse matrix
assembly and impulse application with the joint-only solver. For contact
steps, sparse assembly scales each joint coefficient before writing the
packed matrix. Joint-only steps retain the physical coefficients for
residual checks. For hinges, the sparse plan records which moving bodies
each pair of rows shares and the sign of the linear term. The changing
angular Jacobians and inertia products are still evaluated each step.

A contact can couple directly only to joint rows that
share one of its moving bodies. The first and last such rows bound the
entries of each column of `B`. Contact assembly, the Schur product and the
physical residual check use those bounds. The forward solve can skip
joint groups unreachable from a column through the triangular factor,
including fill. The reverse solve retains all joint rows because the
response `X` can still reach the entire mechanism.

When all contacts in a small reduced system are against static surfaces,
only one endpoint per contact contributes to `C`. The warp computes the
angular response of each row once and reuses it for every pair on the
same moving body. A contact between moving bodies selects the general
calculation for that world.

Several contact points can share the same hinge. When each column of
`B` touches just one of at most two hinges, the solver can write
`B = E W`. The columns of `E` select five joint rows per hinge, and
`W` contains the corresponding contact coefficients. The solver computes
`Q = A⁻¹ E` once, uses only the incident rows of `Q W` to form the
Schur complement, and recovers joint impulses as `y − Q (W p)`. This
preserves every contact point and its individual friction cone.

One warp per world factors the joint block. For a run of
five consecutive pivots with the same external neighbors, a lane can
solve the triangular block in registers. The sparse plan checks the row
order and dependencies across all branches before enabling this grouping.
For the full set of contact columns, one lane follows each column's
precomputed path through these groups. The compact hinge basis and the
reverse sweep use one lane per column on each independent branch.
Where the last groups form a dense triangle or two overlapping triangles
in pivot order, a lane can finish forward substitution across several
groups in registers. The planner verifies the packed entries before
selecting this specialization.
A grouped solve can share one warp between two branches when each needs
at most 16 lanes, including the free response. Other layouts use the
original single-pivot waves. Both paths keep the same accumulation
order for each row and right-hand side.

Above 32 contact rows, the general elimination path reuses the same
joint factor across tiles of at most 32 columns. Only the first tile solves
for the free joint response. Each tile contributes to every row of the
reduced matrix. All points participate together in one contact solve.
A deficient pivot or excess shared-memory requirement selects full-system
ADMM. So do more than 96 active contact rows on a mechanism with over 32
degrees of freedom. Before a
world switches to the full system, the solver fills missing entries with
zeros so an old contact cannot affect a new one.
The full solve leaves joint multipliers free. Both paths project contact
impulses onto friction cones and apply the Coulomb correction unless
`ContactFrictionModel::ConvexCone` is selected. Problems of up to 32 rows
use warp LDLᵀ for the shifted system. Larger systems use cooperative
Cholesky. For the larger reduced systems a packed lower triangle in shared
memory leaves the joint responses intact for recovery. The full system
can use the global factor buffer. The caller supplies contact geometry
in device buffers.

The contact matrix has at most one independent direction per degree of
freedom, six for a free body, however many points touch. Without joints or
after their elimination, systems above 32 rows are first factored as
`H = B Bᵀ` by pivoted Cholesky. If the rank is at most 32 and half the row
count, each shifted solve goes through a system of that rank. The same
factor gives inexpensive semismooth Newton steps on the Coulomb equations
at any number of points. Acceptance always checks the full matrix.

With `ContactSolverOptions::warm_start` enabled (the default), the solver
can reuse committed impulses when the row layout matches. It recomputes
the dual from the current system and checks a projection before reusing
the guess. Systems above 32 rows that keep joint rows start cold.
After joint elimination to at most 32 rows, frictional
contacts that carried load on the last step also provide a sticking
hypothesis. The solver estimates their impulses using the current reduced
matrix. A negative normal impulse suggests lift-off, so the predictor
can remove that point and recompute the load distribution. If the
predicted tangential force exceeds the friction limit, the predictor
can keep the normal reaction and let other points carry the tangential
load. The solver checks the guess against every current contact and
starts ADMM on the full contact set. A point can lift off or regain
load even if the number and order of contact slots stay fixed. If the
previous solve carried load, a stalled warp can also briefly lower the
penalty to redistribute that load among redundant points. All convergence
tests use the original physical tolerances.

In a grazing impact, tangential speed can dominate the closing speed
at every point. If a reduced Coulomb solve stalls in this regime, the
warp alternates the penalty to allow load transfer and then restore
agreement between the linear solve and the projected impulses. It can
extrapolate the change over complete cycles and project the new guess
back onto the cones. With warm starts, the same strategy is available
when two successive contact solves take at least 200 iterations each.
If the impulses drift by nearly the same amount each cycle, the warp
can predict the first sticking point to reach its friction limit and
resume ordinary penalty balancing there.
An extrapolation supplies an initial guess for further ADMM iterations.
Only the full convergence checks can accept the timestep.

## Deformable shells

[`ShellSimulator`](deformable-shells.md#usage) advances triangle meshes on
the CPU, independently of the rigid-body `Model`, `State` and `Simulator`.
It minimizes an implicit Euler potential with kinematic pins, isotropic
or woven membranes and elastic dihedral hinges. Dynamic steps can add
strain damping, two-sided drag, linear normal damping and added normal
inertia. A static solve finds equilibrium under gravity and prescribed
positions.

[Direct Newton and Newton-CG](deformable-solvers.md) support frictionless
self-contact through an IPC barrier and continuous collision detection.
Newton-CG uses block Jacobi by default and can use multigrid. For sheets
without self-contact, [block descent](deformable-shells.md#5-block-descent)
updates one vertex or patch at a time. See the
[cloth examples](examples.md#cloth-and-thin-shells) for simulator comparisons,
recordings and measured marker replay.

## Architecture

There is one authored `Model`, one body `State` interface, and one `Simulator`.
Backend-specific validation, setup, and numerical storage implement
`SimulationBackend`. Force assembly, joint effort/spring helpers, tire contact,
and visualization consume shared model and state data.

ABA retains scalar-templated spatial algebra internally. Its tree frames can differ
from authored body frames: setup rotates/translates inertia and converts initial
states, and each step converts results back to COM body state. External wrenches
are shifted from COM torque to world-origin torque before the spatial ABA call.
The public simulator uses doubles.

### Module map

```
rapide/
├── math/                 Vec3/Mat3 aliases, rotations, poses, SE3, spatial algebra
├── model/                Shared Model/ModelBuilder, body state, joints, forces
├── backend.hpp           SimulationBackend, Backend selection, options/reports
├── simulator.hpp         Shared simulator and force/effort callbacks
├── aba/                  Tree dynamics, contact impulses, drives and kinematics
├── maximal/              Coupled joint and hard-contact solver (ADMM, constraints)
├── integration/          Linear, quaternion and joint configuration updates
├── contact/
│   ├── hard_contact.hpp           Contact geometry, coefficients and reports
│   ├── compliant_tire.hpp         World-space tire contact for either backend
│   ├── loop_tire.hpp              Deformable cross-section loop tire
│   ├── implicit_loop_friction.hpp Implicit friction for the loop tire
│   └── tire.hpp                   Spatial-wrench tire model (motorcycle example)
├── collision/
│   ├── coal.hpp           Coal-backed collision World and contact queries
│   ├── plane_manifold.hpp Analytic box/cylinder manifolds against planes
│   ├── loop_terrain.hpp   Loop-tire contact against Coal terrain
│   └── newton/            Optional: Newton's narrow phase compiled to native
│                          CUDA; shape-pair, hull and mesh contact queries
├── gpu/                  CUDA batch simulator, joint and contact kernels
├── deformable/           CPU shells, materials, air, self-contact, assembly,
│                         vertex and patch updates, multigrid, simulator
└── visualization/        Shared body-state recording export
```

Runnable programs are in `examples/` (described in [examples.md](examples.md)),
with shared models in `examples/models/`. The Newton contact benchmark and
Steel reference scripts live in `examples/newton_contacts/`. Catch2 tests
are in `test/`.

The benchmark suites cover [cross-engine accuracy](development.md#rollout-accuracy)
in `benchmarks/accuracy/`, [measured cloth motion](examples.md#measured-cloth-motion)
in `benchmarks/gauge/` and [GPU throughput](development.md#comparing-passing-presets-on-one-gpu)
in `benchmarks/throughput/`.

Use `tools/viewer/` for playback and rendering, `tools/assets/` to regenerate
robot fixtures and policies, `tools/gpu/` for contact sizing and CUDA validation,
and `tools/docs/` to regenerate the figures in the solver guides.

### Internal ABA tree convention

- Body index 0 is the **world** (fixed, infinite mass).
- `joints[i]` connects `bodies[i+1]` to `parent[i]`.
- `X_tree[i]` is the fixed SE3 from parent-body frame to the joint's predecessor
  frame (set at model-build time, constant).
- Joint state occupies a contiguous slice of `q` and `v`; `TreeData` stores per-joint
  offsets `q_idx[i]`, `v_idx[i]`.

### Floating base (FreeJoint)

`q` slice: 7 scalars `[qx, qy, qz, qw, px, py, pz]` (unit quaternion + position).  
`v` slice: 6 scalars `[ωx, ωy, ωz, vx, vy, vz]` (body-frame spatial velocity).

Configuration updates live under `rapide/integration`. Joint types describe
kinematics but do not implement integration. ABA maps packed state through the
shared joint update and semi-implicit Euler scheme. Maximal uses the same linear
updates and quaternion rotation composition, retaining velocity impulses and
pose/velocity constraint projection in its solver.

Orientation integration uses a body-axis exponential delta quaternion (exact for
angular velocity held constant over a step). Position integration remains Euler;
this does not make the entire dynamics step exact:
```
q_new = normalize(q ⊗ rotation_increment(ω_body * dt))
p_new = p + R * v_body * dt
```

### Motorcycle example topology

The default model in `examples/models/motorcycle.hpp` is an unanchored chassis
with two wheel hinges. ABA supplies the chassis's floating root internally:

```
chassis             [floating, 6 DOF]
├── rear_wheel      [revolute, axis +Y]  ← drive torque
└── front_wheel     [revolute, axis +Y]
```

`attach_tire_forces` applies compliant flat-ground tire forces to both wheels.
`build_motorcycle_suspended` adds a prismatic slider between the chassis and each
wheel; `attach_suspension` adds the corresponding spring-damper forces.
Gravity is handled by the simulator.

## Collision backend

[Coal](https://github.com/coal-library/coal) supplies CPU broad-phase acceleration
and primitive/convex geometry queries through `rapide_collision`. On the GPU,
[Newton](https://github.com/newton-physics/newton) primitive, convex and mesh
queries read the batch poses and write contacts straight into the contact solve.
`RAPIDE_WITH_NEWTON_CONTACTS` builds the full adapter. `RAPIDE_WITH_PYTHON`
also builds the shape queries used by the Python binding.
[BatchContacts](../rapide/collision/newton/batch.hpp) converts shape offsets
from authored body origins to the COM frames exported by the simulator. Pairs
are listed explicitly; there is no GPU broad phase yet. Rapide owns
shapes, self-collision filtering, contact conventions, and contact response.
Rigid geometry can use hard contacts with Coulomb friction or compliant penalty
forces. Specialized tire models compute their own compliant contact response.

A collision experiment compared Coal and
Bullet using Panda and A1 collision models, analytic contact checks, and scenes
with up to 704 shapes.
