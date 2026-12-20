# Deformable simulation plan

Started 2026-12-06. Updated 2026-12-20. The dated experiments below
describe the builds used at the time. See the [shell API](../docs/deformable-shells.md)
and [solver guide](../docs/deformable-solvers.md) for current behavior.

## Current scope

- **CPU shells.** Implicit Euler and static equilibrium, prescribed vertices,
  isotropic or orthotropic StVK membranes, scalar elastic hinges, optional
  Kelvin–Voigt membrane damping, quadratic drag, linear normal air damping
  and added normal mass. All dissipative material and air terms are opt-in.
- **Solvers.** Direct Newton and Newton-CG support frictionless IPC contact
  within a mesh, including between disconnected pieces. CG uses block Jacobi
  or multigrid. Vertex and patch block descent support Chebyshev acceleration
  and an optional force test on meshes without contact. CUDA rigid-body
  batches and the CPU shell simulator have separate state and solvers.
- **Material validation.** Start with the [GAUGE protocol](benchmarks/gauge-cloth.md),
  [air and damping comparison](benchmarks/gauge-response.md) and
  [independent shear results](benchmarks/gauge-shear.md). The standard replay
  scores free markers during bending and flinging. The
  [Oxford probe and funnel checks](benchmarks/gauge-oxford.md) and
  [free ball drop](benchmarks/gauge-drop.md) use separate experiments.
- **Rigid contact prototypes.** [Sphere impact](benchmarks/rigid-cloth.md),
  [gripper slip](benchmarks/gripper.md) and [angled pulls](benchmarks/angled-grip.md)
  use dedicated test fixtures. General rigid coupling and friction remain
  outside the shell API.
- **Hammock.** The [initial Oxford drop](benchmarks/hammock.md) compares
  friction and material choices. The [mesh study](benchmarks/hammock-sensitivity.md)
  isolates spacing, mass and bending changes. The [three-second replays](benchmarks/hammock-satin.md)
  use the fine Oxford hammock. Sliding friction, the Accelerate factorization
  and separate satin properties are local to the experiment.

## Goal

Realistic cloth, cables and soft volumes that run fast on the GPU and couple
with rapide's articulated rigid bodies in one implicit solve:

- Physics: implicit Euler written as minimization of an incremental potential,
  converged to a tolerance (stiffness does not depend on iteration count).
- Contact: augmented-Lagrangian contact with exact Coulomb cones (reuse the
  ADMM cone projection and de Saxce correction) and intersection-free updates.
- Solver: many small block solves on a colored graph (vertex 3x3 blocks,
  articulations as exact dense blocks), not a global dense matrix and not one
  CUDA block per world.

Context: [Newton](https://github.com/newton-physics/newton) 1.8 (Nov 2026) uses
VBD/AVBD with penalty contact and conservative displacement bounds for
deformables, still largely experimental. Skild's Steel is rigid-only (reduced
coordinates + matrix-free PGS) and delegates deformables to VBD. The gap we
target: accurate friction and penetration-free self-contact at near-VBD speed,
jointly solved with articulated robots.

## Models

| Component | Implemented in `rapide/deformable/` | Research or planned work |
|---|---|---|
| Cloth membrane | Constant-strain triangles, isotropic or orthotropic elasticity, independent shear, strain damping | Principal stretch limits and coarse-mesh locking |
| Bending | Rest dihedral hinges, scalar stiffness, Gauss–Newton Hessian | Exact curvature in strongly folded states |
| Air | Local normal drag, damping and inertia | Transfer of fitted parameters across motion and scale |
| Contact | Point–triangle and edge–edge IPC barriers with CCD | Sliding friction, rigid coupling and conservative bounds for block descent |
| Cables and volumes | Outside the shell model | Discrete elastic rods and stable neo-Hookean tetrahedra |

Bending normalization (measured numerically on equilateral meshes with
vertices on the exact surface): `sum theta^2 |e|^2/(A1+A2)` approaches `k^2`
per unit area for a cylinder and `(4/3) k^2` for a sphere. A first-order
centroid-normal argument predicts half the cylinder value; it misses the tilt
of each triangle from the sagitta of its opposite vertex, which is the same
order. The coefficient `D/2` therefore reproduces Kirchhoff cylindrical bending
`D/2 k^2` exactly; doubly curved shapes behave like a plate with `nu = -1/3`.
This is acceptable for cloth, where Gaussian curvature is dominated by
membrane cost. Right-triangle grids are anisotropic under this energy; prefer
equilateral meshes for validation.

## Milestones

1. **CPU reference (implemented).** Implicit Euler with sparse Newton
   and backtracking supports kinematic pins, membrane and hinge elasticity.
   Tests cover derivatives, rigid invariance, analytic stretch, plate
   bending, free-fall momentum and static drape convergence.
2. **Block descent (CPU implemented).** Vertex and patch updates, initial
   guesses, residual stopping and Chebyshev acceleration. CUDA remains open.
3. **Contact and constraints (partial).** CPU self-contact uses an IPC
   barrier and CCD. Rigid Coulomb contact, GPU self-collision, conservative
   local bounds and strain limiting remain research goals.
4. **Rigid coupling (prototypes).** The impact and grasp fixtures above
   cover specific contact geometries. The proposed general solver would
   treat articulations as blocks and use Newton-CG on stalled regions.
5. **Rods and volumes (planned).** Discrete elastic rods and stable
   neo-Hookean tetrahedra.
6. **Benchmarks (partial).** Measured cloth motion, impact, grasp and
   hammock studies are linked above. Cable insertion, garment folding and
   Cusick drape remain proposed scenes.

## Status

- 2026-12-06: plan written. Milestone 1 implemented on CPU, with a CPU
  block-descent prototype as milestone 2 groundwork.

### Implemented (milestone 1)

- `rapide/deformable/mesh.hpp`: triangle mesh, hinge extraction (rejects
  non-manifold or inconsistently oriented meshes), rectangle and equilateral
  sheet generators.
- `rapide/deformable/elements.hpp`: allocation-free fixed-size element
  routines (device-portable): StVK membrane energy/gradient/exact Hessian,
  per-vertex membrane blocks, dihedral angle and gradient, hinge energy with
  Gauss-Newton Hessian, PSD projection.
- `rapide/deformable/shell.hpp`: `ShellMaterial` (including `plate(E, nu, t,
  rho)`), compiled `Shell` with lumped masses, assembly, vertex incidence and
  greedy vertex coloring over triangle and hinge stencils.
- `rapide/deformable/simulator.hpp`: `ShellSimulator` with implicit Euler
  incremental potential, kinematic pins, `solve_static()`, Newton (sparse
  LDLT, Armijo) and block descent (colored per-vertex 3x3 Newton with local
  backtracking). Existing rigid solvers are untouched.
- `test/test_deformable.cpp` (13 cases) and `examples/cloth_hang.cpp`.

### Findings

- Projection on demand matters. Always clamping membrane element Hessians to
  PSD discards the negative curvature of compressed (wrinkling) triangles and
  makes Newton converge linearly (ratio ~0.84, 50+ iterations). Using the
  exact Hessian whenever the full system with inertia is positive definite,
  and projecting only otherwise, cut the hanging-cloth worst case from 50 to
  17 iterations and the mean from 9.7 to 6.1. An abs-eigenvalue projection
  was worse (mean 13). The exact hinge Hessian made no difference there.
- The Armijo test must be skipped when the predicted decrease is below the
  potential's rounding error, otherwise Newton stagnates near 1e-8 m/s.
- Clamped wide plate under gravity: deflection converges to `q L^4 / (8 D)`
  at first order in spacing (19%, 9%, 4% at 10, 5, 2.5 mm against a one-row
  clamp) and is within 0.2% with the clamp line at half a row.
- Block descent without a line search diverged or overshot on strained
  sheets; per-vertex backtracking on the local potential makes it monotone.
  Badly posed comparisons (corner pins, compression, inertia negligible
  relative to stiffness) have many buckled minima; solver agreement is tested
  on a sheet in tension, where block descent reaches the Newton solution to
  2e-9 m.
- Block descent convergence is the milestone-2 problem. Cloth (0.15 kg/m^2,
  mu 2000 N/m) at 4 cm spacing, dt 1/60: Newton averages 7.3 iterations per
  step (23 ms on one Apple CPU core, 210 vertices). Block descent needs ~800
  sweeps (worst 1405) for 1e-4 m/s; with a 200-sweep budget the residual is
  0.11 N, i.e. visibly too soft. Trajectory distance between solvers is not
  a useful metric for hanging cloth (bifurcations); compare per-step
  residual and energy instead.

### Self-contact (2026-12-07, ahead of the rest of milestone 3)

Rendered comparisons (`examples/cloth_record.cpp`,
`tools/viewer/render_cloth.py`) showed the Newton reference passing through
itself and staying tangled, so self-contact moved ahead of the rest of
milestone 2.

- `rapide/deformable/contact.hpp`: point-triangle and edge-edge squared
  distances with closest-feature classification, exact gradients and
  Hessians from a small second-order forward-mode type (`Jet`), the IPC log
  barrier on squared distance, additive CCD (Li et al. 2021), a hash-grid
  broad phase, and an exact self-intersection counter for validation.
- `ShellOptions::contact_distance` (barrier activation, e.g. 3 mm) and
  `contact_stiffness` enable it for the Newton solver: barrier gradient and
  PSD-projected pair Hessians are added, every step is limited by CCD, and
  each timestep starts from an intersection-free point (pins moved first,
  then CCD toward the inertial prediction). Frictionless for now; nearly
  parallel edge-edge pairs use endpoint distances (no IPC mollifier yet).
  Block descent rejects self-contact until it gets per-vertex CCD bounds.
- Corners-together scene (504 vertices, dt 1/60): no intersections over 4 s,
  mean 10 Newton iterations, ~300 ms/step on one core (Jet Hessians and a
  broad-phase rebuild per potential evaluation dominate). Without contact
  the same scene tangles permanently.

Contact stress scenes (`cloth_record drop|twist`), Newton with and without
self-contact:

- drop: an upright 0.36 m sheet (1.5 cm edges, 725 vertices) released 3 cm
  above a 0.6 m hammock pinned at four corners (504 vertices). With contact
  it buckles at the base, folds over, and settles as a layered pile about
  4.4 cm tall; mean 11 Newton iterations, ~1.7 s/step on one core, with
  impact steps up to ~10 s. Without contact it falls through the hammock.
- twist: a 0.6 x 0.3 m sheet (2 cm edges, 558 vertices) with both short
  edges clamped, one turned two revolutions over 3 s while moving 18 cm
  inward. With contact it wrings into a rope (up to ~3000 active pairs);
  mean 20 iterations, ~1.5 s/step. Without contact it passes through itself.
- Membrane locking: with the falling sheet at 3 cm edges, the crumpled sheet
  froze as a 16 cm tall pile holding ~7 mJ of elastic energy. Refining to
  1.5 cm (4.4 cm pile) or softening stretch tenfold (flat) removes it, so
  this is constant-strain triangles locking under a stiff membrane, not
  contact. Coarse cloth needs either finer meshes or a locking-free
  membrane (e.g. treat stretch as a constraint with ALM, or nonconforming /
  higher-order elements).
- The painter's-sort renderer shows speckles where layers are 3 mm apart;
  this is rendering only.

Chebyshev acceleration (milestone 2 start): on the tensioned hanging sheet,
sweeps to 1e-8 m/s fell from 4268 (plain) to 1861/844/458/124 at rho
0.9/0.98/0.995/0.999 (restarts on potential increase make large rho safe;
0.9995 regressed to 217). At a fixed 100-sweep budget per step, plain block
descent injects energy (cloth flips above the pins, residual ~0.3 N), while
Chebyshev stays within ~1e-2 N and tracks Newton's elastic-energy peaks to
three digits in the circle scene.

### Block descent stability (2026-12-07)

Block descent looked unstable in the videos. Measurements with
`examples/cloth_stability.cpp` (sheet released flat from two fixed corners,
so the exact implicit Euler energy can only fall; 504 vertices, dt 1/60) and
`examples/cloth_convergence.cpp` (residual against sweeps from one state on
the Newton trajectory):

- Cause: slow convergence, not a bug. Near-inextensible cloth (membrane
  2000 N/m vs m/h^2 about 0.4 N/m per vertex) has soft modes that need many
  vertices to move together; a single-vertex update always stretches edges.
  From a Newton state at dt 1/60, plain sweeps reach 5e-2 N after 100 and
  4e-3 N after 3000; Chebyshev rho 0.999 reaches 1.8e-2 / 1.3e-3 / 9e-6 N
  after 100 / 300 / 1000. Newton needs 11 iterations to 2e-9 N.
- The leftover error depends on the starting guess (new
  `ShellOptions::initial_guess`). Inertial (x_n + h v_n) injects energy at
  100 sweeps (0.88 J plain, 0.03 J Chebyshev, against ~0.14 J in the
  system); Previous (x_n) never injects but overdamps (slow-motion fall);
  VBD's adaptive guess behaves like inertial here. Chebyshev rho 0.999 at
  300 sweeps injected nothing over 2 s (residual <= 3e-2 N, 0.21 m from the
  Newton trajectory).
- Substepping (Macklin 2019) does not help at equal sweeps: 10 substeps of
  1/600 need ~100 Chebyshev sweeps each for 1e-5 N, the same 1000 sweeps
  per frame as one step at 1/60.
- New `ShellSolver::NewtonCG` (truncated Newton, block-Jacobi PCG on the
  exact Hessian, Steihaug stop on negative curvature): converges fully in
  ~1000-1600 CG iterations at dt 1/60 (~130-220 at 1/600). On fixed budgets
  it is worse than Chebyshev block descent (3-9 N residual) and, started from
  x_hat, blows up (1e8 J): lowering Phi below Phi(x_hat) does not bound
  energy when x_hat is badly stretched. Started from x_n it stays bounded,
  since Phi(y) <= Phi(x_n) bounds E_{n+1} by the previous total energy.
- Residuals must be read against the weight of one vertex (~1.2e-3 N at
  3 cm spacing). Re-recorded hang/shake scenes at 300 Chebyshev sweeps
  (residual ~3-5e-3 N, i.e. several vertex weights) no longer flip or jitter
  but still diverge visibly from Newton within the first second (the sheet
  falls and folds differently). Tracking Newton needs ~1e-5 N, i.e. ~1000+
  sweeps per step at this resolution.
- Iteration counts of both local methods grow with resolution and stiffness
  ratio. A resolution-independent GPU solver needs a multilevel method:
  smoothed-aggregation multigrid preconditioned CG (Tamstorf et al. 2015) or
  block descent as the smoother of a geometric multigrid; or a GPU sparse
  direct factorization (cuDSS) for exact Newton.

### Patch block descent and multigrid (2026-12-07)

Implemented both remedies for the slow convergence above.

- `rapide/deformable/patches.hpp`: greedy graph aggregation (radius-r hop
  balls, leftovers attached by BFS), optional overlap rings, and a patch
  coloring with no shared element per color. `ShellOptions::patch_radius`,
  `patch_overlap`, `patch_newton_iterations` turn block descent into a
  nonlinear multiplicative Schwarz method (dense patch Newton step, exact
  Hessian or per-element projected fallback, local backtracking).
  `force_tolerance` stops on the residual force.
- `rapide/deformable/multigrid.hpp`: smoothed-aggregation AMG (rigid-body
  near-nullspace per aggregate, Jacobi-smoothed prolongator with
  w = 4/(3 rho(D^-1 A)), Galerkin coarse matrices, dense coarsest solve) as
  the preconditioner of `ShellSolver::NewtonCG` (`ShellOptions::multigrid`).
  The hierarchy is built from the PSD-projected Hessian; CG runs on the
  exact Hessian with its negative-curvature stop. Fine-level smoother: damped
  block Jacobi, or the overlapping patches (multiplicative Schwarz over
  colors, forward pre / backward post, so the V-cycle stays symmetric).
- Patch sweeps to 1e-5 N from a Newton state (hanging sheet, dt 1/60,
  Chebyshev rho 0.99; `examples/cloth_patches.cpp`):

  | patch (radius, overlap) | 504 verts | 1927 verts |
  |---|---|---|
  | vertex | 2550 | >3000 (4e-4 N) |
  | r1 o1 | 192 | 822 |
  | r2 o0 | 697 | 2381 |
  | r2 o1 | 141 | 494 |
  | r2 o2 | 76 | 249 |
  | r4 o1 | 91 | 345 |
  | r4 o2 | 66 | 170 |

  Overlap is essential (non-overlapping patches barely help: the stiff
  membrane across patch boundaries carries the error). Without Chebyshev,
  sweeps are 4-7x higher. Counts still grow ~2.5-3x per 4x vertices, as
  one-level Schwarz theory predicts.
- Newton-CG CG iterations per Newton iteration (tolerance 1e-3, same state;
  `examples/cloth_multigrid.cpp`); all reach the direct solution
  (~1e-11 N, 11-12 Newton iterations):

  | verts | block Jacobi | multigrid | multigrid + patches (r2 o1) |
  |---|---|---|---|
  | 504 | 146 | 7 | 3 |
  | 1927 | 303 | 6 | 3 |
  | 7533 | 603 | 6 | 4 |

  Multigrid is resolution-independent. Wall time on CPU is currently
  dominated by assembling two Hessians and rebuilding the hierarchy every
  Newton iteration (7533 verts: direct 10 s, multigrid 5.7 s, Jacobi 5.5 s
  per step); reusing aggregates and prolongators across iterations and
  steps (Tamstorf) and GPU kernels are next.

### Multigrid hierarchy reuse (2026-12-08)

- `Multigrid::build` now does the setup (aggregates, smoothed prolongators)
  and `Multigrid::update(a)` the numeric refresh with the prolongators kept
  (Galerkin coarse matrices, smoother blocks and patch factors, coarsest
  factorization). The V-cycle stays SPD for any SPD `a`.
- Simulator policy (`MultigridOptions::reuse_prolongators`, default on):
  full build when there is no hierarchy, when pins change, or after a CG
  solve took more than `rebuild_cg_iterations` (20); otherwise refresh.
  `ShellStepReport::multigrid_builds` counts the full builds.
- The projected Hessian is no longer assembled separately: bending is
  Gauss-Newton in both, so projected = exact + the correction from the
  triangles whose membrane block is indefinite
  (`Shell::projection_correction_triplets`).
- 10 steps from the hanging-sheet state (`examples/cloth_multigrid.cpp ...
  10 [reuse]`, `CLOTH_STATE_CACHE` caches the slow warm-up), CG tolerance
  1e-3, all at max residual <= 1.4e-8 N:

  | 7533 verts | Newton its | CG/Newton | builds | total | per Newton |
  |---|---|---|---|---|---|
  | direct LDLT | 181 | - | - | 237 s | 1307 ms |
  | block Jacobi CG | 153 | 518 | - | 69 s | 449 ms |
  | MG, rebuild every iteration | 125 | 12.0 | 125 | 74 s | 593 ms |
  | MG, reuse | 111 | 14.6 | 25 | **49 s** | 441 ms |
  | MG + patches, rebuild | 128 | 8.1 | 128 | 94 s | 732 ms |
  | MG + patches, reuse | 133 | 11.2 | 2 | 76 s | 568 ms |

  At 1927 verts: direct 16.9 s, Jacobi 10.9 s, MG reuse 15.8 s vs rebuild
  21.1 s, MG + patches reuse 16.8 s vs rebuild 22.8 s.
- Reuse costs 20-40% more CG iterations and saves 25-35% wall time. MG
  with reuse is 4.8x faster than direct at 7533 verts and beats Jacobi
  there; at 1927 Jacobi still wins on CPU. Patch smoothing halves CG
  iterations but its LLT refresh costs more than it saves on CPU.
- Remaining per-Newton cost at 7533 (MG reuse): ~160-200 ms assembly
  (setFromTriplets of ~4M triplets), ~150 ms refresh (sparse Galerkin
  products), ~90 ms CG. Next: fixed-pattern assembly (scatter element
  blocks straight into the value array via a cached index map) and
  Galerkin products with a cached symbolic structure; both also map
  directly to GPU kernels.

### Preallocated, GPU-shaped assembly (2026-12-08)

- `rapide/deformable/assembly.hpp` `HessianAssembler`: the free-vertex
  Hessian pattern (CSC), per-element value slots and per-nonzero slot lists
  are built once per pin set. Each Newton iteration runs an element pass
  (`Shell::element_hessians`, each element writes only its own slots) and a
  gather pass (each nonzero sums its slots plus inertia): no triplets, no
  sort, no allocation, no atomics. Exact and projected Hessians share the
  pattern; contact pairs stay a separate per-iteration matrix added on top.
  Used by every Newton variant (direct, CG, multigrid).
- `CachedProduct` (multigrid.hpp): A P and P^T (A P) with the symbolic
  product done once (redone only if A's pattern changes, e.g. contact),
  numeric pass per column with a dense accumulator; coarse matrices are
  symmetrized through a cached transpose map.
- The multigrid input matrix uses a compression-clamped membrane Hessian
  (clamp the 2x2 second PK stress to PSD; exact in tension, PSD by
  construction) instead of a 9x9 eigendecomposition per triangle. The
  direct-Newton fallback keeps nearest-PSD projection (documented results).
- 10 steps, same setup as above (`results2`):

  | 10 steps | 1927 verts | 7533 verts | 7533 before |
  |---|---|---|---|
  | direct LDLT | 14.6 s | 232 s | 237 s |
  | block Jacobi CG | 9.8 s | 47 s | 69 s |
  | MG reuse | 10.4 s | **36.5 s** | 49 s |
  | MG rebuild every iteration | 21.3 s | 77 s | 74 s |
  | MG + patches reuse | 12.3 s | 55 s | 76 s |

  Per Newton iteration at 7533 verts, MG reuse: 329 ms (was 441; 6.3x
  less than direct). Full builds still use Eigen's products and per-level
  QR, so rebuild-every-iteration did not improve. Remaining cost is spread
  over element Hessians, the multigrid refresh (block inverses, coarse
  LDLT, products) and CG (~15 V-cycles); next gains come from threading or
  the GPU, not from more CPU restructuring.

### Newton-CG with self-contact (2026-12-20)

The [folding regression](../test/test_deformable_contact.cpp) uses direct
Newton. It passed at 60 Hz. To check the documented Newton-CG option,
repeat its contact-enabled branch with `solver = ShellSolver::NewtonCG`.
Use the same 0.4 m square, 50 mm spacing, two moving pins, 3 mm barrier,
$10^{-4}$ m/s tolerance and 2.5 s of motion. Keep the built-in CG defaults.
The 99 vertices leave 291 unknowns after pinning. These are extra checks
on the CPU, compiled with Apple Clang 17 at `-O2 -DNDEBUG`.

**Memory risk.** I stopped the unmodified block Jacobi case at 60 Hz
when the process reached about 8 GB of resident memory. The grid in
[`SelfContact::candidates`](../rapide/deformable/contact.hpp) inserts
swept triangle and edge boxes for the entire proposed Newton direction.
This happens before CCD limits the motion and before the Armijo test.

In a temporary diagnostic build, count the product of the inclusive
cell spans in each dimension before a `HashGrid::visit` loop. Stop before
a grid would visit three million cells in total, counting repeated visits.
At step 17, Newton iteration 3, the largest absolute component of the
proposed direction was 6.24 m. The grid exceeded the diagnostic limit at
a cell size of 50.09 mm. No previous accepted step had an active contact
pair. This establishes excessive work in the broad phase. The unmodified
run had no instrumentation to locate the exact memory peak.

| Preconditioner | Rate | Result | Steps with active pairs |
|---|---:|---|---:|
| Block Jacobi | 60 Hz | Diagnostic limit at step 17 | 0 through step 16 |
| Block Jacobi | 120 Hz | 300 steps converged | 40 |
| Multigrid, `coarse_size = 300` | 60 Hz | 150 steps converged | 24 |
| Multigrid, `coarse_size = 60` | 60 Hz | 150 steps converged | 6 |

The multigrid checks used a separate limit of 25,000 cells per box.
Neither reached it. Size 300 gives a dense solve on the only level for
this small mesh. Size 60 exercises coarsening. All three completed runs
had positive candidate separation and zero detected edge–triangle
crossings after every step. Changing the preconditioner or timestep
can change which fold develops. These counts do not establish physical
accuracy. The diagnostic limits exist only in the local checks.

### Next steps

1. Validate the experimental sliding law with measured forces and slip.
   Separate contact discretization from mesh locking in fold studies.
2. Bound the swept grid cost for large Newton-CG trial motions while
   preserving CCD coverage. Evaluate local bounds for block descent and
   the treatment of nearly parallel edges.
3. Check fitted air response and directional stiffness on independent
   drives, sizes and warp, weft and bias tests.
4. Extend fixture-specific rigid contact to general body geometry and
   joints while tracking gap, force and torque errors.
5. Evaluate CUDA assembly and colored sweeps on a GPU host (Modal) with
   approval for the cost.
