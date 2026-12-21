# GPU ADMM with Baumgarte stabilization

Implementation notes, updated 2026-12-18.

## Timestep and API

`BatchSimulator::step_with_contacts(dt, contacts, options, gravity)` performs
force prediction, coupled joint/contact velocity correction, and pose
integration. It does not run least-squares position projection. The existing
joint-only `step()` supports eigen, PCG and direct elimination.

`DeviceContactBatch` contains CUDA pointers to world-major contact records,
per-world counts and status, and a shared capacity. Each record carries two
body indices, a world-space point, an A-to-B unit normal, signed gap, and friction
coefficient. Nonzero collision status (including overflow) rejects the step.
Buffers must describe the committed poses and be ready on the simulator device.

Joint stabilization adds `-joint_baumgarte * joint_error / dt` to the velocity
right-hand side. The normal contact bias is

```
[contact_baumgarte * min(gap + position_slop, 0)
 + max(gap - position_slop, 0)] / dt
```

and is subtracted from the normal right-hand side. Penetration receives partial
recovery, positive gaps receive speculative closing allowance, and the slop
interval is a dead zone. Setting a Baumgarte factor to zero disables that
penetration/joint recovery, without disabling speculative contact.

## Parallel solve

One CUDA block per world clears unused impulse slots and records active
row counts. Prepared assembly uses 96, 160 or 224 threads. For more than 32 joint rows, the default
`eliminate_joints` mode tries the
[Schur complement](../docs/design.md#contact-solve). These batches use the
joint-only prediction and assembly kernels. For hinges they share the
five-row geometry calculation, the compact angular Jacobian and the
inverse-inertia products. The contact launch requests scaled entries from
the sparse matrix kernel. It writes `D[i] * D[j] * W[i,j]` directly for
both hinge and mixed-joint models. Eligible hinge solves can assemble this
block in FP32 and verify the original physical equations in FP64. The contact kernel scales the joint
RHS and adds the contact rows. Impulse application follows the same
per-body incidence list as the joint-only solver.

For all-hinge sparse models, setup builds a four-byte `RowCoupling`
per packed coefficient. The low seven bits of each endpoint select
the row and the high bit selects its body. The count is zero for
fill without a moving body, one for a single match and two when
both bodies match. In the last case, flipping both high bits selects
the second term in the original accumulation order. The signed linear
factor is zero unless both rows constrain the same translation axis.
The matrix block reads this table to avoid matching body IDs separately
in every world. Grouped SM120 contact batches with hinges interleave two
worlds in a 512-thread block. One set of model masses serves both worlds.
The angular rows, inertia responses and scales remain independent.

When prepared assembly has at most 32 active contact rows, the last
warp owns all of them, independent of the joint row count. It uses
shuffles for the shared scale of each friction triplet. The block
checks for moving pairs while validating contact IDs. If every contact
is against a static body, each contact lane saves the moving body's
signed Jacobian, angular response, inverse mass and ID in shared memory.
The triangle uses the response of the column, preserving the FP64
operation order. Grouped SM120 hinge systems reuse the moving body's
response in the joint-contact border too. A moving pair keeps the
general matrix calculation. The [assembly benchmarks](performance.md#sparse-hinge-and-contact-assembly-on-2026-12-19)
measure these changes.

For each contact column, the first and last incident joint rows on the
moving bodies bound the nonzeros. This includes both endpoints and any
holes in the range. The kernel updates the contact-by-joint block inside those bounds.
Full ADMM materializes the transpose when needed. The reduced path treats missing entries
as zeros. The full ADMM fallback writes those zeros explicitly, even when
the previous contact in that slot belonged to a different link.

A single warp per world checks the packed joint entries as it loads them,
factors the matrix and transforms the free RHS. At the start of a
nonempty pivot wave each lane fetches seven update descriptors. Loads
past the end of a short wave repeat its last descriptor. The warp applies
only the scheduled updates after the pivot barrier, then streams any
remaining entries beyond 224. A wave with no updates still inverts and
counts its pivots. Joint-only sparse solves use the same factorization.
If the world needs full ADMM, the warp checks the original entries
while expanding them into dense storage. A nonfinite entry fails the
step before ADMM starts.

A second kernel reverses the mapping of blocks to worlds to improve
reuse of the most recently written factors. Correctness is independent
of the order that blocks execute. The [L4 comparison](performance.md#sparse-joint-factorization-and-response-order-on-2026-12-19)
measures both changes. The kernel solves the contact responses on up to
four independent branches. It skips zero updates in the forward
sweep. In reverse, the first spare lane takes the free RHS. At exactly
32 contact rows lane zero handles two columns. The factor, free RHS
and up to 32 contact columns must fit in 48 KiB of shared memory.
The scalar path caches one destination byte per coefficient when it fits.
Larger working sets use full ADMM. A deficient pivot or more than 32
active contact rows also routes that world to full ADMM. The original
physical residuals gate commit. A failed check aborts the batch.

For the response solves, `mark_response_panels` checks groups of five
waves at model setup. Each branch must be idle throughout the group or
comprise five consecutive pivots packed back to back. Their off-diagonal
rows must be identical after removing the earlier pivots. The first column
must include all four other panel rows. These checks ensure that every
row used by a branch is in its first column. The wave scheduler already
proves those columns disjoint. A single failed check keeps single-pivot
waves for the whole model. The factorization schedule is unchanged.

On a matching plan the five values stay in registers. The forward sweep
saves the intermediate values before multiplying by the inverse pivots,
and updates each external row once with the five contributions in pivot
order. In reverse the `prefix` field counts external neighbors with lower
row numbers. Process them first, then the panel triangle and then the
higher-numbered neighbors so the sum has the same order as the scalar
solve. The panel uses the first column's target list directly. The free
right-hand side only needs the reverse sweep since factorization already
transformed it.

The panel kernel uses 16 lanes per branch for the ten-column hinge
basis and for general systems with room for at most 15 response columns.
The free response gets its own lane. A wider reservation uses 32 lanes
per branch even when few contacts are active. The reverse sweep and
the branch-parallel part of the compact forward sweep synchronize
after each group of five pivots.

At setup, `serial_forward_rows` checks the last waves for one active
branch with either a 20-row dense triangle or two 15-row triangles
sharing a five-row panel. It verifies the packed offsets and every
target in pivot order. For the overlapping triangles, only the first
ten columns of the first triangle are stored before the full second
triangle. This occupies 225 entries. The 20-row case uses 210 entries.
Both layouts can jump in row number between panels. Model names and
joint counts play no part in selection.

One lane per response keeps those last 20 or 25 values in registers
through forward substitution. It updates the shared middle panel
before using it as a pivot and writes the unscaled values back for
the normal reverse sweep. A failed layout check keeps the regular
panel method. This affects neither factorization nor the free response.

For general contact columns on a matching plan, `plan_forward_paths`
follows the filled factor from each possible five-row source panel in
wave order up to the start of the serial solve. Each source has a list
of reachable panel heads padded with empty entries. The last list
covers the full prefix for columns that span several groups. This costs
at most 5,200 bytes per model. One lane owns each column, skips empty
spans and follows the list selected by the current contact bounds.
The reverse sweep still visits the entire factor.

For an all-hinge plan, the compact response kernel handles worlds with
more than ten contact rows where every column touches exactly one of
at most two hinges. The warp identifies the first two distinct spans and
checks every column. The ten columns of `A⁻¹ E` in the
[contact solve](../docs/design.md#contact-solve) replace the full set of
contact responses. If only one hinge is present, the second group of
five receives zero load. The ten incident rows of `A⁻¹ B` reuse shared
storage after the last triangular sweep. When the packed factor has less
than ten entries per contact row, or the span test fails, the general
kernel retains one column per contact row. The two kernels launch with
different shared-memory sizes. Recovery repeats the same test against
the immutable spans and forms `W p` once per world.

After reverse substitution each lane writes the same joint row across
columns. A column occupies exactly `nb` doubles, where `nb` is the joint
row count. The free solution follows the response columns. Even with 32
contact columns, the packed result ends before the reduced matrix at
`nb * stride`. Recovery reads ten columns for the compact basis or one
per active contact row for the general case, in the original order.

For the [deferred path](validation/deferred-rtx/protocol.md), the compact
contact projection computes just one triangle and mirrors its entries.
The [mixed path](validation/assembly-friction-rtx/protocol.md) uses FP32
joint assembly for eligible small hinge systems. It evaluates the
original joint block through the per-body FP64 response to the actual
impulses. Accepted worlds reuse the joint loads during integration.
Cold or rejected worlds rebuild their joint block in FP64.

The [compact mixed path](validation/compact-mixed-rtx/protocol.md)
also accepts verified 25-row serial sections with 11–24 reserved
contact rows. Each world must be in flight or pass the current hinge
basis test. The mixed factor and forward solve form the ten-column
Gram matrix in FP32. Keep both multiplications by the contact border
in FP64. In particular, the intermediate uses double storage even
when it replaces a float factor. With multiple points on one body,
rounding that intermediate can spoil cancellation between columns.
The reduced system still contains every active contact row.

The compact predictor can use two committed impulse vectors. Before
the new solve clears the scratch report, it still contains the older
one. For compatible layouts where both solves took at most four
iterations, extrapolate one step as `p0 = last + (last − older)`.
Otherwise use the last impulse. A reset, allocation change or failed
submission discards the older history. Use the same physical vector
for the initial residual, the conversion to absolute contact loads and
the final joint recovery. The last row of factor scratch holds it until
verification. Neither the reports nor the scratch allocations grow.

With FP64 assembly, recovery checks the original scaled coefficients.
Each block copies up to 1,024 packed joint coefficients
into shared memory before loading both endpoints of each off-diagonal
term. Larger matrices use global memory for the entire check. Each warp
publishes its maxima for feasibility, complementarity and friction before
the block checks for nonfinite values. Lane zero combines the warp sets
of maxima and applies the same tolerances.

The warp path handles up to 32 rows after any elimination. The warp
factors the shifted system as L D Lᵀ,
using 8, 12, 16, 24 or 32 columns of register storage per lane. The unit-lower
factor and inverse diagonal stay in padded shared memory, so each new RHS
needs only shuffles, multiplies and additions. Larger systems use a full
block and a global-memory Cholesky factor. The positive ADMM shift allows
redundant physical constraints. Both paths refactor when the adaptive
penalty changes.

The penalty normally adapts every 25 iterations. Reduced systems with
friction also compare the infinity norms of `x − z` and `ρ (z − z_old)`
in scaled coordinates at iterations 4 and 8.
If the former exceeds ten times the latter, double
the penalty. If the latter exceeds ten times the former, divide by four
on these early checks and by two on regular checks. The solver rescales
the dual when the penalty changes. This lets sticking contacts with
small consensus errors settle faster while retaining every physical
acceptance check.

At iteration 100, a reduced Coulomb warp with a matching warm-start
layout and at least one previously positive normal impulse tries
25 iterations at 1e-5, then restores the penalty to 0.2 at iteration
125. A first impact with no previous load keeps ordinary balancing.
The previous load only selects a penalty schedule.

Starting at iteration 200, the regular checks also handle slow load
transfer among redundant points. On these checks the solver first tests
whether to double the penalty to restore consensus. Otherwise, when both
scaled norms are within ten times their respective impulse and velocity
tolerances but the step still has not converged, the reduced friction solver sets
the penalty to 1e-5. This is ten times the proximal shift. If either norm
grows past the threshold, ordinary balancing resumes at the next check.

Grazing impacts can stall with similar primal and dual residuals. At
iteration 200 the warp tests the reduced Coulomb right-hand side, including
the gap bias. If every point has `b_n > 0` and `μ ‖b_t‖ > 10 b_n`, the
solver switches from residual balancing to cycles of 25 iterations at
1e-4 for load redistribution and 25 at 0.1 for consensus. The three rows
of a point have the same scale. With warm starts enabled, the same
switch occurs if the last committed joint-eliminated contact solve took
at least 200 iterations. This covers load transfer after a grazing impact,
when the closing velocity may already be much larger. Both cases require
that the current solve has also reached iteration 200.

At the start of each cycle sample the projected impulse and the dual
multiplied by its penalty, `w = (z, ρ u)`. For every three consecutive
samples compute the changes `d₁ = w₁ − w₀`, `d₂ = w₂ − w₁` and
`a = d₂ − d₁`. Estimate the step that minimizes `‖d₂ + α a‖²` with
`α = clamp(−d₂·a / (a·a), 0, 25)`, using zero for a zero denominator.
Try `w₂ + α d₂` as the next guess and project the impulse onto each
cone. Ignore a nonfinite extrapolation. The next three samples start
a fresh estimate. Each penalty change rescales the dual and invalidates
the shifted factor. The extrapolation cannot accept a step. ADMM must
still pass the original physical tests within the iteration cap.

With nearly constant drift the secant is unreliable. Starting with the
second triple of samples (iteration 450), if `‖a‖² < 1e-12 ‖d₂‖²`,
look for the first sticking point that reaches the edge of its cone
along the impulse component of `d₂`. Exclude points with slack at most
`1e-12 ‖w₂‖`. Each normal lane bisects the feasible interval 48 times
over [0, 1e6] cycles and the warp takes the earliest crossing. If
there is none in range, retain the bounded secant. At a crossing,
extrapolate both the impulse and unscaled dual, move the proximal
reference to the extrapolated impulse, project and stop cycling.
Use 1e-4 for the next 25 iterations, then resume ordinary balancing.
This changes only the path to convergence.

### Local correction for grazing impacts

Starting at iteration 600 and every 100 iterations thereafter, try a
semismooth Newton correction if the regular reduced Coulomb warp is
still in the grazing cycle and has another ADMM iteration left.
Let `p` be the current scaled impulse
and `g = H p − b` the scaled uncorrected velocity residual. Use
`v = p − g / 0.01` to classify each point. Reclassify on every update.

* If `v_n ≤ 0`, solve `p = 0` for the whole triplet.
* Otherwise solve `g_n = 0`. If `‖v_t‖ ≤ μ p_n`, also solve `g_t = 0`.
* For slip, solve `p_t − μ p_n u = 0` with `u = v_t / ‖v_t‖`.
  The derivative uses `du = (I − u uᵀ) dv_t / ‖v_t‖`.

The derivative of the slip equation is nonsymmetric. Use Gauss–Jordan
elimination without pivoting on the old shared factor storage, with
a 1e-9 diagonal shift for the correction only. Rebuild the ADMM factor
after the attempt. The warp keeps its previous impulse and dual if
the correction breaks down or the equations do not reach 1e-11
componentwise in 12 evaluations. Otherwise initialize both primal
variables from the corrected impulse and reconstruct the dual from
the Coulomb stationarity equation. ADMM still projects and verifies
the candidate. These evaluations are extra work outside the reported
ADMM iteration count and are included in the measured wall time.

For other reduced friction systems that reach iteration 1,200, two
checks in each 100-iteration cycle override ordinary balancing. At each
multiple of 100 set the penalty to 1e-5. After 25 iterations reset it
to 0.2. This gives the impulses a short interval to redistribute before
restoring consensus. These systems skip extrapolation. The
[landing sweeps](performance.md#h1-contact-load-transfer-on-2026-12-18)
compare the two schedules and the conditions for selecting them.

For up to 32 remaining rows, `ContactSolverOptions::sticking_predictor` optionally tries
eight iterations of scaled CG on the unconstrained system before ADMM. A
candidate must meet the linear residual target and satisfy every normal ray
and friction cone. Incompatible, separating or sliding guesses fall back to
the zero start. No previous-frame contact IDs are required. This option is
off by default. The standard foot benchmark leaves it off. Iteration counts refer to ADMM alone.

With `ContactSolverOptions::warm_start` enabled, the warp checks the last
committed solve for a matching number and layout of rows. For two consecutive
joint-eliminated frictional systems, the warp predicts sticking at the
points whose last normal impulse was positive. Include all three rows per
loaded slot in the set `K`. When the layout differs or there is no
previous step, grouped SM120 batches with warm starts enabled try
all current points in the reduced friction warp. No old impulse or
penalty is read in that case. A matching layout can still have zero
prior load on every point. If any current reduced normal RHS is positive,
start with all points in that case too. This catches impact after
speculative detection. Otherwise keep the zero guess.
Use the **current** scaled Schur matrix `H` and
right-hand side `b` to compute

```text
A = H[K,K] + p I
y = solve(A, b[K] + p c[K])
z[K] = y + solve(A, p (y - c[K]))
z[outside K] = 0
```

Normally `p = 1e-9` and `c = 0`. For a compact mixed prediction
center the estimate on the last physical impulses divided by today's
scales. Use `p = 1e-5` when every point was loaded and `1e-9` when only
some carried weight. The larger shift stabilizes nearly dependent
directions in the approximate projection. The smaller one resolves
load transfer during lift-off. ADMM retains its own proximal shift of 1e-6.
The second solve reuses the factor for one refinement since
`b[K] − H[K,K] y = p (y − c[K])`. Zero inverse pivots in the omitted columns
implement the restricted solve without compacting or permuting rows.

The warp tries up to eight sets. When any predicted normal is negative,
remove all three rows of the point with the most negative scaled normal
and solve again. Break ties by slot. The next solve can put other points
back in compression, particularly on a rigid sole with redundant contacts.
Otherwise, for points outside their friction cones, remove only their
two tangents. This allows another point to provide traction while the
first still supports weight. Use the first finite, cone-feasible guess.
If the set empties, the factor fails, a result is nonfinite or the eighth
guess still violates a cone, try the previous impulses divided by the
new scales. A fresh contact set uses a zero fallback.
The restriction ends at prediction. The projection screen and ADMM
include every row, even at a point predicted to lift off.

Matching reduced frictional systems start with
`ρ = min(options.penalty, max(1e-4, previous.penalty))`. This saves repeated
balancing during sustained support. The floor limits how far a very small
late penalty carries into the next step and never raises a smaller configured
value. The warp picks this penalty before computing the dual. It keeps
the penalty even if the projection rejects the seed.

For either guess, compute `g = H z − b` on **every row**, including
previously unloaded points, and apply the Coulomb normal correction.
The initial scaled dual is `−g / ρ`. Normally reject the guess if projecting
`z − g / ρ` changes any component of `z` by more than 1% of its largest
absolute component. When a matching reduced friction system previously
carried no load, use the first iteration's consensus and dual-change
bounds instead. For a triplet with scale `s`, its largest absolute
projection change must be at most
`min(impulse_tolerance / s, tolerance × s / ρ)`. This avoids seeding
a sliding impact from an approximate sticking solution. If rejected,
the standard sticking predictor or zero start applies. The usual
physical tolerances govern acceptance. A new contact order can make a slot
a poor predictor even when the number of rows matches.

For this initial dual, the first shifted system already has solution
`x = z`. Substituting the dual cancels the RHS and friction bias and
leaves `(H + (ρ + proximal) I) z` on the right. Delay the full ADMM
factorization until the second iteration if needed. The first projection,
dual update and convergence checks still run. CG seeds always use the
linear solve.

Projection leaves bilateral multipliers unrestricted and projects contacts onto
the nonnegative ray or circular friction cone. Coulomb friction uses the same
de Saxce correction as the CPU implementation; `ConvexCone` selects the convex
alternative. The scaled dual update enforces agreement between the quadratic
and projected impulses. Convergence checks physical-coordinate consensus, dual
change, joint/normal feasibility, complementarity, and friction fixed-point
error. The matrix product and physical checks run when consensus and dual
change permit acceptance or when failure diagnostics are needed. A failed solve or nonfinite integration rejects the entire batch without
changing committed states, time, or diagnostics.

Per-world contact reports include iterations, penalty, residuals, and impulses.
Ordinary `step()` preserves the last contact report; state replacement clears it.
Workspace is allocated on first use or capacity growth and reused thereafter.
The host reads a scalar success flag each step, not body states or contact data.

## Newton connection

`pack_newton_contacts` converts Newton's device geometry output to the contact
records consumed by ADMM. The native `test_newton_admm` executable runs GPU pose
export -> Newton convex/mesh query -> contact packing -> ADMM -> integration.
The query stream is synchronized before handing buffers to the simulator stream.
No host pose/contact round trip occurs in this pipeline; test assertions
explicitly download reports and final states.

## Scope and follow-up

- The shared model permits up to 128 bilateral rows. The contact solver
  allows 224 total rows, reserving up to three rows per contact slot
  within that limit. Counts may vary between worlds.
- The dense buffers scale with the square of the reserved row count.
  Measure larger contact sets and mixed joint/contact scenes separately.
- Each step recomputes numerical matrix entries and factors. Warm starting
  can reuse earlier impulses. With profiling
  enabled, the five stage totals cover assembly, reduction, ADMM,
  recovery with verification, and integration. They include both passes
  when mixed elimination runs.
- Newton geometry remains float32 with origin/scale normalization. State,
  ADMM and physical checks use doubles. Broad phase, shape-local transforms, persistent feature IDs,
  and cross-triangle manifold reduction remain separate work.
- Restitution and joint limits are not added by this change.

## Validation

See the [foot-contact and warm-start comparisons](performance.md) and the earlier
[Steel comparison](benchmarks/steel.md). The following run predates the
warp path.


Passed on an NVIDIA L4 through [Modal](https://modal.com/apps/nick-3/main/ap-wft8i3x7nWY25BqX6janDQ):

- [CUDA regression suite](validation/gpu-admm-l4/cuda.txt): 23,983 assertions,
  17 cases. Includes CPU ADMM comparisons, redundant bilateral rows with 36
  coupled rows, both friction models, analytic Baumgarte/dead-zone/speculative
  checks across 129 worlds, 120-step sliding/rest trajectories, and rollback.
- [Newton integration](validation/gpu-admm-l4/admm.txt): 17 worlds x 200 steps
  for each of friction coefficients 0 and 0.6. Maximum resting height error
  9.824e-6 m. Frictionless horizontal speed stayed at 0.2 m/s; frictional final
  horizontal speed was below 9.33e-8 m/s. Peak ADMM iterations: 547 and 496.
- Existing primitive (771 pairs) and complex geometry/pose-export fixtures passed.
- [Run manifest](validation/gpu-admm-l4/result.json) and
  [device information](validation/gpu-admm-l4/gpu.txt) are tracked with raw results.

Reproduce from the Mac with authenticated Modal:

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --output-dir build/modal-admm
```

This is numerical/integration validation, not a throughput benchmark.
