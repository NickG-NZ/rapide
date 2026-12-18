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

One 128-thread CUDA block per world assembles one triangle of the scaled
dense Delassus matrix and mirrors it. It clears one impulse slot per
thread and records active row counts. A separate kernel solves each world
whose rows fit in a warp. The warp factors the shifted system as L D Lᵀ,
using 8, 16, 24 or 32 columns of register storage per lane. The unit-lower
factor and inverse diagonal stay in padded shared memory, so each new RHS
needs only shuffles, multiplies and additions. Larger systems use a full
block and a global-memory Cholesky factor. The positive ADMM shift allows
redundant physical constraints. Both paths refactor when the adaptive
penalty changes.

For up to 32 rows, `ContactSolverOptions::sticking_predictor` optionally tries
eight iterations of scaled CG on the unconstrained system before ADMM. A
candidate must meet the linear residual target and satisfy every normal ray
and friction cone. Incompatible, separating or sliding guesses fall back to
the zero start. No previous-frame contact IDs are required. This option is
off by default. The contact benchmark turns it on and includes its cost in
the timed solve. Iteration counts refer to ADMM alone.

With `ContactSolverOptions::warm_start` enabled, the warp first tries the
last committed impulses for a matching number and layout of rows. It divides
the impulses by the new scales to get `z`, computes `g = H z − rhs` in the
new system, and applies the Coulomb normal correction where appropriate.
The initial scaled dual is `−g / ρ`. Reject the guess if projecting
`z − g / ρ` changes any component of `z` by more than 1% of its largest
absolute component. In that case the standard sticking predictor or zero
start applies. This threshold only selects the initial guess. The usual
physical tolerances govern acceptance. A new contact order can make a slot
a poor predictor even when the number of rows matches.

For this initial dual, the first shifted system already has solution
`x = z`. Substituting the dual cancels the RHS and friction bias and
leaves `(H + (ρ + proximal) I) z` on the right. Delay factorization until
the second iteration if needed. The first projection, dual update and
convergence checks still run. CG seeds always use the linear solve.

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

- The shared model still permits at most 32 bilateral rows. The contact solver
  allows 128 total rows, reserving three rows per contact capacity even when a
  particular world has zero friction. Counts may vary between worlds.
- The dense buffers scale with the square of the reserved row count.
  Measure larger contact sets and mixed joint/contact scenes separately.
- The optional warm start reuses impulses. Each step computes new matrix
  entries. The contact path has no cross-timestep factor cache and does
  not populate the joint-only stage timing counters.
- Newton geometry remains float32 with origin/scale normalization; dynamics and
  ADMM use doubles. Broad phase, shape-local transforms, persistent feature IDs,
  and cross-triangle manifold reduction remain separate work.
- Restitution and joint limits are not added by this change.

## Validation

See the [warm-start comparison](performance.md) and the earlier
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
