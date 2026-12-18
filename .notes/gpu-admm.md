# GPU ADMM with Baumgarte stabilization

Implementation notes, updated 2026-12-18.

## Timestep and API

`BatchSimulator::step_with_contacts(dt, contacts, options, gravity)` performs
force prediction, coupled joint/contact velocity correction, and pose
integration. It does not run least-squares position projection. The existing
joint-only `step()` and its eigen/PCG choices remain available.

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

One 128-thread CUDA block per world assembles the scaled dense Delassus
matrix and records active row counts. A separate kernel solves each world
whose rows fit in a warp, with a padded shared-memory Cholesky factor, warp
shuffles for triangular substitution and reductions, and no host dispatch.
Larger systems use a full block and a global-memory factor. The positive ADMM
shift allows redundant physical constraints. Both paths refactor when the
adaptive penalty changes.

For up to 32 rows, `ContactSolverOptions::sticking_predictor` optionally tries
eight iterations of scaled CG on the unconstrained system before ADMM. A
candidate must meet the linear residual target and satisfy every normal ray
and friction cone. Incompatible, separating or sliding guesses fall back to
the zero start. No previous-frame contact IDs are required. This option is
off by default. The contact benchmark turns it on and includes its cost in
the timed solve. Iteration counts refer to ADMM alone.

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
- Dense matrices and synchronization-heavy triangular solves are a correctness
  baseline. Profile many-world workloads before claiming acceleration or choosing
  cuSOLVER, iterative, or sparse replacements.
- There is no persistent warm start or cross-timestep factor cache. The contact
  path does not populate the existing joint-only stage timing counters.
- Newton geometry remains float32 with origin/scale normalization; dynamics and
  ADMM use doubles. Broad phase, shape-local transforms, persistent feature IDs,
  and cross-triangle manifold reduction remain separate work.
- Restitution and joint limits are not added by this change.

## Validation

See [Steel comparison](benchmarks/steel.md) for the optimized kernels. The
following run predates the warp path.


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
