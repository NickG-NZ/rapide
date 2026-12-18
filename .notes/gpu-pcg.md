# GPU PCG joint solver

Moved from `docs/development.md` on 2026-12-08: an opt-in, experimental
alternative to the default eigendecomposition joint solve of the CUDA batch
backend. The public docs describe only the default path.

Eigendecomposition remains the default. Select the experimental iterative path
on `BatchSimulator` with:

```cpp
rapide::gpu::JointSolverOptions options;
options.solver = rapide::gpu::JointSolver::PCG;
options.pcg_max_iterations = 128;
options.pcg_fallback = true;
rapide::gpu::BatchSimulator batch(model, 129, 0, options);
```

PCG uses the same assembled dense `W = J M^-1 J^T`, with its diagonal Jacobi
preconditioner implemented by solving `S W S x = S b`, then returning `p = S x`.
One warp handles each world. It starts from zero every timestep, adds no
regularization, and can solve consistent positive-semidefinite systems with
redundant rows. Each lane caches its scaled matrix row. A recursive residual
flags candidate convergence, verified with a fresh matrix product. Acceptance requires
the original physical `max(abs(W p - b))` to meet `velocity_tolerance`. Every
32 iterations it restarts from the recomputed residual to limit roundoff drift.

PCG is not rank revealing. Successful PCG reports have `rank = -1` and include
an iteration count. It does not apply `rank_threshold` or reproduce the spectral
truncation of the eigen solver; near-singular systems can therefore yield
different solutions even when both satisfy their residual checks.

With fallback enabled, any PCG failure reruns the **whole batch** through the
eigen solver before integration. This adds a scalar status read and stream
synchronization to every PCG step. Fallback reports have `used_fallback = true`,
the eigen rank, and zero PCG iterations (the unsuccessful iteration count is not
retained). If the fallback also fails, the existing whole-batch rollback applies.
Set `pcg_fallback = false` for strict PCG: failed convergence, breakdown, or
incompatible equalities reject the step directly. The `reconstruction` option
only affects eigen solves, including fallback.

For PCG, the existing profiling field `decomposition_ms` measures the iterative
solve and fallback decision (plus eigendecomposition when fallback occurs).
Physical residual checking is included in this stage. The separate
`reconstruction_ms` interval is empty except for event overhead on successful
PCG solves. Workspaces for the eigen reference/fallback are still allocated;
this first implementation optimizes solve time rather than memory consumption.

Measured L4/A100 performance and accuracy are recorded in
[the PCG comparison](benchmarks/gpu-pcg.md).
