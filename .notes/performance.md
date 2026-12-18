# Maximal-coordinate GPU performance

## What an instantaneous solve would save

On the 4,096-world tilted four-bar, Rapide took **2.474 ms** per batch
step and Steel 0.4.0 took **0.169 ms**. Both passed the common final
closure and crank-angle checks. These are medians of three synchronized
stepping trials on separate NVIDIA L4 instances, excluding state transfers.

“Instant linear solve” means that once the matrix and right-hand side
exist, the impulses are available for free. For an optimistic bound, also
remove the residual check and fallback decision. Hold all other work fixed.

| Rapide stage | ms per batch step | Share of profiled time |
| --- | ---: | ---: |
| Build constraint rows, predict velocities, form RHS and diagonal scaling | 0.347 | 14.1% |
| Assemble scaled dense constraint matrix | 0.425 | 17.3% |
| PCG, physical residual and fallback decision | 1.635 | 66.3% |
| Reconstruction interval, effectively empty on PCG success | 0.002 | 0.1% |
| Apply impulses and integrate bodies | 0.056 | 2.3% |

- **Free solve only.** Subtracting 1.635 from 2.474 leaves roughly
  0.839 ms, about 3× faster than current Rapide and still 5× Steel's
  full step time. Assembly alone costs 0.773 ms, or 4.6× Steel's step.
- **Free assembly and solve.** Subtracting all three intervals leaves
  about 0.066 ms. That would beat Steel under the same assumptions.
  With today's remaining costs, assembly and solving together would
  have roughly 0.10 ms to match Steel.

These are estimates. The [benchmark](../examples/gpu_joint_benchmark.cpp)
records CUDA events in a separate pass. Those intervals sum to 2.466 ms.
Host wall time also includes the final status read and synchronization.
Fusion or a different algorithm can change several intervals at once.

## What counts as solving

The [timing code](../rapide/gpu/batch.cpp) calls the interval
`decomposition_ms` for both joint solvers. Successful preconditioned
conjugate gradient (PCG) uses diagonal scaling and **no factorization**.
The interval includes the iterations, recomputation of the unscaled
physical residual and the host decision about eigen fallback. If fallback
runs, the eigendecomposition is also inside this interval. The eigen path
measures impulse reconstruction separately. For a direct solver, count
numerical factorization and back-substitution in the cost of obtaining
impulses from an assembled system.

The [contact benchmark](benchmarks/steel.md) groups assembly, ADMM
(including Cholesky), impulse application and integration together.
Its 99.25% combined share for the frictional box cannot identify the
cost of factorization or integration individually.

## Implications for the next implementation

Keep independent body poses and twists. For a fixed mechanism, precompute
which joints share dynamic bodies, the block sparsity pattern and an
elimination order. Recompute numerical coefficients as poses change.
The [current kernels](../rapide/gpu/kernels.cu) predict both bodies per
scalar row, build all 400 entries per four-bar and evaluate the pairwise
coefficients again for the final residual. Measure those costs separately.
Try predicting once per body and applying the physical residual as
`J (M⁻¹ (Jᵀ λ)) − b` while preserving the acceptance tolerance.

Compare sparse constraint-space elimination, a direct body/constraint
system and tree elimination with a small loop Schur complement. The four-bar
has 20 rows of rank 17, so handle dependent constraints explicitly.
Benchmark a fused small-system kernel too. Sparsity alone may save little
for four hinges. These are proposed experiments.

See the [comparison and reproduction commands](benchmarks/steel.md),
[Rapide stage data](validation/steel-l4/joints/benchmark.csv) and
[Steel four-bar trials](validation/steel-l4/steel/four-bar.csv).
