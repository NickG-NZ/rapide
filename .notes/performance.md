# Maximal-coordinate GPU performance

## Rigid joint results on 2026-12-18

At 4,096 worlds, the new FP64 direct solver reached **5.87 million
world-steps/s** on the tilted four-bar. That is 3.55× the previous PCG
throughput and within a factor of 4.12 of Steel 0.4.0's direct loop solver.
The optimized PCG path also cleared the 10× target. The default remains
the eigen solver.

| Four-bar, 1 ms timestep | Batch ms/step | World-steps/s | Steel / Rapide | Max state error vs CPU |
| --- | ---: | ---: | ---: | ---: |
| Previous PCG with fallback | 2.474 | 1,655,509 | 14.62× | 1.24e-9 |
| Shared assembly, PCG with fallback | 1.369 | 2,992,811 | 8.09× | 1.24e-9 |
| Shared assembly, direct with fallback | 0.697 | 5,872,920 | 4.12× | 2.62e-13 |
| Steel 0.4.0, direct loop | 0.169 | 24,199,802 | 1× | — |

Each entry uses the median stepping time for three 50-step runs,
synchronized each step. The two new Rapide modes ran on the same L4.
The earlier baseline and Steel ran on other L4 instances.
Both engines passed the same closure and crank-angle thresholds.
Rapide also checks each body against the CPU maximal solver. Steel uses
FP32 and graph replay with three tree hinges and a closure constraint.
These numbers describe one mechanism. They do not measure jointed robots
in contact or Skild's heterogeneous benchmark.

Set `options.solver = gpu::JointSolver::Direct` on the
`gpu::JointSolverOptions` passed to `gpu::BatchSimulator`. The [benchmark
CSV](validation/direct-l4/benchmark.csv) includes transfers in its throughput
column. For comparison with Steel use 204,800,000 divided by `wall_ms` at
4,096 worlds. Including transfers, the direct run reached 5.03M/s.
See the [original comparison and commands](benchmarks/steel.md),
[device](validation/direct-l4/gpu.txt), [CUDA tests](validation/direct-l4/cuda.txt)
and [assembly tests](validation/direct-l4/packing.txt).

### Time per batch step on the new direct path

| CUDA interval | ms | Share of profiled time |
| --- | ---: | ---: |
| Predict bodies and assemble joint rows, RHS and scale | 0.133 | 19.2% |
| Fill constraint matrix | 0.148 | 21.5% |
| Eliminate, back-substitute, check physical residual and decide fallback | 0.357 | 51.8% |
| Unused eigen reconstruction interval | 0.002 | 0.3% |
| Apply impulses and integrate | 0.050 | 7.2% |

Events in a separate pass total 0.691 ms. The equivalent PCG solve interval
now takes 1.030 ms. Assembly fell from 0.773 to 0.281 ms. Both assembly
and solving still matter for closing the remaining gap.

### What changed in the joint-only timestep

Rapide already used independent body poses and twists, with hard bilateral
joints. The joint-only step solves
`J M⁻¹ Jᵀ λ = −J v_pred − β g / dt` with no compliance or diagonal shift.
The acceptance check bounds the maximum unscaled velocity residual by
1e-8, including dependent rows. Baumgarte stabilization corrects pose error
through velocity, so finite timesteps still allow some drift.

- Predict each body once. Reuse its twist through assembly and integration.
  The attachment frames and connectivity are fixed. Recompute rotated moment
  arms, gaps and orientation derivatives once per joint as the poses change.
- Precompute the lower-triangle entries of rows sharing a dynamic body.
  This mechanism evaluates 135 entries instead of 400, mirrors the result,
  and saves unscaled entries for the physical residual. The extra dense
  FP64 buffer costs 12.5 MiB at 4,096 worlds and 20 rows.
- Use one warp per world for symmetric elimination in model order with
  a 16, 24 or 32 row specialization. For a dependent row, set its free
  impulse to zero and check the original equation. Individual impulses in
  redundant systems can differ from the minimum-norm solution. The reported
  rank counts accepted scaled pivots, which can differ from the eigenvalue
  cutoff near singularities. On failure, retry the batch with eigen unless
  fallback is disabled. Failed steps leave committed state unchanged.
- The direct benchmark checked rank 17 and no fallback on the final step.
  A separate 300-step CUDA test disabled fallback throughout, with 129
  starting conditions and CPU parity to 1e-8. The joint-only row limit
  remains 32. Coupled contact steps still use iterative ADMM.


## Contact warm starts and additional checks

The last measured frictional box result is still **142,062 world-steps/s**
on L4, 22.49× behind Steel. At 4,096 worlds it would need at least
319,510 world-steps/s, or about 12.82 ms per batch, to meet the 10× goal.
The direct joint timings above exclude contacts.

The new optional `ContactSolverOptions::warm_start` uses impulses from the
last committed contact solve when the active layout matches and fits a warp.
It rescales by the current diagonal, recomputes the dual from the current
matrix, RHS and friction correction, and checks how much a projection moves
the guess. A discrepancy above 1% of the largest scaled impulse rejects the
guess and leaves the existing initialization path in place. This is a
heuristic for row slots, without geometric feature tracking. The solver
still tests consensus, dual change, feasibility, complementarity and friction
on the current problem. The default is off.

The following checks ran locally on CPU threads emulating a warp with
barriers and shuffles. They exercise the solver arithmetic only. The
additional CUDA tests and contact benchmark still need a GPU run.

- [Direct solver check](validation/host-check/loop.txt). Ran 50 steps at
  each of three angles and crank torques 0.10, 0.26 and 0.42, using the
  packed geometry and an independent CPU eigensolve. At 0.0001 rad the
  largest final position, linear velocity or angular velocity difference was
  2.43e-12. All steps retained rank 17 and passed the unscaled residual test.
- [Contact check](validation/host-check/contacts.txt). For a single contact
  with unit diagonal, tested frictionless rest, frictional rest and sliding
  at 0.2 m/s. Each converged in one iteration from the previous impulse
  at 1e-8 tolerance. A changed load with a one-iteration budget failed as
  expected (status 3). Separation returned zero impulse. This test does
  not measure the iteration count of Newton's seven-contact box.

For the L4 comparison, run the two commands on the same revision. The
benchmark CSV identifies the setting in the final column. The runner
uploads build inputs to Modal and uses billed GPU time.

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --output-dir build/modal-cold
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --warm-start --output-dir build/modal-warm
```

## Earlier PCG baseline and the instantaneous solve estimate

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
  0.839 ms, about 3× faster than that PCG baseline and still 5× Steel's
  full step time. Assembly alone costs 0.773 ms, or 4.6× Steel's step.
- **Free assembly and solve.** Subtracting all three intervals leaves
  about 0.066 ms. That would beat Steel under the same assumptions.
  With those remaining costs, assembly and solving together would
  have roughly 0.10 ms to match Steel.

These are estimates. The [benchmark](../examples/gpu_joint_benchmark.cpp)
records CUDA events in a separate pass. Those intervals sum to 2.466 ms.
Host wall time also includes the final status read and synchronization.
Fusion or a different algorithm can change several intervals at once.

## What counts as solving

The [timing code](../rapide/gpu/batch.cpp) calls the interval
`decomposition_ms` for all joint solvers. Successful preconditioned
conjugate gradient (PCG) uses diagonal scaling and **no factorization**.
The interval includes the iterations, recomputation of the unscaled
physical residual and the host decision about eigen fallback. If fallback
runs, the eigendecomposition is also inside this interval. The eigen path
measures impulse reconstruction separately. For a direct solver, count
numerical factorization and back-substitution in the cost of obtaining
impulses from an assembled system.

The original [contact benchmark](benchmarks/steel.md) groups assembly, ADMM
(including Cholesky), impulse application and integration together.
Its 99.25% combined share for the frictional box cannot identify the
cost of factorization or integration individually.

## Further optimizations

The new timing breakdown points to two useful experiments.

1. Fuse matrix assembly, elimination and the physical residual check. Try
   evaluating the residual as `J (M⁻¹ (Jᵀ λ)) − b` to eliminate the second
   dense buffer. Preserve validation of every original equation.
2. For larger mechanisms, compare sparse elimination of the maximal
   body/constraint system with tree elimination and a small loop Schur
   complement. Include an articulated landing with changing contact sets
   and track fallback frequency, memory and drift over longer trajectories.

See the [comparison and reproduction commands](benchmarks/steel.md),
[Rapide stage data](validation/steel-l4/joints/benchmark.csv) and
[Steel four-bar trials](validation/steel-l4/steel/four-bar.csv).
