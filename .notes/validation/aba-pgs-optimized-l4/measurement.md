# Optimizing articulated contact on the L4

2026-12-20, `codex/hybrid-aba-pgs`, starting at 04f021a. The solver is
opt-in. The measurements below use the repository's passive robot assets
with foot spheres over a plane. They do not cover controllers, joint limits,
terrain, body collision or manipulation.

## Paired ANYmal C comparison

[Paired run](https://modal.com/apps/nick-3/main/ap-hVau6rBslvfpA2fct2uVLd)
on [one L4](gpu.txt), with [this Newton revision](newton.txt), Warp 1.20.0
and NumPy 2.5.5. The [original protocol](../anymal-steel-l4/measurement.md)
and [original results](../anymal-steel-l4/summary.csv) give the baseline.
4,096 worlds, 1 ms steps, 0.6 friction, 0.01 stabilization. Rapide uses
FP64 with 1e-8 physical tolerances. Steel uses FP32 with graph replay,
kinematics reuse and restitution disabled. Both synchronize every step.
The programs run sequentially. Timings exclude history resets, JIT,
warmups, uploads and diagnostics. Trajectory timings include collision
detection. The one-point and four-point snapshots use precomputed contacts.

[Short measurements](summary.csv) give the median milliseconds per batch
step across 21 resets for snapshots or five 50-step trajectories. Tuned
ADMM changes the penalty from 1 to 0.03. Old ABA was measured on a separate
L4 run. Other columns were measured together.

| ANYmal C | Old ABA | Optimized ABA | Tuned ADMM | Steel 12 |
| --- | ---: | ---: | ---: | ---: |
| One point, first step | 1.064 | 0.894 | 2.913 | 0.743 |
| Four points, first step | 4.332 | 1.364 | 3.560 | 1.070 |
| Support, 50 steps | 4.082 | 1.321 | 2.335 | 1.145 |
| Landing, 50 steps | 3.440 | 1.265 | 2.354 | 1.022 |

The short trajectories are 3.09× and 2.72× faster than the original
articulated solver. The new path is 1.77× and 1.86× faster than tuned
ADMM in this run. Steel 12 is still 1.15× and 1.24× faster. Steel 4
penetrates 0.288 and 0.397 mm at those endpoints, missing the repository's
0.1 mm standard check. Steel 12 meets the tight short endpoint checks.
At 50 steps sampled positions differ from ABA by up to 4.25 and 13.93 µm.
The four-point snapshot takes 12 CG iterations and zero PGS sweeps. At
the end of the short trajectories ABA takes seven and six PGS sweeps.
Both cold ABA snapshots agree with the independent dense sticking solution
within 1e-12 m/s in COM velocity. Steel 12 differs by 0.383 and 0.448 mm/s.

## Sustained throughput

[Long measurements](long.csv) use a 50-step warmup and one fresh
2,000-step trajectory per case per solver. Each sample is one elapsed
batch step in ms. Contacts and Rapide residuals are downloaded outside
the timer at step 1 and every 100 steps. Steel 12 uses the same fixed
budget as in the short comparison. Landing varies initial height over
eight variants and starts at 0.12 m/s horizontal and -0.25 m/s vertical
speed. The previous matrix-free PGS stalled near step 655 in a local
landing replay. Both optimized GPU trajectories completed.

| Case | Solver | Mean | p50 | p95 | p99 | Million world-steps/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Support | ABA | 1.321 | 1.310 | 1.434 | 1.514 | 3.100 |
| Support | Steel 12 | 1.274 | 1.290 | 1.381 | 1.430 | 3.214 |
| Landing | ABA | 1.440 | 1.405 | 1.697 | 1.895 | 2.845 |
| Landing | Steel 12 | 1.279 | 1.285 | 1.373 | 1.419 | 3.203 |

ABA takes 3.7% and 12.6% more time than Steel 12. A single trajectory
does not establish run-to-run variation. Passive collapse leads to
different workloads. At the end of support Rapide has four contacts
and Steel has two. Maximum sampled endpoint link position differences
are 0.214 m and 0.577 m. Final worst foot penetrations are 0.360 and
0.370 mm for Rapide and 1.644 and 0.685 mm for Steel. Both engines
exceed the short test's 0.1 mm penetration target. The worst sampled
final joint anchor gap in support is 0.811 mm for Rapide and below
0.001 mm for Steel. Checking velocity-level constraints cannot prevent
pose drift. These results leave contact-rich accuracy and performance
on controlled trajectories open.

## Implementation and experiments

* The [cached version](cached.csv) solved eight-point G1 support in
  3.27 ms versus [111.82 ms previously](../aba-pgs-l4/block.csv).
  H1 converged in 2.83 ms after previously exhausting 2,000 sweeps.
  Both use the simultaneous sticking predictor. This is a cold snapshot
  gain, with no general 34× claim for moving robots.
* [Parallel chains](branches.csv) reduced G1 and H1 to 2.64 and 2.41 ms.
  [Per-warp PGS](branches-long.csv) still averaged 3.50 and 4.02 ms on
  long ANYmal trajectories. The [compact implementation](compact.csv)
  schedules nonlinear PGS updates across worlds for capacities 2 through
  4, keeping the contact response matrix in a transposed scratch array
  (1,248 bytes per world, allocated on demand). It also uses an in-place
  root inverse and parallel per-body validation. The long timings above
  measure the combined change.
* The [eight-world humanoid probe](compact-humanoid.csv) caught
  [two H1 failures](compact-humanoid.txt) missed by cold snapshots.
  A later change retries stalls only on five to eight active contacts.
  The paired ANYmal run predates that change. Its capacity never exceeds
  four. The final build was also timed independently on Rapide.

## Final validation

[Final L4 run](https://modal.com/apps/nick-3/main/ap-y0FSkem6MCAQ1o2twGfNhh).
After eight unsuccessful PGS sweeps with five to eight active points,
a reduced ADMM trial shares the remaining budget. The reconstructed
velocities still have to pass every original residual check. The
[humanoid probe](final-humanoid.csv) completed all 200 steps on eight
worlds for both motions of both robots. G1 used at most one PGS sweep
and no retry. H1 used at most eight PGS sweeps plus 78 redistribution
iterations in support and 147 on landing. This probes convergence only.
There is no paired Steel throughput claim for the humanoids.

[Cold support](final-articulated.csv) took 2.377 ms on G1 and 2.117 ms
on H1 for 4,096 worlds. Both used 12 predictor iterations. The large
slider batch still handles 1,725 joint and 1,035 contact rows in
31.299 ms. The [final short rerun](final-anymal.csv) measured medians
of 1.315 and 1.266 ms per step. [Long means](final-anymal-long.csv)
were 1.313 and 1.437 ms. All sampled ABA endpoint values matched the
paired build at the precision saved by the benchmark.

All [61 CUDA tests](final-cuda.txt) and [nine articulated host tests](final-articulated.txt)
passed on Modal. Local CTest passed all 21 configured targets with Coal
disabled. For follow-up work, measure controlled trajectories and
record matched contact traces to isolate solver time as the passive
poses diverge. Keep the same velocity checks and measure joint drift
and foot penetration along each trajectory.

## Reproduction

Run in the worktree with the Modal build dependencies installed. The first
two commands launch billed L4 jobs. The final two can use the archived
files directly with NumPy.

```sh
modal run -m tools.modal_anymal
modal run -m tools.modal_articulated
python tools/compare_anymal.py .notes/validation/aba-pgs-optimized-l4
python tools/compare_anymal.py --long .notes/validation/aba-pgs-optimized-l4
```
