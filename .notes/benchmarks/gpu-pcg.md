# Optional GPU PCG comparison

Measured on Modal on 2026-12-02 UTC (2026-12-01 Pacific). The benchmark uses
spatial four-bars with 20 redundant rows (rank 17), double precision, a 1 ms
simulation timestep, and Baumgarte factor 0.2. Each configuration runs three
50-step trials after 10 warmup steps. PCG starts from zero each step, uses
Jacobi scaling and at most 128 iterations, and checks the physical residual
against the same 1e-8 velocity tolerance as the eigen path.

Eigendecomposition remains the default; PCG is opt-in. PCG avoids decomposition
but does not report rank or apply an eigenvalue cutoff. This result is evidence
for the tested small joint systems, not a guarantee for arbitrary ill-conditioned
mechanisms. The tested strict PCG trajectories passed without fallback, including
four-bars initialized at angles 0.7, 0.01, and 0.0001 radians. Forced iteration
exhaustion triggered fallback, while inconsistent redundant constraints failed
both methods and preserved the batch state.

Both GPUs passed 19,387 CUDA assertions and 9,942 packing/assembly assertions
before these benchmark runs. A final expanded L4 run passed 19,451 CUDA
assertions, adding zero-RHS, all-joint-layout, and 32-row PCG coverage.
Every benchmark trajectory was also compared to
the CPU maximal Baumgarte reference. The largest state comparison error was
1.24e-9 for PCG versus 2.27e-13 for eigen; both passed the 1e-8 limit. PCG is
therefore less accurate in these measurements, even though it meets the
configured acceptance criteria.

All times below are median milliseconds for **50 timesteps**, including one
state/force upload and final state download. GPU construction is excluded.
The eigen column uses warp reconstruction. PCG includes automatic fallback
checking; strict PCG disables fallback and its extra status synchronization.

| GPU | Worlds | Eigen warp | PCG | Strict PCG | Eigen / PCG time |
| --- | ---: | ---: | ---: | ---: | ---: |
| L4 | 1 | 38.65 | 8.32 | 7.66 | 4.65× |
| L4 | 16 | 42.34 | 10.47 | 9.63 | 4.04× |
| L4 | 128 | 114.95 | 11.73 | 10.70 | 9.80× |
| L4 | 1,024 | 603.68 | 38.42 | 37.70 | 15.71× |
| L4 | 4,096 | 2349.85 | 135.31 | 134.26 | 17.37× |
| A100 | 1 | 12.25 | 7.82 | 7.11 | 1.57× |
| A100 | 16 | 13.03 | 8.25 | 7.15 | 1.58× |
| A100 | 128 | 15.67 | 8.60 | 7.63 | 1.82× |
| A100 | 1,024 | 48.25 | 11.52 | 10.55 | 4.19× |
| A100 | 4,096 | 159.10 | 26.18 | 25.38 | 6.08× |

At 4,096 worlds, PCG with fallback enabled reached 1.51 million world-steps/sec
on L4 and 7.82 million on A100. These were 17.4× and 6.1× faster than the eigen
path in the same runs. Relative to the two-worker CPU backend on each host,
PCG throughput was about 20.8× on L4 and 82.0× on A100. These CPU comparisons
include the existing CPU backend's additional final pose/velocity diagnostics.
Small batches remain sensitive to GPU launch overhead and can still favor CPU.

The profiled solve interval at 4,096 worlds dropped from about 45.35 ms to
1.76 ms per step on L4, and from 2.83 ms to 0.291 ms on A100. In PCG mode this
interval includes PCG, its physical residual check, and the fallback decision;
it is not solely arithmetic time. Stage timings use a separate instrumented
pass, while total throughput comes from uninstrumented runs. Fixed trial order,
cloud scheduling, and differing CPU hosts limit cross-run comparisons.

See [PCG options](../../docs/development.md#optional-pcg-joint-solver) and
[benchmark methodology](../../docs/development.md#gpu-joint-benchmark). The existing
`--benchmark` Modal command now includes both PCG modes. Raw data:
[L4 CSV](gpu-pcg-l4.csv), [A100 CSV](gpu-pcg-a100.csv), and
[hardware/build metadata and test logs](gpu-pcg-hardware.json).
