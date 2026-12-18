# End-to-end GPU contact benchmark

2026-12-03. Working performance measurements, not a general speedup claim.

The [4,096-world follow-up](../performance.md) includes the optional
warm start. The measurements below preserve the original baseline.

## Reproduction

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --benchmark --output-dir build/modal-contact-benchmark
```

The native target is `gpu_contact_benchmark` in `examples/newton_contacts`.
Requires the optional CUDA and Newton build flags, as used by the Modal image.

## Method

One unit-mass, unit-side box per independent world falls onto a two-triangle
floor. There is one explicit body pair per world and no broad phase or joints.
Newton supplies convex/mesh manifolds directly on the GPU; packing, ADMM with
Baumgarte stabilization, and pose integration follow without downloading states
or contacts. Final diagnostics and state downloads are outside timing.

World counts: 1, 64, 256, 1024, 4096. Friction coefficients: 0 and 0.6. Each case
has three fresh-state trials. Initial height is 0.6 + 0.001*(world modulo 17) m,
and horizontal speed is 0.2 m/s. Each trial advances 20 untimed steps followed by
200 measured steps at dt=0.005 s. Thus timing includes impact and settling, not
just a stationary solve. The 1-world case contains only the first initial height;
larger cases repeat the 17-height population approximately evenly.

Solver settings: contact Baumgarte 0.2, slop 1e-5 m, residual and impulse
tolerances 1e-7, maximum 10000 iterations, contact margin 0.01 m, capacity 32.
The solver reserves 96 rows per world; active rows depend on the manifold and
friction. The existing Newton cross-triangle duplicates are retained.

All timings are host steady-clock elapsed milliseconds. Pose export synchronizes
its simulator stream; collision plus packing synchronizes the query stream;
ADMM/integration synchronizes for its scalar success check. Stage times include
launch/API/synchronization overhead, and sum to the measured wall time. They
are not isolated CUDA kernel timings. Allocation, mesh construction, state
upload, the 20-step warmup, final downloads, and correctness checks are excluded.
Throughput is measured world-steps per wall-clock second, not batch steps/second.

Every step must satisfy the solver's convergence checks. Every trial additionally
checks final resting height and normal velocity, preservation of frictionless
horizontal speed, and cessation of frictional sliding. Iteration/contact columns
are explicitly final-step diagnostics, not trajectory means or maxima.

These measurements assess batching on an L4. They do not compare against a CPU
implementation, other simulators, or a GPU implementation with automatic pair
discovery. Trial order is fixed; three repetitions describe observed variation
rather than establishing statistical confidence. The L4 is not optimized for
high-throughput FP64, which this solver uses.

## L4 results

[Modal run](https://modal.com/apps/nick-3/main/ap-tRe5JjDoOrJ21zA3FEXP0F).
[Raw CSV](../validation/gpu-contact-benchmark-l4/contact-benchmark.csv),
[device details](../validation/gpu-contact-benchmark-l4/gpu.txt), and
[manifest](../validation/gpu-contact-benchmark-l4/result.json).

Median throughput across three trials, with the observed min–max range:

| Worlds | Friction | World-steps/s | Trial range | Batch step ms | Solve/integration share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 485 | 485–485 | 2.060 | 95.72% |
| 1 | 0.6 | 173 | 173–173 | 5.781 | 98.42% |
| 64 | 0 | 22,927 | 22,924–22,929 | 2.791 | 96.05% |
| 64 | 0.6 | 9,464 | 9,463–9,467 | 6.763 | 98.34% |
| 256 | 0 | 49,182 | 49,067–49,188 | 5.205 | 97.74% |
| 256 | 0.6 | 18,692 | 18,685–18,707 | 13.696 | 99.08% |
| 1,024 | 0 | 70,911 | 70,826–70,920 | 14.441 | 99.10% |
| 1,024 | 0.6 | 25,217 | 25,213–25,223 | 40.607 | 99.67% |
| 4,096 | 0 | 74,571 | 74,552–74,578 | 54.928 | 99.61% |
| 4,096 | 0.6 | 25,884 | 25,879–25,885 | 158.241 | 99.85% |

All 30 trials passed their physics checks. Maximum final height error was below
9.825e-6 m. At 4096 worlds, frictionless boxes retained approximately 0.2 m/s
horizontal speed and frictional boxes ended below 9.33e-8 m/s. The existing
CUDA suite also passed 23,983 assertions in 17 cases, plus the Newton fixtures;
the associated logs are in the same results directory.

## Interpretation and next work

- Batching substantially increases aggregate throughput, but it largely saturates
  by 1024 worlds on this workload: going to 4096 adds approximately 5.2% throughput
  without friction and 2.6% with friction. It also increases batch latency.
- At 4096 worlds, pose export plus collision/packing takes approximately 0.2–0.25
  ms per batch step, versus approximately 55 ms without friction and 158 ms with
  friction for the entire step. The combined ADMM/integration stage dominates.
  Host timings alone do not distinguish factorization, triangular solves,
  convergence checks, or integration within that stage.
- Final manifolds contain seven contacts per box (including cross-triangle
  duplicates): seven scalar rows without friction or 21 cone rows with friction.
  Final-step iterations are 125 without friction and up to 300 with friction.
  These counts are not peak impact-step iteration counts.
- Next: profile kernels within ADMM, then test persistent warm starts and manifold
  reduction against this baseline. The current cooperative dense solve has many
  block barriers, making triangular solve synchronization another candidate.
  These are hypotheses for subsequent measurements, not optimizations proved here.
- A CPU comparison remains necessary before reporting GPU-vs-CPU acceleration.
  Broader collision integration is still necessary for automatic pair discovery
  and general multi-body scenes.
