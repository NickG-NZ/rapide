# GPU backend working notes

Updated 2026-12-19. These are implementation status and planning notes, not
public product documentation.

## Current baseline

- CUDA supports batched free bodies and bilateral joints with Baumgarte stabilization.
- Auto uses Eigen through 32 rows and an FP64 sparse direct solver through
  128 rows. The [robot suite](performance.md) covers five trees, a shared
  payload and an inline-four with four closed loops. G1 uses 115 rows and
  945 packed coefficients per world. The sparse solver processes its
  115 pivots in 50 waves, with up to four independent pivots per wave.
  A failed sparse solve rolls back the batch without a dense retry.
- Optional PCG has physical residual checks,
  explicit unknown rank, and per-world Eigen fallback.
- The optional [direct solvers](performance.md) check all physical rows
  in FP64. At 4,096 tilted four-bars on an L4, the standard benchmark
  reached 10.05M world-steps/s with Direct and 16.30M/s with MixedDirect.
  MixedDirect uses FP32 factors and one correction from the FP64 residual.
  It can retry with Direct, then Eigen.
- The optional [GPU ADMM timestep](gpu-admm.md) couples joints and contacts,
  including Coulomb friction and Baumgarte stabilization, with 160 total rows.
  The G1 bench uses 115 joint rows and 24 frictional contact rows.
  Eliminating the joint block reduces the ADMM step to 24 rows.
  With warm starts enabled the warp predicts sticking on previously
  loaded points and reuses a bounded penalty from the last solve.
- A separate [native Newton narrow-phase prototype](newton-contact-prototype.md)
  evaluates geometry reuse. The [convex/mesh extension](newton-complex-contacts.md)
  queries exported GPU batch poses and packs contacts directly into the ADMM step.
- [PCG measurements](benchmarks/gpu-pcg.md) and
  [reconstruction measurements](benchmarks/gpu-joints.md) record the tested
  workloads, hardware, accuracy, and performance limitations.

## Next steps

- [Per-world retries](performance.md#per-world-joint-retries-on-2026-12-18)
  retained 96.8% of throughput for a single near-singular four-bar. Measure
  the crossover to a full retry grid for batches with many rejected worlds.
- [Matrix assembly](performance.md) now accounts for 33% of the profiled
  mixed four-bar step. Try precomputing which joint endpoints share
  moving bodies, then measure the full step with the same error checks.
- Follow the [GPU contact research](gpu-contact-research.md) for collision-library
  options, source examples, and the proposed contact implementation sequence.
- Extend PCG validation to longer trajectories, more mechanisms, and changing
  conditioning; track iteration counts and fallback frequency.
- Extend contact trajectory validation to larger mechanisms and general mesh assets.
- The [end-to-end contact benchmark](benchmarks/gpu-contacts.md) now measures
  up to 4096 worlds on L4. The [Steel comparison](benchmarks/steel.md) covers
  the small-system warp path, sticking predictor and joint PCG changes.
  The [warm-start and LDLᵀ results](performance.md) cover a seven-contact
  box. Next measure mixed joint/contact mechanisms, contact reordering,
  changing loads and longer periods of sliding.
- [Sparse update prefetch and response order](performance.md#sparse-joint-factorization-and-response-order-on-2026-12-19)
  brought G1 support to 1.81 ms in joint elimination at 4,096 worlds.
  Assembly takes 1.31 ms. The [profile](validation/joint-prefetch-l4/phases.csv)
  attributes 60% of G1 response cycles to the triangular sweeps. Test
  whether the two independent leg loads can skip more of the forward
  sweep using symbolic reach. Measure narrower update groups on short
  chains given the 0.6–0.8% joint-only FR3 slowdown.
- [Scaling during sparse assembly](performance.md#scaling-during-sparse-joint-assembly-on-2026-12-18)
  brought the G1 support contact kernel from 0.81 to 0.59 ms. Caching
  contact rows in shared memory gave little benefit. For ANYmal C the
  elimination time offset the assembly savings in that comparison.
- The [H1 load transfer predictor](performance.md#h1-contact-load-transfer-on-2026-12-18)
  reduced ADMM to 0.87 ms per batch in the 200-step landing benchmark.
  Joint elimination now takes 1.52 ms. In the [4,096-height sweep](performance.md#distinct-height-stress-test)
  ADMM still takes 2.81 ms. Use `--distinct-heights` alongside
  `--extended` in `gpu_foot_benchmark` when tuning slow grazing impacts.
  Test alternating support with a reproducible torque trace, tracking
  slip, penetration, joint closure and foot loads.

## Limitations moved from the public docs (2026-12-08)

Removed from `docs/development.md` because they describe implementation status:

- The dense joint solve has a 32 scalar row limit per world, for bounded
  per-world reconstruction storage (a backend limit, not a cuSOLVER limit).
  Matrix storage scales quadratically with rows and linearly with worlds;
  eigen workspaces are allocated for PCG when retries are enabled.
- The single-world `CudaBackend` adapter rejects hard-contact callbacks; GPU
  contacts are only available through `BatchSimulator::step_with_contacts`
  with caller-supplied device contact buffers (see [GPU ADMM](gpu-admm.md)).
  GPU collision detection exists only as the Newton prototype in
  `examples/newton_contacts/`.
- Calls synchronize the instance's CUDA stream; the interface is not
  asynchronous and does not capture CUDA graphs. A device fault may require
  recreating the batch. Instances are not safe for concurrent calls.
- The adapter uploads loads and downloads state every step, requires Baumgarte
  mode for joint models, and computes final pose/velocity diagnostics on the
  CPU. There is no post-step position projection on the GPU.
- GPU eigen uses a spectral cutoff, GPU direct counts retained pivots
  and CPU maximal uses rank-revealing QR. Rank decisions can differ near
  a singularity.
- The PCG option is documented in [GPU PCG joint solver](gpu-pcg.md).
- The Modal image builds with Coal disabled because the CUDA tests do not use
  the CPU collision pipeline.
- Benchmark caveats: the CPU backend computes full per-step pose/velocity
  diagnostics while the GPU batch path does not, so the benchmark compares the
  available APIs rather than identical kernels. CUDA-event stage timings can
  include stream idle time and instrumentation overhead, so they do not sum
  exactly to wall time. CPU hardware and cloud scheduling vary between runs.
