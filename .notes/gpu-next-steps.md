# GPU backend working notes

Updated 2026-12-18. These are implementation status and planning notes, not
public product documentation.

## Current baseline

- CUDA supports batched free bodies and bilateral joints with Baumgarte stabilization.
- The dense joint path currently has a 32-row implementation limit.
- Eigendecomposition is the default. Optional PCG has physical residual checks,
  explicit unknown rank, and whole-batch eigen fallback.
- The optional [direct solvers](performance.md) check all physical rows
  in FP64. At 4,096 tilted four-bars, Direct reached 9.42M world-steps/s
  and MixedDirect reached 14.76M/s using FP32 factors and one correction
  from the FP64 residual. MixedDirect can retry with Direct, then Eigen.
- The optional [GPU ADMM timestep](gpu-admm.md) couples joints and contacts,
  including Coulomb friction and Baumgarte stabilization, with 128 total rows.
- A separate [native Newton narrow-phase prototype](newton-contact-prototype.md)
  evaluates geometry reuse. The [convex/mesh extension](newton-complex-contacts.md)
  queries exported GPU batch poses and packs contacts directly into the ADMM step.
- [PCG measurements](benchmarks/gpu-pcg.md) and
  [reconstruction measurements](benchmarks/gpu-joints.md) record the tested
  workloads, hardware, accuracy, and performance limitations.

## Next steps

- Test deferring the mixed solver's status read to the end of successful
  steps. The [paired run](performance.md) measured 84.5 µs for the solve
  and retry decision vs 71.6 µs with retries disabled. Keep the FP64 checks
  and whole-batch rollback. Measure both the common case and the cost when
  only a few worlds need a retry. Vary angles and mass ratios near singularities.
- Prediction and row assembly take 90.5 µs. Test sharing the angular response
  between row scaling and matrix assembly to avoid computing it twice.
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
- Revisit the row limit and dense matrix storage as larger models are added.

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
