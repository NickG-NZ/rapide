# GPU backend working notes

Updated 2026-12-02. These are implementation status and planning notes, not
public product documentation.

## Current baseline

- CUDA supports batched free bodies and bilateral joints with Baumgarte stabilization.
- The dense joint path currently has a 32-row implementation limit.
- Eigendecomposition is the default. Optional PCG has physical residual checks,
  explicit unknown rank, and whole-batch eigen fallback.
- The batch integrator has no GPU collision detection, contact constraints,
  friction, or ADMM yet.
- A separate [native Newton narrow-phase prototype](newton-contact-prototype.md)
  evaluates geometry reuse. The [convex/mesh extension](newton-complex-contacts.md)
  can query exported GPU batch poses; contact response is not part of the integrator yet.
- [PCG measurements](benchmarks/gpu-pcg.md) and
  [reconstruction measurements](benchmarks/gpu-joints.md) record the tested
  workloads, hardware, accuracy, and performance limitations.

## Next steps

- Follow the [GPU contact research](gpu-contact-research.md) for collision-library
  options, source examples, and the proposed contact implementation sequence.
- Extend PCG validation to longer trajectories, more mechanisms, and changing
  conditioning; track iteration counts and fallback frequency.
- Add frictionless contact with batched ADMM, then friction-cone projection.
- Profile the resulting mixed joint/contact workload before choosing further
  kernel, memory-layout, or synchronization optimizations.
- Revisit the row limit and dense matrix storage as larger models are added.
