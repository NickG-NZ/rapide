# GPU backend working notes

Updated 2026-12-03. These are implementation status and planning notes, not
public product documentation.

## Current baseline

- CUDA supports batched free bodies and bilateral joints with Baumgarte stabilization.
- The dense joint path currently has a 32-row implementation limit.
- Eigendecomposition is the default. Optional PCG has physical residual checks,
  explicit unknown rank, and whole-batch eigen fallback.
- The optional [GPU ADMM timestep](gpu-admm.md) couples joints and contacts,
  including Coulomb friction and Baumgarte stabilization, with 128 total rows.
- A separate [native Newton narrow-phase prototype](newton-contact-prototype.md)
  evaluates geometry reuse. The [convex/mesh extension](newton-complex-contacts.md)
  queries exported GPU batch poses and packs contacts directly into the ADMM step.
- [PCG measurements](benchmarks/gpu-pcg.md) and
  [reconstruction measurements](benchmarks/gpu-joints.md) record the tested
  workloads, hardware, accuracy, and performance limitations.

## Next steps

- Follow the [GPU contact research](gpu-contact-research.md) for collision-library
  options, source examples, and the proposed contact implementation sequence.
- Extend PCG validation to longer trajectories, more mechanisms, and changing
  conditioning; track iteration counts and fallback frequency.
- Extend contact trajectory validation to larger mechanisms and general mesh assets.
- The [end-to-end contact benchmark](benchmarks/gpu-contacts.md) now measures
  up to 4096 worlds on L4. ADMM/integration dominates; profile its kernels, then
  evaluate warm starts and manifold reduction before changing the linear solver.
- Revisit the row limit and dense matrix storage as larger models are added.
