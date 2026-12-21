# Fully Matrix-Free Maximal CUDA Solver — Experiment Log

Branch: `agy/matrix-free-maximal` (based on `7d918ca` / `main` `f4d39a1`).
Handover: [gpu-matrix-free-handover.md](gpu-matrix-free-handover.md).

## Milestone 1: Opt-in FP64 Bilateral Matrix-Free Solver

### Implementation
- Added explicit `JointSolver::MatrixFree` route preserving `Auto`, `Direct`, `MixedDirect`, `SparseDirect`, `Eigen`, and `PCG` fast paths untouched.
- Host/device linear-storage operator and local block inverter in [matrix_free.hpp](../../rapide/gpu/matrix_free.hpp) and host topology/coloring planner in [matrix_free_plan.hpp](../../rapide/gpu/matrix_free_plan.hpp).
- Strided block-per-world CUDA kernels in [matrix_free_kernels.hpp](../../rapide/gpu/matrix_free_kernels.hpp) and [matrix_free_kernels.cu](../../rapide/gpu/matrix_free_kernels.cu) with `Diagonal`, `BlockJacobi` (3×3/5×5/6×6 local blocks), and colored `BlockSSOR` preconditioners.
- Removed the 128-row bilateral cap on the `MatrixFree` route, added variable-length impulse downloads (`BatchSimulator::joint_impulses()`, `contact_impulses()`, `joint_row_count()`) and exact allocated-byte reporting (`BatchSimulator::workspace_bytes()`).
- Dedicated CUDA test suite in [test_cuda_matrix_free.cpp](../../test/test_cuda_matrix_free.cpp), host operator/preconditioner tests in [test_gpu_packing.cpp](../../test/test_gpu_packing.cpp), and benchmark harness in [gpu_matrix_free_benchmark.cpp](../../examples/gpu_matrix_free_benchmark.cpp).

### Validation (NVIDIA L4, SM89, CUDA 12.8.1)
Command:
```sh
modal run tools/modal_matrix_free.py --gpu L4 --tests --bench --worlds 4096 --steps 50 --mode all --output-dir build/modal-mf-m1-l4
```
Raw artifacts archived in [validation/matrix-free-maximal/m1-l4/](validation/matrix-free-maximal/m1-l4/).

- `test_gpu_packing`: **23,172 assertions in 19 test cases passed** (0 skips).
- `ctest -L cuda`: **1/1 passed (20.80 s, 0 skips)**; direct `test_cuda`: **3,469,472 assertions in 61 test cases passed**.
- Connected 210-hinge chain (1,050 rows) and 211-hinge closed redundant loop (1,055 rows) both passed exact unscaled FP64 physical residual `<= 1e-8` (actual `4.75e-9` – `4.93e-9`), matched CPU maximal reference, and verified first and last row impulse contributions via `joint_impulses()`.
- Linear storage verified: `sliders_1025` (1,024 worlds) = 209.2 MB → `sliders_2050` (1,024 worlds) = 415.9 MB (1.99× ratio for 2× rows). `chain210_1050` (256 worlds) = 47.2 MB (184 KB/world vs 8.8 MB/world for a single dense FP64 matrix).

### Baseline L4 FP64 Observations (Before Optimization)
From [m1-l4/benchmark.csv](validation/matrix-free-maximal/m1-l4/benchmark.csv) (4,096 worlds, 50 steps at 1 ms, `beta=0.2`):

| Model | Rows | SparseDirect (ws/s) | MixedDirect (ws/s) | MF Diag (ws/s, iters) | MF BlockJacobi (ws/s, iters) | MF BlockSSOR (ws/s, iters) | MF Diag Mem / Sparse Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| four_bar | 20 | 10.05M (Direct) | 16.04M | 1.56M (17) | 1.52M (15) | 1.10M (8) | 21.4 / 81.5 MB |
| fr3 | 35 | 5.52M | 10.36M | 0.64M (37) | 0.69M (30) | 0.57M (15) | 30.0 / 35.7 MB |
| anymal_c | 60 | 4.21M | 7.13M | 0.56M (32) | 0.84M (18) | 0.45M (10) | 45.7 / 58.4 MB |
| inline_four | 65 | 3.39M | 4.44M | 0.44M (26) | 0.40M (26) | 0.23M (12) | 48.7 / 65.8 MB |
| g1_arms | 70 | 3.98M | 7.75M | 0.47M (51) | 0.49M (43) | 0.42M (22) | 50.2 / 61.7 MB |
| payload | 76 | 3.06M | 4.48M | 0.37M (41) | 0.39M (35) | 0.20M (20) | 60.9 / 73.7 MB |
| h1 | 95 | 2.80M | 4.73M | 0.31M (70) | 0.38M (50) | 0.23M (25) | 65.9 / 84.4 MB |
| g1 | 115 | 2.25M | 4.02M | 0.21M (98) | 0.24M (77) | 0.15M (40) | 77.4 / 99.8 MB |
| sliders_1025 (1k w) | 1025 | unsupported | unsupported | 0.31M (4) | 0.24M (1) | 0.24M (1) | 209.2 MB |
| sliders_2050 (1k w) | 2050 | unsupported | unsupported | 0.12M (4) | 0.11M (1) | 0.12M (1) | 415.9 MB |
| chain210 (256 w) | 1050 | unsupported | unsupported | 2.03k (1642) | 1.70k (1555) | 1.46k (777) | 47.2 MB |
| chain210_loop (256 w) | 1055 | unsupported | unsupported | 2.38k (1367) | 2.04k (1272) | 1.77k (634) | 47.4 MB |

Key bottlenecks identified for Step 6 optimization:
1. **Launch mapping & barrier overhead**: 128 threads/block on 20–115 row systems leaves 70–85% of threads idle during body/joint passes and executes 8+ `__syncthreads()` per PCG iteration. A warp-per-world (32-thread) strided path for `R <= 128, B <= 32` eliminates all block barriers and increases SM world concurrency 4×.
2. **SM89/SM120 1:64 FP64:FP32 throughput**: Running pure FP64 PCG and FP64 5×5 block inversion on L4 is compute-bound by 1:64 FP64 pipes (notice `BlockJacobi` setup alone took 0.79 ms on G1). FP32 preconditioner setup/application and mixed-precision iterative refinement (FP32 inner PCG + exact FP64 physical certification + selective FP64 matrix-free fallback) directly address this while preserving exact `1e-8` FP64 physical acceptance.
3. **High-condition-number long chains**: `BlockSSOR` cuts 210-hinge chain iterations by 2.1× (1,642 → 777) but costs more FP64 flops per iteration. FP32 preconditioner/refinement and overlapping/stronger preconditioners will be tested in Step 6.

## Milestone 2: Coupled Matrix-Free Frictional Contact Solver (Unbounded >224 and >1,024 Rows)

### Implementation
- Added [matrix_free_contact.hpp](../../rapide/gpu/matrix_free_contact.hpp) and [matrix_free_contact_kernels.cu](../../rapide/gpu/matrix_free_contact_kernels.cu), wired into [batch.cpp](../../rapide/gpu/batch.cpp) and [CMakeLists.txt](../../CMakeLists.txt).
- **Zero constraint-count caps**: `reserve_matrix_free_contacts` allocates strictly linear `O(B + nb + 3 * capacity)` storage per world with no 224-row clamp and rollback-safe capacity growth (`cudaMemcpy2DAsync` preserving committed variable-length impulses).
- **Dynamic per-world contact CSR**: `mf_assemble_contacts_kernel` rebuilds only the contact body-incidence list per step (`c_body_offsets`, `c_body_endpoints`), leaving the static bilateral topology untouched, and computes unscaled local `W_jj` and 3×3 `W_cc` blocks.
- **Two matrix-free contact methods** sharing identical exact unshifted FP64 physical residual certification (`primal`, `dual`, `feasibility`, `complementarity`, `friction <= 1e-8`) and full batch rollback:
  1. `MatrixFreeContactMethod::ADMM`: coupled proximal ADMM for Coulomb (de Saxcé dual shift) and ConvexCone friction, solving `(H + (rho + proximal) I) x = v_rhs` via warm-started matrix-free PCG with exact shifted joint blocks and closed-form 3×3 shifted contact blocks, optional warm-start screening, and standard `iter % 25 == 0` penalty balancing matching `rapide::maximal::solve_contact_admm`.
  2. `MatrixFreeContactMethod::ProjectedTwistSweep`: non-nested matrix-free projected Gauss-Seidel directly on body twists (`dv = M^{-1} J^T p`) using colored parallel bilateral sweeps and sequential per-world contact cone projections with Gershgorin step bounds and fresh FP64 physical verification.
- Fixed a shared-memory race on back-to-back block reductions (`warp_buf[0]` overwritten before all warps finished reading) by writing broadcast scalars to dedicated slot `warp_buf[32]` across both [matrix_free_kernels.cu](../../rapide/gpu/matrix_free_kernels.cu) and [matrix_free_contact_kernels.cu](../../rapide/gpu/matrix_free_contact_kernels.cu).

### Validation (NVIDIA L4, SM89, CUDA 12.8.1)
Command:
```sh
modal run tools/modal_matrix_free.py --gpu L4 --tests --output-dir .notes/validation/matrix-free-maximal/m2-l4
```
Raw artifacts archived in [validation/matrix-free-maximal/m2-l4/](validation/matrix-free-maximal/m2-l4/).

- `test_gpu_packing`: **23,172 assertions in 19 test cases passed**.
- `ctest -L cuda`: **1/1 passed (77.49 s, 0 skips)**; direct `test_cuda`: **3,474,124 assertions in 65 test cases passed**.
- Verified exact CPU ADMM parity across `ADMM` and `ProjectedTwistSweep` × `Coulomb` and `ConvexCone` with redundant fixed joints, closed-loop four-bar + frictional contacts, zero-joint free-body contacts, G1 8-sphere foot support (139 coupled rows, 5 steps matching default Rapide), and a hinged plate on **345 frictional contact points = 1,040 active coupled rows (>224 and >1,024)** covering capacity growth (150 → 345), linear memory scaling, sticking and sliding Coulomb regimes, first/last row verification via `contact_impulses()`, and all 6 rollback failure modes.
