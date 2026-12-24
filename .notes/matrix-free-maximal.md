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

## Milestone 3: GPU Parallelism, Mixed-Precision IR-PCG, Tiled Assembled Control & Contact Sticking Predictor

### Implementation
- **Warp-per-world (32-thread, 4 warps/block, zero `__syncthreads()`) bilateral & coupled-contact fast paths**:
  - Bilateral ([matrix_free_kernels.cu](../../rapide/gpu/matrix_free_kernels.cu)): `mf_solve_bilateral_warp_f64` and `mf_solve_bilateral_warp_mixed` for `B <= 32, R <= 128` (4 doubles/floats per lane in registers, staging FP32 Jacobians and 5×5 block inverses in shared memory).
  - Coupled contacts ([matrix_free_contact_kernels.cu](../../rapide/gpu/matrix_free_contact_kernels.cu)): `mf_solve_contacts_admm_warp` for `B <= 32, stride <= 160` (5 doubles/floats per lane in registers, covering `four_bar`, `anymal_c`, `h1`, and `g1` 8-sphere feet).
  - Unbounded strided block kernels (`mf_solve_bilateral_block_mixed`, `mf_solve_contacts_admm`) serve arbitrary `R > 128` / `stride > 160` with zero row caps (tested beyond 2,050 bilateral rows and 1,040 coupled frictional contact rows).
- **Register-resident FP32 5×5 SPD Cholesky block inverter** (`try_invert_spd_5x5_f` in [matrix_free.hpp](../../rapide/gpu/matrix_free.hpp)): cut G1 `mf_mixed_bjacobi` preconditioner setup **4.0×** (`0.630 → 0.158 ms` at 4,096 worlds on L4), with automatic fallback to pivoted LDLT for singular/redundant blocks.
- **Mixed-precision iterative refinement (`matrix_free_mixed_precision`) with exact unshifted FP64 certification**:
  - Outer residual and physical acceptance (`<= 1e-8`) always run in exact unscaled FP64 against the original FP64 Jacobians; FP32 inner PCG runs defect correction on scaled residuals, with seamless in-kernel FP64 matrix-free fallback on any stall or non-finite value.
- **Tiled assembled control (`matrix_free_assembled_control`)**:
  - Added `mf_assemble_dense_control` and `Assembled = true` template instantiations using the identical warp/block PCG launch mapping and identical iteration count while reading an assembled dense Delassus matrix, isolating matrix removal from launch mapping.
- **Contact-only ADMM splitting + nullspace-stabilized matrix-free sticking predictor**:
  - Switched ADMM splitting to `sigma_b = 1e-6`, `sigma_c = rho + 1e-6`, `z_b = x_b`, `dual_b = 0` so bilateral joint blocks invert only once (mathematically equivalent to matrix-free Schur elimination), fixed the bilateral warm-start screening bug (`fabs(buf_d[r])` instead of `fabs(buf_d[r] / trial_rho)`), and enabled contact-only early penalty balancing (`iteration == 4 || iteration == 8`).
  - Added a mixed-precision matrix-free sticking predictor (gated on `warm_start || sticking_predictor`, matching `rapide_default`'s `predict_sticking`) using 5×5 block-Jacobi on bilateral rows, isotropic `1.0` preconditioning on active contacts (preventing spurious opposing internal tangent forces on redundant 4-sphere feet), and a `5e-7` inner FP32 contact shift (eliminating normal twist nullspace blow-up while exact unshifted FP64 outer refinement removes the shift bias). Aborts in ~8 inner iterations on sliding/separating steps and certifies sticking steps in 1 outer iteration.

### Validation (NVIDIA L4, SM89, CUDA 12.8.1)
Raw artifacts archived in [m3-opt-l4-tests/](validation/matrix-free-maximal/m3-opt-l4-tests/), [m3-opt-l4-robots/](validation/matrix-free-maximal/m3-opt-l4-robots/), [m3-opt-l4-scale/](validation/matrix-free-maximal/m3-opt-l4-scale/), [m3-opt-l4-twist/](validation/matrix-free-maximal/m3-opt-l4-twist/), and [m3-opt-l4-contacts/](validation/matrix-free-maximal/m3-opt-l4-contacts/).

- Build: **19/19 targets compiled with 0 warnings** (`sm_80;sm_89;sm_90;sm_120`).
- `test_gpu_packing`: **23,172 assertions in 19 test cases passed**.
- `ctest -L cuda`: **1/1 passed (39.09 s, 0 skips)**; `test_cuda`: **3,487,980 assertions in 68 test cases passed** (including mixed-precision bilateral warp & 1,050/1,055-row block, tiled assembled control exact parity, G1/H1 mixed-precision contacts with sticking predictor on/off, and 1,040-row `plate_345` mixed-precision contacts).

### L4 Bilateral Results (4,096 worlds × 50 steps, exact `1e-8` FP64 certification, 0% fallback)

| Model | Rows | Sparse/Direct (ws/s) | MixedDirect (ws/s) | MF Mixed Diag (ws/s) | MF Mixed BJac (ws/s) | MF FP64 BJac vs Assembled Ctrl | MF Mem / Sparse Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| four_bar | 20 | 10.06M (Direct) | 15.79M | **8.59M** (23.5 it) | 7.68M (17 it) | 2.50M vs 2.59M (0.97×) | 21.0 / 81.5 MB (-74%) |
| fr3 | 35 | 5.52M | 10.42M | 3.79M (62.8 it) | **4.16M** (33 it) | 1.21M vs 0.84M (**1.44×**) | 31.7 / 35.7 MB (-11%) |
| anymal_c | 60 | 4.24M | 7.15M | 4.08M (34.5 it) | **4.66M** (18.6 it, **1.10× SparseDirect**) | 1.40M vs 0.63M (**2.21×**) | 48.6 / 58.4 MB (-17%) |
| inline_four (loop) | 65 | 3.36M | 4.43M | **2.90M** (33.3 it) | 2.05M (30.3 it) | 0.49M vs 0.44M (**1.12×**) | 47.7 / 65.8 MB (-28%) |
| g1_arms | 70 | 4.04M | 7.86M | **3.19M** (60.5 it) | 2.75M (49.3 it) | 0.81M vs 0.32M (**2.58×**) | 49.1 / 61.7 MB (-20%) |
| payload (loop) | 76 | 3.06M | 4.47M | **2.36M** (55.8 it) | 1.76M (43.6 it) | 0.51M vs 0.29M (**1.73×**) | 59.7 / 73.7 MB (-19%) |
| h1 | 95 | 2.84M | 4.85M | **2.18M** (77.8 it) | 1.93M (52.8 it) | 0.55M vs 0.14M (**4.00×**) | 64.3 / 84.4 MB (-24%) |
| g1 | 115 | 2.26M | 4.13M | **1.39M** (113 it) | 1.22M (82.5 it) | 0.34M vs 0.018M (**19.1×**, 92.5 vs 525.8 MB) | 75.5 / 99.8 MB (-24%) |

- **Tiled Assembled Control conclusion**: Using the exact same warp PCG loop and iteration count, matrix-free outperforms assembled Delassus PCG by **1.44× (`fr3`) to 19.1× (`g1`)** while using **5.7× less memory** on `g1` (`92.5` vs `525.8 MB`), confirming that matrix removal — not only launch mapping — drives the bandwidth and memory advantage.
- **Scale sweep (>128 and >1,024 rows)**: `sliders_130..2050` scales linearly in memory (`242.8 MB` @ 1,025 → `483.1 MB` @ 2,050 = 1.99×) reaching `2.31M` → `126.2k ws/s`. On ill-conditioned 210-link open/closed chains (`1,050`/`1,055` rows), pure FP64 `mf_bjacobi` (`1.74k`/`2.06k ws/s`) outperforms `mf_mixed_bssor` (`0.61k`/`1.19k ws/s`) because global FP64 Jacobians are memory-bandwidth-bound and 210-link chains require multiple outer refinement rounds.

### L4 Coupled Contact Results (4,096 worlds × 50 steps, exact `1e-8` FP64 certification, 0% fallback)

- **Nested ADMM-PCG vs Non-nested `ProjectedTwistSweep`** ([m3-opt-l4-twist/benchmark.csv](validation/matrix-free-maximal/m3-opt-l4-twist/benchmark.csv), 256 worlds × 10 steps): ADMM-PCG decisively outperforms `ProjectedTwistSweep` at `1e-8` tolerance (`19.4×` faster on `anymal_c_support`, `2.4×` faster on `anymal_c_landing`; `ProjectedTwistSweep` failed to reach `1e-8` within 8,000 sweeps on all four `g1`/`h1` cases while ADMM converged `< 1e-8` on every case).
- **Full 4,096-world L4 Contact Sweep** ([m3-opt-l4-contacts/benchmark.csv](validation/matrix-free-maximal/m3-opt-l4-contacts/benchmark.csv)):

| Scenario | Rows | Rapide Default (ws/s) | MF ADMM Mixed (ws/s) | Outer / Inner Iters | Fallback | Max Residual | Pose Err vs Rapide | MF Mem / Rapide Mem |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| anymal_c_support | 72 | 1.78M | **623k** (6.63 ms p50) | 1 / 74 | 0% | `9.8e-11` | `1.8e-11 m` | 137.5 / 169.3 MB (-19%) |
| anymal_c_landing | 72 | 1.77M | **690k** (6.84 ms p50) | 1 / 76 | 0% | `2.2e-10` | `1.1e-11 m` | 137.5 / 169.3 MB (-19%) |
| g1_support | 139 | 956k | **352k** (12.0 ms p50) | 1 / 147 | 0% | `3.7e-10` | `3.1e-11 m` | 240.4 / 452.2 MB (-47%) |
| g1_landing | 139 | 953k | **390k** (11.9 ms p50) | 1 / 142 | 0% | `1.1e-9` | `1.6e-11 m` | 240.4 / 452.2 MB (-47%) |
| h1_support | 119 | 982k | **320k** (12.6 ms p50) | 1 / 178 | 0% | `7.4e-10` | `8.2e-10 m` | 207.7 / 349.3 MB (-41%) |
| h1_landing | 119 | 1.04M | **317k** (12.5 ms p50) | 1 / 141 | 0% | `9.9e-10` | `2.3e-10 m` | 207.7 / 349.3 MB (-41%) |
| plate_345_1040 (256 w × 10) | 1040 | unsupported | **3.64k** (6.50 ms p50) | 1 / 0.53 | 0% | `9.5e-9` | n/a | 72.8 MB |
