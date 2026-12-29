#pragma once
#include "rapide/gpu/kernels.hpp"
#include "rapide/gpu/matrix_free.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail {

struct MatrixFreeWorkspace {
  int body_count = 0;
  int joint_count = 0;
  int row_count = 0;
  int block_entries = 0;
  int color_count = 0;
  bool revolute_only = true;
  bool shared_work = false; // True when PCG work vectors live in shared memory

  // Shared model topology (O(B + J), independent of worlds)
  MatrixFreeJointDesc *joints = nullptr;
  int *body_offsets = nullptr;
  MatrixFreeEndpoint *body_endpoints = nullptr;
  int *color_offsets = nullptr;
  int *color_joints = nullptr;

  // Per-world linear storage (O(B + R) per world)
  Vector *jac_ang_a = nullptr;
  Vector *jac_ang_b = nullptr;
  Vector *jac_lin_b = nullptr; // Null when revolute_only
  double *rhs = nullptr;
  double *diag_inv = nullptr;
  double *inv_blocks = nullptr; // Allocated for FP64 BlockJacobi / BlockSSOR
  float *diag_inv_f = nullptr;  // Allocated for mixed-precision Diagonal
  float *inv_blocks_f = nullptr; // Allocated for mixed-precision Block*
  float *work_f = nullptr;      // 5 * worlds * rows (x, r, z, p, q) if !warp
  double *assembled_matrix = nullptr; // Only for matrix_free_assembled_control
  double *impulses = nullptr;   // Scratch impulses (swapped on commit)
  double *work = nullptr;       // 4 * worlds * rows (r, z, p, q) if !shared_work
  Vector *dv_ang = nullptr;     // worlds * body_count
  Vector *dv_lin = nullptr;     // worlds * body_count
  JointSolveReport *reports = nullptr; // Scratch reports (swapped on commit)
};

// Maximum size eligible for the 1-warp-per-world (32-thread, zero __syncthreads)
// bilateral fast path: each lane owns up to 4 strided rows (4 * 32 = 128).
inline constexpr int mf_warp_max_bodies = 32;
inline constexpr int mf_warp_max_rows = 128;
inline constexpr int mf_warps_per_block = 4;

inline bool mf_bilateral_uses_warp(int body_count, int row_count,
                                   int block_entries, bool revolute_only,
                                   const JointSolverOptions &options) {
  if (options.matrix_free_block_threads != 0 ||
      body_count > mf_warp_max_bodies || row_count > mf_warp_max_rows) {
    return false;
  }
  if (!options.matrix_free_mixed_precision ||
      options.matrix_free_assembled_control) {
    std::size_t bytes =
        static_cast<std::size_t>(2) * body_count * sizeof(Vector) +
        static_cast<std::size_t>(options.matrix_free_preconditioner ==
                                         MatrixFreePreconditioner::Diagonal
                                     ? 1
                                     : 2) *
            row_count * sizeof(double);
    bytes = (bytes + 15) & ~std::size_t(15);
    return 2 * bytes <= 46 * 1024;
  }
  std::size_t d_bytes =
      static_cast<std::size_t>(2) * body_count * sizeof(Vector) +
      static_cast<std::size_t>(options.matrix_free_preconditioner ==
                                       MatrixFreePreconditioner::Diagonal
                                   ? 1
                                   : 2) *
          row_count * sizeof(double);
  d_bytes = (d_bytes + 15) & ~std::size_t(15);
  std::size_t f_bytes =
      static_cast<std::size_t>(2) * body_count * sizeof(VectorF) +
      static_cast<std::size_t>(revolute_only ? 2 : 3) * row_count *
          sizeof(VectorF) +
      static_cast<std::size_t>(options.matrix_free_preconditioner ==
                                       MatrixFreePreconditioner::Diagonal
                                   ? 1
                                   : 3) *
          row_count * sizeof(float) +
      static_cast<std::size_t>(options.matrix_free_preconditioner ==
                                       MatrixFreePreconditioner::Diagonal
                                   ? row_count
                                   : block_entries) *
          sizeof(float);
  const std::size_t total = (d_bytes + f_bytes + 15) & ~std::size_t(15);
  return total <= 46 * 1024;
}

// Shared-memory budget for the fast fused per-world bilateral solve.
inline constexpr std::size_t mf_shared_work_limit = 44 * 1024;
// 32 per-warp scratch slots + dedicated broadcast slot [32] (padded to 36).
inline constexpr std::size_t mf_warp_buf_doubles = 36;

inline std::size_t mf_bilateral_shared_bytes(int body_count, int row_count,
                                             int block_entries,
                                             bool revolute_only,
                                             MatrixFreePreconditioner precond,
                                             bool include_work) {
  // Warp reduction scratch (36 doubles, supports up to 1024 threads/block)
  std::size_t bytes = mf_warp_buf_doubles * sizeof(double);
  // Always keep body velocity responses in shared memory when they fit.
  bytes += static_cast<std::size_t>(2) * body_count * sizeof(Vector);
  if (include_work) {
    // x, r, z, p, q, rhs
    bytes += static_cast<std::size_t>(6) * row_count * sizeof(double);
    // jac_ang_a, jac_ang_b, and optional jac_lin_b
    bytes += static_cast<std::size_t>(revolute_only ? 2 : 3) * row_count *
             sizeof(Vector);
    if (precond == MatrixFreePreconditioner::Diagonal) {
      bytes += static_cast<std::size_t>(row_count) * sizeof(double);
    } else {
      bytes += static_cast<std::size_t>(block_entries) * sizeof(double);
    }
  }
  return bytes;
}

cudaError_t launch_matrix_free_assemble(
    const BodyProperties *bodies, const JointRow *joint_rows,
    const double *state, const double *forces, double *predicted,
    std::size_t count, std::size_t worlds, Vector gravity, double dt,
    JointSolverOptions options, MatrixFreeWorkspace ws, cudaStream_t stream,
    cudaEvent_t rows_done = nullptr);

void launch_matrix_free_solve(const BodyProperties *bodies,
                              const JointRow *joint_rows, std::size_t worlds,
                              JointSolverOptions options,
                              MatrixFreeWorkspace ws, StepStatus *failure,
                              cudaStream_t stream);

void launch_matrix_free_apply(const BodyProperties *bodies, double *next,
                              std::size_t count, std::size_t worlds, double dt,
                              MatrixFreeWorkspace ws, StepStatus *failure,
                              cudaStream_t stream);

} // namespace rapide::gpu::detail
