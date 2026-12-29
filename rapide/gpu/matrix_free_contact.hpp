#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/matrix_free_kernels.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail {

struct MatrixFreeContactWorkspace {
  int capacity = 0; // Reserved contact points per world (unbounded)
  int stride = 0;   // Reserved total rows per world: max(1, nb + 3 * capacity)
  int body_count = 0;

  // Per-world contact geometry and dynamic CSR incidence list (O(B + cap))
  int *c_a = nullptr;
  int *c_b = nullptr;
  double *c_mu = nullptr;
  Vector *c_jac_ang_a = nullptr;
  Vector *c_jac_ang_b = nullptr;
  Vector *c_jac_lin_b = nullptr;
  double *c_blocks = nullptr;     // Unscaled physical 3x3 W_cc (9 * cap/world)
  double *c_inv_blocks = nullptr; // Shifted scaled inverse (9 * cap/world)
  float *c_inv_blocks_f = nullptr; // FP32 shifted inverse for mixed inner PCG
  int *c_body_offsets = nullptr;  // (B + 1) per world
  int *c_body_cursor = nullptr;   // B per world
  MatrixFreeEndpoint *c_body_endpoints = nullptr; // (2 * cap) per world

  // Per-world joint unscaled/shifted blocks (only if nb > 0)
  double *j_blocks = nullptr;
  double *j_inv_blocks = nullptr;
  float *j_inv_blocks_f = nullptr;

  // Per-world coupled vectors (stride per world, strictly O(nb + 3 * cap))
  double *rhs_phys = nullptr;
  double *rhs = nullptr;
  double *scale = nullptr;
  double *diag_h = nullptr;
  double *x = nullptr;
  double *z = nullptr;
  double *dual = nullptr;
  double *pcg_work = nullptr;  // 4 * stride per world (r, z_p, p, q)
  float *pcg_work_f = nullptr; // 5 * stride per world (dx, r, z, p, q) for mixed
  double *impulses = nullptr;  // Scratch physical impulses (swapped on commit)

  // Body velocity deltas (reused for integration; allocated if nb == 0)
  Vector *dv_ang = nullptr;
  Vector *dv_lin = nullptr;
  bool owns_dv = false;

  ContactSolveReport *reports = nullptr;
  const ContactSolveReport *previous = nullptr;
  const double *previous_impulses = nullptr;
  int previous_stride = 0;
};

inline constexpr int mf_contact_warp_max_bodies = 32;
inline constexpr int mf_contact_warp_max_rows = 160; // 5 rows/lane * 32 lanes

inline std::size_t mf_contact_warp_bytes_per_warp(int body_count, int nb,
                                                  int capacity, int stride,
                                                  int block_entries,
                                                  bool revolute_only,
                                                  bool mixed_inner) {
  auto align16 = [](std::size_t v) { return (v + 15) & ~std::size_t(15); };
  // FP64 region: dv_ang_d[B], dv_lin_d[B], buf_d[stride]
  std::size_t d_bytes =
      static_cast<std::size_t>(2) * body_count * sizeof(Vector) +
      static_cast<std::size_t>(stride) * sizeof(double);
  d_bytes = align16(d_bytes);
  if (!mixed_inner) {
    // Pure FP64 warp fast path uses shared dv + buf_d + z_buf_d (+ int CSR)
    d_bytes += static_cast<std::size_t>(stride) * sizeof(double);
    d_bytes = align16(d_bytes);
    const std::size_t i_bytes =
        static_cast<std::size_t>(2 * capacity + body_count + 1) * sizeof(int) +
        static_cast<std::size_t>(2 * capacity) * sizeof(MatrixFreeEndpoint);
    return align16(d_bytes + i_bytes);
  }
  // Mixed-precision warp fast path stages FP32 Jacobians, inv_blocks, scale,
  // and PCG scratch inside per-warp shared memory!
  std::size_t f_bytes =
      static_cast<std::size_t>(2) * body_count * sizeof(VectorF) +
      static_cast<std::size_t>(revolute_only ? 2 : 3) * nb * sizeof(VectorF) +
      static_cast<std::size_t>(9) * capacity * sizeof(VectorF) +
      static_cast<std::size_t>(4) * stride * sizeof(float) + // scale, p, r, z
      static_cast<std::size_t>(block_entries + 9 * capacity) * sizeof(float);
  f_bytes = align16(f_bytes);
  const std::size_t i_bytes =
      static_cast<std::size_t>(2 * capacity + body_count + 1) * sizeof(int) +
      static_cast<std::size_t>(2 * capacity) * sizeof(MatrixFreeEndpoint);
  return align16(d_bytes + f_bytes + i_bytes);
}

cudaError_t launch_matrix_free_contact_step(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, const double *state, const double *forces, double *next,
    std::size_t worlds, Vector gravity, double dt, DeviceContactBatch contacts,
    ContactSolverOptions options, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure, cudaStream_t stream,
    cudaEvent_t *events, int &event_count);

} // namespace rapide::gpu::detail
