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
  int *c_body_offsets = nullptr;  // (B + 1) per world
  int *c_body_cursor = nullptr;   // B per world
  MatrixFreeEndpoint *c_body_endpoints = nullptr; // (2 * cap) per world

  // Per-world joint unscaled/shifted blocks (only if nb > 0)
  double *j_blocks = nullptr;
  double *j_inv_blocks = nullptr;

  // Per-world coupled vectors (stride per world, strictly O(nb + 3 * cap))
  double *rhs_phys = nullptr;
  double *rhs = nullptr;
  double *scale = nullptr;
  double *diag_h = nullptr;
  double *x = nullptr;
  double *z = nullptr;
  double *dual = nullptr;
  double *pcg_work = nullptr; // 4 * stride per world (r, z_p, p, q)
  double *impulses = nullptr; // Scratch physical impulses (swapped on commit)

  // Body velocity deltas (reused for integration; allocated if nb == 0)
  Vector *dv_ang = nullptr;
  Vector *dv_lin = nullptr;
  bool owns_dv = false;

  ContactSolveReport *reports = nullptr;
  const ContactSolveReport *previous = nullptr;
  const double *previous_impulses = nullptr;
  int previous_stride = 0;
};

cudaError_t launch_matrix_free_contact_step(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, const double *state, const double *forces, double *next,
    std::size_t worlds, Vector gravity, double dt, DeviceContactBatch contacts,
    ContactSolverOptions options, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure, cudaStream_t stream,
    cudaEvent_t *events, int &event_count);

} // namespace rapide::gpu::detail
