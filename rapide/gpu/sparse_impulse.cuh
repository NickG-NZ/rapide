#pragma once
#include "rapide/gpu/kernels.hpp"

namespace rapide::gpu::detail {
// Joint-only and coupled steps share the incidence list and Jacobians,
// but keep their impulses in buffers with different world strides.
template <bool hinges, bool world_major = false>
__device__ inline void
accumulate_joint_impulses(const JointWorkspace &ws, std::size_t world,
                          std::size_t body, int rows, const double *impulses,
                          Vector &angular, Vector &linear,
                          const Vector *jac = nullptr) {
  for (int k = ws.sparse.body_offsets[body];
       k < ws.sparse.body_offsets[body + 1]; ++k) {
    const int endpoint = ws.sparse.endpoints[k];
    const int j = endpoint / 2;
    const bool left = !(endpoint & 1);
    const auto *p = impulses + j;
    if constexpr (hinges) {
      const Vector impulse{p[0], p[1], p[2]};
      linear = left ? linear - impulse : linear + impulse;
#pragma unroll
      for (int t = 0; t < 5; ++t) {
        const auto v = world_major ? jac[j + t + (left ? 0 : rows)]
                                   : ws.jacobian.load(world, j + t, !left);
        angular = angular + v * p[t];
      }
    } else {
      angular = angular + ws.jacobian.load(world, j, !left) * p[0];
      const auto impulse = ws.jacobian.direction(world, j, rows) * p[0];
      linear = left ? linear - impulse : linear + impulse;
    }
  }
}
} // namespace rapide::gpu::detail
