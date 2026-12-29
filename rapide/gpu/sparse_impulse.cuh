#pragma once
#include "rapide/gpu/hinge_layout.hpp"
#include "rapide/gpu/kernels.hpp"

namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE {
// Compliance of a drive row, and zero for a rigid row.
__device__ inline double row_compliance(const JointWorkspace &ws, int row,
                                        std::size_t world) {
  const int drive = ws.drives.find(row);
  return drive >= 0 ? 1 / ws.drives.stiffness(drive, world) : 0.;
}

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
      for (int t = 0; t < hinge_rows; ++t) {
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

// Recover one entry of J M^-1 J^T from the original FP64 hinge axes,
// with the compliance of a drive row on the diagonal.
__device__ inline double hinge_entry(const JointWorkspace &ws, const Vector *jac,
                                     int rows, RowCoupling pair,
                                     std::size_t world) {
  const int a = pair.p % max_joint_rows, b = pair.q % max_joint_rows;
  double w = 0;
  for (int k = 0; k < pair.count; ++k) {
    const int p = (pair.p / max_joint_rows) ^ k;
    const int q = (pair.q / max_joint_rows) ^ k;
    const auto &joint = ws.refinement.joints[a];
    const auto &body = ws.refinement.bodies[p ? joint.b : joint.a];
    w += dot(jac[a + p * rows], body.inverse_inertia * jac[b + q * rows]) +
         pair.linear * body.inverse_mass;
  }
  if constexpr (hinge_rows == 6) {
    if (a == b) {
      w += row_compliance(ws, a, world);
    }
  }
  return w;
}

// One lane per body. Callers synchronize before reading other lanes.
// A contact solve can retain the raw joint loads to add the contact
// impulses in the usual order during integration.
__device__ inline void hinge_body_response(
    const JointWorkspace &ws, int rows, const Vector *jac, const double *impulse,
    Vector *velocity, Vector *loads = nullptr) {
  const int id = threadIdx.x, count = ws.refinement.body_count;
  if (id < count) {
    const auto &body = ws.refinement.bodies[id];
    Vector angular{}, linear{};
    if (body.inverse_mass) {
      accumulate_joint_impulses<true, true>(ws, 0, id, rows, impulse, angular,
                                            linear, jac);
    }
    velocity[id] = body.inverse_inertia * angular;
    velocity[id + count] = linear * body.inverse_mass;
    if (loads) {
      loads[id] = angular;
      loads[id + count] = linear;
    }
  }
}

// Velocity of row r given the body responses to the joint impulses. A
// drive row's residual also needs row_compliance times its impulse.
__device__ inline double hinge_velocity(const HingeRefinement &ref, int rows,
                                        const Vector *jac, const Vector *velocity,
                                        int r) {
  const auto &joint = ref.joints[r];
  double v = dot(jac[r], velocity[joint.a]) +
             dot(jac[r + rows], velocity[joint.b]);
  if (r % hinge_rows < 3) {
    const auto *linear = velocity + ref.body_count;
    v += component(linear[joint.b] - linear[joint.a], r % hinge_rows);
  }
  return v;
}
} // namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE
