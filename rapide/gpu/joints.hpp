#pragma once
#include "rapide/gpu/math.hpp"

#ifdef __CUDACC__
#define RAPIDE_JOINT_HD __host__ __device__
#else
#define RAPIDE_JOINT_HD
#endif

namespace rapide::gpu {
enum class ImpulseReconstruction { ThreadPerWorld, WarpPerWorld };

enum class JointSolver { Eigen, PCG };

struct JointSolverOptions {
  double baumgarte_factor = .01;
  // Relative eigenvalue cutoff on the diagonally scaled joint system.
  double rank_threshold = 1e-10;
  double velocity_tolerance = 1e-8;
  ImpulseReconstruction reconstruction = ImpulseReconstruction::WarpPerWorld;
  bool profile = false;
  JointSolver solver = JointSolver::Eigen;
  int pcg_max_iterations = 128;
  bool pcg_fallback = true;
};

struct JointSolveReport {
  // PCG does not estimate rank: -1 on a successful PCG solve.
  int rank = 0;
  int iterations = 0;
  bool used_fallback = false;
  double stabilization_error = 0;
  // Model joint order, linear rows followed by angular rows; unused tail is
  // zero.
  double impulses[32] = {};
};

namespace detail {
inline constexpr int max_joint_rows = 32;

// One descriptor per scalar constraint, with attachment offsets from the COM.
struct JointRow {
  int a, b, axis;
  bool angular, prismatic;
  Vector arm_a, arm_b;
  Quaternion frame_a, frame_b;
};

struct RowValues {
  Vector angular_a, linear_a, angular_b, linear_b;
  double residual;
};

RAPIDE_JOINT_HD inline double dot(Vector a, Vector b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

RAPIDE_JOINT_HD inline Vector basis(int axis) {
  return {axis == 0 ? 1. : 0., axis == 1 ? 1. : 0., axis == 2 ? 1. : 0.};
}

RAPIDE_JOINT_HD inline Vector logarithm(Quaternion q) {
  q = q.normalized();
  const double sign = q.w < 0 ? -1 : 1;
  const Vector v{sign * q.x, sign * q.y, sign * q.z};
  const double n = ::sqrt(v.squared_norm());
  return v * (n < 1e-10 ? 2 : 2 * ::atan2(n, sign * q.w) / n);
}

RAPIDE_JOINT_HD inline Vector inverse_left(Vector e, Vector v) {
  const double n = ::sqrt(e.squared_norm());
  const double c =
      n < 1e-5 ? 1. / 12 + n * n / 720 : (1 - .5 * n / ::tan(.5 * n)) / (n * n);
  return v - e.cross(v) * .5 + e.cross(e.cross(v)) * c;
}

// Matches maximal::assemble_constraints, including rotating prismatic axes
// and the principal-log orientation chart (discontinuous at pi).
RAPIDE_JOINT_HD inline RowValues assemble_row(const JointRow &row,
                                              const PackedBodyState &a,
                                              const PackedBodyState &b) {
  const auto qa = a.orientation * row.frame_a;
  const auto qb = b.orientation * row.frame_b;
  const auto arm_a = a.orientation.rotate(row.arm_a);
  const auto arm_b = b.orientation.rotate(row.arm_b);
  const auto d = b.position + arm_b - a.position - arm_a;
  const auto axis = basis(row.axis);
  RowValues out{};
  if (row.angular) {
    const auto e = logarithm(qa.conjugate() * qb);
    out.residual = dot(axis, e);
    // A row of inverse_left(e) * R(qa)^T, expressed as a world vector.
    Vector t{};
    for (int k = 0; k < 3; ++k) {
      t = t + basis(k) *
                  dot(axis, inverse_left(e, qa.conjugate().rotate(basis(k))));
    }
    out.angular_a = a.orientation.conjugate().rotate(t) * -1;
    out.angular_b = b.orientation.conjugate().rotate(t);
  } else {
    const auto t = row.prismatic ? qa.rotate(axis) : axis;
    out.residual = dot(t, d);
    out.linear_a = t * -1;
    out.linear_b = t;
    out.angular_a = a.orientation.conjugate().rotate(t.cross(arm_a));
    if (row.prismatic) {
      out.angular_a =
          out.angular_a + a.orientation.conjugate().rotate(t.cross(d));
    }
    out.angular_b = b.orientation.conjugate().rotate(arm_b.cross(t));
  }
  return out;
}

RAPIDE_JOINT_HD inline double mass_dot(const BodyProperties &body, Vector wa,
                                       Vector va, Vector wb, Vector vb) {
  return dot(wa, body.inverse_inertia * wb) + body.inverse_mass * dot(va, vb);
}

RAPIDE_JOINT_HD inline double delassus(const JointRow &a, const RowValues &ja,
                                       const JointRow &b, const RowValues &jb,
                                       const BodyProperties *bodies) {
  double value = 0;
  if (a.a == b.a) {
    value += mass_dot(bodies[a.a], ja.angular_a, ja.linear_a, jb.angular_a,
                      jb.linear_a);
  }
  if (a.a == b.b) {
    value += mass_dot(bodies[a.a], ja.angular_a, ja.linear_a, jb.angular_b,
                      jb.linear_b);
  }
  if (a.b == b.a) {
    value += mass_dot(bodies[a.b], ja.angular_b, ja.linear_b, jb.angular_a,
                      jb.linear_a);
  }
  if (a.b == b.b) {
    value += mass_dot(bodies[a.b], ja.angular_b, ja.linear_b, jb.angular_b,
                      jb.linear_b);
  }
  return value;
}
} // namespace detail
} // namespace rapide::gpu

#undef RAPIDE_JOINT_HD
