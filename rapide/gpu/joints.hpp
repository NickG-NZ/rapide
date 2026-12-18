#pragma once
#include "rapide/gpu/math.hpp"

#ifdef __CUDACC__
#define RAPIDE_JOINT_HD __host__ __device__
#else
#define RAPIDE_JOINT_HD
#endif

namespace rapide::gpu {
enum class ImpulseReconstruction { ThreadPerWorld, WarpPerWorld };

// Direct uses unregularized symmetric elimination. Redundant rows may have
// different individual impulses from Eigen, with the same net body response.
// MixedDirect factors in float, then refines once using the double residual.
// Body states, assembly, the physical acceptance test and integration stay FP64.
enum class JointSolver { Eigen, PCG, Direct, MixedDirect };

struct JointSolverOptions {
  double baumgarte_factor = .01;
  // Relative eigenvalue cutoff for Eigen. Direct uses an absolute pivot
  // cutoff on the unit-diagonal scaled system. MixedDirect floors the FP32
  // pivot cutoff at 1e-4 to handle rounding in dependent rows.
  double rank_threshold = 1e-10;
  double velocity_tolerance = 1e-8;
  ImpulseReconstruction reconstruction = ImpulseReconstruction::WarpPerWorld;
  bool profile = false;
  JointSolver solver = JointSolver::Eigen;
  int pcg_max_iterations = 128;
  bool pcg_fallback = true;
  // Retry a rejected MixedDirect batch with Direct, then a rejected Direct
  // batch with Eigen. Disabling this rejects the step on the first failure.
  bool direct_fallback = true;
};

struct JointSolveReport {
  // Accepted pivots for direct solves, including the FP32 cutoff for
  // MixedDirect. PCG does not estimate rank and reports -1 on success.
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

// Four 5-row hinges with interactions only between neighboring hinges.
// Store the lower triangle in row order: four triangles and three squares.
struct HingeBand {
  static constexpr int rows = 20;
  static constexpr int entries = 4 * 15 + 3 * 25;

  // Map either half to its lower entry. Off-band coefficients are zero.
  RAPIDE_JOINT_HD static constexpr int index(int a, int b) {
    const int i = a > b ? a : b, j = a > b ? b : a;
    const int block = i / 5, local = i % 5;
    const int first = block == 0 ? 0 : 5 * (block - 1);
    if (i >= rows || j < first) {
      return -1;
    }
    const int prior = block == 0 ? 0 : 15 + 40 * (block - 1) + 5 * local;
    return prior + local * (local + 1) / 2 + j - first;
  }
};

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

// Pose-dependent terms shared by all rows of a physical joint.
struct JointGeometry {
  Quaternion qa;
  Vector arm_a, arm_b, gap, error;
  double coefficient;
};

RAPIDE_JOINT_HD inline JointGeometry
joint_geometry(const JointRow &joint, const PackedBodyState &a,
               const PackedBodyState &b, bool angular) {
  JointGeometry g{};
  g.qa = a.orientation * joint.frame_a;
  g.arm_a = a.orientation.rotate(joint.arm_a);
  g.arm_b = b.orientation.rotate(joint.arm_b);
  g.gap = b.position + g.arm_b - a.position - g.arm_a;
  if (angular) {
    const auto qb = b.orientation * joint.frame_b;
    g.error = logarithm(g.qa.conjugate() * qb);
    const double n = ::sqrt(g.error.squared_norm());
    g.coefficient = n < 1e-5 ? 1. / 12 + n * n / 720
                             : (1 - .5 * n / ::tan(.5 * n)) / (n * n);
  }
  return g;
}

RAPIDE_JOINT_HD inline RowValues
assemble_row(const JointRow &row, const PackedBodyState &a,
             const PackedBodyState &b, const JointGeometry &g) {
  const auto axis = basis(row.axis);
  RowValues out{};
  if (row.angular) {
    out.residual = dot(axis, g.error);
    // Apply the transpose inverse left Jacobian once to this row's axis.
    const auto cross = g.error.cross(axis);
    const auto t = g.qa.rotate(axis + cross * .5 +
                               g.error.cross(cross) * g.coefficient);
    out.angular_a = a.orientation.conjugate().rotate(t) * -1;
    out.angular_b = b.orientation.conjugate().rotate(t);
  } else {
    const auto t = row.prismatic ? g.qa.rotate(axis) : axis;
    out.residual = dot(t, g.gap);
    out.linear_a = t * -1;
    out.linear_b = t;
    out.angular_a = a.orientation.conjugate().rotate(t.cross(g.arm_a));
    if (row.prismatic) {
      out.angular_a = out.angular_a +
                      a.orientation.conjugate().rotate(t.cross(g.gap));
    }
    out.angular_b = b.orientation.conjugate().rotate(g.arm_b.cross(t));
  }
  return out;
}

RAPIDE_JOINT_HD inline RowValues assemble_row(const JointRow &row,
                                              const PackedBodyState &a,
                                              const PackedBodyState &b) {
  return assemble_row(row, a, b, joint_geometry(row, a, b, row.angular));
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
