#pragma once
#include "rapide/integration/hinge.hpp"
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
// Above 32 rows it uses the sparse schedule and retries with SparseDirect.
// Grouped hinge solves can assemble the scaled matrix in FP32. Body state,
// joint geometry, the physical acceptance test and integration stay FP64.
// Auto uses FP64 Direct through 32 rows, with per-world Eigen retry by
// default, and SparseDirect for larger systems. Select Eigen explicitly
// for minimum-norm impulses in the diagonally scaled system.
// Articulated opts into velocity ABA for forests and matrix-free contact
// PGS. It uses separate reports and does not change Auto selection.
enum class JointSolver {
  Eigen,
  PCG,
  Direct,
  MixedDirect,
  SparseDirect,
  Auto,
  MatrixFree,
  Articulated,
  // FP32 articulated factors, velocities and contact iterations. Geometry,
  // state, integration and final physical checks stay FP64. The caller
  // controls tolerance explicitly, as for Articulated.
  ArticulatedFP32
};
enum class MatrixFreePreconditioner { Diagonal, BlockJacobi, BlockSSOR };
// Set RAPIDE_GPU_JOINT_ROWS in CMake for the whole build.
#ifndef RAPIDE_GPU_JOINT_ROWS
#define RAPIDE_GPU_JOINT_ROWS 128
#endif
inline constexpr int max_joint_rows = RAPIDE_GPU_JOINT_ROWS;
inline constexpr bool wide_joints = max_joint_rows > 128;
static_assert(max_joint_rows % 32 == 0 && max_joint_rows >= 128 && max_joint_rows <= 384);
// Joints other than hinges also keep their axes in shared memory. This many
// rows fit 48 KB.
inline constexpr int max_axis_rows = 320;
inline constexpr int warp_joint_rows = 32;

struct JointSolverOptions {
  double baumgarte_factor = .01;
  // Relative eigenvalue cutoff for Eigen. Direct uses an absolute pivot
  // cutoff on the unit-diagonal scaled system. MixedDirect floors the FP32
  // pivot cutoff at 1e-4 to handle rounding in dependent rows.
  double rank_threshold = 1e-10;
  double velocity_tolerance = 1e-8;
  ImpulseReconstruction reconstruction = ImpulseReconstruction::WarpPerWorld;
  bool profile = false;
  JointSolver solver = JointSolver::Auto;
  int pcg_max_iterations = 128;
  bool pcg_fallback = true;
  // Retry only rejected worlds. MixedDirect retries in FP64. Eigen is
  // the final retry for Direct and MixedDirect through 32 rows only.
  // Disabling this rejects the entire step on the first failure.
  bool direct_fallback = true;
  HingeIntegration hinge_integration = HingeIntegration::Standard;
  // MatrixFree solver options. Storage grows linearly with bodies and rows
  // with no 128-row cap.
  MatrixFreePreconditioner matrix_free_preconditioner =
      MatrixFreePreconditioner::BlockJacobi;
  int matrix_free_max_iterations = 4000;
  double matrix_free_ssor_omega = 1.0;
  int matrix_free_block_threads = 0; // 0 selects automatically (warp/128/256)
  bool matrix_free_mixed_precision = false;
  // Benchmark-only control: assemble the dense R x R Delassus matrix and run
  // the identical strided PCG mapping against it to isolate launch mapping
  // from matrix removal. Never allocated when false.
  bool matrix_free_assembled_control = false;
};

struct JointSolveReport {
  // Accepted pivots for direct solves, including the FP32 cutoff for
  // MixedDirect. PCG does not estimate rank and reports -1 on success.
  int rank = 0;
  int iterations = 0;
  bool used_fallback = false; // Only true if this world needed a retry.
  double stabilization_error = 0;
  // Model joint order, linear rows followed by angular rows; unused tail is
  // zero.
  double impulses[max_joint_rows] = {};
};

namespace detail {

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

// One drive row, shared by all worlds; see JointDrive. A servo with both
// an effort limit and armature uses an unbounded armature row and a
// bounded servo row. The limit is infinite for unbounded rows.
struct DriveGain {
  double stiffness, damping, armature, limit;
  int drive;
  bool turns = true; // an angle, which wraps, rather than a distance

  RAPIDE_JOINT_HD double error(double position, double target) const {
    return turns ? ::remainder(position - target, 6.283185307179586)
                 : position - target;
  }
};

// rows maps each bilateral row to its entry of gains, or -1 for a hard
// row. Targets are stored by drive, then world, with the same world
// pitch as the body state. A drive row solves
// J v + impulse / k = bias with k = dt (dt stiffness + damping) + armature.
struct DriveInput {
  const DriveGain *gains = nullptr;
  const int *rows = nullptr;
  const double *targets = nullptr;
  double dt = 0;
  // Rows carry effort limits. Every bilateral row then stays in ADMM.
  bool bounded = false;
  // Stored by drive, then world, like targets. Zero follows the servo law.
  // At +1 or -1 the servo holds its effort limit in that direction, which
  // leaves a row with the armature alone and a constant servo impulse.
  signed char *clamps = nullptr;
  std::size_t pitch = 0;
  // A held servo without armature would have no row. This rotor inertia
  // keeps its row and changes the servo impulse by a negligible amount.
  static constexpr double held_inertia = 1e-9;

  RAPIDE_JOINT_HD int find(int row) const { return rows ? rows[row] : -1; }

  RAPIDE_JOINT_HD int clamp(int entry, std::size_t world) const {
    return clamps ? clamps[gains[entry].drive * pitch + world] : 0;
  }

  RAPIDE_JOINT_HD double stiffness(int entry, std::size_t world) const {
    const auto &g = gains[entry];
    if (clamp(entry, world)) {
      return g.armature > held_inertia ? g.armature : held_inertia;
    }
    return dt * (dt * g.stiffness + g.damping) + g.armature;
  }

  // Bias of a drive row at joint position and rate before this step.
  RAPIDE_JOINT_HD double bias(int entry, double angle, double rate,
                              std::size_t world, std::size_t worlds) const {
    const auto &g = gains[entry];
    if (const int held = clamp(entry, world)) {
      return rate + held * dt * g.limit / stiffness(entry, world);
    }
    const double error = g.error(angle, targets[g.drive * worlds + world]);
    return (g.armature * rate - dt * g.stiffness * error) /
           stiffness(entry, world);
  }
};

struct RowValues {
  Vector angular_a, linear_a, angular_b, linear_b;
  double residual;
};

template <class Real>
RAPIDE_JOINT_HD inline Real dot(BasicVector<Real> a, BasicVector<Real> b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

RAPIDE_JOINT_HD inline Vector basis(int axis) {
  return {axis == 0 ? 1. : 0., axis == 1 ? 1. : 0., axis == 2 ? 1. : 0.};
}

// Store each component contiguously across worlds. Endpoints have
// opposite linear axes, so one direction per row suffices. For hinges
// the direction follows from row order and needs no storage.
struct PackedJacobian {
  double *data = nullptr;
  std::size_t worlds = 0;

  RAPIDE_JOINT_HD Vector read(std::size_t world, int component) const {
    const auto i = component * worlds + world;
    return {data[i], data[i + worlds], data[i + 2 * worlds]};
  }

  RAPIDE_JOINT_HD void write(std::size_t world, int component, Vector v) {
    const auto i = component * worlds + world;
    data[i] = v.x;
    data[i + worlds] = v.y;
    data[i + 2 * worlds] = v.z;
  }

  RAPIDE_JOINT_HD Vector load(std::size_t world, int row, int side) const {
    return read(world, 6 * row + 3 * side);
  }

  RAPIDE_JOINT_HD void store(std::size_t world, int row, int side, Vector v) {
    write(world, 6 * row + 3 * side, v);
  }

  RAPIDE_JOINT_HD Vector direction(std::size_t world, int row, int rows) const {
    return read(world, 6 * rows + 3 * row);
  }

  RAPIDE_JOINT_HD void store_direction(std::size_t world, int row, int rows,
                                        Vector v) {
    write(world, 6 * rows + 3 * row, v);
  }

  // The pose bias is already included in the saved right-hand side.
  // Without stored directions the rows are hinges of hinge_rows each.
  RAPIDE_JOINT_HD RowValues expand(std::size_t world, int row,
                                  int mixed_rows = 0, int hinge_rows = 5) const {
    const auto linear = mixed_rows ? direction(world, row, mixed_rows)
                                   : basis(row % hinge_rows);
    return {load(world, row, 0), linear * -1, load(world, row, 1), linear, 0};
  }
};

// Form the body-to-world rows once for the joint's moment arms and all
// subsequent transformations of constraint axes back into body frames.
struct BodyRotation {
  Vector x, y, z;

  RAPIDE_JOINT_HD explicit BodyRotation(Quaternion q) {
    const double xx = 2 * q.x, yy = 2 * q.y, zz = 2 * q.z;
    x = {1 - (yy * q.y + zz * q.z), yy * q.x - zz * q.w, zz * q.x + yy * q.w};
    y = {yy * q.x + zz * q.w, 1 - (xx * q.x + zz * q.z), zz * q.y - xx * q.w};
    z = {zz * q.x - yy * q.w, zz * q.y + xx * q.w, 1 - (xx * q.x + yy * q.y)};
  }

  RAPIDE_JOINT_HD Vector to_world(Vector v) const {
    return {dot(x, v), dot(y, v), dot(z, v)};
  }

  RAPIDE_JOINT_HD Vector to_body(Vector v) const {
    return x * v.x + y * v.y + z * v.z;
  }
};

// For half-angle h, cot(h) = |q.w| / norm(q.xyz). Both atan2 and
// the ratio cancel the quaternion norm. Use the series near zero to avoid
// cancellation in (1 - h cot(h)) / (4 h^2).
RAPIDE_JOINT_HD inline Vector logarithm(Quaternion q, double &coefficient) {
  const double sign = q.w < 0 ? -1 : 1;
  const Vector v{sign * q.x, sign * q.y, sign * q.z};
  const double w = sign * q.w;
  const double n = ::sqrt(v.squared_norm());
  const double half = ::atan2(n, w);
  const double scale = n > 0 ? 2 * half / n : 2;
  const double theta2 = 4 * half * half;
  coefficient = theta2 < 1e-4
                    ? 1. / 12 + theta2 * (1. / 720 + theta2 / 30240)
                    : (1 - .5 * scale * w) / theta2;
  return v * scale;
}

// Pose-dependent terms shared by all rows of a physical joint.
struct JointGeometry {
  BodyRotation a, b;
  Quaternion qa;
  Vector arm_a, arm_b, gap, error;
  double coefficient = 0;

  RAPIDE_JOINT_HD JointGeometry(Quaternion first, Quaternion second)
      : a(first), b(second) {}
};

RAPIDE_JOINT_HD inline JointGeometry
joint_geometry(const JointRow &joint, const PackedBodyState &a,
               const PackedBodyState &b, bool angular) {
  JointGeometry g(a.orientation, b.orientation);
  g.qa = a.orientation * joint.frame_a;
  g.arm_a = g.a.to_world(joint.arm_a);
  g.arm_b = g.b.to_world(joint.arm_b);
  g.gap = b.position + g.arm_b - a.position - g.arm_a;
  if (angular) {
    const auto qb = b.orientation * joint.frame_b;
    g.error = logarithm(g.qa.conjugate() * qb, g.coefficient);
  }
  return g;
}

template <class Real>
RAPIDE_JOINT_HD inline Real component(BasicVector<Real> v, int axis) {
  return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
}

// For a world basis vector e, R^T(e x arm) needs only two rows of R.
// The hinge kernel unrolls the five rows, so the axis is known at compile time.
RAPIDE_JOINT_HD inline Vector hinge_moment(const BodyRotation &r, Vector arm,
                                        int axis) {
  if (axis == 0) {
    return r.z * arm.y - r.y * arm.z;
  }
  if (axis == 1) {
    return r.x * arm.z - r.z * arm.x;
  }
  return r.y * arm.x - r.x * arm.y;
}

template <bool hinge = false>
RAPIDE_JOINT_HD inline RowValues
assemble_row(const JointRow &row, const JointGeometry &g) {
  const auto axis = basis(row.axis);
  RowValues out{};
  if (row.angular) {
    out.residual = hinge ? component(g.error, row.axis) : dot(axis, g.error);
    // Apply the transpose inverse left Jacobian once to this row's axis.
    // error x axis for the frame axis x, y, or z of a drive row.
    const auto cross =
        hinge ? (row.axis == 0   ? Vector{0, g.error.z, -g.error.y}
                 : row.axis == 1 ? Vector{-g.error.z, 0, g.error.x}
                                 : Vector{g.error.y, -g.error.x, 0})
              : g.error.cross(axis);
    const auto t = g.qa.rotate(axis + cross * .5 +
                               g.error.cross(cross) * g.coefficient);
    out.angular_a = g.a.to_body(t) * -1;
    out.angular_b = g.b.to_body(t);
  } else if constexpr (hinge) {
    out.residual = component(g.gap, row.axis);
    out.linear_a = axis * -1;
    out.linear_b = axis;
    out.angular_a = hinge_moment(g.a, g.arm_a, row.axis);
    out.angular_b = hinge_moment(g.b, g.arm_b, row.axis) * -1;
  } else {
    const auto t = row.prismatic ? g.qa.rotate(axis) : axis;
    out.residual = dot(t, g.gap);
    out.linear_a = t * -1;
    out.linear_b = t;
    out.angular_a = g.a.to_body(t.cross(g.arm_a));
    if (row.prismatic) {
      out.angular_a = out.angular_a + g.a.to_body(t.cross(g.gap));
    }
    out.angular_b = g.b.to_body(g.arm_b.cross(t));
  }
  return out;
}

RAPIDE_JOINT_HD inline RowValues assemble_row(const JointRow &row,
                                              const PackedBodyState &a,
                                              const PackedBodyState &b) {
  return assemble_row(row, joint_geometry(row, a, b, row.angular));
}

RAPIDE_JOINT_HD inline double mass_dot(const BodyProperties &body, Vector wa,
                                       Vector va, Vector wb, Vector vb) {
  return dot(wa, body.inverse_inertia * wb) + body.inverse_mass * dot(va, vb);
}

template <class Endpoints>
RAPIDE_JOINT_HD inline double delassus(const Endpoints &a, const RowValues &ja,
                                       const Endpoints &b, const RowValues &jb,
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
