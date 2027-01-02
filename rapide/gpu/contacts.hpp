#pragma once
#include "rapide/gpu/math.hpp"
#include <span>
#include <vector>

namespace rapide::gpu {
// The coupled solve counts joint rows plus one row per point if all points
// in a world are frictionless, or three per point if any has friction.
// This limit sets the largest block width. Smaller solves can use fewer
// threads. The default fits 128 joint rows and 32 frictional contacts.
// Set RAPIDE_GPU_CONTACT_ROWS in CMake for the whole build. Every translation
// unit must see the same value because it sizes ContactSolveReport.
// tools/gpu/contact_rows.py picks the smallest limit that fits a scene.
#ifndef RAPIDE_GPU_CONTACT_ROWS
#define RAPIDE_GPU_CONTACT_ROWS 224
#endif
inline constexpr int max_contact_solver_rows = RAPIDE_GPU_CONTACT_ROWS;
// A CUDA block has at most 1024 threads. The first 224 lanes hold the joint
// rows and the reduced contact system.
static_assert(max_contact_solver_rows % 32 == 0 &&
              max_contact_solver_rows >= 224 &&
              max_contact_solver_rows <= 1024,
              "RAPIDE_GPU_CONTACT_ROWS must be a multiple of 32 from 224 to 1024");

// Plain device data. Point is world-space, normal is A to B, gap < 0
// penetrates. A and B are body indices within the same world; tangential
// impulses use a deterministic orthonormal frame constructed from the normal.
struct DeviceContact {
  int a = 0, b = 0;
  detail::Vector point{}, normal{};
  double gap = 0, friction = 0;
};

struct DeviceContactBatch {
  const DeviceContact *contacts = nullptr; // world-major, capacity slots/world
  const int *counts = nullptr;             // world_count entries
  const int *status = nullptr; // required: nonzero invalidates world
  int capacity = 0;
};

enum class ContactFrictionModel { Coulomb, ConvexCone };
enum class ContactPrecision { Auto, FP64, Mixed };
enum class MatrixFreeContactMethod { ADMM, ProjectedTwistSweep };

struct ContactSolverOptions {
  double joint_baumgarte = .01;
  double contact_baumgarte = .01;
  double position_slop = 1e-8;
  double tolerance = 1e-8; // physical residual, dual change, complementarity
  double impulse_tolerance = 1e-8; // physical x/z consensus
  double penalty = 1;
  int max_iterations = 2000;
  ContactFrictionModel friction_model = ContactFrictionModel::Coulomb;
  // Seed ADMM from up to eight CG iterations on a sticking hypothesis when
  // at most 32 rows remain. Reported iterations count ADMM only.
  bool sticking_predictor = false;
  // Screen prior impulses against the current problem for systems of up to
  // 32 rows, or above that without joints or once eliminated. Reduced frictional
  // systems of up to 32 rows predict sticking at previously loaded points.
  // Try all points when an unloaded set starts closing, or when a
  // grouped SM120 batch has no matching layout.
  // Cached ABA/PGS screens cone-projected impulses at equal point counts.
  bool warm_start = true;
  // For >32 joint rows, eliminate full-rank joints before contact ADMM
  // when the factor and tile fit shared memory. Above 96 contact rows this
  // needs at most 32 degrees of freedom.
  bool eliminate_joints = true;
  // Allow mixed-precision FP32 joint elimination + FP32 warp ADMM on eligible
  // batches. Final uncondensed physical verification and fallback stay in
  // exact FP64. Set false (or precision = ContactPrecision::FP64) for pure FP64.
  bool mixed_elimination = true;
  // Precision policy for the coupled contact solver:
  // - Auto: uses hardware FP32/FP64 ratio and tolerance (pure FP64 at <1e-5 on
  //   1:2 FP64 GPUs; fused FP32 refinement at <1e-5 on low-FP64 GPUs; single-
  //   pass FP32 elimination + FP32 warp ADMM at >=1e-5 on all GPUs).
  // - FP64: strict pure FP64 everywhere.
  // - Mixed: force mixed-precision path regardless of GPU FP64 ratio.
  ContactPrecision precision = ContactPrecision::Auto;
  // Solves allowed after the first to settle which servos hold an effort
  // limit. Worlds still changing then get a solve with every joint row in
  // ADMM and the limits as bounds, starting from drive_limit_penalty. On a
  // 40 N m ANYmal C walk a penalty of 0.03 needed fewer than half the
  // iterations of 0.3 and above.
  int drive_limit_passes = 4;
  double drive_limit_penalty = .03;
  // Matrix-free contact solver options (active when BatchSimulator uses
  // JointSolver::MatrixFree).
  MatrixFreeContactMethod matrix_free_method = MatrixFreeContactMethod::ADMM;
  bool matrix_free_contact_blocks = true; // Use 3x3 contact preconditioner blocks
  bool matrix_free_block_ssor = false;    // Coupled Block-SSOR inner precond
  bool matrix_free_mixed_precision = false; // FP32 defect-correction inner PCG
  int matrix_free_inner_max_iterations = 256;
  double matrix_free_inner_tolerance = 1e-10;
  // If positive, a definitive FP64 solve that hits max_iterations accepts its
  // best per-world iterate when all physical residuals stay <= this bound,
  // instead of rolling back the whole batch. Set to 0 for strict rollback.
  double fallback_tolerance = 1e-3;
  // Per-tree static equilibrium sleeping for Articulated / ArticulatedFP32
  // multi-object scenes (CUDA Graph compatible). Passive trees sleep after
  // sleep_steps consecutive settled steps below the linear/angular speed
  // thresholds and wake immediately on external force, contact-count change,
  // or transitive contact with any awake tree.
  bool enable_sleeping = false;
  double sleep_linear_threshold = 1e-3;
  double sleep_angular_threshold = 1e-3;
  int sleep_steps = 6;
};

struct ArticulatedSolveReport {
  // Successful simultaneous sticking predictor, otherwise zero. iterations
  // counts only projected Gauss-Seidel sweeps.
  int sticking_iterations = 0;
  // Reduced ADMM steps on stalled manifolds count toward max_iterations.
  int redistribution_iterations = 0;
  int contacts = 0, iterations = 0;
  // Number of passive trees skipped in verified static equilibrium this step.
  int sleeping_trees = 0;
  // True when an ArticulatedFP32 world fell back to FP64 and succeeded.
  bool used_fallback = false;
  // True when a definitive solve accepted a bounded stall under
  // ContactSolverOptions::fallback_tolerance.
  bool accepted_fallback = false;
  // True when at least one bounded joint drive in this world is holding its
  // effort limit.
  bool saturated_drives = false;
  double joint_error = 0, feasibility_error = 0;
  double complementarity_error = 0, friction_error = 0;
};

struct ContactSolveReport {
  // 0 converged; scratch failure diagnostics: 1 input, 2 factor, 3 ADMM, 4
  // integration.
  int status = 0;
  int rows = 0, contacts = 0, iterations = 0;
  // Total inner PCG iterations across outer ADMM iterations (matrix-free path).
  int inner_iterations = 0;
  bool cones = false, eliminated_joints = false;
  // The accepted elimination used FP32, or a rejected FP32 attempt was
  // retried in FP64. Iterations describe the accepted ADMM solve only.
  bool used_mixed_precision = false, used_fallback = false;
  // True when a definitive solve accepted its best bounded iterate at
  // max_iterations under options.fallback_tolerance.
  bool accepted_fallback = false;
  // A servo of this world holds its effort limit. A drive row's impulse
  // is its servo and armature impulse together.
  bool saturated_drives = false;
  double primal_error = 0, dual_error = 0, feasibility_error = 0;
  double complementarity_error = 0, friction_error = 0, penalty = 0;
  double inner_residual = 0;
  // Joint rows first, then normal-only rows if all mu=0, otherwise n,t1,t2.
  // Truncated to max_contact_solver_rows; use BatchSimulator::contact_impulses()
  // for complete variable-length downloads beyond 224 rows.
  double impulses[max_contact_solver_rows] = {};
};

/** Complete variable-length impulse download in model order (joint rows first,
 *  then contact rows). Supports arbitrary active row counts beyond 224. */
struct ContactImpulseBatch {
  std::vector<std::size_t> offsets;
  std::vector<double> values;

  std::size_t world_count() const {
    return offsets.empty() ? 0 : offsets.size() - 1;
  }

  std::span<const double> operator[](std::size_t world) const {
    const auto begin = offsets.at(world);
    const auto end = offsets.at(world + 1);
    return std::span<const double>(values.data() + begin, end - begin);
  }
};
} // namespace rapide::gpu
