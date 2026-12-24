#pragma once
#include "rapide/gpu/math.hpp"
#include <span>
#include <vector>

namespace rapide::gpu {
// Space for 128 joint rows and 32 frictional contacts, or any combination
// of joint and active contact rows within this total.
inline constexpr int max_contact_solver_rows = 224;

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
  // 32 rows or up to 96 rows after joint elimination. Reduced frictional
  // systems of up to 32 rows predict sticking at previously loaded points.
  // Try all points when an unloaded set starts closing, or when a
  // grouped SM120 batch has no matching layout.
  bool warm_start = true;
  // For >32 joint rows, eliminate full-rank joints before contact ADMM
  // when at most 96 rows remain and the factor and tile fit shared memory.
  bool eliminate_joints = true;
  // Allow warm-started FP32 joint elimination on eligible batches.
  // Small hinge systems can also assemble the joint block in FP32.
  // ADMM and the original physical checks stay in FP64. Cold and
  // rejected worlds use FP64 elimination and the full iteration budget.
  bool mixed_elimination = true;
  // Matrix-free contact solver options (active when BatchSimulator uses
  // JointSolver::MatrixFree).
  MatrixFreeContactMethod matrix_free_method = MatrixFreeContactMethod::ADMM;
  bool matrix_free_contact_blocks = true; // Use 3x3 contact preconditioner blocks
  bool matrix_free_block_ssor = false;    // Coupled Block-SSOR inner precond
  bool matrix_free_mixed_precision = false; // FP32 defect-correction inner PCG
  int matrix_free_inner_max_iterations = 256;
  double matrix_free_inner_tolerance = 1e-10;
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
