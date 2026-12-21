#pragma once
#include "rapide/gpu/math.hpp"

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
  // systems of up to 32 rows also predict sticking at previously loaded
  // points. Grouped SM120 batches try all points if no layout matches.
  // Cached ABA/PGS screens cone-projected impulses at equal point counts.
  bool warm_start = true;
  // For >32 joint rows, eliminate full-rank joints before contact ADMM
  // when at most 96 rows remain and the factor and tile fit shared memory.
  bool eliminate_joints = true;
  // Allow warm-started FP32 joint elimination on eligible batches.
  // Small hinge systems can also assemble the joint block in FP32.
  // ADMM and the original physical checks stay in FP64. Cold and
  // rejected worlds use FP64 elimination and the full iteration budget.
  bool mixed_elimination = true;
};

struct ArticulatedSolveReport {
  // Successful simultaneous sticking predictor, otherwise zero. iterations
  // counts only projected Gauss-Seidel sweeps.
  int sticking_iterations = 0;
  // Reduced ADMM steps on stalled manifolds count toward max_iterations.
  int redistribution_iterations = 0;
  int contacts = 0, iterations = 0;
  double joint_error = 0, feasibility_error = 0;
  double complementarity_error = 0, friction_error = 0;
};

struct ContactSolveReport {
  // 0 converged; scratch failure diagnostics: 1 input, 2 factor, 3 ADMM, 4
  // integration.
  int status = 0;
  int rows = 0, contacts = 0, iterations = 0;
  bool cones = false, eliminated_joints = false;
  // The accepted elimination used FP32, or a rejected FP32 attempt was
  // retried in FP64. Iterations describe the accepted ADMM solve only.
  bool used_mixed_precision = false, used_fallback = false;
  double primal_error = 0, dual_error = 0, feasibility_error = 0;
  double complementarity_error = 0, friction_error = 0, penalty = 0;
  // Joint rows first, then normal-only rows if all mu=0, otherwise n,t1,t2.
  double impulses[max_contact_solver_rows] = {};
};
} // namespace rapide::gpu
