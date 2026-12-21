#pragma once
#include "rapide/gpu/math.hpp"

namespace rapide::gpu {
// Rows per world in the coupled contact solve: joint rows, plus one row per
// frictionless contact or three per frictional contact. The solve gives each
// row one thread of a block, so this is also the block width, and a larger
// value slows scenes that would fit a smaller one. The default leaves room for
// 128 joint rows and 32 frictional contacts. Set it for the whole build with
// the CMake variable RAPIDE_GPU_CONTACT_ROWS; tools/contact_rows.py picks the
// value for a scene. Every translation unit must see the same value.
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
  // systems of up to 32 rows also predict sticking at previously loaded points.
  bool warm_start = true;
  // For >32 joint rows, eliminate full-rank joints before contact ADMM
  // when at most 96 rows remain and the factor and tile fit shared memory.
  bool eliminate_joints = true;
};

struct ContactSolveReport {
  // 0 converged; scratch failure diagnostics: 1 input, 2 factor, 3 ADMM, 4
  // integration.
  int status = 0;
  int rows = 0, contacts = 0, iterations = 0;
  bool cones = false, eliminated_joints = false;
  double primal_error = 0, dual_error = 0, feasibility_error = 0;
  double complementarity_error = 0, friction_error = 0, penalty = 0;
  // Joint rows first, then normal-only rows if all mu=0, otherwise n,t1,t2.
  double impulses[max_contact_solver_rows] = {};
};
} // namespace rapide::gpu
