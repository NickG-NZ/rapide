#pragma once
#include "rapide/gpu/sparse_plan.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail {
void launch_copy_pair_poses(const double *state, std::size_t count,
                            std::size_t worlds, int a, int b,
                            double *destination, cudaStream_t stream);
void launch_copy_poses(const double *state, std::size_t count,
                       std::size_t worlds, std::size_t bodies,
                       double *destination, cudaStream_t stream);

// Only outstanding solves prevent integration. The mixed count is consumed
// on device before impulse application, without a separate status transfer.
struct StepStatus {
  int solve; // Outstanding warp rejections, or a terminal solve failure.
  int integration;
  int mixed; // Queue length for the FP64 Direct or SparseDirect retry.
};

// Grouped hinge solves can store angular rows by world, side and row
// in the existing Jacobian allocation. The body and joint descriptors
// enable FP32 matrix assembly with a matrix-free FP64 residual.
struct HingeRefinement {
  Vector *angular = nullptr;
  const BodyProperties *bodies = nullptr;
  const JointRow *joints = nullptr;
  int body_count = 0;
};

struct SparseWorkspace {
  int wave_count = 0;
  int branch_groups = 0;
  BranchPanel *branches = nullptr;
  bool scale_matrix = false; // Set on the contact launch's workspace copy.
  bool paired_contacts = false; // Interleave two scaled hinge systems.
  SparseIndex serial_rows = 0;
  SparseWave *waves = nullptr;
  SparseColumn *columns = nullptr;
  SubstitutionLane *substitutions = nullptr;
  SparseColumn *forward_paths = nullptr;
  RowCoupling *couplings = nullptr;
  SparseUpdate *updates = nullptr;
  ResidualRow *residual_rows = nullptr;
  SparseTerm *terms = nullptr;
  int *body_offsets = nullptr, *endpoints = nullptr;
  // Dense graphs store the packed factor and trailing RHS in device
  // memory when they exceed the per-block shared-memory budget.
  double *scratch = nullptr;
};

struct JointWorkspace {
  SparseWorkspace sparse;
  HingeRefinement refinement;
  int joint_count = 0;
  int offsets[max_joint_rows / 3 + 1] = {};
  int pair_count = 0;
  bool revolute_only = true;
  bool block_tridiagonal = false;
  bool compact_hinges = false;
  // Number of dense matrices whose structural zeros need initialization.
  std::size_t clear_prefix = 0;
  int *pairs = nullptr;
  RowValues *rows = nullptr;
  PackedJacobian jacobian;
  double *physical = nullptr;
  double *matrix = nullptr, *eigenvalues = nullptr;
  double *rhs = nullptr, *scale = nullptr, *impulses = nullptr;
  int *info = nullptr;
  // Each attempt reads a list of world IDs and appends only its rejections.
  // A null selection runs the full batch in model order.
  const int *selection = nullptr;
  int *rejected = nullptr;
  JointSolveReport *reports = nullptr;
};

cudaError_t launch_joint_system(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                const double *state, const double *forces,
                                double *predicted, std::size_t count,
                                std::size_t worlds, Vector gravity, double dt,
                                JointSolverOptions options,
                                JointWorkspace workspace, cudaStream_t stream,
                                cudaEvent_t rows_done = nullptr);
cudaError_t launch_dense_joint_matrix(const BodyProperties *bodies,
                                      const JointRow *joints, int rows,
                                      std::size_t worlds, JointWorkspace ws,
                                      cudaStream_t stream);
void launch_joint_solution(const BodyProperties *bodies, const JointRow *joints,
                           int rows, std::size_t active,
                           JointSolverOptions options, JointWorkspace workspace,
                           int *failure, cudaStream_t stream);
void launch_joint_warp(int rows, std::size_t worlds, JointSolverOptions options,
                       JointWorkspace workspace, StepStatus *failure,
                       cudaStream_t stream);
struct HingeTree {
  int count = 0;
  int parent[max_joint_rows / 5] = {};
  bool reversed[max_joint_rows / 5] = {};
};

void launch_hinge_projection(const JointRow *joints, HingeTree tree,
                             double *next, std::size_t count,
                             std::size_t worlds, std::size_t active,
                             StepStatus *failure, cudaStream_t stream);

void launch_joint_apply(const BodyProperties *bodies, const JointRow *joints,
                        int rows, double *next, std::size_t count,
                        std::size_t worlds, double dt, JointWorkspace workspace,
                        StepStatus *failure, cudaStream_t stream);

void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail
