#pragma once
#include "rapide/gpu/sparse_plan.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail {
void launch_copy_pair_poses(const double *state, std::size_t count,
                            std::size_t worlds, int a, int b,
                            double *destination, cudaStream_t stream);

// The apply kernel reads the completed solve status and can independently
// report an integration failure. Both fields travel in one status transfer.
struct StepFailure {
  int solve;
  int integration;
};

struct SparseWorkspace {
  SparseColumn *columns = nullptr;
  SparseUpdate *updates = nullptr;
  int *offsets = nullptr;
  SparseTerm *terms = nullptr;
  int *body_offsets = nullptr, *endpoints = nullptr;
  // Very dense graphs can exceed the per-block shared-memory budget.
  double *scratch = nullptr;
};

struct JointWorkspace {
  SparseWorkspace sparse;
  int joint_count = 0;
  int offsets[max_joint_rows / 3 + 1] = {};
  int pair_count = 0;
  bool revolute_only = true;
  bool block_tridiagonal = false;
  bool compact_hinges = false;
  bool clear_matrix = true;
  int *pairs = nullptr;
  RowValues *rows = nullptr;
  HingeJacobian hinges;
  double *physical = nullptr;
  double *matrix = nullptr, *eigenvalues = nullptr;
  double *rhs = nullptr, *scale = nullptr, *impulses = nullptr;
  int *info = nullptr;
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
cudaError_t
launch_joint_solution(const BodyProperties *bodies, const JointRow *joints,
                      int rows, double *next, std::size_t count,
                      std::size_t worlds, double dt, JointSolverOptions options,
                      JointWorkspace workspace, StepFailure *failure,
                      cudaStream_t stream, cudaEvent_t impulses_done = nullptr);

void launch_joint_warp(int rows, std::size_t worlds, JointSolverOptions options,
                       JointWorkspace workspace, int *failure,
                       cudaStream_t stream, JointSolver attempt);
void launch_joint_apply(const BodyProperties *bodies, const JointRow *joints,
                        int rows, double *next, std::size_t count,
                        std::size_t worlds, double dt, JointWorkspace workspace,
                        StepFailure *failure, cudaStream_t stream);

void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail
