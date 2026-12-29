#pragma once
#include "rapide/gpu/articulated.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail::articulated {
inline constexpr int tile_size = 12 * 13;

struct Results {
  ArticulatedSolveReport *reports = nullptr;
  Vector *impulses = nullptr;
  int capacity = 0;
};

void observe(const Node *nodes, const double *state, std::size_t worlds,
             int bodies, int joints, float *body_out, float *joint_out,
             cudaStream_t stream);
void targets(const float *input, std::size_t worlds, std::size_t count,
             double *output, int *invalid, cudaStream_t stream);

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail::articulated
