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

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail::articulated
