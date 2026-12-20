#pragma once
#include "rapide/gpu/articulated.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail::articulated {
struct Results {
  ArticulatedSolveReport *reports = nullptr;
  Vector *impulses = nullptr;
  int capacity = 0;
};

void launch(Step step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, int *failure,
            cudaStream_t stream);
} // namespace rapide::gpu::detail::articulated
