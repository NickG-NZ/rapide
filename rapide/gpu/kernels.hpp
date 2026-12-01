#pragma once
#include "rapide/gpu/math.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail {
void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail
