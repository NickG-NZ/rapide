#include "rapide/gpu/kernels.hpp"
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
__global__ void integrate_batch(const BodyProperties *bodies,
                                const double *state, const double *forces,
                                double *next, std::size_t count,
                                std::size_t worlds, Vector gravity, double dt,
                                int *failure) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const auto result =
        integrate(bodies[i / worlds], load_state(state, count, i),
                  load_force(forces, count, i), gravity, dt);
    if (!finite(result)) {
      atomicExch(failure, 1);
    }
    store_state(next, count, i, result);
  }
}

void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto needed = (count + threads - 1) / threads;
  const auto blocks = static_cast<unsigned>(needed < 65535 ? needed : 65535);
  integrate_batch<<<blocks, threads, 0, stream>>>(
      bodies, state, forces, next, count, worlds, gravity, dt, failure);
}
} // namespace rapide::gpu::detail
