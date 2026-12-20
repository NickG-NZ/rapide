#include "rapide/gpu/articulated_kernels.hpp"
#include <cuda_runtime.h>

namespace rapide::gpu::detail::articulated {
namespace {
__global__ void advance(Step step, DeviceContactBatch contacts,
                        ContactSolverOptions options, Results scratch,
                        int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world < step.worlds &&
      !step.solve(contacts, options, scratch.impulses,
                  scratch.reports[step.world])) {
    atomicCAS(failure, 0, static_cast<int>(step.world) + 1);
  }
}
} // namespace

void launch(Step step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, int *failure,
            cudaStream_t stream) {
  constexpr int threads = 64;
  advance<<<(step.worlds + threads - 1) / threads, threads, 0, stream>>>(
      step, contacts, options, scratch, failure);
}
} // namespace rapide::gpu::detail::articulated
