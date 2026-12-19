#pragma once
#include "rapide/gpu/kernels.hpp"
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
// The right hand side follows the packed matrix in the update schedule.
__device__ inline int factor_sparse(SparseWorkspace plan, double *factor,
                                    double threshold, bool &valid) {
  const int lane = threadIdx.x;
  int rank = 0;
  for (int k = 0; k < plan.wave_count; ++k) {
    const auto wave = plan.waves[k];
    bool keep = false;
    if (lane < max_branches) {
      const auto col = plan.columns[k * max_branches + lane];
      if (col.end) {
        const double pivot = factor[col.first];
        keep = pivot > threshold;
        valid &= finite(pivot) && pivot >= -threshold;
        factor[col.first] = keep ? 1 / pivot : 0;
      }
    }
    rank += __popc(__ballot_sync(0xffffffffu, keep));
    __syncwarp();
    // All targets in a wave are distinct. The pivot columns and their
    // RHS entries stay read-only until the next wave.
#pragma unroll 2
    for (int i = wave.begin + lane; i < wave.end; i += 32) {
      const auto u = plan.updates[i];
      factor[u.target] -=
          (factor[u.left] * factor[u.inverse]) * factor[u.right];
    }
    __syncwarp();
  }

  return rank;
}
} // namespace rapide::gpu::detail
