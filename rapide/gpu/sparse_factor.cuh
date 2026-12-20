#pragma once
#include "rapide/gpu/kernels.hpp"
#include <cuda_runtime.h>
#include <type_traits>

namespace rapide::gpu::detail {
template <class Scalar>
__device__ inline void apply_sparse_update(Scalar *factor, SparseUpdate u) {
  factor[u.target] -= (factor[u.left] * factor[u.inverse]) * factor[u.right];
}

// The right hand side follows the packed matrix in the update schedule.
template <class Scalar>
__device__ inline int factor_sparse(SparseWorkspace plan, Scalar *factor,
                                    Scalar threshold, bool &valid) {
  const int lane = threadIdx.x;
  int rank = 0;
  for (int k = 0; k < plan.wave_count; ++k) {
    const auto wave = plan.waves[k];
    // Fetch independent update indices while the pivot lanes compute the
    // reciprocals. Use a shorter prefetch in the SM120 float kernel.
    // Waves wider than the prefetched group use the same tail loop.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    constexpr int batch = std::is_same_v<Scalar, float> ? 4 : 7;
#else
    constexpr int batch = 7;
#endif
    const int first = wave.begin + lane;
    SparseUpdate updates[batch];
    if (wave.begin != wave.end) {
#pragma unroll
      for (int j = 0; j < batch; ++j) {
        // Keep the loads uniform on short waves. Only the lanes with a
        // real update apply it below. A terminal wave can be empty.
        updates[j] = plan.updates[min(first + 32 * j, wave.end - 1)];
      }
    }
    const auto col = plan.columns[k * max_branches + lane % max_branches];
    bool keep = false;
    if (lane < max_branches && col.end) {
      const Scalar pivot = factor[col.first];
      keep = pivot > threshold;
      valid &= finite(pivot) && pivot >= -threshold;
      factor[col.first] = keep ? Scalar(1) / pivot : 0;
    }
    rank += __popc(__ballot_sync(0xffffffffu, keep));
    __syncwarp();
    // All targets in a wave are distinct. The pivot columns and their
    // RHS entries stay read-only until the next wave.
#pragma unroll
    for (int j = 0; j < batch; ++j) {
      if (first + 32 * j < wave.end) {
        apply_sparse_update(factor, updates[j]);
      }
    }
    // A dense hub can exceed the prefetched group.
    for (int i = first + 32 * batch; i < wave.end; i += 32) {
      apply_sparse_update(factor, plan.updates[i]);
    }
    __syncwarp();
  }

  return rank;
}
} // namespace rapide::gpu::detail
