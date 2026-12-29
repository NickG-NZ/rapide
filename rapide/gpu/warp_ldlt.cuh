#pragma once
#include "rapide/gpu/math.hpp"
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
// The positive ADMM shift makes the small system positive definite.
// Eliminate one column per shuffle sweep, keeping each lane's trailing
// row in registers. Store the unit-lower factor off diagonal and D^-1
// on the diagonal so repeated right hand sides need no divisions.
template <int capacity, class Real>
__device__ __forceinline__ bool warp_ldlt(const Real *h, Real *l, int n,
                                          int stride, int pitch, Real shift,
                                          unsigned active) {
  const int lane = threadIdx.x;
  Real row[capacity];
#pragma unroll
  for (int j = 0; j < capacity; ++j) {
    row[j] = lane < n && j < n ? h[j * stride + lane] : Real(0);
    if (j == lane) {
      row[j] += lane < n ? shift : Real(1);
    }
  }
  bool valid = true;
#pragma unroll
  for (int k = 0; k < capacity; ++k) {
    const Real column = row[k];
    const Real pivot = __shfl_sync(0xffffffffu, column, k);
    // Zero inverse skips the update and forces this variable to zero
    // in both substitutions, solving the active principal submatrix.
    const Real inverse = (active & (1u << k)) ? Real(1) / pivot : Real(0);
    const Real factor = column * inverse;
    valid = valid && pivot > 0 && finite(inverse) && finite(factor);
    l[lane * pitch + k] = lane == k ? inverse : factor;
#pragma unroll
    for (int j = k + 1; j < capacity; ++j) {
      row[j] -= factor * __shfl_sync(0xffffffffu, column, j);
    }
  }
  __syncwarp();
  return __all_sync(0xffffffffu, valid);
}

// Solve L D L^T x = v with a scalar per lane.
template <class Real>
__device__ inline Real warp_solve(Real v, const Real *l, int n,
                                    int pitch) {
  const int lane = threadIdx.x;
#pragma unroll 4
  for (int k = 0; k < n; ++k) {
    const Real pivot = __shfl_sync(0xffffffffu, v, k);
    if (lane > k && lane < n) {
      v -= l[lane * pitch + k] * pivot;
    }
  }
  if (lane < n) {
    v *= l[lane * pitch + lane];
  }
#pragma unroll 4
  for (int k = n - 1; k >= 0; --k) {
    const Real pivot = __shfl_sync(0xffffffffu, v, k);
    if (lane < k) {
      v -= l[k * pitch + lane] * pivot;
    }
  }
  return v;
}

} // namespace rapide::gpu::detail
