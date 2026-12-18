#pragma once
#include "rapide/gpu/math.hpp"
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
__device__ inline double warp_sum(double value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

__device__ inline double warp_max(double value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmax(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

struct WarpCGResult {
  double x;
  int iterations;
  bool valid, converged;
};

// One scaled row per lane, with zeros for unused lanes. Cache the matrix
// across all iterations. A fresh product verifies the recursive residual.
__device__ __forceinline__ WarpCGResult
warp_cg(const double *matrix, int rows, int row_stride, int column_stride,
        double b, double scale, double tolerance, int limit) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  double row[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    row[j] = lane < rows && j < rows
                 ? matrix[lane * row_stride + j * column_stride]
                 : 0.;
  }
  double x = 0, r = b, direction = b;
  double rr = warp_sum(r * r);
  bool valid =
      __all_sync(mask, finite(b) && finite(scale) && scale > 0) && finite(rr);
  int iterations = 0;
  while (valid) {
    const bool restart = iterations != 0 && iterations % 32 == 0;
    if (restart || iterations == limit ||
        __all_sync(mask, fabs(r / scale) <= tolerance)) {
      double exact = b;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        exact -= row[j] * __shfl_sync(mask, x, j);
      }
      if (__all_sync(mask, fabs(exact / scale) <= tolerance)) {
        return {x, iterations, true, true};
      }
      if (iterations == limit) {
        break;
      }
      direction = r = exact;
      rr = warp_sum(r * r);
    }
    double ad = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      ad += row[j] * __shfl_sync(mask, direction, j);
    }
    const double curvature = warp_sum(direction * ad);
    if (!finite(curvature) || curvature <= 0 || rr <= 0) {
      valid = false;
      break;
    }
    const double alpha = rr / curvature;
    x += alpha * direction;
    r -= alpha * ad;
    ++iterations;
    const double next_rr = warp_sum(r * r);
    valid = __all_sync(mask, finite(x) && finite(r)) && finite(next_rr);
    direction = r + (next_rr / rr) * direction;
    rr = next_rr;
  }
  return {x, iterations, valid, false};
}
} // namespace rapide::gpu::detail
