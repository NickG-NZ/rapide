#pragma once
#include "rapide/gpu/hinge_layout.hpp"
#include "rapide/gpu/kernels.hpp"

namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE {

// A panel stores one column per hinge row, the first of twice that
// length and each later one shorter by one. Each eight-lane group assigns
// one lane to each local row and its corresponding neighbor row. Only
// these lanes exchange registers.
static_assert(panel_rows <= lanes_per_column && lanes_per_column == 8);

__device__ inline int branch_column(int j) {
  return j * (4 * panel_rows + 1 - j) / 2;
}

// The same packed triangle is consumed by the ordinary sparse tail and
// by both refinement passes. Keep the FP64 physical matrix untouched.
template <class Scalar>
__device__ __forceinline__ int factor_branches(const SparseWorkspace &plan,
                                              Scalar *factor, Scalar *rhs,
                                              Scalar threshold, bool &valid) {
  const int lane = threadIdx.x, i = lane % lanes_per_column;
  const unsigned mask = ((1u << panel_rows) - 1) << (lane - i);
  int rank = 0;
  for (int group = 0; group < plan.branch_groups; ++group) {
    const auto p = plan.branches[group * max_branches + lane / lanes_per_column];
    bool keep = false;
    if (i < panel_rows && p.row != p.neighbor) {
      const int a = p.row, b = p.neighbor;
      auto *base = factor + p.first;
      // This lane owns row i of the two lower triangles and the full
      // intervening square. The neighbor can sort before the local rows.
      Scalar local[panel_rows]{}, cross[panel_rows]{}, neighbor[panel_rows]{};
      int diag[panel_rows], off[panel_rows - 1];
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        diag[k] = p.neighbor_first + p.width * k - k * (k - 1) / 2;
        if (k < panel_rows - 1) {
          off[k] = diag[k] + 1 + p.prefix;
        }
        const auto *col = base + branch_column(k);
        if (i >= k) {
          local[k] = col[i == k ? 0 : (a > b ? panel_rows : 0) + i - k];
        }
        cross[k] = col[(a > b ? 1 : panel_rows - k) + i];
        if (i == k) {
          neighbor[k] = factor[diag[k]];
        } else if (k < panel_rows - 1 && i > k) {
          neighbor[k] = factor[off[k] + i - k - 1];
        }
      }

      Scalar f = rhs[a + i], g = rhs[b + i];
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        const Scalar pivot = __shfl_sync(mask, local[k], k, 8);
        const Scalar inv = pivot > threshold ? Scalar(1) / pivot : Scalar(0);
        if (i == k) {
          valid &= finite(pivot) && pivot >= -threshold;
          keep = pivot > threshold;
          local[k] = inv;
        }
        const Scalar delta = __shfl_sync(mask, f, k, 8) * inv;
        if (i > k) {
          f -= delta * local[k];
        }
        g -= delta * cross[k];
#pragma unroll
        for (int j = 0; j < panel_rows; ++j) {
          if (j > k) {
            const Scalar x = __shfl_sync(mask, local[k], j, 8);
            if (i >= j) {
              local[j] -= (local[k] * inv) * x;
            }
            // Follow the scalar schedule's operand order for the square.
            if (a > b) {
              cross[j] -= (x * inv) * cross[k];
            } else {
              cross[j] -= (cross[k] * inv) * x;
            }
          }
          const Scalar y = __shfl_sync(mask, cross[k], j, 8);
          if (i >= j) {
            neighbor[j] -= (cross[k] * inv) * y;
          }
        }
      }
      rhs[a + i] = f;
      rhs[b + i] = g;
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        auto *col = base + branch_column(k);
        if (i >= k) {
          col[i == k ? 0 : (a > b ? panel_rows : 0) + i - k] = local[k];
        }
        col[(a > b ? 1 : panel_rows - k) + i] = cross[k];
        if (i == k) {
          factor[diag[k]] = neighbor[k];
        } else if (k < panel_rows - 1 && i > k) {
          factor[off[k] + i - k - 1] = neighbor[k];
        }
      }
    }
    rank += __popc(__ballot_sync(0xffffffffu, keep));
    __syncwarp();
  }
  return rank;
}

template <bool forward>
__device__ __forceinline__ void substitute_branches(const SparseWorkspace &plan,
                                                   const float *factor,
                                                   float *rhs) {
  const int lane = threadIdx.x, i = lane % lanes_per_column;
  const unsigned mask = ((1u << panel_rows) - 1) << (lane - i);
  for (int j = 0; j < plan.branch_groups; ++j) {
    const int group = forward ? j : plan.branch_groups - 1 - j;
    const auto p = plan.branches[group * max_branches + lane / lanes_per_column];
    if (i < panel_rows && p.row != p.neighbor) {
      const int a = p.row, b = p.neighbor;
      const auto *base = factor + p.first;
      const float inv = base[branch_column(i)];
      float f = rhs[a + i], g = rhs[b + i];
      float local[panel_rows]{}, cross[panel_rows]{};
      // The forward pass consumes rows, the reverse pass columns.
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        const int r = forward ? i : k, c = forward ? k : i;
        const auto *col = base + branch_column(c);
        if (r > c) {
          local[k] = col[(a > b ? panel_rows : 0) + r - c];
        }
        cross[k] = col[(a > b ? 1 : panel_rows - c) + r];
      }
      if constexpr (forward) {
#pragma unroll
        for (int k = 0; k < panel_rows; ++k) {
          const float delta = __shfl_sync(mask, f * inv, k, 8);
          if (i > k) {
            f -= local[k] * delta;
          }
          g -= cross[k] * delta;
        }
        rhs[b + i] = g;
      } else {
        float sum = 0;
#pragma unroll
        for (int k = 0; k < panel_rows; ++k) {
          sum += cross[k] * rhs[b + k];
        }
#pragma unroll
        for (int k = panel_rows - 1; k >= 0; --k) {
          const float x = __shfl_sync(mask, (f - sum) * inv, k, 8);
          if (i < k) {
            sum += local[k] * x;
          }
        }
        f = (f - sum) * inv;
      }
      rhs[a + i] = f;
    }
    __syncwarp();
  }
}
} // namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE
