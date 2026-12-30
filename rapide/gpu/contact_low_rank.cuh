// The contact matrix has at most one independent direction per degree of
// freedom, six for a free body, however many points touch. With h = B B', a
// shifted solve and a Newton step need only a small dense system. Each lane
// keeps its own row of B.

// out = B' v. sums holds width / 32 * max_rank entries.
template <int width>
__device__ __forceinline__ void project(const double *basis, int rank, double v,
                                        double *sums, double *out) {
  constexpr int warps = width / warp_rows;
  const int lane = threadIdx.x, warp = lane / warp_rows;
  for (int k = 0; k < rank; ++k) {
    const double s = warp_sum(basis[k] * v);
    if (lane % warp_rows == 0) {
      sums[warp * max_rank + k] = s;
    }
  }
  __syncthreads();
  for (int k = 0; k < rank; ++k) {
    double total = 0;
    for (int w = 0; w < warps; ++w) {
      total += sums[w * max_rank + k];
    }
    out[k] = total;
  }
  __syncthreads();
}

// Pivoted Cholesky factor of h, stopped when the remaining diagonal is
// rounding. Return zero when the rank is too high to be worth using, unless
// the caller knows that it is bounded and what remains must be rounding.
// The accepted impulses are always checked against h itself.
template <int width>
__device__ __noinline__ int low_rank_basis(const double *h, int n, int stride,
                                           bool bounded, double *basis,
                                           double *pivot_row, double *scratch) {
  const int lane = threadIdx.x;
  for (int k = 0; k < max_rank; ++k) {
    basis[k] = 0;
  }
  double left = lane < n ? h[lane * stride + lane] : 0.;
  const double top = maximum<width>(left, scratch);
  const int limit = bounded ? max_rank : min(max_rank, n / 2);
  for (int k = 0; k <= limit; ++k) {
    const double peak = maximum<width>(left, scratch);
    if (!finite(peak)) {
      return 0;
    }
    if (peak <= 1e-12 * top) {
      return k;
    }
    if (k == limit) {
      return bounded ? k : 0;
    }
    scratch[lane] = left;
    __syncthreads();
    int pivot = 0;
    while (pivot + 1 < n && scratch[pivot] != peak) {
      ++pivot;
    }
    __syncthreads();
    if (lane == pivot) {
      for (int j = 0; j < k; ++j) {
        pivot_row[j] = basis[j];
      }
    }
    __syncthreads();
    if (lane < n) {
      double v = h[lane * stride + pivot];
      for (int j = 0; j < k; ++j) {
        v -= basis[j] * pivot_row[j];
      }
      v /= sqrt(peak);
      basis[k] = v;
      left = lane == pivot ? 0. : fmax(0., left - v * v);
    }
    __syncthreads();
  }
  return 0;
}

// Cholesky factor of shift I + B' B in small, rank * rank entries.
template <int width>
__device__ __noinline__ bool factor_low_rank(const double *basis, int rank,
                                             double shift, double *small,
                                             double *sums) {
  const int lane = threadIdx.x;
  double column[max_rank];
  for (int k = 0; k < rank; ++k) {
    project<width>(basis, rank, basis[k], sums, column);
    if (lane < rank) {
      small[lane * rank + k] = column[lane] + (lane == k ? shift : 0.);
    }
  }
  __syncthreads();
  bool good = true;
  if (lane < warp_rows) {
    for (int k = 0; k < rank; ++k) {
      if (lane == k) {
        small[k * rank + k] = sqrt(small[k * rank + k]);
        good = finite(small[k * rank + k]) && small[k * rank + k] > 0.;
      }
      __syncwarp();
      if (lane > k && lane < rank) {
        small[lane * rank + k] /= small[k * rank + k];
      }
      __syncwarp();
      if (lane > k && lane < rank) {
        for (int j = k + 1; j <= lane; ++j) {
          small[lane * rank + j] -= small[lane * rank + k] * small[j * rank + k];
        }
      }
      __syncwarp();
    }
  }
  return __syncthreads_and(good);
}

// Solve (B B' + shift I) x = v.
template <int width>
__device__ __noinline__ double solve_low_rank(const double *basis, int rank,
                                              double shift, const double *small,
                                              double v, double *sums) {
  double y[max_rank];
  project<width>(basis, rank, v, sums, y);
  for (int k = 0; k < rank; ++k) {
    for (int j = 0; j < k; ++j) {
      y[k] -= small[k * rank + j] * y[j];
    }
    y[k] /= small[k * rank + k];
  }
  for (int k = rank - 1; k >= 0; --k) {
    for (int j = k + 1; j < rank; ++j) {
      y[k] -= small[j * rank + k] * y[j];
    }
    y[k] /= small[k * rank + k];
  }
  double x = v;
  for (int k = 0; k < rank; ++k) {
    x -= basis[k] * y[k];
  }
  return x / shift;
}

// The Newton step of refine_sliding with h = B B'. The Jacobian is A + C B',
// where A couples only the three rows of one point, so eliminating B' delta
// leaves a system of the rank's size. small takes rank * (rank + 1) entries.
template <int width>
__device__ __noinline__ bool
refine_low_rank(const double *basis, int rank, int n, double rhs, double mu,
                double rho, double shift, double *small, double *sums,
                double &x, double *z, double *dual, double *p, double *g) {
  const int lane = threadIdx.x;
  const int first = lane < n ? lane / 3 * 3 : 0;
  const int part = lane - first;
  const bool normal = lane < n && part == 0;
  const int pitch = rank + 1;
  constexpr double sigma = .01;
  __shared__ int pivot;
  p[lane] = mu;
  __syncthreads();
  const double friction = p[first];
  __syncthreads();
  struct State {
    double g, error, pn, u1, u2, t, mag;
    bool active, slip;
  };
  double y[max_rank];
  auto eval = [&](double value) {
    State s;
    project<width>(basis, rank, value, sums, y);
    s.g = -rhs;
    for (int k = 0; k < rank; ++k) {
      s.g += basis[k] * y[k];
    }
    if (lane >= n) {
      s.g = 0;
    }
    p[lane] = value;
    g[lane] = s.g;
    __syncthreads();
    const double gn = g[first];
    s.pn = p[first];
    const double b = p[first + 1] - g[first + 1] / sigma;
    const double c = p[first + 2] - g[first + 2] / sigma;
    s.mag = hypot(b, c);
    s.active = s.pn > gn / sigma;
    s.slip = s.mag > friction * s.pn && s.mag > 0.;
    s.u1 = s.mag > 0. ? b / s.mag : 0.;
    s.u2 = s.mag > 0. ? c / s.mag : 0.;
    s.t = part == 1 ? s.u1 : s.u2;
    s.error = lane >= n ? 0.
              : !s.active ? value
              : normal || !s.slip ? s.g
                                  : value - friction * s.pn * s.t;
    __syncthreads();
    return s;
  };
  auto merit = [&](double e) {
    double total = 0;
    const double s = warp_sum(e * e);
    if (lane % warp_rows == 0) {
      sums[lane / warp_rows] = s;
    }
    __syncthreads();
    for (int w = 0; w < width / warp_rows; ++w) {
      total += sums[w];
    }
    __syncthreads();
    return total;
  };
  double value = lane < n ? z[lane] : 0.;
  State s = eval(value);
  constexpr int max_steps = 20;
  for (int attempt = 0; attempt <= max_steps; ++attempt) {
    if (!__syncthreads_and(finite(s.error) && finite(value) && finite(s.g))) {
      return false;
    }
    if (__syncthreads_and(fabs(s.error) < 1e-11)) {
      const double u =
          -(s.g + (normal ? mu * hypot(g[first + 1], g[first + 2]) : 0.)) / rho;
      if (!__syncthreads_and(finite(u))) {
        return false;
      }
      x = z[lane] = value;
      dual[lane] = u;
      __syncthreads();
      return true;
    }
    if (attempt == max_steps) {
      break;
    }
    // Solve A v = r for one point at a time. A sliding tangent couples to
    // its normal and to the other tangent.
    const double ratio = s.slip ? friction * s.pn / s.mag : 0.;
    const bool sliding = s.active && s.slip;
    auto local = [&](double r) {
      p[lane] = r;
      __syncthreads();
      double v = 0;
      if (lane >= n) {
      } else if (!s.active) {
        v = r / (1. + shift);
      } else if (normal || !sliding) {
        v = r / shift;
      } else {
        const double vn = p[first] / shift;
        const double r1 = p[first + 1] + friction * s.u1 * vn;
        const double r2 = p[first + 2] + friction * s.u2 * vn;
        // (1 + shift - ratio) I + ratio u u'
        const double a = 1. + shift - ratio;
        const double along = s.u1 * r1 + s.u2 * r2;
        v = ((part == 1 ? r1 : r2) - s.t * along) / a +
            s.t * along / (1. + shift);
      }
      __syncthreads();
      return v;
    };
    double columns[max_rank];
    for (int k = 0; k < rank; ++k) {
      double c = 0;
      p[lane] = basis[k];
      __syncthreads();
      if (lane < n && s.active) {
        c = normal || !sliding
                ? basis[k]
                : ratio / sigma *
                      (basis[k] - s.t * (s.u1 * p[first + 1] + s.u2 * p[first + 2]));
      }
      __syncthreads();
      columns[k] = local(c);
      project<width>(basis, rank, columns[k], sums, y);
      if (lane < rank) {
        small[lane * pitch + k] = y[lane] + (lane == k ? 1. : 0.);
      }
    }
    const double free = local(-s.error);
    project<width>(basis, rank, free, sums, y);
    if (lane < rank) {
      small[lane * pitch + rank] = y[lane];
    }
    __syncthreads();
    // Gauss-Jordan with row pivoting on the first warp.
    bool good = true;
    if (lane < warp_rows) {
      for (int k = 0; k < rank; ++k) {
        const double size =
            lane >= k && lane < rank ? fabs(small[lane * pitch + k]) : -1.;
        const double peak = warp_max(size);
        const unsigned at = __ballot_sync(full_warp, size == peak);
        good = good && peak > 0. && finite(peak) && at;
        if (lane == 0) {
          pivot = at ? __ffs(at) - 1 : k;
        }
        __syncwarp();
        if (pivot != k && lane >= k && lane <= rank) {
          const double swap = small[k * pitch + lane];
          small[k * pitch + lane] = small[pivot * pitch + lane];
          small[pivot * pitch + lane] = swap;
        }
        if (pivot != k && lane == 0 && rank == warp_rows) {
          const double swap = small[k * pitch + rank];
          small[k * pitch + rank] = small[pivot * pitch + rank];
          small[pivot * pitch + rank] = swap;
        }
        __syncwarp();
        if (lane != k && lane < rank) {
          const double factor = small[lane * pitch + k] / small[k * pitch + k];
          for (int j = k + 1; j <= rank; ++j) {
            small[lane * pitch + j] -= factor * small[k * pitch + j];
          }
        }
        __syncwarp();
      }
    }
    if (!__syncthreads_and(good)) {
      return false;
    }
    double delta = free;
    for (int k = 0; k < rank; ++k) {
      delta -= columns[k] * (small[k * pitch + rank] / small[k * pitch + k]);
    }
    __syncthreads();
    if (!__syncthreads_and(finite(delta))) {
      return false;
    }
    const double before = merit(s.error);
    double alpha = 1.;
    State next = s;
    double trial = value;
    for (int search = 0; search < 6; ++search) {
      trial = lane < n ? value + alpha * delta : 0.;
      next = eval(trial);
      const double after = merit(next.error);
      if (finite(after) && after < (1. - 1e-4 * alpha) * before) {
        break;
      }
      alpha *= .5;
    }
    value = trial;
    s = next;
  }
  return false;
}
