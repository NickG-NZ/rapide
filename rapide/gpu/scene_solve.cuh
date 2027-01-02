// Contacts among linked robots, solved robot by robot.
//
// Each robot adds a low-rank matrix L L' to the contact system, with at most
// one column per degree of freedom. Robots couple only where they touch. Put
// enough of them in a separator, usually the shared object, that the others
// (leaves) no longer touch each other. With one unknown per column of L, a
// Newton step then eliminates every leaf on its own warp at once and leaves a
// dense system of the separator's size. Each lane owns one contact as well as
// one or two rows of its warp's small system.
//
// Residuals are in FP64. The elimination only gives the direction of a step, so
// it runs in FP32 first and in FP64 only when those steps converge too slowly.

constexpr int max_part_rank = 32;
constexpr unsigned whole_warp = 0xffffffffu;

struct LinkedBounds {
  int leaf = 1, joint = 1; // largest rank of one leaf and of the separator
};

struct LinkedLayout {
  LinkedBounds bound;
  int rows = 0, parts = 0, bytes = 0;
  // In doubles, then in bytes from mine on.
  int own = 0, shared = 0, own32 = 0, shared32 = 0, local = 0, point = 0,
      residual = 0, y_own = 0, t_own = 0, t_shared = 0, sums = 0, pivot = 0,
      y_shared = 0, total = 0, peaks = 0, mine = 0, order = 0, home = 0;

  __host__ __device__ LinkedLayout(int n, int count, LinkedBounds b)
      : bound(b), rows(n), parts(count) {
    int at = 0;
    const auto take = [&](int entries) {
      const int first = at;
      at += entries;
      return first;
    };
    own = take(n * b.leaf);
    shared = take(n * b.joint);
    own32 = take((n * b.leaf + 1) / 2);
    shared32 = take((n * b.joint + 1) / 2);
    local = take(n * 3);
    point = take(n);
    residual = take(n);
    y_own = take(count * b.leaf);
    t_own = take(count * b.leaf);
    t_shared = take(count * b.joint);
    sums = take(count * b.joint * b.joint);
    pivot = take(count * (b.leaf + b.joint));
    y_shared = take(b.joint);
    total = take(b.joint);
    peaks = take(count);
    mine = 8 * at;
    order = mine + 32 * count;
    home = order + 32 * count + 32;
    bytes = (home + n / 3 + 7) / 8 * 8;
  }
};

__device__ Vector onto_cone(Vector v, double mu) {
  const double t = hypot(v.y, v.z);
  if (t <= mu * v.x) {
    return v;
  }
  if (mu * t <= -v.x) {
    return {0, 0, 0};
  }
  const double n = (v.x + mu * t) / (1 + mu * mu);
  const double s = mu * n / t;
  return {n, s * v.y, s * v.z};
}

extern __shared__ double linked_pool[];

__device__ float largest(float v) {
  for (int offset = 16; offset > 0; offset /= 2) {
    v = fmaxf(v, __shfl_down_sync(whole_warp, v, offset));
  }
  return __shfl_sync(whole_warp, v, 0);
}
__device__ double largest(double v) { return warp_max(v); }

// The calling lane's place among the robots and contacts of its world.
struct LinkedPlace {
  const LinkedLayout &at;
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int rank = 0, joint = 0, count = 0;
  int row = -1; // first of the three rows of this lane's contact, if any
  const unsigned char *mine = nullptr; // contacts of this warp
};

// Factors of the contact matrix in one precision, and the small systems made
// from them. Scratch is shared by both precisions, which never run together.
template <class Real> struct LinkedFactor {
  const LinkedPlace &me;
  const int own_width, width;
  const Real *own, *shared;
  Real *local, *point, *y_own, *t_own, *t_shared, *sums, *pivot, *y_shared, *total;
  unsigned char *order, *top;
  Real inverse[3][3], product[3][3];
  Real a[2][2 * max_part_rank], s[max_part_rank];
  int column = -1, top_column = -1;

  __device__ explicit LinkedFactor(const LinkedPlace &p)
      : me(p), own_width(p.at.bound.leaf), width(p.at.bound.joint) {
    const auto &l = p.at;
    const auto place = [&](int i) { return reinterpret_cast<Real *>(linked_pool + i); };
    own = place(sizeof(Real) == 8 ? l.own : l.own32);
    shared = place(sizeof(Real) == 8 ? l.shared : l.shared32);
    local = place(l.local);
    point = place(l.point);
    y_own = place(l.y_own) + me.warp * own_width;
    t_own = place(l.t_own) + me.warp * own_width;
    t_shared = place(l.t_shared);
    sums = place(l.sums);
    pivot = place(l.pivot) + me.warp * (own_width + width);
    y_shared = place(l.y_shared);
    total = place(l.total);
    auto *ids = reinterpret_cast<unsigned char *>(linked_pool);
    order = ids + l.order + 32 * me.warp;
    top = ids + l.order + 32 * l.parts;
  }

  // L' v over this warp's contacts.
  __device__ void columns(const Real v[3], Real *out) {
    if (me.row >= 0) {
      for (int i = 0; i < 3; ++i) {
        point[me.row + i] = v[i];
      }
    }
    __syncwarp();
    Real o = 0, t = 0;
    for (int c = 0; c < me.count; ++c) {
      const int r = 3 * me.mine[c];
      const Real p0 = point[r], p1 = point[r + 1], p2 = point[r + 2];
      if (me.lane < me.rank) {
        const Real *f = own + r * own_width + me.lane;
        o += f[0] * p0 + f[own_width] * p1 + f[2 * own_width] * p2;
      }
      if (me.lane < me.joint) {
        const Real *f = shared + r * width + me.lane;
        t += f[0] * p0 + f[width] * p1 + f[2 * width] * p2;
      }
    }
    if (me.lane < me.rank) {
      out[me.lane] = o;
    }
    if (me.lane < me.joint) {
      t_shared[me.warp * width + me.lane] = t;
    }
  }

  // L y at this lane's contact.
  __device__ void expand(Real out[3]) const {
    Real v0 = 0, v1 = 0, v2 = 0;
    if (me.row >= 0) {
      const Real *f = own + me.row * own_width;
      for (int k = 0; k < me.rank; ++k, ++f) {
        const Real y = y_own[k];
        v0 += f[0] * y;
        v1 += f[own_width] * y;
        v2 += f[2 * own_width] * y;
      }
      f = shared + me.row * width;
      for (int k = 0; k < me.joint; ++k, ++f) {
        const Real y = y_shared[k];
        v0 += f[0] * y;
        v1 += f[width] * y;
        v2 += f[2 * width] * y;
      }
    }
    out[0] = v0;
    out[1] = v1;
    out[2] = v2;
  }

  // H p
  __device__ void multiply(const Real p[3], Real g[3]) {
    columns(p, y_own);
    __syncthreads();
    if (!me.warp && me.lane < me.joint) {
      Real v = 0;
      for (int w = 0; w < me.at.parts; ++w) {
        v += t_shared[w * width + me.lane];
      }
      y_shared[me.lane] = v;
    }
    __syncthreads();
    expand(g);
  }

  // invert for at most this many rows, which then fit in registers.
  static constexpr int few = 28;

  // Each pivot takes the first column and rotates its replacement to the end,
  // so that every register index is a constant.
  __device__ bool invert_few(Real *m, int size, int rows, Real *line,
                             unsigned char *picks, int &unknown) {
    const int lane = me.lane;
    const bool mine = lane < rows;
    Real v[few];
#pragma unroll
    for (int c = 0; c < few; ++c) {
      v[c] = mine && c < rows ? m[c] : 0;
    }
    unknown = -1;
    for (int k = 0; k < size; ++k) {
      const Real peak = largest(lane < size && unknown < 0 ? fabs(v[0]) : Real(-1));
      const unsigned who = __ballot_sync(
          whole_warp, lane < size && unknown < 0 && fabs(v[0]) == peak);
      if (!(peak > 0) || !finite(peak) || !who) {
        return false;
      }
      const int chosen = __ffs(who) - 1;
      if (lane == chosen) {
        const Real d = 1 / v[0];
#pragma unroll
        for (int c = 0; c < few; ++c) {
          if (c < rows) {
            line[c] = v[c] = c == rows - 1 ? d : v[c + 1 < few ? c + 1 : c] * d;
          }
        }
        picks[k] = chosen;
        unknown = k;
      }
      __syncwarp();
      if (mine && lane != chosen) {
        const Real f = v[0];
#pragma unroll
        for (int c = 0; c < few; ++c) {
          if (c < rows) {
            v[c] = (c == rows - 1 ? 0 : v[c + 1 < few ? c + 1 : c]) - f * line[c];
          }
        }
      }
      __syncwarp();
    }
    if (mine) {
#pragma unroll
      for (int c = 0; c < few; ++c) {
        if (c < rows) {
          m[c + size < rows ? c + size : c + size - rows] = v[c];
        }
      }
    }
    return true;
  }

  // In-place Gauss-Jordan inverse of the leading size columns, taking pivots
  // from the first size rows. Column k then belongs to the original row
  // picks[k], whose lane holds unknown k.
  __device__ bool invert(Real (*m)[2 * max_part_rank], int size, int rows,
                         Real *line, unsigned char *picks, int &unknown) {
    if (sizeof(Real) == 4 && rows <= few) {
      return invert_few(m[0], size, rows, line, picks, unknown);
    }
    const int lane = me.lane;
    unknown = -1;
    for (int k = 0; k < size; ++k) {
      const Real v = lane < size && unknown < 0 ? fabs(m[0][k]) : Real(-1);
      const Real peak = largest(v);
      const unsigned who = __ballot_sync(whole_warp, v == peak);
      if (!(peak > 0) || !finite(peak) || !who) {
        return false;
      }
      const int chosen = __ffs(who) - 1;
      if (lane == chosen) {
        const Real d = 1 / m[0][k];
        m[0][k] = 1;
        for (int c = 0; c < rows; ++c) {
          line[c] = m[0][c] *= d;
        }
        picks[k] = chosen;
        unknown = k;
      }
      __syncwarp();
      for (int h = 0; h < 2; ++h) {
        if (lane + 32 * h < rows && (h || lane != chosen)) {
          Real *to = m[h];
          const Real f = to[k];
          to[k] = 0;
          int c = 0;
          for (; c + 4 <= rows; c += 4) {
            const Real t0 = to[c] - f * line[c];
            const Real t1 = to[c + 1] - f * line[c + 1];
            const Real t2 = to[c + 2] - f * line[c + 2];
            const Real t3 = to[c + 3] - f * line[c + 3];
            to[c] = t0;
            to[c + 1] = t1;
            to[c + 2] = t2;
            to[c + 3] = t3;
          }
          for (; c < rows; ++c) {
            to[c] -= f * line[c];
          }
        }
      }
      __syncwarp();
    }
    return true;
  }

  // Row r of L' M L against count columns of one of the factors.
  __device__ __forceinline__ void products(const Real (*u)[3], const Real *f,
                                           int pitch, int columns, Real *out) {
    for (int j = 0; j < columns; j += 4) {
      Real v0 = 0, v1 = 0, v2 = 0, v3 = 0;
      const int left = columns - j;
      for (int c = 0; c < me.count; ++c) {
        const Real *e = f + 3 * me.mine[c] * pitch + j;
#pragma unroll
        for (int i = 0; i < 3; ++i, e += pitch) {
          const Real w = u[c][i];
          v0 += w * e[0];
          v1 += left > 1 ? w * e[1] : 0;
          v2 += left > 2 ? w * e[2] : 0;
          v3 += left > 3 ? w * e[3] : 0;
        }
      }
      out[j] += v0;
      if (left > 1) out[j + 1] += v1;
      if (left > 2) out[j + 2] += v2;
      if (left > 3) out[j + 3] += v3;
    }
  }

  // Factor I + L' A^-1 C L from each contact's A^-1 C in product.
  __device__ bool factor() {
    const int lane = me.lane, rank = me.rank, joint = me.joint;
    if (me.row >= 0) {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          local[3 * (me.row + i) + j] = product[i][j];
        }
      }
    }
    __syncwarp();
    const int rows = rank + joint;
    Real u[32][3];
    for (int h = 0; h < 2; ++h) {
      const int r = lane + 32 * h;
      if (r >= rows) {
        continue;
      }
      const int pitch = r < rank ? own_width : width;
      const Real *f = r < rank ? own + r : shared + r - rank;
      for (int c = 0; c < me.count; ++c) {
        const int q = 3 * me.mine[c];
        const Real *l = f + q * pitch, *m = local + 3 * q;
        const Real l0 = l[0], l1 = l[pitch], l2 = l[2 * pitch];
        u[c][0] = l0 * m[0] + l1 * m[3] + l2 * m[6];
        u[c][1] = l0 * m[1] + l1 * m[4] + l2 * m[7];
        u[c][2] = l0 * m[2] + l1 * m[5] + l2 * m[8];
      }
      for (int j = 0; j < rows; ++j) {
        a[h][j] = r == j && r < rank ? 1 : 0;
      }
      products(u, own, own_width, rank, a[h]);
      products(u, shared, width, joint, a[h] + rank);
    }
    bool good = invert(a, rank, rows, pivot, order, column);
    for (int h = 0; h < 2; ++h) {
      const int r = lane + 32 * h - rank;
      if (r >= 0 && r < joint) {
        for (int j = 0; j < joint; ++j) {
          sums[(me.warp * width + r) * width + j] = a[h][rank + j];
        }
      }
    }
    if (!__syncthreads_and(good)) {
      return false;
    }
    if (!me.warp) {
      Real m[2][2 * max_part_rank];
      if (lane < joint) {
        for (int j = 0; j < joint; ++j) {
          Real v = lane == j ? 1 : 0;
          for (int w = 0; w < me.at.parts; ++w) {
            v += sums[(w * width + lane) * width + j];
          }
          m[0][j] = v;
        }
      }
      good = invert(m, joint, joint, pivot, top, top_column);
      for (int j = 0; lane < joint && j < joint; ++j) {
        s[j] = m[0][j];
      }
    }
    return __syncthreads_and(good);
  }

  // d = (A + C H)^-1 r with the last factor.
  __device__ void solve(const Real r[3], Real d[3]) {
    const int lane = me.lane, rank = me.rank, joint = me.joint;
    Real v[3]{};
    if (me.row >= 0) {
      for (int i = 0; i < 3; ++i) {
        v[i] = inverse[i][0] * r[0] + inverse[i][1] * r[1] + inverse[i][2] * r[2];
      }
    }
    columns(v, t_own);
    __syncwarp();
    for (int h = 0; h < 2; ++h) {
      const int j = lane + 32 * h - rank;
      if (j >= 0 && j < joint) {
        Real t = 0;
        for (int k = 0; k < rank; ++k) {
          t += a[h][k] * t_own[order[k]];
        }
        t_shared[me.warp * width + j] += t;
      }
    }
    __syncthreads();
    if (!me.warp) {
      if (lane < joint) {
        Real t = 0;
        for (int w = 0; w < me.at.parts; ++w) {
          t += t_shared[w * width + lane];
        }
        total[lane] = t;
      }
      __syncwarp();
      if (lane < joint) {
        Real y = 0;
        for (int k = 0; k < joint; ++k) {
          y += s[k] * total[top[k]];
        }
        y_shared[top_column] = y;
      }
    }
    __syncthreads();
    if (lane < rank) {
      Real y = 0;
      for (int k = 0; k < rank; ++k) {
        y += a[0][k] * t_own[order[k]];
      }
      for (int k = 0; k < joint; ++k) {
        y -= a[0][rank + k] * y_shared[k];
      }
      y_own[column] = y;
    }
    __syncwarp();
    Real e[3];
    expand(e);
    for (int i = 0; i < 3; ++i) {
      d[i] = me.row < 0 ? 0
                        : v[i] - product[i][0] * e[0] - product[i][1] * e[1] -
                              product[i][2] * e[2];
    }
  }

  // Factor H + shift I.
  __device__ bool shifted(Real shift) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        inverse[i][j] = product[i][j] = i == j ? 1 / shift : 0;
      }
    }
    return factor();
  }

  // A^-1 and A^-1 C for the Jacobian A + C H of one contact's equations.
  __device__ void linearize(bool active, bool slip, Real u1, Real u2, Real mu,
                            Real ratio, Real sigma, Real shift) {
    const Real open = 1 / (1 + shift), held = 1 / shift;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        inverse[i][j] = i != j ? 0 : active ? held : open;
        product[i][j] = active ? inverse[i][j] : 0;
      }
    }
    if (active && slip) {
      // Tangents: (1 + shift - ratio) I + ratio u u', and -mu u on the normal.
      const Real k = 1 / (1 + shift - ratio), t = open - k;
      const Real n = mu * held * open;
      inverse[1][0] = n * u1;
      inverse[2][0] = n * u2;
      inverse[1][1] = k + t * u1 * u1;
      inverse[2][2] = k + t * u2 * u2;
      inverse[1][2] = inverse[2][1] = t * u1 * u2;
      // C acts on the tangents as ratio / sigma times I - u u'.
      const Real c = ratio / sigma * k;
      product[1][0] = inverse[1][0];
      product[2][0] = inverse[2][0];
      product[1][1] = c * u2 * u2;
      product[2][2] = c * u1 * u1;
      product[1][2] = product[2][1] = -c * u1 * u2;
    }
  }
};

struct LinkedSolver {
  LinkedPlace me;
  LinkedFactor<double> exact{me};
  LinkedFactor<float> rough{me};
  double b[3]{}, mu = 0;
  double *peaks;

  __device__ explicit LinkedSolver(const LinkedLayout &l)
      : me{l}, peaks(linked_pool + l.peaks) {
    me.mine = reinterpret_cast<unsigned char *>(linked_pool) + l.mine + 32 * me.warp;
  }

  __device__ double block_max(double v) {
    const double m = warp_max(v);
    if (!me.lane) {
      peaks[me.warp] = m;
    }
    __syncthreads();
    double out = 0;
    for (int w = 0; w < me.at.parts; ++w) {
      out = fmax(out, peaks[w]);
    }
    __syncthreads();
    return out;
  }

  // g = H p - b
  __device__ void gradient(const double p[3], double g[3]) {
    exact.multiply(p, g);
    for (int i = 0; i < 3; ++i) {
      g[i] -= b[i];
    }
  }

  // Look for a set of points that carry load without sliding. Return true if
  // one exists. p otherwise holds the last estimate, clipped to the cones.
  __device__ bool support(double p[3]) {
    constexpr double shift = 1e-7;
    bool on[3]{me.row >= 0, me.row >= 0, me.row >= 0};
    for (int attempt = 0; attempt < 8; ++attempt) {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          exact.inverse[i][j] = i != j ? 0 : on[i] ? 1 / shift : 1 / (1 + shift);
          exact.product[i][j] = i == j && on[i] ? 1 / shift : 0;
        }
      }
      if (!exact.factor()) {
        return false;
      }
      double q[3]{};
      for (int pass = 0; pass < 2; ++pass) {
        double r[3], d[3];
        if (pass) {
          gradient(q, r);
        }
        for (int i = 0; i < 3; ++i) {
          r[i] = !on[i] ? 0 : pass ? -r[i] : b[i];
        }
        exact.solve(r, d);
        for (int i = 0; i < 3; ++i) {
          q[i] += d[i];
        }
      }
      if (!__syncthreads_and(finite(q[0]) && finite(q[1]) && finite(q[2]))) {
        return false;
      }
      const double slack = on[0] ? mu * q[0] - hypot(q[1], q[2]) : 0.;
      const double peak = block_max(on[0] ? -q[0] : 0.);
      const auto z = onto_cone({q[0], q[1], q[2]}, mu);
      p[0] = z.x;
      p[1] = z.y;
      p[2] = z.z;
      if (peak <= 0 && __syncthreads_and(slack >= 0)) {
        return true;
      }
      // Release the most tensile points, or else the tangents that slip.
      if (peak > 0) {
        if (on[0] && -q[0] >= .999 * peak) {
          on[0] = on[1] = on[2] = false;
        }
      } else if (slack < 0) {
        on[1] = on[2] = false;
      }
      if (!__syncthreads_or(on[0])) {
        return false;
      }
    }
    return false;
  }

  struct Outcome {
    bool solved = false;
    double start = 0, least = HUGE_VAL;
  };

  // Semismooth Newton steps on the equations of refine_sliding from p. Gives up
  // on a start from which they cycle among contact regimes and, in FP32, once
  // they slow down. p then holds the best point, and g is valid on success.
  template <class Real>
  __device__ Outcome newton(LinkedFactor<Real> &system, double p[3], double g[3],
                            double sigma, double shift, int &steps) {
    constexpr bool quick = sizeof(Real) == 4;
    double q[3]{p[0], p[1], p[2]}, h[3], before = HUGE_VAL, earlier = HUGE_VAL;
    Outcome out;
    for (int attempt = 0;; ++attempt) {
      gradient(q, h);
      const bool held = me.row >= 0;
      const double v1 = q[1] - h[1] / sigma, v2 = q[2] - h[2] / sigma;
      const double size = sqrt(v1 * v1 + v2 * v2);
      const bool active = held && q[0] > h[0] / sigma;
      const bool slip = active && size > mu * q[0] && size > 0;
      const double away = slip ? 1 / size : 0., u1 = v1 * away, u2 = v2 * away;
      double e[3]{};
      if (held) {
        e[0] = active ? h[0] : q[0];
        e[1] = !active ? q[1] : slip ? q[1] - mu * q[0] * u1 : h[1];
        e[2] = !active ? q[2] : slip ? q[2] - mu * q[0] * u2 : h[2];
      }
      const double error = fmax(fabs(e[0]), fmax(fabs(e[1]), fabs(e[2])));
      if (!__syncthreads_and(finite(e[0]) && finite(e[1]) && finite(e[2]))) {
        return out;
      }
      const double worst = block_max(error);
      if (!attempt) {
        out.start = worst;
      }
      if (worst < out.least) {
        out.least = worst;
        for (int i = 0; i < 3; ++i) {
          p[i] = q[i];
          g[i] = h[i];
        }
      }
      if (worst < 1e-9) {
        out.solved = true;
        return out;
      }
      const bool poor = out.least > .1 * out.start;
      if (attempt == 20 || (attempt >= (quick ? 4 : 8) && poor) ||
          (quick && attempt >= 3 && !poor && worst > .1 * earlier)) {
        return out;
      }
      earlier = before;
      before = worst;
      ++steps;
      if (held) {
        system.linearize(active, slip, Real(u1), Real(u2), Real(mu),
                         Real(mu * q[0] * away), Real(sigma), Real(shift));
      }
      if (!system.factor()) {
        return out;
      }
      const double down = -1 / worst;
      const Real r[3]{Real(down * e[0]), Real(down * e[1]), Real(down * e[2])};
      Real d[3];
      system.solve(r, d);
      for (int i = 0; held && i < 3; ++i) {
        q[i] += worst * d[i];
      }
    }
  }
};

template <int Threads>
__global__ void __launch_bounds__(Threads)
solve_linked(SceneView scene, ContactSolverOptions options,
                             LinkedLayout at) {
  const int w = blockIdx.x, thread = threadIdx.x;
  auto &report = scene.ws.reports[w];
  if (!scene.counts[w] || report.status || scene.pending[w] < 1 || !report.cones ||
      scene.counts[w] * 3 > at.rows || scene.counts[w] > blockDim.x) {
    return;
  }
  LinkedSolver solver(at);
  const int lane = solver.me.lane, part = solver.me.warp;
  const int points = scene.counts[w], n = 3 * points, stride = scene.ws.stride;
  const auto base = std::size_t(w) * stride;
  const auto *contacts = scene.contacts + std::size_t(w) * scene.capacity;
  const double *s = scene.ws.scale + base, *rhs = scene.ws.rhs + base;
  __shared__ unsigned separator, linked, touching[max_scene_robots];
  __shared__ int ranks[max_scene_robots], offsets[max_scene_robots],
      held[max_scene_robots], joint;
  __shared__ bool single[max_scene_robots];
  auto *bytes = reinterpret_cast<unsigned char *>(linked_pool);
  auto *mine = bytes + at.mine, *home = bytes + at.home;
  bool good = true;
  if (thread < scene.robots) {
    touching[thread] = 0;
    held[thread] = 0;
    single[thread] = false;
  }
  __syncthreads();
  int first = -1, second = -1;
  if (thread < points) {
    const auto a = owner(scene, contacts[thread].a), b = owner(scene, contacts[thread].b);
    first = a.robot;
    second = b.robot;
    if (first >= 0) {
      single[first] = scene.robot[a.type].moving == 1;
    }
    if (second >= 0) {
      single[second] = scene.robot[b.type].moving == 1;
    }
    if (first >= 0 && second >= 0 && first != second) {
      atomicOr(touching + first, 1u << second);
      atomicOr(touching + second, 1u << first);
    }
  }
  __syncthreads();
  if (!part) {
    // Cut the robot with the most links, or a loose object in a tie, until no
    // two of the rest touch.
    const unsigned links = lane < scene.robots ? touching[lane] : 0u;
    unsigned cut = 0;
    while (true) {
      const int open = cut >> lane & 1 ? 0 : __popc(links & ~cut);
      int score = open ? 2 * open + (lane < scene.robots && single[lane]) : 0;
      const int own = score;
      for (int offset = 16; offset > 0; offset /= 2) {
        score = max(score, __shfl_down_sync(whole_warp, score, offset));
      }
      score = __shfl_sync(whole_warp, score, 0);
      if (!score) {
        break;
      }
      const unsigned best = __ballot_sync(whole_warp, own == score);
      cut |= best & -best;
    }
    const unsigned all = __ballot_sync(whole_warp, links != 0);
    if (!lane) {
      separator = cut;
      linked = all;
    }
  }
  __syncthreads();
  // Each contact goes to its leaf, or else to its first robot.
  if (thread < points) {
    int to = first >= 0 ? first : second;
    if (second >= 0 && (separator >> to & 1) && !(separator >> second & 1)) {
      to = second;
    }
    home[thread] = to;
  }
  __syncthreads();
  if (thread < points) {
    const int to = home[thread];
    int slot = 0;
    for (int i = 0; i < thread; ++i) {
      slot += home[i] == to;
    }
    if (slot < 32) {
      mine[32 * to + slot] = thread;
    }
    atomicAdd(held + to, 1);
    good = slot < 32;
  }
  if (!__syncthreads_and(good)) {
    if (!thread) scene.pending[w] = 2;
    return;
  }
  // Pivoted Cholesky factor of this robot's own matrix, three rows a lane.
  double factor[3][max_part_rank];
  const int *slots = nullptr;
  int touches = 0, rank = 0;
  const bool cut = separator >> part & 1;
  if (linked >> part & 1) {
    int t = 0;
    while (part >= scene.robot[t].first_robot + scene.robot[t].copies) {
      ++t;
    }
    const auto &robot = scene.robot[t];
    const auto i = std::size_t(part - robot.first_robot) * scene.worlds + w;
    const auto own = reduced(robot, i);
    slots = robot.slots + i * robot.capacity;
    touches = own.m / 3;
    good = touches <= 32;
    double left[3]{}, f[3]{};
    const int row = 3 * lane;
    for (int k = 0; good && lane < touches && k < 3; ++k) {
      f[k] = s[3 * slots[lane] + k] / own.scale[row + k];
      left[k] = own.h[std::size_t(row + k) * own.pitch + row + k] * f[k] * f[k];
    }
    const int limit = cut ? at.bound.joint : at.bound.leaf;
    double top = 0;
    while (good) {
      const double most = fmax(left[0], fmax(left[1], left[2]));
      const double peak = warp_max(most);
      top = rank ? top : peak;
      if (!finite(peak) || peak <= 1e-12 * top) {
        good = finite(peak);
        break;
      }
      if (rank == limit) {
        // All freedoms are used up, so rounding must be what remains.
        good = peak <= 1e-8 * top;
        break;
      }
      const int who = __ffs(__ballot_sync(whole_warp, most == peak)) - 1;
      const int which =
          __shfl_sync(whole_warp, left[0] == most ? 0 : left[1] == most ? 1 : 2, who);
      const double scale = __shfl_sync(whole_warp, f[which], who);
      double v[3]{};
      for (int k = 0; lane < touches && k < 3; ++k) {
        v[k] = own.h[std::size_t(row + k) * own.pitch + 3 * who + which] * f[k] * scale;
      }
      for (int j = 0; j < rank; ++j) {
        const double p = __shfl_sync(whole_warp, lane < touches ? factor[which][j] : 0., who);
        for (int k = 0; lane < touches && k < 3; ++k) {
          v[k] -= factor[k][j] * p;
        }
      }
      for (int k = 0; k < 3; ++k) {
        factor[k][rank] = v[k] /= sqrt(peak);
        left[k] = lane == who && k == which ? 0. : fmax(0., left[k] - v[k] * v[k]);
      }
      ++rank;
    }
  }
  if (!lane) {
    ranks[part] = rank;
  }
  double *own64 = linked_pool + at.own, *shared64 = linked_pool + at.shared;
  auto *own32 = reinterpret_cast<float *>(linked_pool + at.own32);
  auto *shared32 = reinterpret_cast<float *>(linked_pool + at.shared32);
  for (int i = thread; i < n * at.bound.joint; i += blockDim.x) {
    shared64[i] = 0;
    shared32[i] = 0;
  }
  __syncthreads();
  if (!thread) {
    int total = 0;
    for (int r = 0; r < scene.robots; ++r) {
      offsets[r] = total;
      total += separator >> r & 1 ? ranks[r] : 0;
    }
    joint = total;
    good = good && total <= at.bound.joint;
  }
  if (!__syncthreads_and(good)) {
    if (!thread) scene.pending[w] = 3;
    return;
  }
  for (int i = 0; lane < touches && i < 3; ++i) {
    const int row = 3 * slots[lane] + i;
    for (int k = 0; k < rank; ++k) {
      if (cut) {
        const int e = row * at.bound.joint + offsets[part] + k;
        shared64[e] = factor[i][k];
        shared32[e] = float(factor[i][k]);
      } else {
        const int e = row * at.bound.leaf + k;
        own64[e] = factor[i][k];
        own32[e] = float(factor[i][k]);
      }
    }
  }
  solver.me.rank = cut ? 0 : rank;
  solver.me.joint = joint;
  solver.me.count = held[part];
  const int c = lane < held[part] ? solver.me.mine[lane] : -1;
  const auto *last = scene.ws.previous ? scene.ws.previous + w : nullptr;
  const bool cold = !last || last->rows != report.rows || !last->cones;
  double scale = 1, p[3]{}, g[3]{};
  if (c >= 0) {
    solver.me.row = 3 * c;
    solver.mu = contacts[c].friction;
    scale = s[3 * c];
    for (int i = 0; i < 3; ++i) {
      solver.b[i] = rhs[3 * c + i];
      p[i] = cold ? 0. : last->impulses[3 * c + i] / scale;
    }
  }
  __syncthreads();
  const double mu = solver.mu;
  int steps = 0, iterations = 0;
  double rho = 1, x[3]{p[0], p[1], p[2]}, u[3]{};
  constexpr int rounds = 12, burst = 10;
  bool started = false;
  for (int round = 0; round < rounds; ++round) {
    bool solved = false;
    double q[3];
    const auto attempt = [&](auto &system, double sigma, double shift) {
      const auto out = solver.newton(system, q, g, sigma, shift, steps);
      solved = out.solved;
      return out.least < .1 * out.start;
    };
    const auto restart = [&] {
      for (int i = 0; i < 3; ++i) {
        q[i] = p[i];
      }
    };
    // Start from the last impulses, then from points that stick, then from no
    // load. A first impact can have several solutions. Like the dense solve,
    // prefer one in which as many points as possible stick.
    const int start = round + cold;
    if (start == 1) {
      solver.support(p);
    } else if (start == 2) {
      p[0] = p[1] = p[2] = 0;
    }
    for (double sigma : {1., .01}) {
      if (!solved) {
        restart();
        if (attempt(solver.rough, sigma, 1e-4) && !solved) {
          attempt(solver.exact, sigma, 1e-7);
        }
      }
    }
    // H1's weakest directions need the smallest shift. Redundant sliding
    // points need the largest.
    for (double shift : {1e-8, 1e-6, 1e-4}) {
      if (!solved) {
        restart();
        attempt(solver.exact, 1., shift);
      }
    }
    if (solved) {
      // Check the impulses against the assembled equations.
      const auto z = onto_cone({q[0], q[1], q[2]}, mu);
      const double moved = scale * fmax(fabs(z.x - q[0]), fmax(fabs(z.y - q[1]), fabs(z.z - q[2])));
      double *all = linked_pool + at.point, *residual = linked_pool + at.residual;
      if (c >= 0) {
        all[3 * c] = z.x;
        all[3 * c + 1] = z.y;
        all[3 * c + 2] = z.z;
      }
      __syncthreads();
      for (int r = thread; r < n; r += blockDim.x) {
        const double *h = scene.ws.matrix + (base + r) * stride;
        double v = -rhs[r];
        for (int k = 0; k < n; ++k) {
          v += h[k] * all[k];
        }
        residual[r] = v / s[r];
      }
      __syncthreads();
      double feasibility = 0, complementarity = 0, friction = 0;
      const Vector f = z * scale;
      if (c >= 0) {
        Vector v{residual[3 * c], residual[3 * c + 1], residual[3 * c + 2]};
        const double slide = mu * hypot(v.y, v.z);
        feasibility = fmax(0., -v.x);
        v.x += slide;
        complementarity = fabs(f.x * v.x + f.y * v.y + f.z * v.z);
        const auto e = f - onto_cone(f - v, mu);
        friction = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
      }
      const double most = fmax(feasibility, fmax(complementarity, friction));
      if (__syncthreads_and(finite(most) && most <= options.tolerance &&
                            moved <= options.impulse_tolerance)) {
        for (int i = 0; c >= 0 && i < 3; ++i) {
          const double v = i == 0 ? f.x : i == 1 ? f.y : f.z;
          report.impulses[3 * c + i] = scene.ws.impulses[base + 3 * c + i] = v;
        }
        const double worst[4]{solver.block_max(moved), solver.block_max(feasibility),
                              solver.block_max(complementarity), solver.block_max(friction)};
        if (!thread) {
          report.iterations = iterations + 1;
          report.inner_iterations = steps;
          report.penalty = options.penalty;
          report.primal_error = worst[0];
          report.dual_error = 0;
          report.feasibility_error = worst[1];
          report.complementarity_error = worst[2];
          report.friction_error = worst[3];
          scene.pending[w] = 0;
        }
        return;
      }
    }
    if (round + 1 == rounds) {
      if (!thread) {
        scene.pending[w] = -1; // a larger block would not do better
      }
      return;
    }
    if (start < 2) {
      continue;
    }
    // A short run of ADMM finds another contact regime to start from.
    if (!started) {
      started = true;
      solver.gradient(p, g);
      const double lift = mu * hypot(g[1], g[2]);
      for (int i = 0; i < 3; ++i) {
        u[i] = c >= 0 ? -(g[i] + (i ? 0. : lift)) / rho : 0.;
        x[i] = p[i];
      }
    }
    constexpr double proximal = 1e-6;
    bool stale = true;
    for (int k = 0; k < burst; ++k) {
      const bool quick = rho >= 1e-3;
      if (stale && !(quick ? solver.rough.shifted(float(rho + proximal))
                           : solver.exact.shifted(rho + proximal))) {
    if (!thread) scene.pending[w] = 4;
    return;
  }
      stale = false;
      double v[3];
      const double lift = mu * rho * hypot(u[1], u[2]);
      for (int i = 0; i < 3; ++i) {
        v[i] = solver.b[i] - (i ? 0. : lift) + proximal * x[i] + rho * (p[i] - u[i]);
      }
      if (quick) {
        const float r[3]{float(v[0]), float(v[1]), float(v[2])};
        float d[3];
        solver.rough.solve(r, d);
        for (int i = 0; i < 3; ++i) {
          x[i] = d[i];
        }
      } else {
        solver.exact.solve(v, x);
      }
      const auto z = onto_cone({x[0] + u[0], x[1] + u[1], x[2] + u[2]}, mu);
      const double next[3]{z.x, z.y, z.z};
      double apart = 0, change = 0;
      for (int i = 0; i < 3; ++i) {
        const double d = c >= 0 ? x[i] - next[i] : 0.;
        apart = fmax(apart, fabs(d));
        change = fmax(change, fabs(rho * (next[i] - p[i])));
        u[i] += d;
        p[i] = c >= 0 ? next[i] : 0.;
      }
      ++iterations;
      if (k % 5 == 4) {
        const double rp = solver.block_max(apart), rd = solver.block_max(change);
        const double old = rho;
        if (rp > 3 * rd) {
          rho = fmin(4 * rho, 1e4);
        } else if (rd > 3 * rp) {
          rho = fmax(rho / 4, 1e-6);
        }
        stale = rho != old;
        for (double &d : u) {
          d *= old / rho;
        }
      }
    }
  }
}
