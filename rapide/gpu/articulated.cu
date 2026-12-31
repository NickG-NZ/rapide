#include "rapide/gpu/articulated_kernels.hpp"
#include "rapide/gpu/warp_ldlt.cuh"
#include <climits>
#include <cuda_runtime.h>

namespace rapide::gpu::detail::articulated {
namespace {
// Tile a contact row's ancestor walk into a fixed-width shared-memory window
// [base, base + tile), tracking the next visited DOF above the window so the
// caller skips empty DOF ranges (e.g. uninvolved robots or fingers).
template <int rows, int tile, class Real> struct TiledColumns {
  Real *jac, *response;
  int base;
  int *next_dof;
  unsigned *touched;

  __device__ void set(int dof, Real j, Real dv) const {
    const int k = dof - base;
    if (k >= 0 && k < tile) {
      jac[k * rows] = j;
      response[k * rows] = dv;
      if (touched) {
        *touched |= (1u << k);
      }
    } else if (dof >= base + tile && dof < *next_dof) {
      *next_dof = dof;
    }
  }
};

template <class Real>
__device__ BasicVector<Real> triple(Real value, int start) {
  return {__shfl_sync(0xffffffffu, value, start),
          __shfl_sync(0xffffffffu, value, start + 1),
          __shfl_sync(0xffffffffu, value, start + 2)};
}

template <class Real>
__device__ Real error(BasicVector<Real> p, BasicVector<Real> v, Real mu) {
  struct {
    Real feasibility_error, complementarity_error, friction_error;
  } r{};
  if (!finite(p) || !Step::residual(p, v, mu, r)) {
    return INFINITY;
  }
  return ::fmax(r.feasibility_error,
                ::fmax(r.complementarity_error, r.friction_error));
}

template <class Real> __device__ Real warp_sum(Real x) {
  for (int offset = 16; offset; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
  }
  return x;
}

__device__ int warp_min_int(int x) {
  for (int offset = 16; offset; offset >>= 1) {
    const int other = __shfl_xor_sync(0xffffffffu, x, offset);
    if (other < x) {
      x = other;
    }
  }
  return x;
}

__device__ unsigned warp_or_u32(unsigned x) {
  for (int offset = 16; offset; offset >>= 1) {
    x |= __shfl_xor_sync(0xffffffffu, x, offset);
  }
  return x;
}

template <int warps, class Real>
__device__ Real block_sum(Real x, Real *warp_buf) {
  x = warp_sum(x);
  const int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
  if (!lid) {
    warp_buf[wid] = x;
  }
  __syncthreads();
  Real total = 0;
#pragma unroll
  for (int w = 0; w < warps; ++w) {
    total += warp_buf[w];
  }
  __syncthreads();
  return total;
}

template <int warps, class Real>
__device__ Real block_max(Real x, Real *warp_buf) {
  for (int offset = 16; offset; offset >>= 1) {
    x = ::fmax(x, __shfl_xor_sync(0xffffffffu, x, offset));
  }
  const int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
  if (!lid) {
    warp_buf[wid] = x;
  }
  __syncthreads();
  Real best = warp_buf[0];
#pragma unroll
  for (int w = 1; w < warps; ++w) {
    best = ::fmax(best, warp_buf[w]);
  }
  __syncthreads();
  return best;
}

template <int warps>
__device__ int block_min_int(int x, int *warp_buf) {
  x = warp_min_int(x);
  const int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
  if (!lid) {
    warp_buf[wid] = x;
  }
  __syncthreads();
  int best = warp_buf[0];
#pragma unroll
  for (int w = 1; w < warps; ++w) {
    if (warp_buf[w] < best) {
      best = warp_buf[w];
    }
  }
  __syncthreads();
  return best;
}

// Leave headroom for rounding when the physical velocities are independently
// reconstructed. Acceptance still uses the exact caller-supplied tolerance.
template <class Real> __device__ Real threshold_for(double tolerance) {
  return Real((std::is_same_v<Real, float> ? .5 : .999) * tolerance);
}

// Several coplanar points on a foot can make W singular. CG on the
// sticking system still works when the velocity target is in its range.
// Reject any candidate outside the cones or with a poor physical residual.
template <int rows, class Real>
__device__ int sticking(const Real (&w)[rows][rows], int n, Real mu,
                        Real tolerance, Real &v, Real &p) {
  const int lane = threadIdx.x;
  constexpr unsigned mask = 0xffffffffu;
  const bool active = lane < n;
  const int row = active ? lane : 0;
  const int base = 3 * (row / 3);
  Real r = active ? -v : 0, d = r, x = active ? p : 0;
  Real rr = warp_sum(r * r);
  for (int k = 1; k <= 16 && rr > 0; ++k) {
    Real wd = 0;
    for (int j = 0; j < n; ++j) {
      wd += w[j][row] * __shfl_sync(mask, d, j);
    }
    if (!active) {
      wd = 0;
    }
    const Real denom = warp_sum(d * wd);
    if (!(denom > 0)) {
      break;
    }
    const Real alpha = rr / denom;
    x += alpha * d;
    r -= alpha * wd;
    const Real next = warp_sum(r * r);
    if (next <= tolerance * tolerance) {
      const auto trial = triple(x, base);
      const auto speed = triple(-r, base);
      const bool ok = ::hypot(trial.y, trial.z) <= mu * trial.x &&
                      error(trial, speed, mu) <= tolerance;
      if (__all_sync(mask, !active || ok)) {
        p = x;
        v = -r;
        return k;
      }
      break;
    }
    d = r + d * (next / rr);
    rr = next;
  }
  return 0;
}

template <class Real>
__global__ void prepare(StepT<Real> step, DeviceContactBatch contacts,
                        Results scratch, int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds) {
    return;
  }
  auto &report = scratch.reports[step.world];
  if (!step.validate(contacts, scratch.impulses, report)) {
    report.iterations = -1;
    atomicCAS(failure, 0, int(step.world) + 1);
  }
}

__device__ int uf_find(int *parent, int x) {
  int r = x;
  while (parent[r] != r) {
    r = parent[r];
  }
  while (parent[x] != r) {
    const int next = parent[x];
    parent[x] = r;
    x = next;
  }
  return r;
}

// Validate contacts and partition each world's active contacts into
// dynamically independent tree islands, bucketing by active contact count.
template <class Real>
__global__ void prepare_islands(StepT<Real> step, DeviceContactBatch contacts,
                                Results scratch, IslandWorkspace ws, int dofs,
                                int wide_limit, int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds) {
    return;
  }
  auto &report = scratch.reports[step.world];
  if (!step.validate(contacts, scratch.impulses, report)) {
    report.iterations = -1;
    atomicCAS(failure, 0, int(step.world) + 1);
    return;
  }
  const int count = report.contacts;
  if (!count) {
    return;
  }
  const auto emit_bucket = [&](int c) -> int {
    if (c <= 8) {
      return 0;
    }
    if (c <= 16) {
      return 1;
    }
    if (c <= wide_limit) {
      return 2;
    }
    return 3;
  };
  if (ws.num_trees <= 1) {
    const int idx = atomicAdd(&ws.bucket_counts[4], 1);
    ws.islands[idx] = {int(step.world), 0, count, 0};
    const int b = emit_bucket(count);
    ws.buckets[b][atomicAdd(&ws.bucket_counts[b], 1)] = idx;
    return;
  }
  const DeviceContact *pts =
      contacts.contacts + step.world * contacts.capacity;
  const int nt = ws.num_trees;
  int local_parent[64], local_id[64], local_cnt[64], local_off[64],
      local_min_dof[64];
  int *parent = local_parent;
  int *island_id = local_id;
  int *island_cnt = local_cnt;
  int *island_off = local_off;
  int *island_min_dof = local_min_dof;
  if (nt > 64) {
    int *base = ws.uf_scratch + step.world * (5 * nt);
    parent = base;
    island_id = base + nt;
    island_cnt = base + 2 * nt;
    island_off = base + 3 * nt;
    island_min_dof = base + 4 * nt;
  }
  for (int t = 0; t < nt; ++t) {
    parent[t] = t;
    island_id[t] = -1;
  }
  for (int i = 0; i < count; ++i) {
    const int ta = step.nodes[pts[i].a].tree;
    const int tb = step.nodes[pts[i].b].tree;
    if (ta >= 0 && tb >= 0) {
      const int ra = uf_find(parent, ta);
      const int rb = uf_find(parent, tb);
      if (ra != rb) {
        if (ra < rb) {
          parent[rb] = ra;
        } else {
          parent[ra] = rb;
        }
      }
    }
  }
  int num_islands = 0;
  for (int i = 0; i < count; ++i) {
    const int ta = step.nodes[pts[i].a].tree;
    const int tb = step.nodes[pts[i].b].tree;
    const int t = ta >= 0 ? ta : tb;
    const int r = uf_find(parent, t);
    int id = island_id[r];
    if (id < 0) {
      id = num_islands++;
      island_id[r] = id;
      island_cnt[id] = 0;
      island_min_dof[id] = dofs;
    }
    if (ta >= 0 && ws.tree_dof_offset[ta] < island_min_dof[id]) {
      island_min_dof[id] = ws.tree_dof_offset[ta];
    }
    if (tb >= 0 && ws.tree_dof_offset[tb] < island_min_dof[id]) {
      island_min_dof[id] = ws.tree_dof_offset[tb];
    }
    ++island_cnt[id];
  }
  int cursor = int(step.world * contacts.capacity);
  for (int id = 0; id < num_islands; ++id) {
    island_off[id] = cursor;
    cursor += island_cnt[id];
  }
  for (int i = 0; i < count; ++i) {
    const int ta = step.nodes[pts[i].a].tree;
    const int tb = step.nodes[pts[i].b].tree;
    const int r = uf_find(parent, ta >= 0 ? ta : tb);
    const int id = island_id[r];
    ws.contact_order[island_off[id]++] = i;
  }
  const int first = atomicAdd(&ws.bucket_counts[4], num_islands);
  for (int id = 0; id < num_islands; ++id) {
    const int idx = first + id;
    const int c = island_cnt[id];
    const int min_dof = island_min_dof[id] < dofs ? island_min_dof[id] : 0;
    ws.islands[idx] = {int(step.world), island_off[id] - c, c, min_dof};
    const int b = emit_bucket(c);
    ws.buckets[b][atomicAdd(&ws.bucket_counts[b], 1)] = idx;
  }
}

template <class Real>
__global__ void factor(StepT<Real> step, double beta_dt, int start,
                       Results scratch, int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds) {
    return;
  }
  if (atomicAdd(&scratch.reports[step.world].iterations, 0) < 0) {
    return;
  }
  if (!step.factor_chain(step.nodes[start + blockIdx.y].chain, beta_dt)) {
    atomicExch(&scratch.reports[step.world].iterations, -1);
    atomicCAS(failure, 0, int(step.world) + 1);
  }
}

template <class Real>
__global__ void recover_level(StepT<Real> step, int start, Results scratch) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds ||
      scratch.reports[step.world].iterations < 0) {
    return;
  }
  step.recover_chain(step.nodes[start + blockIdx.y].chain);
}

// One thread per world for small coupled manifolds. The nonlinear
// projection is serial in contact order. Tiling the reduced matrices
// across worlds lets neighboring threads consume the same matrix element
// without repeating the projection in every lane of a warp.
template <class Real> struct Tile {
  Real *data;
  size_t stride;

  __device__ Real &at(int row, int col) const {
    return data[(row * 12 + col) * stride];
  }

  __device__ BasicVector<Real> column(int i, int col) const {
    return {at(3 * i, col), at(3 * i + 1, col), at(3 * i + 2, col)};
  }
};

template <class Real>
__global__ void sweep(StepT<Real> step, DeviceContactBatch contacts,
                      ContactSolverOptions options, Results scratch,
                      Real *matrix) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds) {
    return;
  }
  auto &report = scratch.reports[step.world];
  const int count = report.contacts;
  if (report.iterations < 0 || !count || report.sticking_iterations) {
    return;
  }
  const Tile<Real> tile{matrix + step.world, step.worlds};
  BasicVector<Real> v[4]{}, p[4]{};
  Real mu[4]{};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k < count) {
      v[k] = {tile.at(12, 3 * k), tile.at(12, 3 * k + 1),
              tile.at(12, 3 * k + 2)};
      p[k] = scratch.impulses[step.index(k)].template cast<Real>();
      mu[k] = contacts.contacts[step.world * contacts.capacity + k].friction;
    }
  }
  int iteration = 0;
  for (; iteration < options.max_iterations;) {
    ++iteration;
    for (int i = 0; i < count; ++i) {
      const int j = i * 3;
      const MobilityT<Real> a{tile.at(j, j),         tile.at(j + 1, j),
                              tile.at(j + 2, j),     tile.at(j + 1, j + 1),
                              tile.at(j + 2, j + 1), tile.at(j + 2, j + 2)};
      BasicVector<Real> old{}, speed{};
      Real friction = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (i == k) {
          old = p[k];
          speed = v[k];
          friction = mu[k];
        }
      }
      const auto next = a.update(old, speed, friction);
      const auto delta = next - old;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < count) {
          v[k] = v[k] + tile.column(k, j) * delta.x +
                 tile.column(k, j + 1) * delta.y +
                 tile.column(k, j + 2) * delta.z;
          if (k == i) {
            p[k] = next;
          }
        }
      }
    }
    Real worst = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < count) {
        worst = ::fmax(worst, error(p[k], v[k], mu[k]));
      }
    }
    if (worst <= threshold_for<Real>(options.tolerance)) {
      break;
    }
  }
  report.iterations = iteration;
  const auto *points = contacts.contacts + step.world * contacts.capacity;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k < count) {
      const Vector imp = p[k].template cast<double>();
      scratch.impulses[step.index(k)] = imp;
      if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
        const auto &c = points[k];
        const auto f = frame(c, step.dt, options);
        step.template visit<true>(c, f.n * imp.x + f.t * imp.y + f.u * imp.z);
      }
    }
  }
}

// When points share a rigid foot, a nearly null mode can take thousands
// of point updates to move the load from one edge to the other. Try a
// coupled redistribution on just the reduced contact problem. Alternate
// a small shift for load transfer with a larger one to restore consensus.
// Both stages use the same physical acceptance test as PGS.
template <class Real>
__device__ int redistribute(const Real (&w)[24][24], Real *factor, int n,
                            Real mu, Real free_speed, Real threshold,
                            int budget, Real &p, Real &v) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x;
  const int row = lane < n ? lane : 0, base = 3 * (row / 3);
  Real dual = 0, z = p;
  int steps = 0;
  while (steps < budget) {
    const Real rho = (steps / 25) % 2 ? Real(.01) : Real(1e-5);
    if (!warp_ldlt<24>(&w[0][0], factor, n, 24, 24, rho, mask)) {
      break;
    }
    for (int k = 0; k < 25 && steps < budget; ++k) {
      ++steps;
      const auto y = triple(dual, base);
      const Real shift = lane == base ? mu * ::hypot(y.y, y.z) : Real(0);
      const Real x =
          warp_solve(rho * z - dual - free_speed - shift, factor, n, 24);
      const auto projected = cone(triple(x + dual / rho, base), mu);
      z = lane < n ? component(projected, lane % 3) : 0;
      dual += rho * (x - z);
      Real speed = free_speed;
      for (int j = 0; j < n; ++j) {
        speed += w[j][row] * __shfl_sync(mask, z, j);
      }
      const auto velocity = triple(speed, base);
      if (__all_sync(mask, lane >= n ||
                               error(projected, velocity, mu) <= threshold)) {
        p = z;
        v = speed;
        return steps;
      }
    }
  }
  // Keep the original PGS iterate if the coupled trial did not solve it.
  return -steps;
}

// Warp-level solver for any island with 1..4 (rows=12) or 1..8 (rows=24)
// active contacts, independent of the model's total body or DOF count.
template <int rows, class Real>
__device__ void solve_warp_island(StepT<Real> step, DeviceContactBatch contacts,
                                  ContactSolverOptions options, Results scratch,
                                  Results previous, int dofs,
                                  const int *dof_node, const int *contact_order,
                                  IslandDesc desc, Real *matrix,
                                  Real *jac, Real *response,
                                  Real (&w)[rows][rows]) {
  constexpr unsigned mask = 0xffffffffu;
  constexpr int tile = 32;
  const int lane = threadIdx.x;
  step.world = desc.world;
  auto &report = scratch.reports[step.world];
  const int count = desc.count;
  if (report.iterations < 0 || !count) {
    return;
  }
  const int n = count * 3;
  const bool active = lane < n;
  const int point = active ? lane / 3 : 0;
  const int axis = lane % 3;
  const int slot =
      active ? (contact_order ? contact_order[desc.offset + point] : point) : 0;
  Real mu = 0, v = 0, p = 0;
  const bool warm =
      options.warm_start &&
      previous.reports[step.world].contacts == report.contacts;
  const DeviceContact *world_pts =
      contacts.contacts + step.world * contacts.capacity;
  DeviceContact c{};
  ContactFrame f{};
  Vector dir{};
  if (active) {
    c = world_pts[slot];
    f = frame(c, step.dt, options);
    mu = c.friction;
    dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
    if (warm) {
      p = component(
          cone(previous.impulses[step.index(slot)].template cast<Real>(), mu),
          axis);
    }
    for (int j = 0; j < n; ++j) {
      w[j][lane] = 0;
    }
  }

  // Assemble W = J M^-1 J' in 32-DOF tiles, skipping untouched DOF ranges.
  int base_dof = desc.min_dof;
  int tile_len = 0;
  bool single_tile = true;
  unsigned touched_mask = 0;
  for (int pass = 0;; ++pass) {
    tile_len = dofs - base_dof;
    if (tile_len > tile) {
      tile_len = tile;
    }
    if (tile_len < 0) {
      tile_len = 0;
    }
    int next_dof = INT_MAX;
    unsigned local_touched = 0;
    if (active) {
      for (int k = 0; k < tile_len; ++k) {
        jac[k * rows + lane] = 0;
        response[k * rows + lane] = 0;
      }
      TiledColumns<rows, tile, Real> cols{
          jac + lane, response + lane, base_dof, &next_dof,
          pass == 0 ? &local_touched : nullptr};
      const auto resp = step.template visit<false>(c, dir, cols);
      if (pass == 0) {
        v = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
      }
    }
    if (pass == 0) {
      touched_mask = warp_or_u32(local_touched);
    }
    __syncwarp();
    if (active) {
      for (int j = 0; j < n; ++j) {
        Real dot = 0;
#pragma unroll 4
        for (int k = 0; k < tile_len; ++k) {
          dot += jac[k * rows + lane] * response[k * rows + j];
        }
        w[j][lane] += dot;
      }
    }
    const int next_base = warp_min_int(next_dof);
    if (next_base == INT_MAX) {
      break;
    }
    single_tile = false;
    base_dof = next_base;
    __syncwarp();
  }
  __syncwarp();

  const int row = active ? lane : 0;
  const int base = 3 * point;
  const Real free_speed = v;
  if (warm) {
    Real trial = v;
    for (int j = 0; j < n; ++j) {
      trial += w[j][row] * __shfl_sync(mask, p, j);
    }
    // Slot order and even bodies can change. Screen the whole candidate
    // against the current contact problem before using it.
    Real before = error({}, triple(v, base), mu);
    Real after = error(triple(p, base), triple(trial, base), mu);
    for (int offset = 16; offset; offset >>= 1) {
      before = ::fmax(before, __shfl_xor_sync(mask, before, offset));
      after = ::fmax(after, __shfl_xor_sync(mask, after, offset));
    }
    if (after < before) {
      v = trial;
    } else {
      p = 0;
    }
  }
  // Try full sticking on cold support or a broad patch. Favor a warm
  // sweep on small manifolds, especially when a point is already sliding.
  const bool predict =
      __all_sync(mask, !active || mu > 0) && count > 1 && (count > 4 || !warm);
  const Real threshold = threshold_for<Real>(options.tolerance);
  const int predictor = predict ? sticking(w, n, mu, threshold, v, p) : 0;
  if constexpr (rows == 12) {
    if (matrix && !predictor) {
      const Tile<Real> t{matrix + step.world, step.worlds};
      const auto impulse = triple(p, base);
      if (active) {
        for (int j = 0; j < n; ++j) {
          t.at(row, j) = w[j][row];
        }
        t.at(12, row) = v;
        if (axis == 0) {
          scratch.impulses[step.index(slot)] = impulse.template cast<double>();
        }
      }
      return;
    }
  }
  int iterations = 0, coupled = 0;
  for (; !predictor && iterations + coupled < options.max_iterations;) {
    ++iterations;
    for (int j = 0; j < n; j += 3) {
      const MobilityT<Real> a{w[j][j],         w[j][j + 1],     w[j][j + 2],
                              w[j + 1][j + 1], w[j + 1][j + 2], w[j + 2][j + 2]};
      const auto old = triple(p, j);
      const auto next = a.update(old, triple(v, j), __shfl_sync(mask, mu, j));
      const auto delta = next - old;
      v += w[j][row] * delta.x + w[j + 1][row] * delta.y +
           w[j + 2][row] * delta.z;
      if (base == j) {
        p = component(next, axis);
      }
    }
    const Real e = error(triple(p, base), triple(v, base), mu);
    if (__all_sync(mask, !active || e <= threshold)) {
      break;
    }
    if constexpr (rows == 24) {
      if (iterations == 8 && count > 4 && options.max_iterations > iterations) {
        // Reuse the dead Jacobian storage for the shifted factor.
        const int remaining = options.max_iterations - iterations;
        const int result =
            redistribute(w, jac, n, mu, free_speed, threshold,
                         remaining < 200 ? remaining : 200, p, v);
        coupled = result < 0 ? -result : result;
        if (result > 0) {
          break;
        }
      }
    }
  }
  const auto impulse = triple(p, base);
  if (active && axis == 0) {
    scratch.impulses[step.index(slot)] = impulse.template cast<double>();
  }
  if (single_tile && dof_node) {
    // All touched DOFs live in [base_dof, base_dof + tile_len) and response
    // was preserved in shared memory. Apply deltas across all lanes in parallel.
    Real delta = 0;
    for (int j = 0; j < n; ++j) {
      const auto imp = __shfl_sync(mask, p, j);
      if (lane < tile_len) {
        delta += response[lane * rows + j] * imp;
      }
    }
    jac[lane] = delta;
    __syncwarp();
    if (lane < tile_len && (touched_mask & (1u << lane))) {
      const int b = dof_node[base_dof + lane];
      if (b >= 0) {
        const auto &node = step.nodes[b];
        auto &body = step.body(b);
        if (node.kind == Kind::Floating) {
          body.velocity =
              body.velocity +
              SpatialT<Real>{{jac[lane], jac[lane + 1], jac[lane + 2]},
                             {jac[lane + 3], jac[lane + 4], jac[lane + 5]}};
        } else if (node.kind == Kind::Hinge || node.kind == Kind::Slider) {
          body.link.speed += jac[lane];
        }
      }
    }
  } else {
    __syncwarp();
    if (!lane) {
      for (int i = 0; i < count; ++i) {
        const int s = contact_order ? contact_order[desc.offset + i] : i;
        const Vector imp = scratch.impulses[step.index(s)];
        if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
          const auto &ci = world_pts[s];
          const auto fi = frame(ci, step.dt, options);
          step.template visit<true>(
              ci, fi.n * imp.x + fi.t * imp.y + fi.u * imp.z);
        }
      }
    }
  }
  if (!lane) {
    if (contact_order) {
      atomicMax(&report.iterations, iterations);
      atomicMax(&report.sticking_iterations, predictor);
      atomicMax(&report.redistribution_iterations, coupled);
    } else {
      report.iterations = iterations;
      report.sticking_iterations = predictor;
      report.redistribution_iterations = coupled;
    }
  }
}

template <int rows, class Real>
__global__ void solve_contacts_direct(StepT<Real> step,
                                      DeviceContactBatch contacts,
                                      ContactSolverOptions options,
                                      Results scratch, Results previous,
                                      int dofs, const int *dof_node,
                                      Real *matrix) {
  __shared__ Real jac[32 * rows], response[32 * rows], w[rows][rows];
  const int world = blockIdx.x;
  const IslandDesc desc{world, 0, scratch.reports[world].contacts, 0};
  solve_warp_island<rows, Real>(step, contacts, options, scratch, previous,
                                dofs, dof_node, nullptr, desc, matrix, jac,
                                response, w);
}

template <int rows, class Real>
__global__ void solve_islands_warp(StepT<Real> step,
                                   DeviceContactBatch contacts,
                                   ContactSolverOptions options,
                                   Results scratch, Results previous, int dofs,
                                   IslandWorkspace ws) {
  __shared__ Real jac[32 * rows], response[32 * rows], w[rows][rows];
  const int total = ws.bucket_counts[0];
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const IslandDesc desc = ws.islands[ws.buckets[0][idx]];
    solve_warp_island<rows, Real>(step, contacts, options, scratch, previous,
                                  dofs, ws.dof_node, ws.contact_order, desc,
                                  nullptr, jac, response, w);
  }
}

// ── Block-level coupled solver for 9..16 (rows=48) and 17..32 (rows=96) ──────

__device__ __forceinline__ int tri_off(int r) { return (r * (r + 1)) >> 1; }

template <class Real>
__device__ __forceinline__ Real tri_get(const Real *w, int r, int c) {
  return r >= c ? w[tri_off(r) + c] : w[tri_off(c) + r];
}

template <int rows, int tile, class Real>
constexpr std::size_t block_smem_bytes() {
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work =
      std::size_t(2) * tile * rows > tri ? std::size_t(2) * tile * rows : tri;
  // w[tri] + union(jac+response, factor)[work] + 8 * rows vectors + scalars
  constexpr std::size_t vecs = 8 * std::size_t(rows) + 16;
  return (tri + work + vecs) * sizeof(Real) + 16 * sizeof(int);
}

template <int rows, int warps, class Real>
__device__ bool block_ldlt(const Real *w, Real *L, Real *col_a, int n, Real rho,
                           int *flag) {
  const int t = threadIdx.x;
  if (!t) {
    *flag = 1;
  }
  if (t < n) {
    const int base = tri_off(t);
    for (int c = 0; c <= t; ++c) {
      L[base + c] = w[base + c] + (c == t ? rho : Real(0));
    }
  }
  __syncthreads();
  for (int k = 0; k < n; ++k) {
    if (t == k) {
      const Real pivot = L[tri_off(k) + k];
      if (!(pivot > 0) || !finite(pivot)) {
        *flag = 0;
      } else {
        L[tri_off(k) + k] = Real(1) / pivot;
      }
    }
    __syncthreads();
    if (!(*flag)) {
      return false;
    }
    const Real inv = L[tri_off(k) + k];
    if (t > k && t < n) {
      const int idx = tri_off(t) + k;
      const Real a_tk = L[idx];
      const Real l_tk = a_tk * inv;
      if (!finite(l_tk)) {
        *flag = 0;
      }
      col_a[t] = a_tk;
      L[idx] = l_tk;
    }
    __syncthreads();
    if (!(*flag)) {
      return false;
    }
    if (t > k && t < n) {
      const int base = tri_off(t);
      const Real l_tk = L[base + k];
      for (int c = k + 1; c <= t; ++c) {
        L[base + c] -= l_tk * col_a[c];
      }
    }
    __syncthreads();
  }
  return true;
}

template <class Real>
__device__ void block_ldlt_solve(const Real *L, Real *s, int n) {
  const int t = threadIdx.x;
  for (int k = 0; k < n; ++k) {
    const Real yk = s[k];
    if (t > k && t < n) {
      s[t] -= L[tri_off(t) + k] * yk;
    }
    __syncthreads();
  }
  if (t < n) {
    s[t] *= L[tri_off(t) + t];
  }
  __syncthreads();
  for (int k = n - 1; k >= 0; --k) {
    const Real xk = s[k];
    if (t < k) {
      s[t] -= L[tri_off(k) + t] * xk;
    }
    __syncthreads();
  }
}

template <int rows, int warps, class Real>
__device__ int sticking_block(const Real *w, int n, const Real *mu,
                              Real threshold, Real *p, Real *v, Real *r_buf,
                              Real *d_buf, Real *x_buf, Real *warp_buf) {
  const int t = threadIdx.x;
  const bool active = t < n;
  const int point = active ? t / 3 : 0;
  const int base = 3 * point;
  const Real mu_i = active ? mu[point] : Real(0);
  if (active) {
    r_buf[t] = -v[t];
    d_buf[t] = -v[t];
    x_buf[t] = p[t];
  }
  __syncthreads();
  Real rr = block_sum<warps>(active ? r_buf[t] * r_buf[t] : Real(0), warp_buf);
  constexpr int max_cg = rows <= 48 ? 24 : 32;
  for (int k = 1; k <= max_cg && rr > 0; ++k) {
    Real wd = 0;
    if (active) {
      for (int j = 0; j < n; ++j) {
        wd += tri_get(w, t, j) * d_buf[j];
      }
    }
    const Real denom =
        block_sum<warps>(active ? d_buf[t] * wd : Real(0), warp_buf);
    if (!(denom > 0)) {
      break;
    }
    const Real alpha = rr / denom;
    if (active) {
      x_buf[t] += alpha * d_buf[t];
      r_buf[t] -= alpha * wd;
    }
    __syncthreads();
    const Real next =
        block_sum<warps>(active ? r_buf[t] * r_buf[t] : Real(0), warp_buf);
    if (next <= threshold * threshold) {
      bool ok = true;
      if (active) {
        const BasicVector<Real> trial{x_buf[base], x_buf[base + 1],
                                      x_buf[base + 2]};
        const BasicVector<Real> speed{-r_buf[base], -r_buf[base + 1],
                                      -r_buf[base + 2]};
        ok = ::hypot(trial.y, trial.z) <= mu_i * trial.x &&
             error(trial, speed, mu_i) <= threshold;
      }
      if (__syncthreads_and(ok)) {
        if (active) {
          p[t] = x_buf[t];
          v[t] = -r_buf[t];
        }
        __syncthreads();
        return k;
      }
      break;
    }
    const Real beta = next / rr;
    if (active) {
      d_buf[t] = r_buf[t] + beta * d_buf[t];
    }
    __syncthreads();
    rr = next;
  }
  return 0;
}

template <int rows, int warps, class Real>
__device__ int redistribute_block(const Real *w, Real *L, Real *col_a, int n,
                                  const Real *mu, const Real *free_v,
                                  Real threshold, int budget, Real *p, Real *v,
                                  Real *z_buf, Real *dual_buf, Real *s_buf,
                                  int *flag) {
  const int t = threadIdx.x;
  const bool active = t < n;
  const int point = active ? t / 3 : 0;
  const int base = 3 * point;
  const Real mu_i = active ? mu[point] : Real(0);
  if (active) {
    z_buf[t] = p[t];
    dual_buf[t] = 0;
  }
  __syncthreads();
  int steps = 0;
  while (steps < budget) {
    const Real rho = (steps / 25) % 2 ? Real(.01) : Real(1e-5);
    if (!block_ldlt<rows, warps>(w, L, col_a, n, rho, flag)) {
      break;
    }
    for (int k = 0; k < 25 && steps < budget; ++k) {
      ++steps;
      if (active) {
        const Real shift =
            (t == base)
                ? mu_i * ::hypot(dual_buf[base + 1], dual_buf[base + 2])
                : Real(0);
        s_buf[t] = rho * z_buf[t] - dual_buf[t] - free_v[t] - shift;
      }
      __syncthreads();
      block_ldlt_solve(L, s_buf, n);
      // s_buf[t] now holds x_t.
      Real next_z = 0;
      if (active) {
        const BasicVector<Real> cand{
            s_buf[base] + dual_buf[base] / rho,
            s_buf[base + 1] + dual_buf[base + 1] / rho,
            s_buf[base + 2] + dual_buf[base + 2] / rho};
        const auto projected = cone(cand, mu_i);
        next_z = component(projected, t % 3);
        dual_buf[t] += rho * (s_buf[t] - next_z);
      }
      __syncthreads();
      if (active) {
        z_buf[t] = next_z;
      }
      __syncthreads();
      Real speed = 0;
      if (active) {
        speed = free_v[t];
        for (int j = 0; j < n; ++j) {
          speed += tri_get(w, t, j) * z_buf[j];
        }
        s_buf[t] = speed;
      }
      __syncthreads();
      bool ok = true;
      if (active) {
        const BasicVector<Real> proj{z_buf[base], z_buf[base + 1],
                                     z_buf[base + 2]};
        const BasicVector<Real> vel{s_buf[base], s_buf[base + 1],
                                    s_buf[base + 2]};
        ok = error(proj, vel, mu_i) <= threshold;
      }
      if (__syncthreads_and(ok)) {
        if (active) {
          p[t] = z_buf[t];
          v[t] = s_buf[t];
        }
        __syncthreads();
        return steps;
      }
    }
  }
  return -steps;
}

template <int rows, int threads, int tile, int bucket_id, class Real>
__global__ void solve_islands_block(StepT<Real> step,
                                    DeviceContactBatch contacts,
                                    ContactSolverOptions options,
                                    Results scratch, Results previous, int dofs,
                                    IslandWorkspace ws) {
  constexpr int warps = threads / 32;
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work =
      std::size_t(2) * tile * rows > tri ? std::size_t(2) * tile * rows : tri;
  extern __shared__ unsigned char smem_raw[];
  Real *smem = reinterpret_cast<Real *>(smem_raw);
  Real *w = smem;
  Real *work_buf = w + tri;
  Real *jac = work_buf;
  Real *response = work_buf + std::size_t(tile) * rows;
  Real *p = work_buf + work;
  Real *v = p + rows;
  Real *free_v = v + rows;
  Real *buf1 = free_v + rows;
  Real *buf2 = buf1 + rows;
  Real *buf3 = buf2 + rows;
  Real *buf4 = buf3 + rows;
  Real *mu = buf4 + rows; // uses rows/3 entries; next slots hold warp_buf/delta
  Real *warp_buf = mu + (rows / 3);
  Real *delta_s = warp_buf + 8;
  int *ibuf = reinterpret_cast<int *>(mu + rows + 16);

  const int t = threadIdx.x;
  const int total = ws.bucket_counts[bucket_id];
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const IslandDesc desc = ws.islands[ws.buckets[bucket_id][idx]];
    step.world = desc.world;
    auto &report = scratch.reports[step.world];
    const int count = desc.count;
    if (report.iterations < 0 || !count) {
      continue;
    }
    const int n = count * 3;
    const bool active = t < n;
    const int point = active ? t / 3 : 0;
    const int axis = t % 3;
    const int base = 3 * point;
    const int slot =
        active
            ? (ws.contact_order ? ws.contact_order[desc.offset + point] : point)
            : 0;
    const bool warm =
        options.warm_start &&
        previous.reports[step.world].contacts == report.contacts;
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;
    DeviceContact c{};
    ContactFrame f{};
    Vector dir{};
    if (active) {
      c = world_pts[slot];
      f = frame(c, step.dt, options);
      if (axis == 0) {
        mu[point] = Real(c.friction);
      }
      dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
      p[t] = warm ? component(cone(previous.impulses[step.index(slot)]
                                       .template cast<Real>(),
                                   Real(c.friction)),
                              axis)
                  : Real(0);
      const int row_base = tri_off(t);
      for (int j = 0; j <= t; ++j) {
        w[row_base + j] = 0;
      }
    }
    __syncthreads();

    // Tiled W = J M^-1 J' assembly (lower triangle only).
    int base_dof = desc.min_dof;
    for (int pass = 0;; ++pass) {
      int tile_len = dofs - base_dof;
      if (tile_len > tile) {
        tile_len = tile;
      }
      if (tile_len < 0) {
        tile_len = 0;
      }
      int next_dof = INT_MAX;
      if (active) {
        for (int k = 0; k < tile_len; ++k) {
          jac[k * rows + t] = 0;
          response[k * rows + t] = 0;
        }
        TiledColumns<rows, tile, Real> cols{jac + t, response + t, base_dof,
                                            &next_dof, nullptr};
        const auto resp = step.template visit<false>(c, dir, cols);
        if (pass == 0) {
          v[t] = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
        }
      }
      __syncthreads();
      if (active) {
        const int row_base = tri_off(t);
        for (int j = 0; j <= t; ++j) {
          Real dot = 0;
#pragma unroll 4
          for (int k = 0; k < tile_len; ++k) {
            dot += jac[k * rows + t] * response[k * rows + j];
          }
          w[row_base + j] += dot;
        }
      }
      const int next_base = block_min_int<warps>(next_dof, ibuf);
      if (next_base == INT_MAX) {
        break;
      }
      base_dof = next_base;
      __syncthreads();
    }
    if (active) {
      free_v[t] = v[t];
    }
    __syncthreads();

    const Real mu_i = active ? mu[point] : Real(0);
    if (warm) {
      Real trial = active ? v[t] : Real(0);
      if (active) {
        for (int j = 0; j < n; ++j) {
          trial += tri_get(w, t, j) * p[j];
        }
        buf1[t] = trial;
      }
      __syncthreads();
      Real before_e = 0, after_e = 0;
      if (active && axis == 0) {
        before_e = error({}, {v[base], v[base + 1], v[base + 2]}, mu_i);
        after_e = error({p[base], p[base + 1], p[base + 2]},
                        {buf1[base], buf1[base + 1], buf1[base + 2]}, mu_i);
      }
      const Real before = block_max<warps>(before_e, warp_buf);
      const Real after = block_max<warps>(after_e, warp_buf);
      if (active) {
        if (after < before) {
          v[t] = buf1[t];
        } else {
          p[t] = 0;
        }
      }
      __syncthreads();
    }

    const bool predict = __syncthreads_and(!active || mu_i > 0) && count > 1;
    const Real threshold = threshold_for<Real>(options.tolerance);
    const int predictor =
        predict ? sticking_block<rows, warps>(w, n, mu, threshold, p, v, buf1,
                                              buf2, buf3, warp_buf)
                : 0;

    int iterations = 0, coupled = 0;
    for (; !predictor && iterations + coupled < options.max_iterations;) {
      ++iterations;
      for (int j = 0; j < n; j += 3) {
        if (!t) {
          const MobilityT<Real> a{tri_get(w, j, j),         tri_get(w, j + 1, j),
                                  tri_get(w, j + 2, j),     tri_get(w, j + 1, j + 1),
                                  tri_get(w, j + 2, j + 1), tri_get(w, j + 2, j + 2)};
          const BasicVector<Real> old{p[j], p[j + 1], p[j + 2]};
          const BasicVector<Real> speed{v[j], v[j + 1], v[j + 2]};
          const auto next = a.update(old, speed, mu[j / 3]);
          const auto delta = next - old;
          p[j] = next.x;
          p[j + 1] = next.y;
          p[j + 2] = next.z;
          delta_s[0] = delta.x;
          delta_s[1] = delta.y;
          delta_s[2] = delta.z;
        }
        __syncthreads();
        if (active) {
          v[t] += tri_get(w, t, j) * delta_s[0] +
                  tri_get(w, t, j + 1) * delta_s[1] +
                  tri_get(w, t, j + 2) * delta_s[2];
        }
        __syncthreads();
      }
      bool ok = true;
      if (active && axis == 0) {
        ok = error({p[base], p[base + 1], p[base + 2]},
                   {v[base], v[base + 1], v[base + 2]}, mu_i) <= threshold;
      }
      if (__syncthreads_and(ok)) {
        break;
      }
      if (iterations == 8 && options.max_iterations > iterations) {
        const int remaining = options.max_iterations - iterations;
        const int result = redistribute_block<rows, warps>(
            w, work_buf, buf1, n, mu, free_v, threshold,
            remaining < 200 ? remaining : 200, p, v, buf2, buf3, buf4, ibuf);
        coupled = result < 0 ? -result : result;
        if (result > 0) {
          break;
        }
      }
    }
    if (active && axis == 0) {
      scratch.impulses[step.index(slot)] =
          BasicVector<Real>{p[base], p[base + 1], p[base + 2]}
              .template cast<double>();
    }
    __syncthreads();
    if (!t) {
      for (int i = 0; i < count; ++i) {
        const int s = ws.contact_order ? ws.contact_order[desc.offset + i] : i;
        const Vector imp = scratch.impulses[step.index(s)];
        if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
          const auto &ci = world_pts[s];
          const auto fi = frame(ci, step.dt, options);
          step.template visit<true>(
              ci, fi.n * imp.x + fi.t * imp.y + fi.u * imp.z);
        }
      }
      atomicMax(&report.iterations, iterations);
      atomicMax(&report.sticking_iterations, predictor);
      atomicMax(&report.redistribution_iterations, coupled);
    }
    __syncthreads();
  }
}

// Matrix-free per-island PGS for >32 coupled contacts (no contact-count limit).
template <class Real>
__global__ void solve_islands_mf(StepT<Real> step, DeviceContactBatch contacts,
                                 ContactSolverOptions options, Results scratch,
                                 IslandWorkspace ws, int *failure) {
  const int total = ws.bucket_counts[3];
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += stride) {
    const IslandDesc desc = ws.islands[ws.buckets[3][idx]];
    step.world = desc.world;
    auto &report = scratch.reports[step.world];
    if (report.iterations < 0 || !desc.count) {
      continue;
    }
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;
    int iterations = 0;
    for (;;) {
      ++iterations;
      for (int i = 0; i < desc.count; ++i) {
        const int s = ws.contact_order ? ws.contact_order[desc.offset + i] : i;
        const auto &c = world_pts[s];
        if (!step.project(c, frame(c, step.dt, options),
                          scratch.impulses[step.index(s)])) {
          atomicExch(&report.iterations, -1);
          atomicCAS(failure, 0, int(step.world) + 1);
          return;
        }
      }
      ArticulatedSolveReport local{};
      bool ok = true;
      for (int i = 0; i < desc.count; ++i) {
        const int s = ws.contact_order ? ws.contact_order[desc.offset + i] : i;
        const auto &c = world_pts[s];
        const auto f = frame(c, step.dt, options);
        const auto vn = step.template visit<false>(c, f.n);
        const auto vt = step.template visit<false>(c, f.t);
        const auto vu = step.template visit<false>(c, f.u);
        const Vector v{double(vn.velocity) + f.bias, double(vt.velocity),
                       double(vu.velocity)};
        ok &= StepT<Real>::residual(scratch.impulses[step.index(s)], v,
                                    c.friction, local);
      }
      if (!ok) {
        atomicExch(&report.iterations, -1);
        atomicCAS(failure, 0, int(step.world) + 1);
        return;
      }
      if (local.feasibility_error <= options.tolerance &&
          local.complementarity_error <= options.tolerance &&
          local.friction_error <= options.tolerance) {
        break;
      }
      if (iterations >= options.max_iterations) {
        break;
      }
    }
    atomicMax(&report.iterations, iterations);
  }
}

template <bool do_recover, class Real>
__global__ void finish(StepT<Real> step, DeviceContactBatch contacts,
                       ContactSolverOptions options, Results scratch,
                       int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds) {
    return;
  }
  auto &r = scratch.reports[step.world];
  if (r.iterations < 0) {
    return;
  }
  if constexpr (do_recover) {
    step.recover();
  }
  const auto *points = contacts.contacts
                           ? contacts.contacts + step.world * contacts.capacity
                           : nullptr;
  bool ok = true;
  for (int i = 0; i < r.contacts; ++i) {
    const auto &c = points[i];
    ok &= step.check_contact(c, frame(c, step.dt, options),
                             scratch.impulses[step.index(i)], r);
  }
  // Always check reconstructed physical velocities. Near the rounding
  // threshold a reduced solve can pass while reconstruction fails.
  if (!ok || r.feasibility_error > options.tolerance ||
      r.complementarity_error > options.tolerance ||
      r.friction_error > options.tolerance) {
    atomicCAS(failure, 0, int(step.world) + 1);
  }
}

// Joint rows are independent after recovery. Validate and retract in
// parallel, preserving the maximum original-row error in the report.
template <class Real>
__global__ void integrate(StepT<Real> step, ContactSolverOptions options,
                          Results scratch, int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || scratch.reports[step.world].iterations < 0) {
    return;
  }
  const int i = blockIdx.y;
  double error = 0;
  if (!step.integrate_body(i, options.joint_baumgarte / step.dt,
                           options.tolerance, error)) {
    atomicCAS(failure, 0, int(step.world) + 1);
    return;
  }
  // All errors are finite and nonnegative. Their unsigned bit patterns
  // have the same ordering as their numerical values.
  if (error > 0) {
    atomicMax(reinterpret_cast<unsigned long long *>(
                  &scratch.reports[step.world].joint_error),
              static_cast<unsigned long long>(__double_as_longlong(error)));
  }
}
} // namespace

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            const IslandWorkspace &islands, int *failure, cudaStream_t stream) {
  constexpr int threads = 64;
  const int blocks = (step.worlds + threads - 1) / threads;
  const bool use_islands =
      contacts.capacity > 0 &&
      (islands.num_trees > 1 || contacts.capacity > 8);

  int wide_limit = 32;
  constexpr std::size_t smem48 = block_smem_bytes<48, 24, Real>();
  constexpr std::size_t smem96 = block_smem_bytes<96, 24, Real>();
  if (use_islands && contacts.capacity >= 17 && smem96 > 48 * 1024) {
    int device = 0, max_optin = 48 * 1024;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&max_optin,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (smem96 <= static_cast<std::size_t>(max_optin)) {
      cudaFuncSetAttribute(solve_islands_block<96, 128, 24, 2, Real>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(smem96));
    } else {
      wide_limit = 16;
    }
  }

  if (use_islands) {
    cudaMemsetAsync(islands.bucket_counts, 0, 5 * sizeof(int), stream);
    prepare_islands<<<blocks, threads, 0, stream>>>(
        step, contacts, scratch, islands, dofs, wide_limit, failure);
  } else {
    prepare<<<blocks, threads, 0, stream>>>(step, contacts, scratch, failure);
  }

  for (int i = depth - 1; i >= 0; --i) {
    const dim3 grid(blocks, levels[i + 1] - levels[i]);
    factor<<<grid, threads, 0, stream>>>(
        step, options.joint_baumgarte / step.dt, levels[i], scratch, failure);
  }

  if (contacts.capacity > 0) {
    if (!use_islands) {
      if (contacts.capacity < 2 || contacts.capacity > 4) {
        matrix = nullptr;
      }
      if (contacts.capacity <= 4) {
        solve_contacts_direct<12><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, islands.dof_node,
            matrix);
      } else {
        solve_contacts_direct<24><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, islands.dof_node,
            static_cast<Real *>(nullptr));
      }
      if (matrix) {
        sweep<<<blocks, threads, 0, stream>>>(step, contacts, options, scratch,
                                              matrix);
      }
    } else {
      const int max_ipw = islands.max_islands_per_world;
      const auto cap_grid = [&](int per_world, int ceiling) -> int {
        const std::size_t want = step.worlds * std::size_t(per_world);
        return int(want < std::size_t(ceiling) ? want : std::size_t(ceiling));
      };
      const int grid0 = cap_grid(max_ipw, 65535);
      if (grid0 > 0) {
        solve_islands_warp<24><<<grid0, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, islands);
      }
      if (contacts.capacity >= 9) {
        const int per_w =
            max_ipw < contacts.capacity / 9 ? max_ipw : contacts.capacity / 9;
        const int grid1 = cap_grid(per_w, 2048);
        if (grid1 > 0) {
          solve_islands_block<48, 64, 24, 1, Real>
              <<<grid1, 64, smem48, stream>>>(step, contacts, options, scratch,
                                              previous, dofs, islands);
        }
      }
      if (contacts.capacity >= 17 && wide_limit >= 32) {
        const int per_w =
            max_ipw < contacts.capacity / 17 ? max_ipw : contacts.capacity / 17;
        const int grid2 = cap_grid(per_w, 2048);
        if (grid2 > 0) {
          solve_islands_block<96, 128, 24, 2, Real>
              <<<grid2, 128, smem96, stream>>>(step, contacts, options, scratch,
                                               previous, dofs, islands);
        }
      }
      if (contacts.capacity > wide_limit) {
        const int per_w = max_ipw < contacts.capacity / (wide_limit + 1)
                              ? max_ipw
                              : contacts.capacity / (wide_limit + 1);
        const int total_mf = cap_grid(per_w, 65535);
        const int mf_blocks = (total_mf + threads - 1) / threads;
        if (mf_blocks > 0) {
          solve_islands_mf<<<mf_blocks, threads, 0, stream>>>(
              step, contacts, options, scratch, islands, failure);
        }
      }
    }
  }

  if (step.bodies > 32) {
    for (int i = 0; i < depth; ++i) {
      const dim3 grid(blocks, levels[i + 1] - levels[i]);
      recover_level<<<grid, threads, 0, stream>>>(step, levels[i], scratch);
    }
    finish<false><<<blocks, threads, 0, stream>>>(step, contacts, options,
                                                  scratch, failure);
  } else {
    finish<true><<<blocks, threads, 0, stream>>>(step, contacts, options,
                                                 scratch, failure);
  }
  integrate<<<dim3(blocks, step.bodies), threads, 0, stream>>>(
      step, options, scratch, failure);
}

template void launch(StepT<double>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, double *,
                     const IslandWorkspace &, int *, cudaStream_t);
template void launch(StepT<float>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, float *,
                     const IslandWorkspace &, int *, cudaStream_t);
} // namespace rapide::gpu::detail::articulated
