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

__device__ __forceinline__ bool share_tree(int ta1, int tb1, int ta2, int tb2) {
  return (ta1 >= 0 && (ta1 == ta2 || ta1 == tb2)) ||
         (tb1 >= 0 && (tb1 == ta2 || tb1 == tb2));
}

__device__ __forceinline__ WarmKey make_warm_key(const DeviceContact &c) {
  return {c.a, c.b, float(c.point.x), float(c.point.y), float(c.point.z), 0};
}

// Match a current contact to a previous-step impulse by body pair and spatial
// proximity so flickering contact counts/slots preserve warm starts.
template <class Real>
__device__ BasicVector<Real>
match_warm_impulse(const StepT<Real> &step, Results previous, int prev_count,
                   int cur_total_contacts, int slot, const DeviceContact &c,
                   Real mu) {
  if (prev_count <= 0 || !previous.impulses || !previous.keys) {
    return {};
  }
  const float cx = float(c.point.x);
  const float cy = float(c.point.y);
  const float cz = float(c.point.z);
  constexpr float fast_d2 = 1e-4f;   // (1.0 cm)^2
  constexpr float max_d2 = 2.25e-4f; // (1.5 cm)^2
  bool slot_same_pair = false;
  if (slot < prev_count) {
    const WarmKey k = previous.keys[step.index(slot)];
    if (k.a == c.a && k.b == c.b) {
      slot_same_pair = true;
      const float dx = cx - k.px;
      const float dy = cy - k.py;
      const float dz = cz - k.pz;
      if (dx * dx + dy * dy + dz * dz <= fast_d2) {
        return cone(previous.impulses[step.index(slot)].template cast<Real>(),
                    mu);
      }
    }
  }
  int best_q = -1;
  float best_d2 = max_d2;
  for (int q = 0; q < prev_count; ++q) {
    const WarmKey k = previous.keys[step.index(q)];
    if (k.a == c.a && k.b == c.b) {
      const float dx = cx - k.px;
      const float dy = cy - k.py;
      const float dz = cz - k.pz;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= best_d2) {
        best_d2 = d2;
        best_q = q;
      }
    }
  }
  if (best_q >= 0) {
    return cone(previous.impulses[step.index(best_q)].template cast<Real>(),
                mu);
  }
  if (slot_same_pair && prev_count == cur_total_contacts) {
    return cone(previous.impulses[step.index(slot)].template cast<Real>(), mu);
  }
  return {};
}

// Several coplanar points on a foot can make W singular. Diagonal-preconditioned
// CG on the sticking system handles mixed heavy/light inertia and still works
// when the velocity target is in range(W). Reject any candidate outside the
// cones or with a poor physical residual.
template <int rows, class Real>
__device__ int sticking(const Real (&w)[rows][rows], int n, Real mu,
                        Real tolerance, Real free_speed, Real &v, Real &p) {
  const int lane = threadIdx.x;
  constexpr unsigned mask = 0xffffffffu;
  const bool active = lane < n;
  const int row = active ? lane : 0;
  const int base = 3 * (row / 3);
  const Real diag = active ? w[row][row] : Real(0);
  const Real inv_d = diag > Real(0) ? Real(1) / diag : Real(0);
  Real r = active ? -v : Real(0);
  Real z = inv_d * r;
  Real d = z, x = active ? p : Real(0);
  Real rz = warp_sum(r * z);
  for (int k = 1; k <= 24 && rz > Real(0) && finite(rz); ++k) {
    Real wd = 0;
    for (int j = 0; j < n; ++j) {
      wd += w[j][row] * __shfl_sync(mask, d, j);
    }
    if (!active) {
      wd = 0;
    }
    const Real denom = warp_sum(d * wd);
    if (!(denom > Real(0)) || !finite(denom)) {
      break;
    }
    const Real alpha = rz / denom;
    x += alpha * d;
    r -= alpha * wd;
    Real r_inf = active ? ::fabs(r) : Real(0);
    for (int off = 16; off; off >>= 1) {
      r_inf = ::fmax(r_inf, __shfl_xor_sync(mask, r_inf, off));
    }
    if (r_inf <= tolerance) {
      Real v_cand = active ? free_speed : Real(0);
      for (int j = 0; j < n; ++j) {
        v_cand += w[j][row] * __shfl_sync(mask, x, j);
      }
      const auto trial = triple(x, base);
      const auto speed = triple(v_cand, base);
      const bool ok = trial.x >= Real(0) &&
                      ::hypot(trial.y, trial.z) <= mu * trial.x &&
                      error(trial, speed, mu) <= tolerance;
      if (__all_sync(mask, !active || ok)) {
        p = x;
        v = v_cand;
        return k;
      }
      break;
    }
    z = inv_d * r;
    const Real rz_next = warp_sum(r * z);
    if (!(rz_next > Real(0)) || !finite(rz_next)) {
      break;
    }
    d = z + d * (rz_next / rz);
    rz = rz_next;
  }
  return 0;
}

template <class Real>
__global__ void prepare(StepT<Real> step, DeviceContactBatch contacts,
                        Results scratch, const int *only, const int *only_any,
                        int *world_failed, int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world])) {
    return;
  }
  auto &report = scratch.reports[step.world];
  if (!step.validate(contacts, scratch.impulses, report)) {
    report.iterations = -1;
    if (world_failed) {
      world_failed[step.world] = 1;
    }
    atomicCAS(failure, 0, int(step.world) + 1);
  }
}

// Validate contacts, handle per-tree equilibrium wake/sleep gating, and
// partition active awake contacts into dynamically independent tree islands.
template <class Real>
__global__ void prepare_islands(StepT<Real> step, DeviceContactBatch contacts,
                                Results scratch, IslandWorkspace ws, int dofs,
                                int wide_limit, bool sleep_active,
                                const int *only, const int *only_any,
                                int *world_failed, int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world])) {
    return;
  }
  auto &report = scratch.reports[step.world];
  if (!step.validate(contacts, scratch.impulses, report)) {
    report.iterations = -1;
    if (world_failed) {
      world_failed[step.world] = 1;
    }
    atomicCAS(failure, 0, int(step.world) + 1);
    return;
  }
  const int count = report.contacts;
  const int nt = ws.num_trees;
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
  if (!sleep_active) {
    if (!count) {
      return;
    }
    if (nt <= 1) {
      const int idx = atomicAdd(&ws.bucket_counts[4], 1);
      ws.islands[idx] = {int(step.world), 0, count, 0};
      const int b = emit_bucket(count);
      ws.buckets[b][atomicAdd(&ws.bucket_counts[b], 1)] = idx;
      return;
    }
  }
  const DeviceContact *pts =
      contacts.contacts ? contacts.contacts + step.world * contacts.capacity
                        : nullptr;
  int local_parent[64], local_id[64], local_cnt[64], local_off[64],
      local_min_dof[64], local_tcnt[64], local_isl_awake[64];
  int *parent = local_parent;
  int *island_id = local_id;
  int *island_cnt = local_cnt;
  int *island_off = local_off;
  int *island_min_dof = local_min_dof;
  int *tcnt = local_tcnt;
  int *island_awake = local_isl_awake;
  const std::size_t uf_stride = nt > 64 ? step.worlds : 1;
  if (nt > 64) {
    const std::size_t plane = std::size_t(nt) * step.worlds;
    int *base = ws.uf_scratch + step.world;
    parent = base;
    island_id = base + plane;
    island_cnt = base + 2 * plane;
    island_off = base + 3 * plane;
    island_min_dof = base + 4 * plane;
    tcnt = base + 5 * plane;
    island_awake = base + 6 * plane;
  }
  const auto uf_at = [&](int *arr, int k) -> int & {
    return arr[std::size_t(k) * uf_stride];
  };
  const auto uf_find_s = [&](int x) -> int {
    int r = x;
    while (uf_at(parent, r) != r) {
      r = uf_at(parent, r);
    }
    while (uf_at(parent, x) != r) {
      const int next = uf_at(parent, x);
      uf_at(parent, x) = r;
      x = next;
    }
    return r;
  };
  for (int t = 0; t < nt; ++t) {
    uf_at(parent, t) = t;
    uf_at(island_id, t) = -1;
    if (sleep_active) {
      uf_at(tcnt, t) = 0;
    }
  }
  for (int i = 0; i < count; ++i) {
    const int ta = step.nodes[pts[i].a].tree;
    const int tb = step.nodes[pts[i].b].tree;
    if (sleep_active) {
      if (ta >= 0) {
        ++uf_at(tcnt, ta);
      }
      if (tb >= 0 && tb != ta) {
        ++uf_at(tcnt, tb);
      }
    }
    if (ta >= 0 && tb >= 0) {
      const int ra = uf_find_s(ta);
      const int rb = uf_find_s(tb);
      if (ra != rb) {
        if (ra < rb) {
          uf_at(parent, rb) = ra;
        } else {
          uf_at(parent, ra) = rb;
        }
      }
    }
  }
  const auto sleep_idx = [&](int t) -> std::size_t {
    return std::size_t(t) * step.worlds + step.world;
  };
  if (sleep_active) {
    for (int t = 0; t < nt; ++t) {
      const std::size_t sidx = sleep_idx(t);
      if (ws.tree_awake[sidx]) {
        continue;
      }
      bool wake = (uf_at(tcnt, t) != ws.tree_sleep_contacts[sidx]);
      if (!wake && ws.tree_body_offset && ws.tree_bodies) {
        const int b0 = ws.tree_body_offset[t];
        const int b1 = ws.tree_body_offset[t + 1];
        for (int k = b0; k < b1; ++k) {
          const int b = ws.tree_bodies[k];
          if (step.drives && step.drives[b].targets) {
            wake = true;
            break;
          }
          const Wrench wf =
              load_force(step.forces, step.bodies * step.worlds, step.index(b));
          if (wf.force.x != 0 || wf.force.y != 0 || wf.force.z != 0 ||
              wf.torque.x != 0 || wf.torque.y != 0 || wf.torque.z != 0) {
            wake = true;
            break;
          }
        }
      }
      if (wake) {
        ws.tree_awake[sidx] = 1;
        ws.tree_still[sidx] = 0;
      }
    }
  }
  int num_islands = 0;
  for (int i = 0; i < count; ++i) {
    const int ta = step.nodes[pts[i].a].tree;
    const int tb = step.nodes[pts[i].b].tree;
    const int t = ta >= 0 ? ta : tb;
    const int r = uf_find_s(t);
    int id = uf_at(island_id, r);
    if (id < 0) {
      id = num_islands++;
      uf_at(island_id, r) = id;
      uf_at(island_cnt, id) = 0;
      uf_at(island_min_dof, id) = dofs;
      if (sleep_active) {
        uf_at(island_awake, id) = 0;
      }
    }
    if (ta >= 0 && ws.tree_dof_offset[ta] < uf_at(island_min_dof, id)) {
      uf_at(island_min_dof, id) = ws.tree_dof_offset[ta];
    }
    if (tb >= 0 && ws.tree_dof_offset[tb] < uf_at(island_min_dof, id)) {
      uf_at(island_min_dof, id) = ws.tree_dof_offset[tb];
    }
    if (sleep_active) {
      if (ta >= 0 && ws.tree_awake[sleep_idx(ta)]) {
        uf_at(island_awake, id) = 1;
      }
      if (tb >= 0 && ws.tree_awake[sleep_idx(tb)]) {
        uf_at(island_awake, id) = 1;
      }
    }
    ++uf_at(island_cnt, id);
  }
  if (sleep_active) {
    // Transitive wake: any sleeping tree sharing an island with an awake tree
    // wakes up immediately on this step before factoring runs.
    int sleeping = 0;
    for (int t = 0; t < nt; ++t) {
      const std::size_t sidx = sleep_idx(t);
      if (!ws.tree_awake[sidx] && uf_at(tcnt, t) > 0) {
        const int id = uf_at(island_id, uf_find_s(t));
        if (id >= 0 && uf_at(island_awake, id)) {
          ws.tree_awake[sidx] = 1;
          ws.tree_still[sidx] = 0;
        }
      }
      if (ws.tree_awake[sidx]) {
        ws.tree_sleep_contacts[sidx] = uf_at(tcnt, t);
      } else {
        ++sleeping;
      }
    }
    report.sleeping_trees = sleeping;
  }
  if (!count) {
    return;
  }
  int cursor = int(step.world * contacts.capacity);
  int emit_count = 0;
  for (int id = 0; id < num_islands; ++id) {
    if (!sleep_active || uf_at(island_awake, id)) {
      uf_at(island_off, id) = cursor;
      cursor += uf_at(island_cnt, id);
      ++emit_count;
    }
  }
  if (!emit_count) {
    return;
  }
  if (ws.contact_order) {
    for (int i = 0; i < count; ++i) {
      const int ta = step.nodes[pts[i].a].tree;
      const int tb = step.nodes[pts[i].b].tree;
      const int r = uf_find_s(ta >= 0 ? ta : tb);
      const int id = uf_at(island_id, r);
      if (sleep_active && !uf_at(island_awake, id)) {
        continue;
      }
      ws.contact_order[uf_at(island_off, id)++] = i;
    }
  } else {
    for (int id = 0; id < num_islands; ++id) {
      if (!sleep_active || uf_at(island_awake, id)) {
        uf_at(island_off, id) += uf_at(island_cnt, id);
      }
    }
  }
  int out_idx = atomicAdd(&ws.bucket_counts[4], emit_count);
  for (int id = 0; id < num_islands; ++id) {
    if (sleep_active && !uf_at(island_awake, id)) {
      continue;
    }
    const int idx = out_idx++;
    const int c = uf_at(island_cnt, id);
    const int min_dof =
        uf_at(island_min_dof, id) < dofs ? uf_at(island_min_dof, id) : 0;
    const int off = ws.contact_order ? (uf_at(island_off, id) - c) : 0;
    ws.islands[idx] = {int(step.world), off, c, min_dof};
    const int b = emit_bucket(c);
    ws.buckets[b][atomicAdd(&ws.bucket_counts[b], 1)] = idx;
  }
}

template <class Real>
__global__ void factor(StepT<Real> step, double beta_dt, int start,
                       Results scratch, const unsigned char *tree_awake,
                       int num_trees, const int *only, const int *only_any,
                       int *world_failed, int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world])) {
    return;
  }
  if (atomicAdd(&scratch.reports[step.world].iterations, 0) < 0) {
    return;
  }
  const int chain = step.nodes[start + blockIdx.y].chain;
  if (tree_awake) {
    const int tree = step.nodes[chain].tree;
    if (tree >= 0 && !tree_awake[std::size_t(tree) * step.worlds + step.world]) {
      return;
    }
  }
  if (!step.factor_chain(chain, beta_dt)) {
    atomicExch(&scratch.reports[step.world].iterations, -1);
    if (world_failed) {
      world_failed[step.world] = 1;
    }
    atomicCAS(failure, 0, int(step.world) + 1);
  }
}

template <class Real>
__global__ void recover_level(StepT<Real> step, int start, Results scratch,
                              const unsigned char *tree_awake, int num_trees,
                              const int *only, const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world]) ||
      scratch.reports[step.world].iterations < 0) {
    return;
  }
  const int chain = step.nodes[start + blockIdx.y].chain;
  if (tree_awake) {
    const int tree = step.nodes[chain].tree;
    if (tree >= 0 && !tree_awake[std::size_t(tree) * step.worlds + step.world]) {
      return;
    }
  }
  step.recover_chain(chain);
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
                      Real *matrix, const int *only, const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world])) {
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
// Equilibrated warp LDL^T for H_ij = s_i * w[j][i] * s_j + shift * delta_ij.
template <int capacity, class Real>
__device__ bool warp_ldlt_scaled(const Real (&w)[capacity][capacity],
                                 Real *l, int n, Real s_row, Real shift) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x;
  Real row[capacity];
#pragma unroll
  for (int j = 0; j < capacity; ++j) {
    const Real s_j = __shfl_sync(mask, s_row, j);
    row[j] = (lane < n && j < n) ? s_row * w[j][lane] * s_j : Real(0);
    if (j == lane) {
      row[j] += lane < n ? shift : Real(1);
    }
  }
  bool valid = true;
#pragma unroll
  for (int k = 0; k < capacity; ++k) {
    const Real column = row[k];
    const Real pivot = __shfl_sync(mask, column, k);
    const Real inverse = k < n ? Real(1) / pivot : Real(0);
    const Real factor = column * inverse;
    valid = valid && (k >= n || (pivot > 0 && finite(inverse) && finite(factor)));
    l[lane * capacity + k] = lane == k ? inverse : factor;
#pragma unroll
    for (int j = k + 1; j < capacity; ++j) {
      row[j] -= factor * __shfl_sync(mask, column, j);
    }
  }
  __syncwarp();
  return __all_sync(mask, valid);
}

// Coupled semismooth Newton refinement on the equilibrated Coulomb system
// H p - b (with H_ij = s_i W_ij s_j, b_i = -s_i v_free_i). Uses the retired
// factor buffer for the nonsymmetric Jacobian and Gauss-Jordan solve.
template <bool damped, class Real>
__device__ __noinline__ bool refine_warp(const Real (&w)[24][24], Real *work, int n,
                            Real s_row, Real rhs, Real mu, Real rho, Real shift,
                            Real threshold, Real &x, Real &z, Real &dual) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x;
  const bool active_lane = lane < n;
  const int row = active_lane ? lane : 0;
  const int first = 3 * (row / 3);
  const bool normal = lane == first;
  const Real friction = __shfl_sync(mask, mu, first);
  constexpr Real sigma = Real(.01);

  auto eval = [&](Real pv, Real &g_out, Real &err_out, Real &pn_out,
                  Real &u1_out, Real &u2_out, Real &t_out, Real &mag_out,
                  bool &act_out, bool &slip_out) {
    Real gv = -rhs;
    for (int j = 0; j < n; ++j) {
      const Real pj = __shfl_sync(mask, pv, j);
      const Real sj = __shfl_sync(mask, s_row, j);
      gv += (s_row * w[j][row] * sj) * pj;
    }
    const Real pn = __shfl_sync(mask, pv, first);
    const Real gn = __shfl_sync(mask, gv, first);
    const Real vn = damped ? (pn - gn / sigma) : pn;
    const Real v = pv - gv / sigma;
    const Real b = __shfl_sync(mask, v, first + 1);
    const Real c = __shfl_sync(mask, v, first + 2);
    const Real mag = ::hypot(b, c);
    const bool act = pn > gn / sigma;
    const bool slip =
        friction == Real(0) || (mag > friction * vn && mag > Real(0));
    const Real u1 = mag > Real(0) ? b / mag : Real(0);
    const Real u2 = mag > Real(0) ? c / mag : Real(0);
    const Real t = lane == first + 1 ? u1 : u2;
    g_out = gv;
    if (!act) {
      err_out = pv;
    } else if (normal) {
      err_out = gv;
    } else if (friction == Real(0)) {
      err_out = pv;
    } else if (!slip) {
      err_out = gv;
    } else {
      err_out = pv - friction * vn * t;
    }
    pn_out = vn;
    u1_out = u1;
    u2_out = u2;
    t_out = t;
    mag_out = mag;
    act_out = act;
    slip_out = slip;
  };

  Real p = active_lane ? z : Real(0);
  Real g = 0, err = 0, pn = 0, u1 = 0, u2 = 0, t = 0, mag = 0;
  bool act = false, slip = false;
  eval(p, g, err, pn, u1, u2, t, mag, act, slip);
  constexpr int max_steps = damped ? 24 : 12;
  for (int attempt = 0; attempt <= max_steps; ++attempt) {
    if (!__all_sync(mask, !active_lane ||
                              (finite(err) && finite(p) && finite(g)))) {
      return false;
    }
    const Real pp = active_lane ? s_row * p : Real(0);
    const Real vp = active_lane ? g / s_row : Real(0);
    const auto pp_tri = triple(pp, first);
    const auto vp_tri = triple(vp, first);
    if (__all_sync(mask, !active_lane ||
                             error(pp_tri, vp_tri, friction) <= threshold)) {
      const Real gt1 = __shfl_sync(mask, g, first + 1);
      const Real gt2 = __shfl_sync(mask, g, first + 2);
      const Real u =
          -(g + (normal ? friction * ::hypot(gt1, gt2) : Real(0))) / rho;
      if (!__all_sync(mask, !active_lane || finite(u))) {
        return false;
      }
      if (active_lane) {
        x = z = p;
        dual = u;
      }
      return true;
    }
    if (attempt == max_steps) {
      break;
    }
    // Store J with pitch 32 (work has 32*24 entries) so all 32 lanes write
    // unconditionally and nvcc cannot hoist active_lane past __shfl_sync.
    for (int j = 0; j < n; ++j) {
      const Real sj = __shfl_sync(mask, s_row, j);
      const Real hij = active_lane ? s_row * w[j][row] * sj : Real(0);
      const Real id = lane == j ? Real(1) : Real(0);
      Real val = act ? hij : id;
      if (act && !normal) {
        if (friction == Real(0)) {
          val = id;
        } else if (slip) {
          const Real dvn =
              damped ? ((j == first ? Real(1) : Real(0)) -
                        (s_row * w[j][first] * sj) / sigma)
                     : (j == first ? Real(1) : Real(0));
          const Real dv1 = (j == first + 1 ? Real(1) : Real(0)) -
                           (s_row * w[j][first + 1] * sj) / sigma;
          const Real dv2 = (j == first + 2 ? Real(1) : Real(0)) -
                           (s_row * w[j][first + 2] * sj) / sigma;
          const Real dv = lane == first + 1 ? dv1 : dv2;
          const Real dotv = u1 * dv1 + u2 * dv2;
          val = id - friction * (dvn * t + pn * (dv - t * dotv) / mag);
        }
      }
      work[j * 32 + lane] = val + id * shift;
    }
    __syncwarp();
    Real delta = -err;
    for (int j = 0; j < n; ++j) {
      Real col = work[j * 32 + lane];
      Real best_val = (lane >= j && lane < n) ? ::fabs(col) : Real(-1);
      int best_row = lane;
      for (int off = 16; off; off >>= 1) {
        const Real ov = __shfl_xor_sync(mask, best_val, off);
        const int orow = __shfl_xor_sync(mask, best_row, off);
        if (ov > best_val || (ov == best_val && orow < best_row)) {
          best_val = ov;
          best_row = orow;
        }
      }
      if (!(best_val > Real(0)) || !finite(best_val)) {
        return false;
      }
      if (best_row != j) {
        const Real cj = __shfl_sync(mask, col, j);
        const Real cb = __shfl_sync(mask, col, best_row);
        if (lane == j) {
          col = cb;
        } else if (lane == best_row) {
          col = cj;
        }
        const Real dj = __shfl_sync(mask, delta, j);
        const Real db = __shfl_sync(mask, delta, best_row);
        if (lane == j) {
          delta = db;
        } else if (lane == best_row) {
          delta = dj;
        }
      }
      const Real piv = __shfl_sync(mask, col, j);
      const Real inv = Real(1) / piv;
      if (!finite(inv) || piv == Real(0)) {
        return false;
      }
      if (lane == j) {
        delta *= inv;
      }
      const Real dpiv = __shfl_sync(mask, delta, j);
      if (lane != j) {
        delta -= col * dpiv;
      }
      for (int k = j + 1; k < n; ++k) {
        Real val = work[k * 32 + lane];
        if (best_row != j) {
          const Real vj = __shfl_sync(mask, val, j);
          const Real vb = __shfl_sync(mask, val, best_row);
          if (lane == j) {
            val = vb;
          } else if (lane == best_row) {
            val = vj;
          }
        }
        if (lane == j) {
          val *= inv;
        }
        const Real upper = __shfl_sync(mask, val, j);
        work[k * 32 + lane] = lane == j ? val : val - col * upper;
      }
    }
    if (!__all_sync(mask, !active_lane || finite(delta))) {
      return false;
    }
    if constexpr (!damped) {
      if (active_lane) {
        p += delta;
      }
      eval(p, g, err, pn, u1, u2, t, mag, act, slip);
    } else {
      const Real cur_n2 = warp_sum(active_lane ? err * err : Real(0));
      Real alpha = Real(1);
      Real p_next = p, g_next = g, e_next = err;
      Real pn_n = pn, u1_n = u1, u2_n = u2, t_n = t, mag_n = mag;
      bool act_n = act, slip_n = slip;
      bool accepted = false;
      for (int ls = 0; ls < 10; ++ls) {
        const Real pt = active_lane ? p + alpha * delta : Real(0);
        eval(pt, g_next, e_next, pn_n, u1_n, u2_n, t_n, mag_n, act_n, slip_n);
        p_next = pt;
        const Real try_n2 = warp_sum(active_lane ? e_next * e_next : Real(0));
        if (__all_sync(mask, !active_lane || (finite(e_next) && finite(g_next))) &&
            try_n2 < (Real(1) - Real(1e-4) * alpha) * cur_n2) {
          accepted = true;
          break;
        }
        alpha *= Real(.5);
      }
      if (!accepted) {
        return false;
      }
      p = p_next;
      g = g_next;
      err = e_next;
      pn = pn_n;
      u1 = u1_n;
      u2 = u2_n;
      t = t_n;
      mag = mag_n;
      act = act_n;
      slip = slip_n;
    }
  }
  return false;
}

// Equilibrated proximal ADMM + coupled semismooth Newton on the reduced
// warp contact problem. Triplet diagonal scaling handles mixed heavy/light
// links (e.g. 35 kg humanoid feet + 12 g Allegro fingertips) seamlessly.
template <class Real>
__device__ __noinline__ int redistribute(const Real (&w)[24][24], Real *factor, int n,
                            Real mu, Real free_speed, Real threshold,
                            int budget, Real &p, Real &v,
                            bool try_immediate = false) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x;
  const bool active = lane < n;
  const int row = active ? lane : 0, base = 3 * (row / 3);
  const Real d0 = w[base][base], d1 = w[base + 1][base + 1],
             d2 = w[base + 2][base + 2];
  const Real dmax = ::fmax(d0, ::fmax(d1, d2));
  const Real s = (active && dmax > Real(0)) ? Real(1) / ::sqrt(dmax) : Real(1);
  const Real rhs = active ? -s * free_speed : Real(0);
  constexpr Real prox = std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-6);

  Real z = active ? p / s : Real(0);
  Real x = z;
  Real rho = Real(1);
  Real dual = Real(0);
  if (try_immediate) {
    bool solved = false;
    if constexpr (std::is_same_v<Real, float>) {
      for (Real shift : {Real(1e-5), Real(1e-4), Real(1e-3)}) {
        if (!solved) {
          solved = refine_warp<false>(w, factor, n, s, rhs, mu, rho, shift,
                                      threshold, x, z, dual);
        }
      }
    } else {
      for (Real shift : {Real(1e-9), Real(1e-7), Real(1e-6), Real(1e-5),
                         Real(1e-4), Real(1e-3)}) {
        if (!solved) {
          solved = refine_warp<false>(w, factor, n, s, rhs, mu, rho, shift,
                                      threshold, x, z, dual);
        }
      }
    }
    if (solved) {
      const Real np = active ? s * z : Real(0);
      Real nspeed = free_speed;
      for (int j = 0; j < n; ++j) {
        nspeed += w[j][row] * __shfl_sync(mask, np, j);
      }
      const auto np_tri = triple(np, base);
      const auto nv_tri = triple(nspeed, base);
      if (__all_sync(mask, !active || error(np_tri, nv_tri, mu) <= threshold)) {
        p = np;
        v = nspeed;
        return 1;
      }
    }
    x = z = active ? p / s : Real(0);
    dual = Real(0);
  }
  Real best_p = p, best_v = v;
  const auto init_p_tri = triple(p, base);
  const auto init_v_tri = triple(v, base);
  Real best_e = active ? error(init_p_tri, init_v_tri, mu) : Real(0);
  for (int off = 16; off; off >>= 1) {
    best_e = ::fmax(best_e, __shfl_xor_sync(mask, best_e, off));
  }
  bool need_factor = true;
  int steps = 0;
  while (steps < budget) {
    if (need_factor) {
      if (!warp_ldlt_scaled<24>(w, factor, n, s, rho + prox)) {
        break;
      }
      need_factor = false;
    }
    ++steps;
    const Real prev_z = z;
    const auto u_tri = triple(dual, base);
    const Real ds = lane == base ? mu * rho * ::hypot(u_tri.y, u_tri.z) : Real(0);
    const Real x_rhs =
        active ? (rhs - ds + prox * x + rho * (z - dual)) : Real(0);
    x = warp_solve(x_rhs, factor, n, 24);
    const auto projected = cone(triple(x + dual, base), mu);
    z = active ? component(projected, lane % 3) : Real(0);
    dual += x - z;

    const Real p_phys = active ? s * z : Real(0);
    Real speed = free_speed;
    for (int j = 0; j < n; ++j) {
      speed += w[j][row] * __shfl_sync(mask, p_phys, j);
    }
    const auto p_tri = triple(p_phys, base);
    const auto v_tri = triple(speed, base);
    Real e_cur = active ? error(p_tri, v_tri, mu) : Real(0);
    for (int off = 16; off; off >>= 1) {
      e_cur = ::fmax(e_cur, __shfl_xor_sync(mask, e_cur, off));
    }
    if (e_cur <= threshold) {
      p = p_phys;
      v = speed;
      return steps;
    }
    if (e_cur < best_e && finite(e_cur)) {
      best_e = e_cur;
      best_p = p_phys;
      best_v = speed;
    }
    if (steps >= budget) {
      break;
    }
    const bool try_newton =
        steps == 25 || steps == 75 ||
        (steps >= 100 && steps <= 600 && steps % 100 == 0) ||
        (steps >= 650 && steps % 50 == 0);
    if (try_newton) {
      need_factor = true;
      bool solved = false;
      if constexpr (std::is_same_v<Real, float>) {
        for (Real shift : {Real(1e-5), Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_warp<false>(w, factor, n, s, rhs, mu, rho, shift,
                                        threshold, x, z, dual);
          }
        }
        if (!solved) {
          for (Real shift : {Real(1e-4), Real(1e-3)}) {
            if (!solved) {
              solved = refine_warp<true>(w, factor, n, s, rhs, mu, rho, shift,
                                         threshold, x, z, dual);
            }
          }
        }
      } else {
        for (Real shift : {Real(1e-9), Real(1e-7), Real(1e-6), Real(1e-5),
                           Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_warp<false>(w, factor, n, s, rhs, mu, rho, shift,
                                        threshold, x, z, dual);
          }
        }
        if (!solved) {
          for (Real shift :
               {Real(1e-7), Real(1e-6), Real(1e-5), Real(1e-4), Real(1e-3),
                Real(1e-2)}) {
            if (!solved) {
              solved = refine_warp<true>(w, factor, n, s, rhs, mu, rho, shift,
                                         threshold, x, z, dual);
            }
          }
        }
      }
      if (solved) {
        const Real np = active ? s * z : Real(0);
        Real nspeed = free_speed;
        for (int j = 0; j < n; ++j) {
          nspeed += w[j][row] * __shfl_sync(mask, np, j);
        }
        const auto np_tri = triple(np, base);
        const auto nv_tri = triple(nspeed, base);
        if (__all_sync(mask, !active || error(np_tri, nv_tri, mu) <= threshold)) {
          p = np;
          v = nspeed;
          return steps;
        }
        continue;
      }
    }
    if (steps == 4 || steps == 8 || steps % 25 == 0) {
      Real rp = active ? ::fabs(x - z) : Real(0);
      Real rd = active ? rho * ::fabs(z - prev_z) : Real(0);
      for (int off = 16; off; off >>= 1) {
        rp = ::fmax(rp, __shfl_xor_sync(mask, rp, off));
        rd = ::fmax(rd, __shfl_xor_sync(mask, rd, off));
      }
      Real next_rho = rho;
      if (steps >= 600 && steps % 50 == 0) {
        next_rho = Real(1e-5);
      } else if (steps >= 625 && steps % 50 == 25) {
        next_rho = Real(.1);
      } else if (rp > Real(10) * rd) {
        next_rho = ::fmin(Real(2) * rho, Real(1e8));
      } else if (rd > Real(10) * rp) {
        next_rho = ::fmax(rho / (steps < 25 ? Real(4) : Real(2)), Real(1e-8));
      }
      if (next_rho != rho) {
        dual *= rho / next_rho;
        rho = next_rho;
        need_factor = true;
      }
    }
  }
  // Keep the lowest-residual iterate seen across ADMM steps so subsequent
  // exact-cone PGS sweeps (or fallback_tolerance acceptance) start from the
  // best physical state rather than a late rho-shock perturbation.
  p = best_p;
  v = best_v;
  return -steps;
}

// Warp-level solver for any island with 1..4 (rows=12) or 1..8 (rows=24)
// active contacts, independent of the model's total body or DOF count.
template <int rows, class Real>
__device__ void solve_warp_island(StepT<Real> step, DeviceContactBatch contacts,
                                  ContactSolverOptions options, Results scratch,
                                  Results previous, int dofs,
                                  const int *dof_node,
                                  const int *tree_dof_offset,
                                  const int *contact_order,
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
  const int base = 3 * point;
  const int slot =
      active ? (contact_order ? contact_order[desc.offset + point] : point) : 0;
  Real mu = 0, v = 0, p = 0;
  const int prev_count =
      options.warm_start ? previous.reports[step.world].contacts : 0;
  const bool warm = prev_count > 0;
  const DeviceContact *world_pts =
      contacts.contacts + step.world * contacts.capacity;
  DeviceContact c{};
  ContactFrame f{};
  Vector dir{};
  int ta = -1, tb = -1;
  int my_next_dof = INT_MAX;
  if (active) {
    c = world_pts[slot];
    f = frame(c, step.dt, options);
    mu = c.friction;
    dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
    ta = step.nodes[c.a].tree;
    tb = step.nodes[c.b].tree;
    if (tree_dof_offset) {
      if (ta >= 0) {
        const int lo = tree_dof_offset[ta], hi = tree_dof_offset[ta + 1];
        if (lo < hi && lo < my_next_dof) {
          my_next_dof = lo;
        }
      }
      if (tb >= 0) {
        const int lo = tree_dof_offset[tb], hi = tree_dof_offset[tb + 1];
        if (lo < hi && lo < my_next_dof) {
          my_next_dof = lo;
        }
      }
    } else {
      my_next_dof = desc.min_dof;
    }
    if (warm && axis == 0) {
      const auto wi = match_warm_impulse(step, previous, prev_count,
                                         report.contacts, slot, c, mu);
      jac[base] = wi.x;
      jac[base + 1] = wi.y;
      jac[base + 2] = wi.z;
    }
    for (int j = 0; j < n; ++j) {
      w[j][lane] = 0;
    }
  }
  __syncwarp();
  if (active && warm) {
    p = jac[lane];
  }

  // Assemble W = J M^-1 J' in 32-DOF tiles, skipping untouched DOF ranges.
  int base_dof = desc.min_dof;
  int tile_len = 0;
  bool single_tile = true;
  bool have_v = false;
  unsigned touched_mask = 0;
  for (int pass = 0;; ++pass) {
    tile_len = dofs - base_dof;
    if (tile_len > tile) {
      tile_len = tile;
    }
    if (tile_len < 0) {
      tile_len = 0;
    }
    const int tile_end = base_dof + tile_len;
    const bool touches_tile = active && my_next_dof < tile_end;
    unsigned local_touched = 0;
    if (touches_tile) {
      for (int k = 0; k < tile_len; ++k) {
        jac[k * rows + lane] = 0;
        response[k * rows + lane] = 0;
      }
      int next_dof = INT_MAX;
      TiledColumns<rows, tile, Real> cols{
          jac + lane, response + lane, base_dof, &next_dof,
          pass == 0 ? &local_touched : nullptr};
      const auto resp = step.template visit<false>(c, dir, cols);
      my_next_dof = next_dof;
      if (!have_v) {
        v = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
        have_v = true;
      }
    } else if (pass == 0 && active) {
      for (int k = 0; k < tile_len; ++k) {
        response[k * rows + lane] = 0;
      }
    }
    if (pass == 0) {
      touched_mask = warp_or_u32(local_touched);
    }
    const unsigned touched_lanes = __ballot_sync(mask, touches_tile);
    __syncwarp();
    if (touches_tile) {
      for (int j = 0; j < n; ++j) {
        if (!(touched_lanes & (1u << j))) {
          continue;
        }
        Real dot = 0;
#pragma unroll 4
        for (int k = 0; k < tile_len; ++k) {
          dot += jac[k * rows + lane] * response[k * rows + j];
        }
        w[j][lane] += dot;
      }
    }
    const int next_base = warp_min_int(active ? my_next_dof : INT_MAX);
    if (next_base == INT_MAX) {
      break;
    }
    single_tile = false;
    base_dof = next_base;
    __syncwarp();
  }
  if (active && !have_v) {
    const auto resp = step.template visit<false>(c, dir);
    v = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
  }
  __syncwarp();

  const int row = active ? lane : 0;
  const Real free_speed = v;
  const Real threshold = threshold_for<Real>(options.tolerance);
  const bool has_warm = warm && __any_sync(mask, active && p != Real(0));
  bool warm_solved = false;
  if (has_warm) {
    Real trial = v;
    for (int j = 0; j < n; ++j) {
      trial += w[j][row] * __shfl_sync(mask, p, j);
    }
    const auto v_tri = triple(v, base);
    const auto p_tri = triple(p, base);
    const auto t_tri = triple(trial, base);
    const Real e_before = (active && axis == 0) ? error({}, v_tri, mu) : Real(0);
    const Real e_after =
        (active && axis == 0) ? error(p_tri, t_tri, mu) : Real(0);
    const Real before_sum = warp_sum(e_before);
    const Real after_sum = warp_sum(e_after);
    Real after_max = e_after;
    for (int offset = 16; offset; offset >>= 1) {
      after_max = ::fmax(after_max, __shfl_xor_sync(mask, after_max, offset));
    }
    if (after_sum < before_sum && finite(after_sum)) {
      v = trial;
      warm_solved = after_max <= threshold && finite(after_max);
    } else {
      p = 0;
    }
  }
  // Try full sticking on cold support or a broad patch. Favor a warm
  // sweep on small manifolds, especially when a point is already sliding.
  const bool predict = !warm_solved && __all_sync(mask, !active || mu > 0) &&
                       count > 1 && (count > 4 || !has_warm);
  const int predictor =
      warm_solved
          ? 1
          : (predict ? sticking(w, n, mu, threshold, free_speed, v, p) : 0);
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
          if (scratch.keys) {
            scratch.keys[step.index(slot)] = make_warm_key(c);
          }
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
      const int handoff = count > 4 ? 8 : 25;
      if ((iterations == handoff || iterations == 80) && count > 1 &&
          options.max_iterations > iterations + coupled) {
        // Reuse the dead Jacobian storage for equilibrated ADMM + Newton.
        const int remaining = options.max_iterations - iterations - coupled;
        const int cap = iterations == handoff ? 250 : remaining;
        const int admm_budget = remaining > cap ? cap : remaining;
        const int result = redistribute(w, jac, n, mu, free_speed, threshold,
                                        admm_budget, p, v, iterations == 80);
        coupled += result < 0 ? -result : result;
        if (result > 0) {
          break;
        }
      }
    }
  }
  const auto impulse = triple(p, base);
  if (active && axis == 0) {
    scratch.impulses[step.index(slot)] = impulse.template cast<double>();
    if (scratch.keys) {
      scratch.keys[step.index(slot)] = make_warm_key(c);
    }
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
                                      const int *tree_dof_offset,
                                      Real *matrix, const int *only,
                                      const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  const int world = blockIdx.x;
  if (only && !only[world]) {
    return;
  }
  __shared__ Real jac[32 * rows], response[32 * rows], w[rows][rows];
  const IslandDesc desc{world, 0, scratch.reports[world].contacts, 0};
  solve_warp_island<rows, Real>(step, contacts, options, scratch, previous,
                                dofs, dof_node, tree_dof_offset, nullptr, desc,
                                matrix, jac, response, w);
}

template <int rows, class Real>
__global__ void solve_islands_warp(StepT<Real> step,
                                   DeviceContactBatch contacts,
                                   ContactSolverOptions options,
                                   Results scratch, Results previous, int dofs,
                                   IslandWorkspace ws, const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  __shared__ Real jac[32 * rows], response[32 * rows], w[rows][rows];
  const int total = ws.bucket_counts[0];
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const IslandDesc desc = ws.islands[ws.buckets[0][idx]];
    solve_warp_island<rows, Real>(step, contacts, options, scratch, previous,
                                  dofs, ws.dof_node, ws.tree_dof_offset,
                                  ws.contact_order, desc, nullptr, jac,
                                  response, w);
  }
}

// ── Block-level coupled solver for 9..16 (rows=48) and 17..32 (rows=96) ──────

inline constexpr int max_color_width = 8;

template <class Real>
__host__ __device__ constexpr int fast_pgs_sweeps_for() {
  return std::is_same_v<Real, float> ? 32 : 12;
}

__device__ __forceinline__ int tri_off(int r) { return (r * (r + 1)) >> 1; }

template <class Real>
__device__ __forceinline__ Real tri_get(const Real *w, int r, int c) {
  return r >= c ? w[tri_off(r) + c] : w[tri_off(c) + r];
}

template <int rows, int tile, class Real>
__host__ __device__ constexpr std::size_t block_work_entries() {
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t tiles = std::size_t(2) * tile * rows;
  // For rows <= 48, reserve J (rows*rows) + lower triangle of J'J (tri) so
  // damped Levenberg-Marquardt Newton fits in shared memory alongside J.
  constexpr std::size_t full_j =
      rows <= 48
          ? (std::size_t(rows) * std::size_t(rows) + tri)
          : (std::is_same_v<Real, float> ? std::size_t(rows) * std::size_t(rows)
                                         : tri);
  constexpr std::size_t m1 = tiles > tri ? tiles : tri;
  return m1 > full_j ? m1 : full_j;
}

template <int rows, int tile, class Real>
__host__ __device__ constexpr std::size_t block_fast_smem_bytes() {
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work = std::size_t(2) * tile * rows;
  constexpr std::size_t pts = rows / 3;
  // w[tri] + work_buf[work] (aliases jac+response, then buf1..buf4) +
  // p, v, free_v + mu[pts] + warp_buf[8] + delta_s[3 * max_color_width]
  constexpr std::size_t reals =
      tri + work + 3 * std::size_t(rows) + pts + 8 + 3 * max_color_width;
  // ibuf[16] + c_ta/c_tb/touched_pt/color_pts[pts] + color_off[pts+1] + nc[1]
  constexpr std::size_t ints = 16 + 5 * pts + 2;
  return reals * sizeof(Real) + ints * sizeof(int);
}

template <int rows, int tile, class Real>
__host__ __device__ constexpr std::size_t block_hard_smem_bytes() {
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work = block_work_entries<rows, tile, Real>();
  constexpr std::size_t pts = rows / 3;
  // w[tri] + work_buf[work] + 7*rows vectors + mu[pts] + scale[pts] +
  // warp_buf[8] + delta_s[3 * max_color_width]
  constexpr std::size_t reals =
      tri + work + 7 * std::size_t(rows) + 2 * pts + 8 + 3 * max_color_width;
  constexpr std::size_t ints = 16 + 5 * pts + 2;
  return reals * sizeof(Real) + ints * sizeof(int);
}

template <int rows, int warps, class Real>
__device__ bool block_ldlt_scaled(const Real *w, const Real *scale, Real *L,
                                  Real *col_a, int n, Real shift, int *flag) {
  const int t = threadIdx.x;
  if (!t) {
    *flag = 1;
  }
  if (t < n) {
    const int base = tri_off(t);
    const Real st = scale[t / 3];
    for (int c = 0; c <= t; ++c) {
      L[base + c] = st * w[base + c] * scale[c / 3] + (c == t ? shift : Real(0));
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
      if (l_tk != Real(0)) {
        for (int c = k + 1; c <= t; ++c) {
          L[base + c] -= l_tk * col_a[c];
        }
      }
    }
    __syncthreads();
  }
  return true;
}

template <int warps, class Real>
__device__ bool block_gauss_jordan(Real *J, Real *rhs, Real *inv_tmp,
                                   Real *warp_buf, int n, int *ibuf) {
  const int t = threadIdx.x;
  const int wid = t >> 5, lid = t & 31;
  int *flag = ibuf;
  int *piv_row_s = ibuf + 1;
  int *warp_row = ibuf + 2;
  if (!t) {
    *flag = 1;
  }
  __syncthreads();
  for (int j = 0; j < n; ++j) {
    Real best_val = (t >= j && t < n) ? ::fabs(J[t * n + j]) : Real(-1);
    int best_row = t;
    for (int off = 16; off; off >>= 1) {
      const Real ov = __shfl_xor_sync(0xffffffffu, best_val, off);
      const int orow = __shfl_xor_sync(0xffffffffu, best_row, off);
      if (ov > best_val || (ov == best_val && orow < best_row)) {
        best_val = ov;
        best_row = orow;
      }
    }
    if (!lid) {
      warp_buf[wid] = best_val;
      warp_row[wid] = best_row;
    }
    __syncthreads();
    if (!t) {
      Real bv = warp_buf[0];
      int br = warp_row[0];
      for (int w = 1; w < warps; ++w) {
        if (warp_buf[w] > bv || (warp_buf[w] == bv && warp_row[w] < br)) {
          bv = warp_buf[w];
          br = warp_row[w];
        }
      }
      if (!(bv > Real(0)) || !finite(bv)) {
        *flag = 0;
      } else {
        *piv_row_s = br;
      }
    }
    __syncthreads();
    if (!(*flag)) {
      return false;
    }
    const int piv_row = *piv_row_s;
    if (piv_row != j) {
      if (t >= j && t < n) {
        const Real tmp = J[j * n + t];
        J[j * n + t] = J[piv_row * n + t];
        J[piv_row * n + t] = tmp;
      }
      if (!t) {
        const Real tmp = rhs[j];
        rhs[j] = rhs[piv_row];
        rhs[piv_row] = tmp;
      }
      __syncthreads();
    }
    if (t == j) {
      const Real piv = J[j * n + j];
      const Real inv = Real(1) / piv;
      if (!finite(inv) || piv == Real(0)) {
        *flag = 0;
      } else {
        inv_tmp[j] = inv;
        rhs[j] *= inv;
      }
    }
    __syncthreads();
    if (!(*flag)) {
      return false;
    }
    const Real inv = inv_tmp[j];
    if (t > j && t < n) {
      J[j * n + t] *= inv;
    }
    __syncthreads();
    const Real rhs_j = rhs[j];
    if (t < n && t != j) {
      const Real col = J[t * n + j];
      if (col != Real(0)) {
        rhs[t] -= col * rhs_j;
        for (int k = j + 1; k < n; ++k) {
          J[t * n + k] -= col * J[j * n + k];
        }
      }
    }
    __syncthreads();
  }
  return __syncthreads_and(t >= n || finite(rhs[t]));
}

template <class Real>
__device__ bool block_ldlt_inplace(Real *L, Real *col_a, int n, int *flag) {
  const int t = threadIdx.x;
  if (!t) {
    *flag = 1;
  }
  __syncthreads();
  for (int k = 0; k < n; ++k) {
    if (t == k) {
      const Real pivot = L[tri_off(k) + k];
      if (!(pivot > Real(0)) || !finite(pivot)) {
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
      if (l_tk != Real(0)) {
        for (int c = k + 1; c <= t; ++c) {
          L[base + c] -= l_tk * col_a[c];
        }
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

// Active-set diagonal-preconditioned CG sticking predictor for block islands
// (9..32 contacts). On warm-started steps, restricts the sticking solve to
// previously loaded or closing contacts, and runs up to 2 active-set updates
// when lifting/closing normal contacts are the only violation (no sliding).
template <int rows, int warps, class Real>
__device__ int sticking_block(const Real *w, int n, int count, const Real *mu,
                              const Real *free_v, Real threshold, bool warm,
                              int ta, int tb, const int *c_ta, const int *c_tb,
                              Real *p, Real *v, Real *r_buf, Real *d_buf,
                              Real *x_buf, Real *z_buf, Real *warp_buf) {
  const int t = threadIdx.x;
  const bool active = t < n;
  const int point = active ? t / 3 : 0;
  const int base = 3 * point;
  const Real mu_i = active ? mu[point] : Real(0);

  const bool warm_live =
      active && (p[base] > Real(0) || v[base] < -threshold);
  const bool use_subset = warm && __syncthreads_or(warm_live);
  bool live = active && (!use_subset || warm_live);

  const Real diag = active ? tri_get(w, t, t) : Real(0);
  const Real inv_d_all = diag > Real(0) ? Real(1) / diag : Real(0);
  if (active) {
    x_buf[t] = live ? p[t] : Real(0);
    r_buf[t] = live ? -v[t] : Real(0);
  }
  int total_iters = 0;
  for (int as = 0; as < 3; ++as) {
    const Real inv_d = live ? inv_d_all : Real(0);
    if (active) {
      const Real z0 = inv_d * r_buf[t];
      z_buf[t] = z0;
      d_buf[t] = z0;
    }
    __syncthreads();
    Real rz =
        block_sum<warps>(live ? r_buf[t] * z_buf[t] : Real(0), warp_buf);
    const int max_cg =
        (as == 0) ? (rows <= 48 ? 32 : 64) : (rows <= 48 ? 24 : 32);
    bool cg_converged = false;
    for (int k = 1; k <= max_cg && rz > Real(0) && finite(rz); ++k) {
      ++total_iters;
      Real wd = 0;
      if (live) {
        for (int jp = 0; jp < count; ++jp) {
          if (share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
            const int j = 3 * jp;
            wd += tri_get(w, t, j) * d_buf[j] +
                  tri_get(w, t, j + 1) * d_buf[j + 1] +
                  tri_get(w, t, j + 2) * d_buf[j + 2];
          }
        }
      }
      const Real denom =
          block_sum<warps>(live ? d_buf[t] * wd : Real(0), warp_buf);
      if (!(denom > Real(0)) || !finite(denom)) {
        break;
      }
      const Real alpha = rz / denom;
      if (live) {
        x_buf[t] += alpha * d_buf[t];
        r_buf[t] -= alpha * wd;
      }
      __syncthreads();
      const Real r_inf =
          block_max<warps>(live ? ::fabs(r_buf[t]) : Real(0), warp_buf);
      if (r_inf <= threshold) {
        cg_converged = true;
        break;
      }
      if (live) {
        z_buf[t] = inv_d * r_buf[t];
      }
      __syncthreads();
      const Real rz_next =
          block_sum<warps>(live ? r_buf[t] * z_buf[t] : Real(0), warp_buf);
      if (!(rz_next > Real(0)) || !finite(rz_next)) {
        break;
      }
      const Real beta = rz_next / rz;
      if (live) {
        d_buf[t] = z_buf[t] + beta * d_buf[t];
      }
      __syncthreads();
      rz = rz_next;
    }
    if (!cg_converged) {
      break;
    }
    // Reconstruct exact velocities for all contacts (including inactive ones)
    // to verify cone feasibility and complementarity with zero CG drift.
    if (active) {
      Real vc = free_v[t];
      for (int jp = 0; jp < count; ++jp) {
        if (share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
          const int j = 3 * jp;
          vc += tri_get(w, t, j) * x_buf[j] +
                tri_get(w, t, j + 1) * x_buf[j + 1] +
                tri_get(w, t, j + 2) * x_buf[j + 2];
        }
      }
      z_buf[t] = vc;
    }
    __syncthreads();
    bool ok = true;
    bool cone_ok = true;
    if (active && t == base) {
      const BasicVector<Real> trial{x_buf[base], x_buf[base + 1],
                                    x_buf[base + 2]};
      const BasicVector<Real> speed{z_buf[base], z_buf[base + 1],
                                    z_buf[base + 2]};
      cone_ok = trial.x <= Real(0) ||
                ::hypot(trial.y, trial.z) <= mu_i * trial.x;
      ok = trial.x >= Real(0) && cone_ok &&
           error(trial, speed, mu_i) <= threshold;
    }
    if (__syncthreads_and(ok)) {
      if (active) {
        p[t] = x_buf[t];
        v[t] = z_buf[t];
      }
      __syncthreads();
      return total_iters;
    }
    // If all positive-normal contacts stayed inside their friction cones and
    // only normal separation/closing mismatched, update the active set once.
    if (as >= 2 || !__syncthreads_and(cone_ok)) {
      break;
    }
    const bool next_live =
        active && (x_buf[base] > Real(0) || z_buf[base] < -threshold);
    if (!__syncthreads_or(next_live != live) || !__syncthreads_or(next_live)) {
      break;
    }
    live = next_live;
    if (active) {
      x_buf[t] = (live && x_buf[base] > Real(0)) ? x_buf[t] : Real(0);
    }
    __syncthreads();
    if (active) {
      Real vel = free_v[t];
      for (int jp = 0; jp < count; ++jp) {
        if (share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
          const int j = 3 * jp;
          vel += tri_get(w, t, j) * x_buf[j] +
                 tri_get(w, t, j + 1) * x_buf[j + 1] +
                 tri_get(w, t, j + 2) * x_buf[j + 2];
        }
      }
      r_buf[t] = live ? -vel : Real(0);
    }
    __syncthreads();
  }
  return 0;
}

// Coupled semismooth Newton refinement for block-level islands (n <= 48/96).
// When polish_pgs is true, run 16 fast PGS sweeps on the starting iterate to
// snap grazing/stick-slip contacts onto the exact active set before LM Newton.
template <bool damped, int warps, class Real>
__device__ __noinline__ bool refine_block(const Real *w, const Real *scale, Real *J, int n,
                             const Real *mu, const Real *free_v, Real rho,
                             Real shift, Real threshold, Real &x_reg, Real *z_buf,
                             Real *dual_buf, Real *p_buf, Real *g_buf,
                             Real *rhs_buf, Real *warp_buf, int *flag,
                             int polish_pgs = 0) {
  const int t = threadIdx.x;
  const bool active_t = t < n;
  const int point = active_t ? t / 3 : 0;
  const int first = 3 * point;
  const bool normal = t == first;
  const Real mu_i = active_t ? mu[point] : Real(0);
  const Real st = active_t ? scale[point] : Real(1);
  const Real b_i = active_t ? -st * free_v[t] : Real(0);
  // Unit-equilibrated H has O(1) entries; use sigma = 1 in LM (J'J) so the
  // normal equations don't square a 1/sigma factor, and sigma = 0.01 in
  // undamped Gauss-Jordan (matching contact_kernels.cu on grazing impacts).
  constexpr Real sigma = damped ? Real(1) : Real(.01);

  if (active_t) {
    p_buf[t] = (polish_pgs < 0 && !normal) ? Real(0) : z_buf[t];
  }
  __syncthreads();
  if (polish_pgs > 0) {
    // Polish in physical coordinates (p_phys in p_buf, v_phys in g_buf), then
    // rescale back to p_buf = p_phys / scale.
    if (active_t) {
      p_buf[t] = st * z_buf[t];
    }
    __syncthreads();
    if (active_t) {
      Real vp = free_v[t];
      for (int j = 0; j < n; ++j) {
        vp += tri_get(w, t, j) * p_buf[j];
      }
      g_buf[t] = vp;
    }
    __syncthreads();
    for (int sweep = 0; sweep < polish_pgs; ++sweep) {
      for (int j = 0; j < n; j += 3) {
        if (!t) {
          const MobilityT<Real> a{tri_get(w, j, j),         tri_get(w, j + 1, j),
                                  tri_get(w, j + 2, j),     tri_get(w, j + 1, j + 1),
                                  tri_get(w, j + 2, j + 1), tri_get(w, j + 2, j + 2)};
          const BasicVector<Real> old{p_buf[j], p_buf[j + 1], p_buf[j + 2]};
          const BasicVector<Real> speed{g_buf[j], g_buf[j + 1], g_buf[j + 2]};
          const auto next = a.update(old, speed, mu[j / 3]);
          const auto delta = next - old;
          p_buf[j] = next.x;
          p_buf[j + 1] = next.y;
          p_buf[j + 2] = next.z;
          rhs_buf[0] = delta.x;
          rhs_buf[1] = delta.y;
          rhs_buf[2] = delta.z;
        }
        __syncthreads();
        if (active_t) {
          g_buf[t] += tri_get(w, t, j) * rhs_buf[0] +
                      tri_get(w, t, j + 1) * rhs_buf[1] +
                      tri_get(w, t, j + 2) * rhs_buf[2];
        }
        __syncthreads();
      }
    }
    if (active_t) {
      p_buf[t] /= st;
    }
    __syncthreads();
  }

  auto eval = [&](const Real *p_in, Real &err_out, Real &pn_out, Real &u1_out,
                  Real &u2_out, Real &dir_out, Real &mag_out, bool &act_out,
                  bool &slip_out) {
    if (active_t) {
      Real gv = -b_i;
      for (int j = 0; j < n; ++j) {
        gv += (st * tri_get(w, t, j) * scale[j / 3]) * p_in[j];
      }
      g_buf[t] = gv;
    }
    __syncthreads();
    if (active_t) {
      const Real pv = p_in[t];
      const Real gv = g_buf[t];
      const Real pn = p_in[first];
      const Real gn = g_buf[first];
      const Real vn = damped ? (pn - gn / sigma) : pn;
      const Real b = p_in[first + 1] - g_buf[first + 1] / sigma;
      const Real c = p_in[first + 2] - g_buf[first + 2] / sigma;
      const Real mag = ::hypot(b, c);
      const bool act = pn > gn / sigma;
      const bool slip = mu_i == Real(0) || (mag > mu_i * vn && mag > Real(0));
      const Real u1 = mag > Real(0) ? b / mag : Real(0);
      const Real u2 = mag > Real(0) ? c / mag : Real(0);
      const Real dir = t == first + 1 ? u1 : u2;
      if (!act) {
        err_out = pv;
      } else if (normal) {
        err_out = gv;
      } else if (mu_i == Real(0)) {
        err_out = pv;
      } else if (!slip) {
        err_out = gv;
      } else {
        err_out = pv - mu_i * vn * dir;
      }
      pn_out = vn;
      u1_out = u1;
      u2_out = u2;
      dir_out = dir;
      mag_out = mag;
      act_out = act;
      slip_out = slip;
    } else {
      err_out = 0;
    }
  };

  Real err = 0, pn = 0, u1 = 0, u2 = 0, dir = 0, mag = 0;
  bool act = false, slip = false;
  eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
  const Real init_n2 =
      damped ? block_sum<warps>(active_t ? err * err : Real(0), warp_buf)
             : Real(0);
  Real cur_shift = shift;
  constexpr Real min_shift =
      std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-11);
  constexpr int max_steps = damped ? 64 : 12;
  auto try_gj_finish = [&]() -> bool {
    const Real p_save_gj = active_t ? p_buf[t] : Real(0);
    for (Real gshift : {Real(1e-9), Real(1e-7), Real(1e-5)}) {
      if (active_t) {
        p_buf[t] = p_save_gj;
      }
      __syncthreads();
      eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
      for (int step_gj = 0; step_gj < 8; ++step_gj) {
        if (!__syncthreads_and(!active_t ||
                               (finite(err) && finite(p_buf[t]) && finite(g_buf[t])))) {
          break;
        }
        bool pok = true;
        if (active_t && normal) {
          const BasicVector<Real> pp{st * p_buf[first], st * p_buf[first + 1],
                                     st * p_buf[first + 2]};
          const BasicVector<Real> vp{g_buf[first] / st, g_buf[first + 1] / st,
                                     g_buf[first + 2] / st};
          pok = error(pp, vp, mu_i) <= threshold;
        }
        if (__syncthreads_and(pok)) {
          Real u_new = 0;
          if (active_t) {
            const Real gt1 = g_buf[first + 1], gt2 = g_buf[first + 2];
            u_new = -(g_buf[t] + (normal ? mu_i * ::hypot(gt1, gt2) : Real(0))) /
                    rho;
          }
          if (!__syncthreads_and(!active_t || finite(u_new))) {
            break;
          }
          if (active_t) {
            x_reg = p_buf[t];
            z_buf[t] = p_buf[t];
            dual_buf[t] = u_new;
          }
          __syncthreads();
          return true;
        }
        if (active_t) {
          rhs_buf[t] = -err;
          for (int j = 0; j < n; ++j) {
            const Real sj = scale[j / 3];
            const Real hij = st * tri_get(w, t, j) * sj;
            const Real id = t == j ? Real(1) : Real(0);
            Real val = act ? hij : id;
            if (act && !normal) {
              if (mu_i == Real(0)) {
                val = id;
              } else if (slip) {
                const Real dvn =
                    (j == first ? Real(1) : Real(0)) -
                    (st * tri_get(w, first, j) * sj) / sigma;
                const Real dv1 =
                    (j == first + 1 ? Real(1) : Real(0)) -
                    (st * tri_get(w, first + 1, j) * sj) / sigma;
                const Real dv2 =
                    (j == first + 2 ? Real(1) : Real(0)) -
                    (st * tri_get(w, first + 2, j) * sj) / sigma;
                const Real dv = t == first + 1 ? dv1 : dv2;
                const Real dotv = u1 * dv1 + u2 * dv2;
                val = id - mu_i * (dvn * dir + pn * (dv - dir * dotv) / mag);
              }
            }
            J[t * n + j] = val + id * gshift;
          }
        }
        __syncthreads();
        if (!block_gauss_jordan<warps>(J, rhs_buf, g_buf, warp_buf, n, flag)) {
          break;
        }
        if (active_t) {
          p_buf[t] += rhs_buf[t];
        }
        __syncthreads();
        eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
      }
    }
    if (active_t) {
      p_buf[t] = p_save_gj;
    }
    __syncthreads();
    eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
    return false;
  };

  for (int attempt = 0; attempt <= max_steps; ++attempt) {
    if (!__syncthreads_and(!active_t ||
                           (finite(err) && finite(p_buf[t]) && finite(g_buf[t])))) {
      return false;
    }
    bool phys_ok = true;
    if (active_t && normal) {
      const BasicVector<Real> pp{st * p_buf[first], st * p_buf[first + 1],
                                 st * p_buf[first + 2]};
      const BasicVector<Real> vp{g_buf[first] / st, g_buf[first + 1] / st,
                                 g_buf[first + 2] / st};
      phys_ok = error(pp, vp, mu_i) <= threshold;
    }
    if (__syncthreads_and(phys_ok)) {
      Real u_new = 0;
      if (active_t) {
        const Real gt1 = g_buf[first + 1], gt2 = g_buf[first + 2];
        u_new = -(g_buf[t] + (normal ? mu_i * ::hypot(gt1, gt2) : Real(0))) /
                rho;
      }
      if (!__syncthreads_and(!active_t || finite(u_new))) {
        return false;
      }
      if (active_t) {
        x_reg = p_buf[t];
        z_buf[t] = p_buf[t];
        dual_buf[t] = u_new;
      }
      __syncthreads();
      return true;
    }
    if constexpr (damped && !std::is_same_v<Real, float>) {
      if (attempt == max_steps || (attempt >= 16 && attempt % 16 == 0)) {
        const Real n2_chk =
            block_sum<warps>(active_t ? err * err : Real(0), warp_buf);
        if (n2_chk < Real(1e-4) && try_gj_finish()) {
          return true;
        }
      }
    }
    if (attempt == max_steps) {
      break;
    }
    // Assemble row t of the nonsymmetric semismooth Jacobian J[t * n + j].
    if (active_t) {
      rhs_buf[t] = -err;
      for (int j = 0; j < n; ++j) {
        const Real sj = scale[j / 3];
        const Real hij = st * tri_get(w, t, j) * sj;
        const Real id = t == j ? Real(1) : Real(0);
        Real val = act ? hij : id;
        if (act && !normal) {
          if (mu_i == Real(0)) {
            val = id;
          } else if (slip) {
            const Real dvn =
                damped ? ((j == first ? Real(1) : Real(0)) -
                          (st * tri_get(w, first, j) * sj) / sigma)
                       : (j == first ? Real(1) : Real(0));
            const Real dv1 =
                (j == first + 1 ? Real(1) : Real(0)) -
                (st * tri_get(w, first + 1, j) * sj) / sigma;
            const Real dv2 =
                (j == first + 2 ? Real(1) : Real(0)) -
                (st * tri_get(w, first + 2, j) * sj) / sigma;
            const Real dv = t == first + 1 ? dv1 : dv2;
            const Real dotv = u1 * dv1 + u2 * dv2;
            val = id - mu_i * (dvn * dir + pn * (dv - dir * dotv) / mag);
          }
        }
        J[t * n + j] = damped ? val : (val + id * shift);
      }
    }
    __syncthreads();
    if constexpr (!damped) {
      // Solve J * delta = rhs_buf (reusing g_buf as pivot-inverse temp).
      if (!block_gauss_jordan<warps>(J, rhs_buf, g_buf, warp_buf, n, flag)) {
        return false;
      }
      if (active_t) {
        p_buf[t] += rhs_buf[t];
      }
      __syncthreads();
      eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
    } else {
      // Damped Levenberg-Marquardt: solve (J'J + lambda I) delta = -J' err.
      // Guaranteed SPD and strict descent of 0.5 ||err||^2 even on
      // rank-deficient flat feet and nonsymmetric sliding friction.
      const Real cur_n2 =
          block_sum<warps>(active_t ? err * err : Real(0), warp_buf);
      if (active_t) {
        g_buf[t] = err;
      }
      __syncthreads();
      Real *A = J + std::size_t(n) * std::size_t(n);
      const Real p_old = active_t ? p_buf[t] : Real(0);
      bool accepted = false;
      for (int lm = 0; lm < 10 && !accepted; ++lm) {
        Real jt_e_reg = 0;
        if (active_t) {
          const int row_base = tri_off(t);
          Real jt_e = 0;
          for (int r = 0; r < n; ++r) {
            jt_e += J[r * n + t] * g_buf[r];
          }
          jt_e_reg = jt_e;
          rhs_buf[t] = -jt_e;
          for (int c = 0; c <= t; ++c) {
            Real dot = 0;
            for (int r = 0; r < n; ++r) {
              dot += J[r * n + t] * J[r * n + c];
            }
            A[row_base + c] = dot + (c == t ? cur_shift : Real(0));
          }
        }
        __syncthreads();
        // Temporarily reuse p_buf as col_a during LDL^T (p_old is in register).
        if (!block_ldlt_inplace(A, p_buf, n, flag)) {
          cur_shift = ::fmin(::fmax(cur_shift * Real(10), min_shift), Real(1e2));
          continue;
        }
        block_ldlt_solve(A, rhs_buf, n);
        if (!__syncthreads_and(!active_t || finite(rhs_buf[t]))) {
          cur_shift = ::fmin(::fmax(cur_shift * Real(10), min_shift), Real(1e2));
          continue;
        }
        const Real d_step = active_t ? rhs_buf[t] : Real(0);
        // Exact directional derivative of ||F||^2 along d_step is 2 * (J'F)' d < 0.
        const Real slope =
            Real(2) * block_sum<warps>(active_t ? jt_e_reg * d_step : Real(0),
                                       warp_buf);
        if (!(slope < Real(0)) || !finite(slope)) {
          cur_shift = ::fmin(::fmax(cur_shift * Real(10), min_shift), Real(1e2));
          continue;
        }
        Real alpha = Real(1);
        for (int ls = 0; ls < 8; ++ls) {
          if (active_t) {
            p_buf[t] = p_old + alpha * d_step;
          }
          __syncthreads();
          eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
          const Real try_n2 =
              block_sum<warps>(active_t ? err * err : Real(0), warp_buf);
          if (__syncthreads_and(!active_t ||
                                (finite(err) && finite(g_buf[t]))) &&
              try_n2 < cur_n2 + Real(1e-4) * alpha * slope) {
            accepted = true;
            cur_shift =
                alpha == Real(1) && try_n2 < Real(.25) * cur_n2
                    ? ::fmax(cur_shift * Real(.1), min_shift)
                    : ::fmax(cur_shift * Real(.5), min_shift);
            break;
          }
          alpha *= Real(.5);
        }
        if (!accepted) {
          if (active_t) {
            p_buf[t] = p_old;
          }
          __syncthreads();
          eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
          if (active_t) {
            g_buf[t] = err;
          }
          __syncthreads();
          cur_shift = ::fmin(::fmax(cur_shift * Real(10), min_shift), Real(1e2));
        }
      }
      if (!accepted) {
        if constexpr (damped && !std::is_same_v<Real, float>) {
          if (cur_n2 < Real(1e-4) && try_gj_finish()) {
            return true;
          }
        }
        break;
      }
    }
  }
  if constexpr (damped) {
    if (polish_pgs == 0) {
      // Restore g_buf = H*p - b (the LM failure path overwrites g_buf with err).
      eval(p_buf, err, pn, u1, u2, dir, mag, act, slip);
      const Real end_n2 =
          block_sum<warps>(active_t ? err * err : Real(0), warp_buf);
      if (finite(end_n2) && end_n2 < init_n2 * Real(.25)) {
        Real u_new = 0;
        if (active_t) {
          const Real gt1 = g_buf[first + 1], gt2 = g_buf[first + 2];
          u_new = -(g_buf[t] + (normal ? mu_i * ::hypot(gt1, gt2) : Real(0))) /
                  rho;
        }
        if (__syncthreads_and(!active_t ||
                              (finite(p_buf[t]) && finite(u_new)))) {
          if (active_t) {
            x_reg = p_buf[t];
            z_buf[t] = p_buf[t];
            dual_buf[t] = u_new;
          }
          __syncthreads();
        }
      }
    }
  }
  return false;
}

template <int rows, int warps, std::size_t work_entries, class Real>
__device__ __noinline__ int redistribute_block(const Real *w, Real *work_buf,
                                  Real *newton_ext, Real *col_a, int n,
                                  const Real *mu, Real *scale,
                                  const Real *free_v, Real threshold,
                                  int budget, Real *p, Real *v, Real *z_buf,
                                  Real *dual_buf, Real *s_buf, Real *warp_buf,
                                  int *flag, int immediate_mode = 0) {
  const int t = threadIdx.x;
  const bool active = t < n;
  const int point = active ? t / 3 : 0;
  const int base = 3 * point;
  const Real mu_i = active ? mu[point] : Real(0);
  if (active && t == base) {
    const Real d0 = tri_get(w, base, base);
    const Real d1 = tri_get(w, base + 1, base + 1);
    const Real d2 = tri_get(w, base + 2, base + 2);
    const Real dmax = ::fmax(d0, ::fmax(d1, d2));
    scale[point] = dmax > Real(0) ? Real(1) / ::sqrt(dmax) : Real(1);
  }
  __syncthreads();

  const Real st = active ? scale[point] : Real(1);
  const Real rhs_i = active ? -st * free_v[t] : Real(0);
  constexpr Real prox = std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-6);
  Real rho = Real(1);
  Real x_reg = active ? p[t] / st : Real(0);
  if (active) {
    z_buf[t] = x_reg;
    dual_buf[t] = Real(0);
  }
  __syncthreads();
  const bool smem_gj = std::size_t(n) * std::size_t(n) <= work_entries;
  const bool smem_lm =
      std::size_t(n) * std::size_t(n) + std::size_t(n) * (n + 1) / 2 <=
      work_entries;
  Real *gj_buf = smem_gj ? work_buf : newton_ext;
  Real *lm_buf = smem_lm ? work_buf : newton_ext;
  const bool can_gj = gj_buf != nullptr;
  const bool can_lm = lm_buf != nullptr;

  if (immediate_mode > 0 && can_gj) {
    bool solved = false;
    const Real p_saved = active ? p[t] : Real(0);
    if constexpr (std::is_same_v<Real, float>) {
      if (immediate_mode == 1) {
        for (Real shift : {Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
      } else {
        for (Real shift : {Real(1e-5), Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
        if (!solved && can_lm) {
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-4), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
        }
      }
    } else {
      if (immediate_mode == 1) {
        for (Real shift : {Real(1e-7), Real(1e-4)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
      } else {
        for (Real shift : {Real(1e-9), Real(1e-7), Real(1e-6), Real(1e-5),
                           Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
        if (!solved && can_lm) {
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-6), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
        }
      }
    }
    if (active) {
      p[t] = p_saved;
    }
    __syncthreads();
    if (solved) {
      if (active) {
        Real speed = free_v[t];
        for (int j = 0; j < n; ++j) {
          speed += tri_get(w, t, j) * (scale[j / 3] * z_buf[j]);
        }
        s_buf[t] = speed;
      }
      __syncthreads();
      bool nok = true;
      if (active && t == base) {
        const BasicVector<Real> p_phys{st * z_buf[base], st * z_buf[base + 1],
                                       st * z_buf[base + 2]};
        const BasicVector<Real> vel{s_buf[base], s_buf[base + 1],
                                    s_buf[base + 2]};
        nok = error(p_phys, vel, mu_i) <= threshold;
      }
      if (__syncthreads_and(nok)) {
        if (active) {
          p[t] = st * z_buf[t];
          v[t] = s_buf[t];
        }
        __syncthreads();
        return 1;
      }
    }
    if (active) {
      x_reg = p_saved / st;
      z_buf[t] = x_reg;
      dual_buf[t] = Real(0);
    }
    __syncthreads();
  }

  bool need_factor = true;
  int steps = 0;
  while (steps < budget) {
    if (need_factor) {
      if (!block_ldlt_scaled<rows, warps>(w, scale, work_buf, col_a, n,
                                          rho + prox, flag)) {
        break;
      }
      need_factor = false;
    }
    ++steps;
    const Real prev_z = active ? z_buf[t] : Real(0);
    if (active) {
      const Real ds =
          (t == base)
              ? mu_i * rho * ::hypot(dual_buf[base + 1], dual_buf[base + 2])
              : Real(0);
      s_buf[t] = rhs_i - ds + prox * x_reg + rho * (z_buf[t] - dual_buf[t]);
    }
    __syncthreads();
    block_ldlt_solve(work_buf, s_buf, n);
    if (active) {
      x_reg = s_buf[t];
    }
    Real next_z = 0;
    if (active) {
      const BasicVector<Real> cand{
          s_buf[base] + dual_buf[base],
          s_buf[base + 1] + dual_buf[base + 1],
          s_buf[base + 2] + dual_buf[base + 2]};
      const auto projected = cone(cand, mu_i);
      next_z = component(projected, t % 3);
      dual_buf[t] += x_reg - next_z;
    }
    __syncthreads();
    if (active) {
      z_buf[t] = next_z;
    }
    __syncthreads();

    // Check physical contact residual.
    if (active) {
      Real speed = free_v[t];
      for (int j = 0; j < n; ++j) {
        speed += tri_get(w, t, j) * (scale[j / 3] * z_buf[j]);
      }
      s_buf[t] = speed;
    }
    __syncthreads();
    bool ok = true;
    if (active && t == base) {
      const BasicVector<Real> p_phys{st * z_buf[base], st * z_buf[base + 1],
                                     st * z_buf[base + 2]};
      const BasicVector<Real> vel{s_buf[base], s_buf[base + 1],
                                  s_buf[base + 2]};
      ok = error(p_phys, vel, mu_i) <= threshold;
    }
    if (__syncthreads_and(ok)) {
      if (active) {
        p[t] = st * z_buf[t];
        v[t] = s_buf[t];
      }
      __syncthreads();
      return steps;
    }
    if (steps >= budget) {
      break;
    }

    const bool try_newton =
        can_gj &&
        (steps == 25 || steps == 75 ||
         (steps >= 100 && steps <= 600 && steps % 100 == 0) ||
         (steps >= 650 && steps % 50 == 0));
    if (try_newton) {
      if (smem_gj || (can_lm && smem_lm)) {
        need_factor = true;
      }
      bool solved = false;
      const Real p_saved = active ? p[t] : Real(0);
      if constexpr (std::is_same_v<Real, float>) {
        for (Real shift : {Real(1e-5), Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
        if (!solved && can_lm) {
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-3), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
        }
      } else {
        for (Real shift : {Real(1e-9), Real(1e-7), Real(1e-6), Real(1e-5),
                           Real(1e-4), Real(1e-3)}) {
          if (!solved) {
            solved = refine_block<false, warps>(
                w, scale, gj_buf, n, mu, free_v, rho, shift, threshold, x_reg,
                z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag);
          }
        }
        if (!solved && can_lm) {
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-4), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag, 0);
        }
        if (!solved && can_lm && steps >= 75) {
          const int polish = steps >= 400 ? 64 : 32;
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-4), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag, polish);
        }
        if (!solved && can_lm && steps >= 75) {
          // Interior-cone restart: clear tangent impulses to escape bogus
          // mixed stick/slip splits on redundant multi-point rigid feet.
          solved = refine_block<true, warps>(
              w, scale, lm_buf, n, mu, free_v, rho, Real(1e-4), threshold,
              x_reg, z_buf, dual_buf, p, col_a, s_buf, warp_buf, flag, -1);
        }
      }
      if (active) {
        p[t] = p_saved;
      }
      __syncthreads();
      if (solved) {
        if (active) {
          Real speed = free_v[t];
          for (int j = 0; j < n; ++j) {
            speed += tri_get(w, t, j) * (scale[j / 3] * z_buf[j]);
          }
          s_buf[t] = speed;
        }
        __syncthreads();
        bool nok = true;
        if (active && t == base) {
          const BasicVector<Real> p_phys{st * z_buf[base], st * z_buf[base + 1],
                                         st * z_buf[base + 2]};
          const BasicVector<Real> vel{s_buf[base], s_buf[base + 1],
                                      s_buf[base + 2]};
          nok = error(p_phys, vel, mu_i) <= threshold;
        }
        if (__syncthreads_and(nok)) {
          if (active) {
            p[t] = st * z_buf[t];
            v[t] = s_buf[t];
          }
          __syncthreads();
          return steps;
        }
        continue;
      }
    }

    if (steps == 4 || steps == 8 || steps % 25 == 0) {
      const Real rp =
          block_max<warps>(active ? ::fabs(x_reg - z_buf[t]) : Real(0),
                           warp_buf);
      const Real rd = block_max<warps>(
          active ? rho * ::fabs(z_buf[t] - prev_z) : Real(0), warp_buf);
      Real next_rho = rho;
      if (steps >= 600 && steps % 50 == 0) {
        next_rho = Real(1e-5);
      } else if (steps >= 625 && steps % 50 == 25) {
        next_rho = Real(.1);
      } else if (rp > Real(10) * rd) {
        next_rho = ::fmin(Real(2) * rho, Real(1e8));
      } else if (rd > Real(10) * rp) {
        next_rho = ::fmax(rho / (steps < 25 ? Real(4) : Real(2)), Real(1e-8));
      }
      if (next_rho != rho) {
        if (active) {
          dual_buf[t] *= rho / next_rho;
        }
        rho = next_rho;
        need_factor = true;
        __syncthreads();
      }
    }
  }
  // Preserve ADMM's final iterate if it improved over the incoming PGS iterate
  // so subsequent exact-cone PGS sweeps can finish aligning sliding feet/hands.
  {
    Real e_old_t = 0, e_new_t = 0;
    if (active && t == base) {
      e_old_t = error({p[base], p[base + 1], p[base + 2]},
                      {v[base], v[base + 1], v[base + 2]}, mu_i);
      e_new_t = error({st * z_buf[base], st * z_buf[base + 1], st * z_buf[base + 2]},
                      {s_buf[base], s_buf[base + 1], s_buf[base + 2]}, mu_i);
    }
    const Real e_old = block_max<warps>(e_old_t, warp_buf);
    const Real e_new = block_max<warps>(e_new_t, warp_buf);
    if (e_new < e_old && finite(e_new)) {
      if (active) {
        p[t] = st * z_buf[t];
        v[t] = s_buf[t];
      }
      __syncthreads();
    }
  }
  return -steps;
}

// Partition contacts into color rounds where contacts in the same round touch
// strictly disjoint trees (so W_ij == 0 identically between them).
__device__ void build_tree_colors(int count, const int *c_ta, const int *c_tb,
                                  int *color_pts, int *color_off,
                                  int *num_colors_s) {
  if (threadIdx.x != 0) {
    return;
  }
  unsigned assigned = 0;
  int out_pos = 0;
  int nc = 0;
  color_off[0] = 0;
  while (out_pos < count) {
    int batch_ta[max_color_width];
    int batch_tb[max_color_width];
    int m = 0;
    // Schedule 2-tree coupling contacts first so they pair with other robots'
    // 1-tree ground contacts in the same color round.
    for (int phase = 0; phase < 2 && m < max_color_width; ++phase) {
      for (int i = 0; i < count && m < max_color_width; ++i) {
        if (assigned & (1u << i)) {
          continue;
        }
        const int tai = c_ta[i], tbi = c_tb[i];
        const bool two_tree = (tai >= 0 && tbi >= 0);
        if ((phase == 0) != two_tree) {
          continue;
        }
        bool conflict = false;
        for (int k = 0; k < m; ++k) {
          if (share_tree(tai, tbi, batch_ta[k], batch_tb[k])) {
            conflict = true;
            break;
          }
        }
        if (!conflict) {
          assigned |= (1u << i);
          batch_ta[m] = tai;
          batch_tb[m] = tbi;
          color_pts[out_pos++] = i;
          ++m;
        }
      }
    }
    color_off[++nc] = out_pos;
  }
  *num_colors_s = nc;
}

// Tree-sparse tiled Delassus assembly: each contact walks only tiles that
// overlap its remaining untouched DOFs, and dot products skip disjoint-tree
// pairs where W_ij == 0 structurally.
template <int rows, int tile, int warps, class Real>
__device__ void assemble_block_delassus(
    const StepT<Real> &step, const DeviceContact &c, const ContactFrame &f,
    const Vector &dir, int dofs, int min_dof, const int *tree_dof_offset,
    bool active, int point, int axis, int ta, int tb, const int *c_ta,
    const int *c_tb, int *touched_pt, Real *w, Real *jac, Real *response,
    Real *v, Real *free_v, int *ibuf) {
  const int t = threadIdx.x;
  int my_next_dof = INT_MAX;
  if (active) {
    if (tree_dof_offset) {
      if (ta >= 0) {
        const int lo = tree_dof_offset[ta], hi = tree_dof_offset[ta + 1];
        if (lo < hi && lo < my_next_dof) {
          my_next_dof = lo;
        }
      }
      if (tb >= 0) {
        const int lo = tree_dof_offset[tb], hi = tree_dof_offset[tb + 1];
        if (lo < hi && lo < my_next_dof) {
          my_next_dof = lo;
        }
      }
    } else {
      my_next_dof = min_dof;
    }
  }
  int base_dof = min_dof;
  bool have_v = false;
  for (int pass = 0;; ++pass) {
    int tile_len = dofs - base_dof;
    if (tile_len > tile) {
      tile_len = tile;
    }
    if (tile_len < 0) {
      tile_len = 0;
    }
    const int tile_end = base_dof + tile_len;
    const bool touches_tile = active && my_next_dof < tile_end;
    if (active && axis == 0) {
      touched_pt[point] = touches_tile ? 1 : 0;
    }
    if (touches_tile) {
      for (int k = 0; k < tile_len; ++k) {
        jac[k * rows + t] = 0;
        response[k * rows + t] = 0;
      }
      int next_dof = INT_MAX;
      TiledColumns<rows, tile, Real> cols{jac + t, response + t, base_dof,
                                          &next_dof, nullptr};
      const auto resp = step.template visit<false>(c, dir, cols);
      my_next_dof = next_dof;
      if (!have_v) {
        v[t] = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
        have_v = true;
      }
    }
    __syncthreads();
    if (touches_tile) {
      const int row_base = tri_off(t);
      for (int j = 0; j <= t; ++j) {
        const int jp = j / 3;
        if (!touched_pt[jp] || !share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
          continue;
        }
        Real dot = 0;
#pragma unroll 4
        for (int k = 0; k < tile_len; ++k) {
          dot += jac[k * rows + t] * response[k * rows + j];
        }
        w[row_base + j] += dot;
      }
    }
    const int next_base =
        block_min_int<warps>(active ? my_next_dof : INT_MAX, ibuf);
    if (next_base == INT_MAX) {
      break;
    }
    base_dof = next_base;
    __syncthreads();
  }
  if (active && !have_v) {
    const auto resp = step.template visit<false>(c, dir);
    v[t] = resp.velocity + (axis == 0 ? Real(f.bias) : Real(0));
  }
  if (active) {
    free_v[t] = v[t];
  }
  __syncthreads();
}

// Parallel tree-colored PGS sweep: updates up to max_color_width disjoint-tree
// contacts simultaneously per color round, reducing barriers and serial latency
// by ~N_robots with exact Gauss-Seidel equivalence.
template <class Real>
__device__ void block_colored_pgs_sweep(
    const Real *w, const Real *mu, bool active, int ta, int tb, const int *c_ta,
    const int *c_tb, const int *color_pts, const int *color_off, int num_colors,
    Real *p, Real *v, Real *delta_s) {
  const int t = threadIdx.x;
  for (int col = 0; col < num_colors; ++col) {
    const int k0 = color_off[col];
    const int m = color_off[col + 1] - k0;
    if (t < m) {
      const int pt = color_pts[k0 + t];
      const int j = 3 * pt;
      const MobilityT<Real> a{tri_get(w, j, j),         tri_get(w, j + 1, j),
                              tri_get(w, j + 2, j),     tri_get(w, j + 1, j + 1),
                              tri_get(w, j + 2, j + 1), tri_get(w, j + 2, j + 2)};
      const BasicVector<Real> old{p[j], p[j + 1], p[j + 2]};
      const BasicVector<Real> speed{v[j], v[j + 1], v[j + 2]};
      const auto next = a.update(old, speed, mu[pt]);
      const auto delta = next - old;
      p[j] = next.x;
      p[j + 1] = next.y;
      p[j + 2] = next.z;
      delta_s[3 * t] = delta.x;
      delta_s[3 * t + 1] = delta.y;
      delta_s[3 * t + 2] = delta.z;
    }
    __syncthreads();
    if (active) {
      Real dv = 0;
      for (int k = 0; k < m; ++k) {
        const Real dx = delta_s[3 * k];
        const Real dy = delta_s[3 * k + 1];
        const Real dz = delta_s[3 * k + 2];
        if (dx == Real(0) && dy == Real(0) && dz == Real(0)) {
          continue;
        }
        const int pt = color_pts[k0 + k];
        if (share_tree(ta, tb, c_ta[pt], c_tb[pt])) {
          const int j = 3 * pt;
          dv += tri_get(w, t, j) * dx +
                tri_get(w, t, j + 1) * dy +
                tri_get(w, t, j + 2) * dz;
        }
      }
      v[t] += dv;
    }
    __syncthreads();
  }
}

// Apply solved impulses in parallel across disjoint-tree contacts in each
// color round.
template <class Real>
__device__ void block_colored_apply(const StepT<Real> &step,
                                    const DeviceContact *world_pts,
                                    const ContactSolverOptions &options,
                                    Results scratch, const IslandWorkspace &ws,
                                    const IslandDesc &desc,
                                    const int *color_pts, const int *color_off,
                                    int num_colors) {
  const int t = threadIdx.x;
  for (int col = 0; col < num_colors; ++col) {
    const int k0 = color_off[col];
    const int m = color_off[col + 1] - k0;
    if (t < m) {
      const int pt = color_pts[k0 + t];
      const int s = ws.contact_order ? ws.contact_order[desc.offset + pt] : pt;
      const Vector imp = scratch.impulses[step.index(s)];
      if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
        const auto &ci = world_pts[s];
        const auto fi = frame(ci, step.dt, options);
        step.template visit<true>(ci,
                                  fi.n * imp.x + fi.t * imp.y + fi.u * imp.z);
      }
    }
    __syncthreads();
  }
}

// Lean high-occupancy fast-path kernel for block48 / block96: runs tree-sparse
// Delassus assembly, proximity warm-start, active-set Jacobi PCG, and up to
// fast_pgs_sweeps of tree-colored PGS. Unconverged islands are compacted into
// hard_buckets[hard_id] for the heavy ADMM + Newton tail kernel.
template <int rows, int threads, int tile, int bucket_id, int hard_id,
          class Real>
__global__ void solve_islands_block_fast(StepT<Real> step,
                                         DeviceContactBatch contacts,
                                         ContactSolverOptions options,
                                         Results scratch, Results previous,
                                         int dofs, IslandWorkspace ws,
                                         const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  const int total = ws.bucket_counts[bucket_id];
  if (!total) {
    return;
  }
  constexpr int warps = threads / 32;
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work = std::size_t(2) * tile * rows;
  constexpr int pts = rows / 3;
  extern __shared__ unsigned char smem_raw[];
  Real *smem = reinterpret_cast<Real *>(smem_raw);
  Real *w = smem;
  Real *work_buf = w + tri;
  Real *jac = work_buf;
  Real *response = work_buf + std::size_t(tile) * rows;
  // buf1..buf4 alias jac/response after Delassus assembly finishes.
  Real *buf1 = work_buf;
  Real *buf2 = buf1 + rows;
  Real *buf3 = buf2 + rows;
  Real *buf4 = buf3 + rows;
  Real *p = work_buf + work;
  Real *v = p + rows;
  Real *free_v = v + rows;
  Real *mu = free_v + rows;
  Real *warp_buf = mu + pts;
  Real *delta_s = warp_buf + 8;
  int *ibuf = reinterpret_cast<int *>(delta_s + 3 * max_color_width);
  int *c_ta = ibuf + 16;
  int *c_tb = c_ta + pts;
  int *touched_pt = c_tb + pts;
  int *color_pts = touched_pt + pts;
  int *color_off = color_pts + pts;
  int *num_colors_s = color_off + (pts + 1);

  const int t = threadIdx.x;
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const int island_idx = ws.buckets[bucket_id][idx];
    const IslandDesc desc = ws.islands[island_idx];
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
    const int prev_count =
        options.warm_start ? previous.reports[step.world].contacts : 0;
    const bool warm = prev_count > 0;
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;
    DeviceContact c{};
    ContactFrame f{};
    Vector dir{};
    int ta = -1, tb = -1;
    if (active) {
      c = world_pts[slot];
      f = frame(c, step.dt, options);
      ta = step.nodes[c.a].tree;
      tb = step.nodes[c.b].tree;
      dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
      if (axis == 0) {
        mu[point] = Real(c.friction);
        c_ta[point] = ta;
        c_tb[point] = tb;
        const BasicVector<Real> wi =
            warm ? match_warm_impulse(step, previous, prev_count,
                                      report.contacts, slot, c,
                                      Real(c.friction))
                 : BasicVector<Real>{};
        p[base] = wi.x;
        p[base + 1] = wi.y;
        p[base + 2] = wi.z;
      }
      const int row_base = tri_off(t);
      for (int j = 0; j <= t; ++j) {
        w[row_base + j] = 0;
      }
    }
    __syncthreads();
    build_tree_colors(count, c_ta, c_tb, color_pts, color_off, num_colors_s);
    __syncthreads();
    const int num_colors = *num_colors_s;

    assemble_block_delassus<rows, tile, warps, Real>(
        step, c, f, dir, dofs, desc.min_dof, ws.tree_dof_offset, active, point,
        axis, ta, tb, c_ta, c_tb, touched_pt, w, jac, response, v, free_v,
        ibuf);

    const Real threshold = threshold_for<Real>(options.tolerance);
    const Real mu_i = active ? mu[point] : Real(0);
    const bool has_warm = warm && __syncthreads_or(active && p[t] != Real(0));
    bool warm_solved = false;
    if (has_warm) {
      Real trial = active ? v[t] : Real(0);
      if (active) {
        for (int jp = 0; jp < count; ++jp) {
          if (share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
            const int j = 3 * jp;
            trial += tri_get(w, t, j) * p[j] +
                     tri_get(w, t, j + 1) * p[j + 1] +
                     tri_get(w, t, j + 2) * p[j + 2];
          }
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
      const Real before_sum = block_sum<warps>(before_e, warp_buf);
      const Real after_sum = block_sum<warps>(after_e, warp_buf);
      const Real after_max = block_max<warps>(after_e, warp_buf);
      if (after_sum < before_sum && finite(after_sum)) {
        if (active) {
          v[t] = buf1[t];
        }
        warm_solved = after_max <= threshold && finite(after_max);
      } else {
        if (active) {
          p[t] = 0;
        }
      }
      __syncthreads();
    }

    const bool predict =
        !warm_solved && __syncthreads_and(!active || mu_i > 0) && count > 1;
    const int predictor =
        warm_solved
            ? 1
            : (predict ? sticking_block<rows, warps>(
                             w, n, count, mu, free_v, threshold, has_warm, ta,
                             tb, c_ta, c_tb, p, v, buf1, buf2, buf3, buf4,
                             warp_buf)
                       : 0);

    bool converged = predictor != 0;
    int iterations = 0;
    constexpr int fast_sweeps = fast_pgs_sweeps_for<Real>();
    const int fast_limit =
        options.max_iterations < fast_sweeps ? options.max_iterations
                                             : fast_sweeps;
    for (; !converged && iterations < fast_limit;) {
      ++iterations;
      block_colored_pgs_sweep(w, mu, active, ta, tb, c_ta, c_tb, color_pts,
                              color_off, num_colors, p, v, delta_s);
      bool ok = true;
      if (active && axis == 0) {
        ok = error({p[base], p[base + 1], p[base + 2]},
                   {v[base], v[base + 1], v[base + 2]}, mu_i) <= threshold;
      }
      if (__syncthreads_and(ok)) {
        converged = true;
        break;
      }
    }

    if (active && axis == 0) {
      scratch.impulses[step.index(slot)] =
          BasicVector<Real>{p[base], p[base + 1], p[base + 2]}
              .template cast<double>();
      if (scratch.keys) {
        scratch.keys[step.index(slot)] = make_warm_key(c);
      }
    }
    __syncthreads();

    if (!converged && iterations < options.max_iterations) {
      // Defer to the compacted hard-tail kernel without applying impulses yet.
      if (!t) {
        ws.hard_buckets[hard_id]
                       [atomicAdd(&ws.bucket_counts[5 + hard_id], 1)] =
            island_idx;
      }
      __syncthreads();
      continue;
    }

    block_colored_apply(step, world_pts, options, scratch, ws, desc, color_pts,
                        color_off, num_colors);
    if (!t) {
      atomicMax(&report.iterations, iterations);
      atomicMax(&report.sticking_iterations, predictor);
    }
    __syncthreads();
  }
}

// Compacted hard-tail kernel for unconverged block48 / block96 islands:
// inherits the fast_pgs_sweeps PGS iterate from scratch.impulses and runs
// immediate Gauss-Jordan + ADMM + damped LM Newton + remaining PGS sweeps.
template <int rows, int threads, int tile, int hard_id, class Real>
__global__ void solve_islands_block_hard(StepT<Real> step,
                                         DeviceContactBatch contacts,
                                         ContactSolverOptions options,
                                         Results scratch, int dofs,
                                         IslandWorkspace ws,
                                         const int *only_any) {
  if (only_any && !*only_any) {
    return;
  }
  const int total = ws.bucket_counts[5 + hard_id];
  if (!total) {
    return;
  }
  constexpr int warps = threads / 32;
  constexpr std::size_t tri = std::size_t(rows) * (rows + 1) / 2;
  constexpr std::size_t work = block_work_entries<rows, tile, Real>();
  constexpr int pts = rows / 3;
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
  Real *mu = buf4 + rows;
  Real *scale = mu + pts;
  Real *warp_buf = scale + pts;
  Real *delta_s = warp_buf + 8;
  int *ibuf = reinterpret_cast<int *>(delta_s + 3 * max_color_width);
  int *c_ta = ibuf + 16;
  int *c_tb = c_ta + pts;
  int *touched_pt = c_tb + pts;
  int *color_pts = touched_pt + pts;
  int *color_off = color_pts + pts;
  int *num_colors_s = color_off + (pts + 1);

  const int t = threadIdx.x;
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const IslandDesc desc = ws.islands[ws.hard_buckets[hard_id][idx]];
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
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;
    DeviceContact c{};
    ContactFrame f{};
    Vector dir{};
    int ta = -1, tb = -1;
    if (active) {
      c = world_pts[slot];
      f = frame(c, step.dt, options);
      ta = step.nodes[c.a].tree;
      tb = step.nodes[c.b].tree;
      dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
      if (axis == 0) {
        mu[point] = Real(c.friction);
        c_ta[point] = ta;
        c_tb[point] = tb;
      }
      // Inherit the fast_pgs_sweeps PGS iterate saved by solve_islands_block_fast.
      p[t] = component(
          scratch.impulses[step.index(slot)].template cast<Real>(), axis);
      const int row_base = tri_off(t);
      for (int j = 0; j <= t; ++j) {
        w[row_base + j] = 0;
      }
    }
    __syncthreads();
    build_tree_colors(count, c_ta, c_tb, color_pts, color_off, num_colors_s);
    __syncthreads();
    const int num_colors = *num_colors_s;

    assemble_block_delassus<rows, tile, warps, Real>(
        step, c, f, dir, dofs, desc.min_dof, ws.tree_dof_offset, active, point,
        axis, ta, tb, c_ta, c_tb, touched_pt, w, jac, response, v, free_v,
        ibuf);

    // Reconstruct v = free_v + W * p for the inherited iterate.
    if (active) {
      Real vel = free_v[t];
      for (int jp = 0; jp < count; ++jp) {
        if (share_tree(ta, tb, c_ta[jp], c_tb[jp])) {
          const int j = 3 * jp;
          vel += tri_get(w, t, j) * p[j] +
                 tri_get(w, t, j + 1) * p[j + 1] +
                 tri_get(w, t, j + 2) * p[j + 2];
        }
      }
      v[t] = vel;
    }
    __syncthreads();

    const Real threshold = threshold_for<Real>(options.tolerance);
    const Real mu_i = active ? mu[point] : Real(0);
    Real *newton_ext =
        (rows > 48 && ws.wide_newton)
            ? (reinterpret_cast<Real *>(ws.wide_newton) +
               std::size_t(blockIdx.x) * wide_newton_stride)
            : nullptr;

    int iterations = fast_pgs_sweeps_for<Real>();
    int coupled = 0;
    bool solved = false;
    if (options.max_iterations > iterations) {
      const int remaining = options.max_iterations - iterations;
      const int admm_budget = remaining > 250 ? 250 : remaining;
      const int result = redistribute_block<rows, warps, work>(
          w, work_buf, newton_ext, buf1, n, mu, scale, free_v, threshold,
          admm_budget, p, v, buf2, buf3, buf4, warp_buf, ibuf, 1);
      coupled += result < 0 ? -result : result;
      if (result > 0) {
        solved = true;
      }
    }

    for (; !solved && iterations + coupled < options.max_iterations;) {
      ++iterations;
      block_colored_pgs_sweep(w, mu, active, ta, tb, c_ta, c_tb, color_pts,
                              color_off, num_colors, p, v, delta_s);
      bool ok = true;
      if (active && axis == 0) {
        ok = error({p[base], p[base + 1], p[base + 2]},
                   {v[base], v[base + 1], v[base + 2]}, mu_i) <= threshold;
      }
      if (__syncthreads_and(ok)) {
        break;
      }
      if (iterations == 80 && options.max_iterations > iterations + coupled) {
        const int remaining = options.max_iterations - iterations - coupled;
        const int result = redistribute_block<rows, warps, work>(
            w, work_buf, newton_ext, buf1, n, mu, scale, free_v, threshold,
            remaining, p, v, buf2, buf3, buf4, warp_buf, ibuf, 2);
        coupled += result < 0 ? -result : result;
        if (result > 0) {
          break;
        }
      }
    }

    if (active && axis == 0) {
      scratch.impulses[step.index(slot)] =
          BasicVector<Real>{p[base], p[base + 1], p[base + 2]}
              .template cast<double>();
      if (scratch.keys) {
        scratch.keys[step.index(slot)] = make_warm_key(c);
      }
    }
    __syncthreads();
    block_colored_apply(step, world_pts, options, scratch, ws, desc, color_pts,
                        color_off, num_colors);
    if (!t) {
      atomicMax(&report.iterations, iterations);
      atomicMax(&report.redistribution_iterations, coupled);
    }
    __syncthreads();
  }
}

inline constexpr int mf_smem_cap = 256;

template <class Real>
__host__ __device__ constexpr int mf_fast_pgs_sweeps_for() {
  return std::is_same_v<Real, float> ? 32 : 24;
}

template <class Real>
__host__ __device__ constexpr std::size_t block_mf_hard_smem_bytes() {
  // diag_w[cap] (6) + free_v, x, z, u, r, d [cap] (18) + scale[cap] (1) +
  // diag_w(6) + free_v(3) + x(3) + z(3) + u(3) + r(3) + d(3) + tmp(3) +
  // nstate(3) + scale(1) = 31 Reals/contact, plus warp_buf[8] + int arrays.
  constexpr std::size_t reals = 31 * std::size_t(mf_smem_cap) + 8;
  constexpr std::size_t ints = 7 * std::size_t(mf_smem_cap) + 9;
  return reals * sizeof(Real) + ints * sizeof(int);
}

// Exact 3x3 symmetric SPD block-Jacobi preconditioner:
// returns (s^2 * diag_w + shift * I)^(-1) * r.
template <class Real>
__device__ __forceinline__ BasicVector<Real>
inv_sym3_apply(const MobilityT<Real> &w, Real s, Real shift,
               BasicVector<Real> r) {
  const Real s2 = s * s;
  const Real a = s2 * w.nn + shift;
  const Real b = s2 * w.nt;
  const Real c = s2 * w.nu;
  const Real d = s2 * w.tt + shift;
  const Real e = s2 * w.tu;
  const Real f = s2 * w.uu + shift;
  const Real c00 = d * f - e * e;
  const Real c01 = c * e - b * f;
  const Real c02 = b * e - c * d;
  const Real det = a * c00 + b * c01 + c * c02;
  if (det > Real(0)) {
    const Real inv = Real(1) / det;
    if (finite(inv)) {
      const Real c11 = a * f - c * c;
      const Real c12 = b * c - a * e;
      const Real c22 = a * d - b * b;
      return {(c00 * r.x + c01 * r.y + c02 * r.z) * inv,
              (c01 * r.x + c11 * r.y + c12 * r.z) * inv,
              (c02 * r.x + c12 * r.y + c22 * r.z) * inv};
    }
  }
  return {a > Real(0) ? r.x / a : Real(0),
          d > Real(0) ? r.y / d : Real(0),
          f > Real(0) ? r.z / f : Real(0)};
}

// Exact 3x3 general (nonsymmetric) block inverse apply for sliding contacts
// in matrix-free semismooth Newton BiCGSTAB preconditioning.
template <class Real>
__device__ __forceinline__ BasicVector<Real>
inv_gen3_apply(Real m00, Real m01, Real m02, Real m10, Real m11, Real m12,
               Real m20, Real m21, Real m22, BasicVector<Real> r) {
  const Real c00 = m11 * m22 - m12 * m21;
  const Real c01 = m12 * m20 - m10 * m22;
  const Real c02 = m10 * m21 - m11 * m20;
  const Real det = m00 * c00 + m01 * c01 + m02 * c02;
  if (::fabs(det) > Real(1e-30)) {
    const Real inv = Real(1) / det;
    if (finite(inv)) {
      const Real c10 = m02 * m21 - m01 * m22;
      const Real c11 = m00 * m22 - m02 * m20;
      const Real c12 = m01 * m20 - m00 * m21;
      const Real c20 = m01 * m12 - m02 * m11;
      const Real c21 = m02 * m10 - m00 * m12;
      const Real c22 = m00 * m11 - m01 * m10;
      return {(c00 * r.x + c10 * r.y + c20 * r.z) * inv,
              (c01 * r.x + c11 * r.y + c21 * r.z) * inv,
              (c02 * r.x + c12 * r.y + c22 * r.z) * inv};
    }
  }
  return {::fabs(m00) > Real(1e-30) ? r.x / m00 : r.x,
          ::fabs(m11) > Real(1e-30) ? r.y / m11 : r.y,
          ::fabs(m22) > Real(1e-30) ? r.z / m22 : r.z};
}

// Collect unique dynamic tree IDs touched by an island (up to mf_smem_cap;
// returns -1 if exceeded so callers zero all bodies).
__device__ void build_mf_unique_trees(int count, const int *c_ta,
                                      const int *c_tb, int *isl_trees,
                                      int *n_trees_out) {
  if (threadIdx.x != 0) {
    return;
  }
  unsigned seen[8] = {};
  int nt = 0;
  bool overflow = false;
  const auto add_tree = [&](int tr) {
    if (tr < 0 || overflow) {
      return;
    }
    if (tr < 256) {
      if (seen[tr >> 5] & (1u << (tr & 31))) {
        return;
      }
      seen[tr >> 5] |= (1u << (tr & 31));
    } else {
      for (int k = 0; k < nt; ++k) {
        if (isl_trees[k] == tr) {
          return;
        }
      }
    }
    if (nt >= mf_smem_cap) {
      overflow = true;
      return;
    }
    isl_trees[nt++] = tr;
  };
  for (int i = 0; i < count && !overflow; ++i) {
    add_tree(c_ta[i]);
    add_tree(c_tb[i]);
  }
  *n_trees_out = overflow ? -1 : nt;
}

// Graph-color up to mf_smem_cap contacts by touched trees (c_ta, c_tb) so
// every contact in a color round touches strictly disjoint dynamic trees.
__device__ void build_mf_colors(int count, const int *c_ta, const int *c_tb,
                                int *color_pts, int *color_off,
                                int *num_colors_s) {
  if (threadIdx.x != 0) {
    return;
  }
  unsigned assigned[8] = {};
  int out_pos = 0;
  int nc = 0;
  color_off[0] = 0;
  while (out_pos < count) {
    unsigned tree_used[8] = {};
    int overflow_trees[32];
    int n_overflow = 0;
    const auto is_used = [&](int tree) -> bool {
      if (tree < 0) {
        return false;
      }
      if (tree < 256) {
        return (tree_used[tree >> 5] & (1u << (tree & 31))) != 0;
      }
      for (int k = 0; k < n_overflow; ++k) {
        if (overflow_trees[k] == tree) {
          return true;
        }
      }
      return n_overflow >= 32;
    };
    const auto mark_used = [&](int tree) {
      if (tree < 0) {
        return;
      }
      if (tree < 256) {
        tree_used[tree >> 5] |= (1u << (tree & 31));
      } else if (n_overflow < 32) {
        overflow_trees[n_overflow++] = tree;
      }
    };
    for (int phase = 0; phase < 2; ++phase) {
      for (int i = 0; i < count; ++i) {
        if (assigned[i >> 5] & (1u << (i & 31))) {
          continue;
        }
        const int tai = c_ta[i], tbi = c_tb[i];
        const bool two_tree = (tai >= 0 && tbi >= 0);
        if ((phase == 0) != two_tree) {
          continue;
        }
        if (is_used(tai) || is_used(tbi)) {
          continue;
        }
        const int need_ov = int(tai >= 256) + int(tbi >= 256 && tbi != tai);
        if (n_overflow + need_ov > 32 && out_pos > color_off[nc]) {
          continue;
        }
        assigned[i >> 5] |= (1u << (i & 31));
        mark_used(tai);
        mark_used(tbi);
        color_pts[out_pos++] = i;
      }
    }
    color_off[++nc] = out_pos;
  }
  *num_colors_s = nc;
}

// Fast-path block-parallel tree-colored matrix-free PGS for >32 coupled
// contacts. Islands that do not converge within mf_fast_pgs_sweeps_for<Real>()
// sweeps restore free velocities and compact into hard_buckets[2] for
// matrix-free equilibrated PADMM + 3x3 block-Jacobi PCG.
template <int threads, class Real>
__global__ void solve_islands_mf_fast(StepT<Real> step,
                                      DeviceContactBatch contacts,
                                      ContactSolverOptions options,
                                      Results scratch, Results previous,
                                      IslandWorkspace ws, const int *only_any,
                                      int *world_failed, int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  const int total = ws.bucket_counts[3];
  if (!total) {
    return;
  }
  constexpr int warps = threads / 32;
  __shared__ MobilityT<Real> diag_w[mf_smem_cap];
  __shared__ int slot_s[mf_smem_cap];
  __shared__ int c_ta[mf_smem_cap];
  __shared__ int c_tb[mf_smem_cap];
  __shared__ int color_pts[mf_smem_cap];
  __shared__ int color_off[mf_smem_cap + 1];
  __shared__ Real warp_buf[warps];
  __shared__ int num_colors_s;
  __shared__ int bad_flag;

  const int t = threadIdx.x;
  const Real threshold = threshold_for<Real>(options.tolerance);
  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const int island_idx = ws.buckets[3][idx];
    const IslandDesc desc = ws.islands[island_idx];
    step.world = desc.world;
    auto &report = scratch.reports[step.world];
    const int count = desc.count;
    if (report.iterations < 0 || !count) {
      continue;
    }
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;

    // Unlimited-contact serial fallback for >mf_smem_cap coupled contacts in
    // one island, still accelerated by single-walk visit_diag_block/vel.
    if (count > mf_smem_cap) {
      if (!t) {
        int iterations = 0;
        for (;;) {
          ++iterations;
          for (int i = 0; i < count; ++i) {
            const int s =
                ws.contact_order ? ws.contact_order[desc.offset + i] : i;
            const auto &c = world_pts[s];
            const auto f = frame(c, step.dt, options);
            const auto a = step.visit_diag_block(c, f);
            const auto vel = step.visit_frame_vel(c, f);
            if (!finite(a.nn) || !finite(vel) || !finite(f.bias)) {
              atomicExch(&report.iterations, -1);
              if (world_failed) {
                world_failed[step.world] = 1;
              }
              atomicCAS(failure, 0, int(step.world) + 1);
              break;
            }
            const BasicVector<Real> old =
                scratch.impulses[step.index(s)].template cast<Real>();
            BasicVector<Real> next{};
            if (a.nn > Real(0) && (old.x > Real(0) || vel.x < Real(0))) {
              if (c.friction == 0) {
                next.x = ::fmax(Real(0), old.x - vel.x / a.nn);
              } else {
                next = a.update(old, vel, Real(c.friction));
              }
            }
            if (!finite(next)) {
              atomicExch(&report.iterations, -1);
              if (world_failed) {
                world_failed[step.world] = 1;
              }
              atomicCAS(failure, 0, int(step.world) + 1);
              break;
            }
            const auto delta = next - old;
            if (delta.x != 0 || delta.y != 0 || delta.z != 0) {
              step.template visit<true>(
                  c, f.n * double(delta.x) + f.t * double(delta.y) +
                         f.u * double(delta.z));
              scratch.impulses[step.index(s)] = next.template cast<double>();
            }
          }
          if (report.iterations < 0) {
            break;
          }
          Real max_e = 0;
          for (int i = 0; i < count; ++i) {
            const int s =
                ws.contact_order ? ws.contact_order[desc.offset + i] : i;
            const auto &c = world_pts[s];
            const auto vel = step.visit_frame_vel(c, frame(c, step.dt, options));
            const auto p = scratch.impulses[step.index(s)].template cast<Real>();
            max_e = ::fmax(max_e, error(p, vel, Real(c.friction)));
          }
          if (!finite(max_e)) {
            atomicExch(&report.iterations, -1);
            if (world_failed) {
              world_failed[step.world] = 1;
            }
            atomicCAS(failure, 0, int(step.world) + 1);
            break;
          }
          if (max_e <= threshold || iterations >= options.max_iterations) {
            break;
          }
        }
        if (report.iterations >= 0) {
          if (scratch.keys) {
            for (int i = 0; i < count; ++i) {
              const int s =
                  ws.contact_order ? ws.contact_order[desc.offset + i] : i;
              scratch.keys[step.index(s)] = make_warm_key(world_pts[s]);
            }
          }
          atomicMax(&report.iterations, iterations);
        }
      }
      __syncthreads();
      continue;
    }

    if (!t) {
      bad_flag = 0;
    }
    __syncthreads();

    const int prev_count =
        options.warm_start ? previous.reports[step.world].contacts : 0;
    const bool warm = prev_count > 0;
    bool local_has_warm = false;
    for (int i = t; i < count; i += threads) {
      const int s = ws.contact_order ? ws.contact_order[desc.offset + i] : i;
      slot_s[i] = s;
      const DeviceContact c = world_pts[s];
      c_ta[i] = step.nodes[c.a].tree;
      c_tb[i] = step.nodes[c.b].tree;
      const ContactFrame f = frame(c, step.dt, options);
      const MobilityT<Real> a = step.visit_diag_block(c, f);
      diag_w[i] = a;
      if (!finite(a.nn) || !finite(a.nt) || !finite(a.nu) || !finite(a.tt) ||
          !finite(a.tu) || !finite(a.uu) || !finite(f.bias)) {
        bad_flag = 1;
      }
      if (warm) {
        const BasicVector<Real> wi = match_warm_impulse(
            step, previous, prev_count, report.contacts, s, c, Real(c.friction));
        if (wi.x != Real(0) || wi.y != Real(0) || wi.z != Real(0)) {
          scratch.impulses[step.index(s)] = wi.template cast<double>();
          local_has_warm = true;
        }
      }
    }
    __syncthreads();
    if (bad_flag) {
      if (!t) {
        atomicExch(&report.iterations, -1);
        if (world_failed) {
          world_failed[step.world] = 1;
        }
        atomicCAS(failure, 0, int(step.world) + 1);
      }
      __syncthreads();
      continue;
    }

    build_mf_colors(count, c_ta, c_tb, color_pts, color_off, &num_colors_s);
    __syncthreads();
    const int num_colors = num_colors_s;

    // Screen and apply matched warm-start impulses in parallel color rounds.
    bool warm_solved = false;
    if (__syncthreads_or(local_has_warm)) {
      Real before_local = 0;
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        const DeviceContact c = world_pts[s];
        const BasicVector<Real> vel =
            step.visit_frame_vel(c, frame(c, step.dt, options));
        before_local += error({}, vel, Real(c.friction));
      }
      const Real before_sum = block_sum<warps>(before_local, warp_buf);
      for (int col = 0; col < num_colors; ++col) {
        const int k0 = color_off[col];
        const int m = color_off[col + 1] - k0;
        for (int k = t; k < m; k += threads) {
          const int s = slot_s[color_pts[k0 + k]];
          const Vector imp = scratch.impulses[step.index(s)];
          if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
            const DeviceContact c = world_pts[s];
            const ContactFrame f = frame(c, step.dt, options);
            step.template visit<true>(c,
                                      f.n * imp.x + f.t * imp.y + f.u * imp.z);
          }
        }
        __syncthreads();
      }
      Real after_local = 0, after_max_local = 0;
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        const DeviceContact c = world_pts[s];
        const BasicVector<Real> vel =
            step.visit_frame_vel(c, frame(c, step.dt, options));
        const BasicVector<Real> imp =
            scratch.impulses[step.index(s)].template cast<Real>();
        const Real e = error(imp, vel, Real(c.friction));
        after_local += e;
        after_max_local = ::fmax(after_max_local, e);
      }
      const Real after_sum = block_sum<warps>(after_local, warp_buf);
      const Real after_max = block_max<warps>(after_max_local, warp_buf);
      if (after_sum < before_sum && finite(after_sum)) {
        warm_solved = after_max <= threshold && finite(after_max);
      } else {
        // Revert rejected warm-start impulses cleanly.
        for (int col = 0; col < num_colors; ++col) {
          const int k0 = color_off[col];
          const int m = color_off[col + 1] - k0;
          for (int k = t; k < m; k += threads) {
            const int s = slot_s[color_pts[k0 + k]];
            const Vector imp = scratch.impulses[step.index(s)];
            if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
              const DeviceContact c = world_pts[s];
              const ContactFrame f = frame(c, step.dt, options);
              step.template visit<true>(
                  c, f.n * -imp.x + f.t * -imp.y + f.u * -imp.z);
              scratch.impulses[step.index(s)] = {};
            }
          }
          __syncthreads();
        }
      }
    }

    bool converged = warm_solved;
    int iterations = 0;
    constexpr int fast_sweeps = mf_fast_pgs_sweeps_for<Real>();
    const int fast_limit =
        options.max_iterations < fast_sweeps ? options.max_iterations
                                             : fast_sweeps;
    for (; !converged && iterations < fast_limit;) {
      ++iterations;
      for (int col = 0; col < num_colors; ++col) {
        const int k0 = color_off[col];
        const int m = color_off[col + 1] - k0;
        for (int k = t; k < m; k += threads) {
          const int ci = color_pts[k0 + k];
          const int s = slot_s[ci];
          const DeviceContact c = world_pts[s];
          const ContactFrame f = frame(c, step.dt, options);
          const BasicVector<Real> vel = step.visit_frame_vel(c, f);
          const BasicVector<Real> old =
              scratch.impulses[step.index(s)].template cast<Real>();
          const MobilityT<Real> a = diag_w[ci];
          BasicVector<Real> next{};
          if (a.nn > Real(0) && (old.x > Real(0) || vel.x < Real(0))) {
            if (c.friction == 0) {
              next.x = ::fmax(Real(0), old.x - vel.x / a.nn);
            } else {
              next = a.update(old, vel, Real(c.friction));
            }
          }
          if (!finite(next)) {
            bad_flag = 1;
          } else {
            const BasicVector<Real> delta = next - old;
            if (delta.x != Real(0) || delta.y != Real(0) ||
                delta.z != Real(0)) {
              step.template visit<true>(
                  c, f.n * double(delta.x) + f.t * double(delta.y) +
                         f.u * double(delta.z));
              scratch.impulses[step.index(s)] = next.template cast<double>();
            }
          }
        }
        __syncthreads();
      }
      if (bad_flag) {
        break;
      }
      Real local_max_e = 0;
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        const DeviceContact c = world_pts[s];
        const BasicVector<Real> vel =
            step.visit_frame_vel(c, frame(c, step.dt, options));
        const BasicVector<Real> imp =
            scratch.impulses[step.index(s)].template cast<Real>();
        local_max_e = ::fmax(local_max_e, error(imp, vel, Real(c.friction)));
      }
      const Real max_e = block_max<warps>(local_max_e, warp_buf);
      if (!finite(max_e)) {
        if (!t) {
          bad_flag = 1;
        }
        __syncthreads();
        break;
      }
      if (max_e <= threshold) {
        converged = true;
        break;
      }
    }

    if (bad_flag) {
      if (!t) {
        atomicExch(&report.iterations, -1);
        if (world_failed) {
          world_failed[step.world] = 1;
        }
        atomicCAS(failure, 0, int(step.world) + 1);
      }
      __syncthreads();
      continue;
    }

    if (!converged && iterations < options.max_iterations &&
        ws.hard_buckets[2]) {
      // Restore free velocities on step.work while retaining scratch.impulses
      // to warm-start matrix-free PADMM in solve_islands_mf_hard.
      for (int col = 0; col < num_colors; ++col) {
        const int k0 = color_off[col];
        const int m = color_off[col + 1] - k0;
        for (int k = t; k < m; k += threads) {
          const int s = slot_s[color_pts[k0 + k]];
          const Vector imp = scratch.impulses[step.index(s)];
          if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
            const DeviceContact c = world_pts[s];
            const ContactFrame f = frame(c, step.dt, options);
            step.template visit<true>(
                c, f.n * -imp.x + f.t * -imp.y + f.u * -imp.z);
          }
        }
        __syncthreads();
      }
      if (!t) {
        ws.hard_buckets[2][atomicAdd(&ws.bucket_counts[7], 1)] = island_idx;
      }
      __syncthreads();
      continue;
    }

    if (scratch.keys) {
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        scratch.keys[step.index(s)] = make_warm_key(world_pts[s]);
      }
    }
    if (!t) {
      atomicMax(&report.iterations, iterations);
      if (warm_solved) {
        atomicMax(&report.sticking_iterations, 1);
      }
    }
    __syncthreads();
  }
}

// Compacted hard-tail kernel for stiff >32-contact islands (33..256 contacts):
// runs equilibrated matrix-free PADMM with exact 3x3 block-Jacobi PCG inner
// solves (reusing dead post-factor BodyWorkT::momentum for zero-allocation
// O(contacts) Delassus matvecs), followed by tree-colored PGS polish.
template <int threads, class Real>
__global__ void solve_islands_mf_hard(StepT<Real> step,
                                      DeviceContactBatch contacts,
                                      ContactSolverOptions options,
                                      Results scratch, IslandWorkspace ws,
                                      const int *only_any, int *world_failed,
                                      int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  const int total = ws.bucket_counts[7];
  if (!total) {
    return;
  }
  constexpr int warps = threads / 32;
  static_assert(threads == 128 && mf_smem_cap == 256,
                "solve_islands_mf_hard assumes at most 2 contacts per thread");
  static_assert(sizeof(MobilityT<Real>) == 6 * sizeof(Real));
  static_assert(sizeof(BasicVector<Real>) == 3 * sizeof(Real));

  extern __shared__ unsigned char smem_raw[];
  Real *smem = reinterpret_cast<Real *>(smem_raw);
  MobilityT<Real> *diag_w = reinterpret_cast<MobilityT<Real> *>(smem);
  BasicVector<Real> *free_v =
      reinterpret_cast<BasicVector<Real> *>(smem + 6 * mf_smem_cap);
  BasicVector<Real> *x_vec = free_v + mf_smem_cap;
  BasicVector<Real> *z_vec = x_vec + mf_smem_cap;
  BasicVector<Real> *u_vec = z_vec + mf_smem_cap;
  BasicVector<Real> *r_vec = u_vec + mf_smem_cap;
  BasicVector<Real> *d_vec = r_vec + mf_smem_cap;
  BasicVector<Real> *tmp_vec = d_vec + mf_smem_cap;
  BasicVector<Real> *nstate_vec = tmp_vec + mf_smem_cap;
  Real *scale = reinterpret_cast<Real *>(nstate_vec + mf_smem_cap);
  Real *warp_buf = scale + mf_smem_cap;
  int *slot_s = reinterpret_cast<int *>(warp_buf + 8);
  int *c_ta = slot_s + mf_smem_cap;
  int *c_tb = c_ta + mf_smem_cap;
  int *color_pts = c_tb + mf_smem_cap;
  int *color_off = color_pts + mf_smem_cap;
  int *isl_trees = color_off + (mf_smem_cap + 1);
  int *nstate_flag = isl_trees + mf_smem_cap;
  int *ibuf = nstate_flag + mf_smem_cap;
  int &num_colors_s = ibuf[0];
  int &n_isl_trees_s = ibuf[1];
  int &bad_flag = ibuf[2];

  const int t = threadIdx.x;
  const Real threshold = threshold_for<Real>(options.tolerance);
  constexpr Real prox = std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-6);
  constexpr Real abs_floor =
      std::is_same_v<Real, float> ? Real(1e-6) : Real(1e-11);

  for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
    const IslandDesc desc = ws.islands[ws.hard_buckets[2][idx]];
    step.world = desc.world;
    auto &report = scratch.reports[step.world];
    const int count = desc.count;
    if (report.iterations < 0 || !count || count > mf_smem_cap) {
      continue;
    }
    const DeviceContact *world_pts =
        contacts.contacts + step.world * contacts.capacity;
    if (!t) {
      bad_flag = 0;
    }
    __syncthreads();

    for (int i = t; i < count; i += threads) {
      const int s = ws.contact_order ? ws.contact_order[desc.offset + i] : i;
      slot_s[i] = s;
      const DeviceContact c = world_pts[s];
      c_ta[i] = step.nodes[c.a].tree;
      c_tb[i] = step.nodes[c.b].tree;
      const ContactFrame f = frame(c, step.dt, options);
      const MobilityT<Real> a = step.visit_diag_block(c, f);
      diag_w[i] = a;
      free_v[i] = step.visit_frame_vel(c, f);
      const Real dmax = ::fmax(a.nn, ::fmax(a.tt, a.uu));
      const Real si = dmax > Real(0) ? Real(1) / ::sqrt(dmax) : Real(1);
      scale[i] = si;
      const BasicVector<Real> p0 =
          scratch.impulses[step.index(s)].template cast<Real>();
      const BasicVector<Real> x0 = p0 * (Real(1) / si);
      x_vec[i] = x0;
      z_vec[i] = x0;
      u_vec[i] = {};
    }
    __syncthreads();

    build_mf_colors(count, c_ta, c_tb, color_pts, color_off, &num_colors_s);
    build_mf_unique_trees(count, c_ta, c_tb, isl_trees, &n_isl_trees_s);
    __syncthreads();
    const int num_colors = num_colors_s;
    const int n_isl_trees = n_isl_trees_s;

    const auto zero_island_delta = [&]() {
      if (n_isl_trees == 1 && ws.tree_body_offset && ws.tree_bodies) {
        const int tr = isl_trees[0];
        const int b0 = ws.tree_body_offset[tr];
        const int b1 = ws.tree_body_offset[tr + 1];
        for (int k = b0 + t; k < b1; k += threads) {
          step.body(ws.tree_bodies[k]).momentum = {};
        }
      } else if (n_isl_trees > 0 && ws.tree_body_offset && ws.tree_bodies) {
        for (int k = t; k < n_isl_trees; k += threads) {
          const int tr = isl_trees[k];
          const int b0 = ws.tree_body_offset[tr];
          const int b1 = ws.tree_body_offset[tr + 1];
          for (int bi = b0; bi < b1; ++bi) {
            step.body(ws.tree_bodies[bi]).momentum = {};
          }
        }
      } else {
        for (int b = t; b < step.bodies; b += threads) {
          step.body(b).momentum = {};
        }
      }
      __syncthreads();
    };

    const auto apply_scaled_delta = [&](const BasicVector<Real> *vec) {
      zero_island_delta();
      for (int col = 0; col < num_colors; ++col) {
        const int k0 = color_off[col];
        const int m = color_off[col + 1] - k0;
        for (int k = t; k < m; k += threads) {
          const int ci = color_pts[k0 + k];
          const BasicVector<Real> q = vec[ci] * scale[ci];
          if (q.x != Real(0) || q.y != Real(0) || q.z != Real(0)) {
            const DeviceContact c = world_pts[slot_s[ci]];
            const ContactFrame f = frame(c, step.dt, options);
            step.visit_apply_delta(
                c, f.n * double(q.x) + f.t * double(q.y) + f.u * double(q.z));
          }
        }
        __syncthreads();
      }
    };

    // Measure incoming PGS iterate residual and check dual warm-start.
    apply_scaled_delta(z_vec);
    Real best_e_local = 0, zmax_local = 0;
    for (int i = t; i < count; i += threads) {
      const DeviceContact c = world_pts[slot_s[i]];
      const ContactFrame f = frame(c, step.dt, options);
      const BasicVector<Real> v_phys = free_v[i] + step.visit_read_delta(c, f);
      const BasicVector<Real> p_phys = z_vec[i] * scale[i];
      best_e_local =
          ::fmax(best_e_local, error(p_phys, v_phys, Real(c.friction)));
      zmax_local = ::fmax(
          zmax_local,
          ::fmax(::fabs(z_vec[i].x),
                 ::fmax(::fabs(z_vec[i].y), ::fabs(z_vec[i].z))));
    }
    Real best_e = block_max<warps>(best_e_local, warp_buf);
    const Real zmax_init = block_max<warps>(zmax_local, warp_buf);

    int iterations = mf_fast_pgs_sweeps_for<Real>();
    int coupled = 0;
    int stick_iters = 0;
    bool admm_solved = best_e <= threshold && finite(best_e);

    // Phase 0: Fast matrix-free active-set sticking PCG predictor.
    // On heavy-on-light static stacks and settled manifolds where all loaded
    // contacts stick, solves (S W_AA S + shift I) x = -S v_free directly in
    // ~15-60 PCG iterations; aborts quickly on sliding/separating cascades.
    if (!admm_solved) {
      bool act_reg[2]{};
      BasicVector<Real> p_save[2]{};
      for (int sidx = 0; sidx < 2; ++sidx) {
        const int i = t + sidx * threads;
        if (i < count) {
          p_save[sidx] = z_vec[i];
          act_reg[sidx] = (z_vec[i].x > Real(0)) || (free_v[i].x < Real(0));
          x_vec[i] = act_reg[sidx] ? z_vec[i] : BasicVector<Real>{};
        }
      }
      __syncthreads();
      constexpr Real stick_shift =
          std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-9);
      const Real stick_tol =
          ::fmax(abs_floor, Real(0.05) * threshold);
      for (int round = 0; round < 3 && !admm_solved; ++round) {
        apply_scaled_delta(x_vec);
        Real rz_local = 0, rinf_local = 0, cur_e_local = 0;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const DeviceContact c = world_pts[slot_s[i]];
            const ContactFrame f = frame(c, step.dt, options);
            const BasicVector<Real> w_x = step.visit_read_delta(c, f);
            const BasicVector<Real> v_phys = free_v[i] + w_x;
            const Real si = scale[i];
            const BasicVector<Real> p_phys = x_vec[i] * si;
            cur_e_local =
                ::fmax(cur_e_local, error(p_phys, v_phys, Real(c.friction)));
            if (act_reg[sidx]) {
              const BasicVector<Real> ri = v_phys * (-si);
              r_vec[i] = ri;
              const BasicVector<Real> zi =
                  inv_sym3_apply(diag_w[i], si, stick_shift, ri);
              d_vec[i] = zi;
              rz_local += dot(ri, zi);
              const Real inv_s = ::fmax(Real(1), Real(1) / si);
              rinf_local = ::fmax(
                  rinf_local,
                  inv_s * ::fmax(::fabs(ri.x),
                                 ::fmax(::fabs(ri.y), ::fabs(ri.z))));
            } else {
              r_vec[i] = {};
              d_vec[i] = {};
            }
          }
        }
        __syncthreads();
        const Real cur_e = block_max<warps>(cur_e_local, warp_buf);
        if (finite(cur_e) && cur_e <= threshold) {
          for (int i = t; i < count; i += threads) {
            scratch.impulses[step.index(slot_s[i])] =
                (x_vec[i] * scale[i]).template cast<double>();
          }
          __syncthreads();
          best_e = cur_e;
          admm_solved = true;
          coupled = 1;
          break;
        }
        if (round == 2) {
          break;
        }
        Real rz = block_sum<warps>(rz_local, warp_buf);
        Real rinf = block_max<warps>(rinf_local, warp_buf);
        if (!(rinf > stick_tol) || !(rz > Real(0)) || !finite(rz)) {
          break;
        }
        const Real round_tol =
            round == 0 ? ::fmax(stick_tol, Real(1e-3) * rinf) : stick_tol;
        for (int cg = 0; cg < 64 && rinf > round_tol && rz > Real(0) &&
                         finite(rz);
             ++cg) {
          ++stick_iters;
          apply_scaled_delta(d_vec);
          BasicVector<Real> ad_reg[2]{};
          Real denom_local = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            const int i = t + sidx * threads;
            if (i < count && act_reg[sidx]) {
              const DeviceContact c = world_pts[slot_s[i]];
              const ContactFrame f = frame(c, step.dt, options);
              const BasicVector<Real> adi =
                  step.visit_read_delta(c, f) * scale[i] +
                  d_vec[i] * stick_shift;
              ad_reg[sidx] = adi;
              denom_local += dot(d_vec[i], adi);
            }
          }
          const Real denom = block_sum<warps>(denom_local, warp_buf);
          if (!(denom > Real(0)) || !finite(denom)) {
            break;
          }
          const Real alpha = rz / denom;
          BasicVector<Real> z_reg[2]{};
          Real rz_next_local = 0, rinf_next_local = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            const int i = t + sidx * threads;
            if (i < count && act_reg[sidx]) {
              x_vec[i] = x_vec[i] + d_vec[i] * alpha;
              const BasicVector<Real> ri = r_vec[i] - ad_reg[sidx] * alpha;
              r_vec[i] = ri;
              const BasicVector<Real> zi =
                  inv_sym3_apply(diag_w[i], scale[i], stick_shift, ri);
              z_reg[sidx] = zi;
              rz_next_local += dot(ri, zi);
              const Real inv_s = ::fmax(Real(1), Real(1) / scale[i]);
              rinf_next_local = ::fmax(
                  rinf_next_local,
                  inv_s * ::fmax(::fabs(ri.x),
                                 ::fmax(::fabs(ri.y), ::fabs(ri.z))));
            }
          }
          rinf = block_max<warps>(rinf_next_local, warp_buf);
          const Real rz_next = block_sum<warps>(rz_next_local, warp_buf);
          if (rinf <= round_tol || !(rz_next > Real(0)) || !finite(rz_next)) {
            break;
          }
          const Real beta = rz_next / rz;
          for (int sidx = 0; sidx < 2; ++sidx) {
            const int i = t + sidx * threads;
            if (i < count && act_reg[sidx]) {
              d_vec[i] = z_reg[sidx] + d_vec[i] * beta;
            }
          }
          __syncthreads();
          rz = rz_next;
        }
        // Admissibility check: abort sticking predictor if tensile or outside
        // Coulomb cone so sliding cascades proceed straight to PADMM.
        Real max_pn_local = 0;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count && act_reg[sidx]) {
            max_pn_local = ::fmax(max_pn_local, ::fabs(x_vec[i].x * scale[i]));
          }
        }
        const Real margin =
            Real(1e-3) * ::fmax(Real(1), block_max<warps>(max_pn_local, warp_buf));
        bool adm_bad = false;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count && act_reg[sidx]) {
            const BasicVector<Real> p_phys = x_vec[i] * scale[i];
            const Real mu_i = Real(world_pts[slot_s[i]].friction);
            const Real pt = ::hypot(p_phys.y, p_phys.z);
            if (!finite(p_phys) || p_phys.x < -margin ||
                pt > mu_i * ::fmax(Real(0), p_phys.x) + margin) {
              adm_bad = true;
            }
          }
        }
        if (__syncthreads_or(adm_bad)) {
          break;
        }
      }
      if (!admm_solved) {
        // Restore incoming PGS iterate before starting PADMM.
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            x_vec[i] = p_save[sidx];
            z_vec[i] = p_save[sidx];
            u_vec[i] = {};
          }
        }
        __syncthreads();
      }
    }

    // Optional dual warm-start from incoming PGS iterate if close to cone KKT.
    Real rho = Real(options.penalty > 0 ? options.penalty : 1.0);
    if (!admm_solved && zmax_init > Real(0)) {
      apply_scaled_delta(z_vec);
      Real u_err_local = 0;
      bool u_bad = false;
      BasicVector<Real> u_cand[2]{};
      for (int sidx = 0; sidx < 2; ++sidx) {
        const int i = t + sidx * threads;
        if (i < count) {
          const DeviceContact c = world_pts[slot_s[i]];
          const ContactFrame f = frame(c, step.dt, options);
          const Real si = scale[i];
          const Real mu_i = Real(c.friction);
          const BasicVector<Real> v_phys =
              free_v[i] + step.visit_read_delta(c, f);
          BasicVector<Real> g = v_phys * si;
          g.x += mu_i * ::hypot(g.y, g.z);
          const BasicVector<Real> uc = g * (Real(-1) / rho);
          u_cand[sidx] = uc;
          if (!finite(uc)) {
            u_bad = true;
          } else {
            const BasicVector<Real> diff = cone(z_vec[i] + uc, mu_i) - z_vec[i];
            u_err_local = ::fmax(
                u_err_local,
                ::fmax(::fabs(diff.x), ::fmax(::fabs(diff.y), ::fabs(diff.z))));
          }
        }
      }
      const Real u_err = block_max<warps>(u_err_local, warp_buf);
      if (!__syncthreads_or(u_bad) && finite(u_err) &&
          u_err <= Real(0.05) * zmax_init) {
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            u_vec[i] = u_cand[sidx];
          }
        }
        __syncthreads();
      }
    }

    const int remaining_total = options.max_iterations - iterations;
    const int admm_budget = remaining_total > 0 ? remaining_total : 0;
    const int inner_limit =
        options.matrix_free_inner_max_iterations > 32
            ? options.matrix_free_inner_max_iterations
            : 32;
    const Real tight_target = ::fmax(
        abs_floor, ::fmin(Real(options.matrix_free_inner_tolerance),
                          Real(0.05) * threshold));
    constexpr Real rho_min =
        std::is_same_v<Real, float> ? Real(1e-4) : Real(1e-5);
    constexpr Real alpha_or = Real(1);
    Real last_outer_scale = Real(1);
    bool force_tight_inner = false;

    // Matrix-free damped semismooth Newton polish with exact 3x3 block-Jacobi
    // right-preconditioned BiCGSTAB. Uses r_vec (current iterate) and d_vec
    // (matvec scratch) with zero extra shared memory or O(n^2) storage.
    const auto try_mf_newton = [&](Real &best_e_ref, bool &solved_ref) {
      for (int i = t; i < count; i += threads) {
        r_vec[i] = z_vec[i];
      }
      __syncthreads();

      bool act_n[2]{}, slip_n[2]{};
      Real vn_n[2]{}, u1_n[2]{}, u2_n[2]{}, mag_n[2]{};
      BasicVector<Real> f_cur[2]{};

      const auto eval_f = [&](const BasicVector<Real> *p_arr,
                              BasicVector<Real> f_out[2], Real &fn2_out,
                              Real &phys_e_out, bool save_state) {
        apply_scaled_delta(p_arr);
        Real fn2_loc = 0, pe_loc = 0;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const DeviceContact c = world_pts[slot_s[i]];
            const ContactFrame f = frame(c, step.dt, options);
            const Real si = scale[i];
            const Real mu_i = Real(c.friction);
            const BasicVector<Real> pv = p_arr[i];
            const BasicVector<Real> v_phys =
                free_v[i] + step.visit_read_delta(c, f);
            const BasicVector<Real> gv = v_phys * si;
            pe_loc = ::fmax(pe_loc, error(pv * si, v_phys, mu_i));
            const Real vn = pv.x - gv.x;
            const Real bt = pv.y - gv.y;
            const Real bu = pv.z - gv.z;
            const Real mag = ::hypot(bt, bu);
            const bool act = vn > Real(0);
            const bool slip =
                mu_i == Real(0) || (mag > mu_i * vn && mag > Real(0));
            const Real u1 = mag > Real(0) ? bt / mag : Real(0);
            const Real u2 = mag > Real(0) ? bu / mag : Real(0);
            BasicVector<Real> fv;
            if (!act) {
              fv = pv;
            } else {
              fv.x = gv.x;
              if (mu_i == Real(0)) {
                fv.y = pv.y;
                fv.z = pv.z;
              } else if (!slip) {
                fv.y = gv.y;
                fv.z = gv.z;
              } else {
                fv.y = pv.y - mu_i * vn * u1;
                fv.z = pv.z - mu_i * vn * u2;
              }
            }
            f_out[sidx] = fv;
            fn2_loc += dot(fv, fv);
            if (save_state) {
              act_n[sidx] = act;
              slip_n[sidx] = slip;
              vn_n[sidx] = vn;
              u1_n[sidx] = u1;
              u2_n[sidx] = u2;
              mag_n[sidx] = mag;
              nstate_flag[i] =
                  !act ? 0 : (mu_i == Real(0) ? 1 : (!slip ? 2 : 3));
              nstate_vec[i] = {u1, u2, mag > Real(0) ? vn / mag : Real(0)};
            }
          } else {
            f_out[sidx] = {};
          }
        }
        fn2_out = block_sum<warps>(fn2_loc, warp_buf);
        phys_e_out = block_max<warps>(pe_loc, warp_buf);
      };

      // Local 3x3 inverse apply (J_ii + nshift I)^(-1) * rhs for contact ci.
      const auto solve_local_jblock = [&](int ci, BasicVector<Real> rv,
                                          Real nshift) -> BasicVector<Real> {
        const int fl = nstate_flag[ci];
        if (fl == 0) {
          return rv * (Real(1) / (Real(1) + nshift));
        }
        const Real si = scale[ci];
        if (fl == 1) {
          const Real s2 = si * si;
          const MobilityT<Real> &w = diag_w[ci];
          const Real m00 = s2 * w.nn + nshift;
          const Real m01 = s2 * w.nt;
          const Real m02 = s2 * w.nu;
          const Real inv1 = Real(1) / (Real(1) + nshift);
          const Real qy = rv.y * inv1;
          const Real qz = rv.z * inv1;
          const Real qx =
              ::fabs(m00) > Real(1e-30) ? (rv.x - m01 * qy - m02 * qz) / m00
                                        : rv.x;
          return {qx, qy, qz};
        }
        if (fl == 2) {
          return inv_sym3_apply(diag_w[ci], si, nshift, rv);
        }
        const Real s2 = si * si;
        const MobilityT<Real> &w = diag_w[ci];
        const Real h00 = s2 * w.nn, h01 = s2 * w.nt, h02 = s2 * w.nu;
        const Real h11 = s2 * w.tt, h12 = s2 * w.tu, h22 = s2 * w.uu;
        const Real mu_i = Real(world_pts[slot_s[ci]].friction);
        const BasicVector<Real> sv = nstate_vec[ci];
        const Real u1 = sv.x, u2 = sv.y, c_ang = sv.z;
        const Real dvn0 = Real(1) - h00, dvn1 = -h01, dvn2 = -h02;
        const Real dv10 = -h01, dv11 = Real(1) - h11, dv12 = -h12;
        const Real dv20 = -h02, dv21 = -h12, dv22 = Real(1) - h22;
        const Real dot0 = u1 * dv10 + u2 * dv20;
        const Real dot1 = u1 * dv11 + u2 * dv21;
        const Real dot2 = u1 * dv12 + u2 * dv22;
        const Real m10 = -mu_i * (dvn0 * u1 + c_ang * (dv10 - u1 * dot0));
        const Real m11 = (Real(1) + nshift) -
                         mu_i * (dvn1 * u1 + c_ang * (dv11 - u1 * dot1));
        const Real m12 = -mu_i * (dvn2 * u1 + c_ang * (dv12 - u1 * dot2));
        const Real m20 = -mu_i * (dvn0 * u2 + c_ang * (dv20 - u2 * dot0));
        const Real m21 = -mu_i * (dvn1 * u2 + c_ang * (dv21 - u2 * dot1));
        const Real m22 = (Real(1) + nshift) -
                         mu_i * (dvn2 * u2 + c_ang * (dv22 - u2 * dot2));
        return inv_gen3_apply(h00 + nshift, h01, h02, m10, m11, m12, m20, m21,
                              m22, rv);
      };

      // Symmetric tree-colored Block-SSOR right preconditioner for (J + nshift I):
      // propagates coupled impulses across all layers in forward + backward sweeps.
      const auto apply_precond_to_dvec = [&](const BasicVector<Real> in_v[2],
                                             Real nshift) {
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            tmp_vec[i] = in_v[sidx];
            d_vec[i] = {};
          }
        }
        __syncthreads();
        zero_island_delta();
        const auto sub_c_h = [&](int ci, BasicVector<Real> rv,
                                 BasicVector<Real> h_off) -> BasicVector<Real> {
          const int fl = nstate_flag[ci];
          if (fl == 0) {
            return rv;
          }
          if (fl == 1) {
            return {rv.x - h_off.x, rv.y, rv.z};
          }
          if (fl == 2) {
            return rv - h_off;
          }
          const Real mu_i = Real(world_pts[slot_s[ci]].friction);
          const BasicVector<Real> sv = nstate_vec[ci];
          const Real u1 = sv.x, u2 = sv.y, c_ang = sv.z;
          const Real a10 = mu_i * u1, a20 = mu_i * u2;
          const Real a11 = mu_i * c_ang * (Real(1) - u1 * u1);
          const Real a12 = -mu_i * c_ang * u1 * u2;
          const Real a22 = mu_i * c_ang * (Real(1) - u2 * u2);
          return {rv.x - h_off.x,
                  rv.y - (a10 * h_off.x + a11 * h_off.y + a12 * h_off.z),
                  rv.z - (a20 * h_off.x + a12 * h_off.y + a22 * h_off.z)};
        };

        // Forward color sweep: 0 .. num_colors - 1.
        for (int col = 0; col < num_colors; ++col) {
          const int k0 = color_off[col];
          const int m = color_off[col + 1] - k0;
          for (int k = t; k < m; k += threads) {
            const int ci = color_pts[k0 + k];
            const int fl = nstate_flag[ci];
            const DeviceContact c = world_pts[slot_s[ci]];
            const ContactFrame f = frame(c, step.dt, options);
            const Real si = scale[ci];
            BasicVector<Real> rhs_loc = tmp_vec[ci];
            if (fl != 0 && col > 0) {
              const BasicVector<Real> h_off =
                  step.visit_read_delta(c, f) * si;
              rhs_loc = sub_c_h(ci, rhs_loc, h_off);
            }
            const BasicVector<Real> zi = solve_local_jblock(ci, rhs_loc, nshift);
            d_vec[ci] = zi;
            const BasicVector<Real> q = zi * si;
            if (q.x != Real(0) || q.y != Real(0) || q.z != Real(0)) {
              step.visit_apply_delta(
                  c, f.n * double(q.x) + f.t * double(q.y) + f.u * double(q.z));
            }
          }
          __syncthreads();
        }

        // Backward color sweep: num_colors - 2 .. 0.
        for (int col = num_colors - 2; col >= 0; --col) {
          const int k0 = color_off[col];
          const int m = color_off[col + 1] - k0;
          for (int k = t; k < m; k += threads) {
            const int ci = color_pts[k0 + k];
            const int fl = nstate_flag[ci];
            if (fl == 0) {
              continue;
            }
            const DeviceContact c = world_pts[slot_s[ci]];
            const ContactFrame f = frame(c, step.dt, options);
            const Real si = scale[ci];
            const Real s2 = si * si;
            const MobilityT<Real> &w = diag_w[ci];
            const BasicVector<Real> z_old = d_vec[ci];
            const BasicVector<Real> h_diag{
                s2 * (w.nn * z_old.x + w.nt * z_old.y + w.nu * z_old.z),
                s2 * (w.nt * z_old.x + w.tt * z_old.y + w.tu * z_old.z),
                s2 * (w.nu * z_old.x + w.tu * z_old.y + w.uu * z_old.z)};
            const BasicVector<Real> h_off =
                step.visit_read_delta(c, f) * si - h_diag;
            const BasicVector<Real> rhs_loc =
                sub_c_h(ci, tmp_vec[ci], h_off);
            const BasicVector<Real> z_new =
                solve_local_jblock(ci, rhs_loc, nshift);
            d_vec[ci] = z_new;
            const BasicVector<Real> dq = (z_new - z_old) * si;
            if (dq.x != Real(0) || dq.y != Real(0) || dq.z != Real(0)) {
              step.visit_apply_delta(c, f.n * double(dq.x) +
                                            f.t * double(dq.y) +
                                            f.u * double(dq.z));
            }
          }
          __syncthreads();
        }
      };

      // Exact J * q = D * q + C * (S W S q) using d_vec as input q.
      // When apply_delta is false, step.body(...).momentum already holds
      // W * (S * d_vec) from the immediately preceding Block-SSOR sweep.
      const auto apply_jac_from_dvec = [&](BasicVector<Real> out_v[2],
                                           Real nshift,
                                           bool apply_delta = true) {
        if (apply_delta) {
          apply_scaled_delta(d_vec);
        }
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const BasicVector<Real> q = d_vec[i];
            if (!act_n[sidx]) {
              out_v[sidx] = q * (Real(1) + nshift);
            } else {
              const DeviceContact c = world_pts[slot_s[i]];
              const ContactFrame f = frame(c, step.dt, options);
              const BasicVector<Real> h =
                  step.visit_read_delta(c, f) * scale[i];
              const Real mu_i = Real(c.friction);
              BasicVector<Real> y;
              y.x = h.x + nshift * q.x;
              if (mu_i == Real(0)) {
                y.y = q.y * (Real(1) + nshift);
                y.z = q.z * (Real(1) + nshift);
              } else if (!slip_n[sidx]) {
                y.y = h.y + nshift * q.y;
                y.z = h.z + nshift * q.z;
              } else {
                const Real u1 = u1_n[sidx], u2 = u2_n[sidx];
                const Real c_ang = vn_n[sidx] / mag_n[sidx];
                const Real dvn = q.x - h.x;
                const Real dv1 = q.y - h.y;
                const Real dv2 = q.z - h.z;
                const Real dotv = u1 * dv1 + u2 * dv2;
                y.y = q.y * (Real(1) + nshift) -
                      mu_i * (dvn * u1 + c_ang * (dv1 - u1 * dotv));
                y.z = q.z * (Real(1) + nshift) -
                      mu_i * (dvn * u2 + c_ang * (dv2 - u2 * dotv));
              }
              out_v[sidx] = y;
            }
          } else {
            out_v[sidx] = {};
          }
        }
      };

      // Exact J^T * w = D^T * w + S W S (C^T * w), using d_vec as scratch.
      const auto apply_jac_t = [&](const BasicVector<Real> in_w[2],
                                   BasicVector<Real> out_v[2]) {
        BasicVector<Real> dtw[2]{};
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const BasicVector<Real> w = in_w[sidx];
            if (!act_n[sidx]) {
              dtw[sidx] = w;
              d_vec[i] = {};
            } else {
              const Real mu_i = Real(world_pts[slot_s[i]].friction);
              if (mu_i == Real(0)) {
                dtw[sidx] = {Real(0), w.y, w.z};
                d_vec[i] = {w.x, Real(0), Real(0)};
              } else if (!slip_n[sidx]) {
                dtw[sidx] = {};
                d_vec[i] = w;
              } else {
                const Real u1 = u1_n[sidx], u2 = u2_n[sidx];
                const Real c_ang = vn_n[sidx] / mag_n[sidx];
                const Real a10 = mu_i * u1;
                const Real a20 = mu_i * u2;
                const Real a11 = mu_i * c_ang * (Real(1) - u1 * u1);
                const Real a12 = -mu_i * c_ang * u1 * u2;
                const Real a22 = mu_i * c_ang * (Real(1) - u2 * u2);
                d_vec[i] = {w.x + a10 * w.y + a20 * w.z,
                            a11 * w.y + a12 * w.z,
                            a12 * w.y + a22 * w.z};
                dtw[sidx] = {-a10 * w.y - a20 * w.z,
                             (Real(1) - a11) * w.y - a12 * w.z,
                             -a12 * w.y + (Real(1) - a22) * w.z};
              }
            }
          }
        }
        __syncthreads();
        apply_scaled_delta(d_vec);
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const DeviceContact c = world_pts[slot_s[i]];
            const ContactFrame f = frame(c, step.dt, options);
            out_v[sidx] = dtw[sidx] + step.visit_read_delta(c, f) * scale[i];
          } else {
            out_v[sidx] = {};
          }
        }
      };

      // Symmetric 3x3 block preconditioner (M_i^T M_i + lambda I)^(-1) for LM.
      const auto apply_lm_precond = [&](const BasicVector<Real> in_v[2],
                                        BasicVector<Real> out_v[2],
                                        Real lambda) {
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const BasicVector<Real> rv = in_v[sidx];
            if (!act_n[sidx]) {
              out_v[sidx] = rv * (Real(1) / (Real(1) + lambda));
            } else {
              const Real s2 = scale[i] * scale[i];
              const MobilityT<Real> &w = diag_w[i];
              const Real h00 = s2 * w.nn, h01 = s2 * w.nt, h02 = s2 * w.nu;
              const Real h11 = s2 * w.tt, h12 = s2 * w.tu, h22 = s2 * w.uu;
              const Real mu_i = Real(world_pts[slot_s[i]].friction);
              Real m00 = h00, m01 = h01, m02 = h02;
              Real m10, m11, m12, m20, m21, m22;
              if (mu_i == Real(0)) {
                m10 = 0; m11 = 1; m12 = 0;
                m20 = 0; m21 = 0; m22 = 1;
              } else if (!slip_n[sidx]) {
                m10 = h01; m11 = h11; m12 = h12;
                m20 = h02; m21 = h12; m22 = h22;
              } else {
                const Real u1 = u1_n[sidx], u2 = u2_n[sidx];
                const Real c_ang = vn_n[sidx] / mag_n[sidx];
                const Real a10 = mu_i * u1, a20 = mu_i * u2;
                const Real a11 = mu_i * c_ang * (Real(1) - u1 * u1);
                const Real a12 = -mu_i * c_ang * u1 * u2;
                const Real a22 = mu_i * c_ang * (Real(1) - u2 * u2);
                m10 = -a10 + a10 * h00 + a11 * h01 + a12 * h02;
                m11 = (Real(1) - a11) + a10 * h01 + a11 * h11 + a12 * h12;
                m12 = -a12 + a10 * h02 + a11 * h12 + a12 * h22;
                m20 = -a20 + a20 * h00 + a12 * h01 + a22 * h02;
                m21 = -a12 + a20 * h01 + a12 * h11 + a22 * h12;
                m22 = (Real(1) - a22) + a20 * h02 + a12 * h12 + a22 * h22;
              }
              MobilityT<Real> g{
                  m00 * m00 + m10 * m10 + m20 * m20,
                  m00 * m01 + m10 * m11 + m20 * m21,
                  m00 * m02 + m10 * m12 + m20 * m22,
                  m01 * m01 + m11 * m11 + m21 * m21,
                  m01 * m02 + m11 * m12 + m21 * m22,
                  m02 * m02 + m12 * m12 + m22 * m22};
              out_v[sidx] = inv_sym3_apply(g, Real(1), lambda, rv);
            }
          } else {
            out_v[sidx] = {};
          }
        }
      };

      Real cur_fn2 = 0, cur_pe = 0;
      eval_f(r_vec, f_cur, cur_fn2, cur_pe, true);
      if (!finite(cur_fn2) || !finite(cur_pe)) {
        return;
      }
      const Real init_pe = cur_pe;
      constexpr Real min_nshift =
          std::is_same_v<Real, float> ? Real(1e-5) : Real(1e-11);
      Real nshift = ::fmax(
          min_nshift,
          ::fmin(Real(1e-3),
                 Real(0.01) * ::fmax(cur_pe, std::is_same_v<Real, float>
                                                 ? Real(1e-3)
                                                 : Real(1e-5))));
      Real lm_lambda = std::is_same_v<Real, float> ? Real(1e-4) : Real(1e-5);
      bool use_lm = false;
      int fails = 0;

      for (int ns = 0; ns < 32; ++ns) {
        if (cur_pe <= threshold) {
          for (int i = t; i < count; i += threads) {
            scratch.impulses[step.index(slot_s[i])] =
                (r_vec[i] * scale[i]).template cast<double>();
          }
          __syncthreads();
          best_e_ref = cur_pe;
          solved_ref = true;
          return;
        }

        BasicVector<Real> delta_bi[2]{};
        Real slope = Real(0);

        if (!use_lm) {
          // Fast path: Right-preconditioned BiCGSTAB for (J + nshift I) delta = -f_cur.
          BasicVector<Real> r_bi[2]{}, r0_bi[2]{}, p_bi[2]{}, v_bi[2]{},
              t_bi[2]{};
          Real r0_n2_loc = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            const int i = t + sidx * threads;
            if (i < count) {
              r_bi[sidx] = f_cur[sidx] * Real(-1);
              r0_bi[sidx] = r_bi[sidx];
              r0_n2_loc += dot(r_bi[sidx], r_bi[sidx]);
            }
          }
          const Real r0_norm = ::sqrt(block_sum<warps>(r0_n2_loc, warp_buf));
          if (!(r0_norm > Real(0)) || !finite(r0_norm)) {
            break;
          }
          const Real lin_tol = ::fmax(
              abs_floor, ::fmin(Real(1e-3) * r0_norm, Real(0.05) * threshold));
          Real rho_bi = Real(1), alpha_bi = Real(1), omega_bi = Real(1);
          for (int bi = 0; bi < 256; ++bi) {
            Real rho_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                rho_loc += dot(r0_bi[sidx], r_bi[sidx]);
              }
            }
            const Real rho_new = block_sum<warps>(rho_loc, warp_buf);
            if (!(::fabs(rho_new) > Real(1e-30)) || !finite(rho_new)) {
              break;
            }
            const Real beta =
                (bi == 0) ? Real(0)
                          : (rho_new / rho_bi) * (alpha_bi / omega_bi);
            if (!finite(beta)) {
              break;
            }
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                p_bi[sidx] =
                    r_bi[sidx] + (p_bi[sidx] - v_bi[sidx] * omega_bi) * beta;
              }
            }
            apply_precond_to_dvec(p_bi, nshift);
            apply_jac_from_dvec(v_bi, nshift, false);
            Real den_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                den_loc += dot(r0_bi[sidx], v_bi[sidx]);
              }
            }
            const Real denom = block_sum<warps>(den_loc, warp_buf);
            if (!(::fabs(denom) > Real(1e-30)) || !finite(denom)) {
              break;
            }
            alpha_bi = rho_new / denom;
            if (!finite(alpha_bi)) {
              break;
            }
            Real sn2_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              const int i = t + sidx * threads;
              if (i < count) {
                delta_bi[sidx] = delta_bi[sidx] + d_vec[i] * alpha_bi;
                r_bi[sidx] = r_bi[sidx] - v_bi[sidx] * alpha_bi;
                sn2_loc += dot(r_bi[sidx], r_bi[sidx]);
              }
            }
            const Real s_norm = ::sqrt(block_sum<warps>(sn2_loc, warp_buf));
            if (!finite(s_norm) || s_norm <= lin_tol) {
              break;
            }
            apply_precond_to_dvec(r_bi, nshift);
            apply_jac_from_dvec(t_bi, nshift, false);
            Real ts_loc = 0, tt_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                ts_loc += dot(t_bi[sidx], r_bi[sidx]);
                tt_loc += dot(t_bi[sidx], t_bi[sidx]);
              }
            }
            const Real ts = block_sum<warps>(ts_loc, warp_buf);
            const Real tt = block_sum<warps>(tt_loc, warp_buf);
            if (!(tt > Real(1e-30)) || !finite(tt) || !finite(ts)) {
              break;
            }
            omega_bi = ts / tt;
            if (!finite(omega_bi)) {
              break;
            }
            Real rn2_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              const int i = t + sidx * threads;
              if (i < count) {
                delta_bi[sidx] = delta_bi[sidx] + d_vec[i] * omega_bi;
                r_bi[sidx] = r_bi[sidx] - t_bi[sidx] * omega_bi;
                rn2_loc += dot(r_bi[sidx], r_bi[sidx]);
              }
            }
            const Real r_norm = ::sqrt(block_sum<warps>(rn2_loc, warp_buf));
            rho_bi = rho_new;
            if (!finite(r_norm) || r_norm <= lin_tol ||
                !(::fabs(omega_bi) > Real(1e-30))) {
              break;
            }
          }
        } else {
          // Guaranteed-descent matrix-free Levenberg-Marquardt:
          // solve SPD (J^T J + lm_lambda I) delta = -J^T f_cur via PCG.
          BasicVector<Real> r_lm[2]{}, z_lm[2]{}, p_lm[2]{}, jp_lm[2]{},
              jtjp_lm[2]{}, g_lm[2]{};
          apply_jac_t(f_cur, g_lm);
          Real g_n2_loc = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            if (t + sidx * threads < count) {
              r_lm[sidx] = g_lm[sidx] * Real(-1);
              g_n2_loc += dot(g_lm[sidx], g_lm[sidx]);
            }
          }
          const Real g_norm = ::sqrt(block_sum<warps>(g_n2_loc, warp_buf));
          if (!(g_norm > Real(0)) || !finite(g_norm)) {
            break;
          }
          apply_lm_precond(r_lm, z_lm, lm_lambda);
          Real rz_loc = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            if (t + sidx * threads < count) {
              p_lm[sidx] = z_lm[sidx];
              rz_loc += dot(r_lm[sidx], z_lm[sidx]);
            }
          }
          Real rz = block_sum<warps>(rz_loc, warp_buf);
          const Real lm_tol = ::fmax(abs_floor, Real(1e-3) * g_norm);
          for (int cg = 0; cg < 128 && rz > Real(0) && finite(rz); ++cg) {
            for (int sidx = 0; sidx < 2; ++sidx) {
              const int i = t + sidx * threads;
              if (i < count) {
                d_vec[i] = p_lm[sidx];
              }
            }
            __syncthreads();
            apply_jac_from_dvec(jp_lm, Real(0), true);
            apply_jac_t(jp_lm, jtjp_lm);
            Real den_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                jtjp_lm[sidx] = jtjp_lm[sidx] + p_lm[sidx] * lm_lambda;
                den_loc += dot(p_lm[sidx], jtjp_lm[sidx]);
              }
            }
            const Real denom = block_sum<warps>(den_loc, warp_buf);
            if (!(denom > Real(0)) || !finite(denom)) {
              break;
            }
            const Real alpha_cg = rz / denom;
            Real rn2_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                delta_bi[sidx] = delta_bi[sidx] + p_lm[sidx] * alpha_cg;
                r_lm[sidx] = r_lm[sidx] - jtjp_lm[sidx] * alpha_cg;
                rn2_loc += dot(r_lm[sidx], r_lm[sidx]);
              }
            }
            const Real rn = ::sqrt(block_sum<warps>(rn2_loc, warp_buf));
            if (!finite(rn) || rn <= lm_tol) {
              break;
            }
            apply_lm_precond(r_lm, z_lm, lm_lambda);
            Real rz_next_loc = 0;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                rz_next_loc += dot(r_lm[sidx], z_lm[sidx]);
              }
            }
            const Real rz_next = block_sum<warps>(rz_next_loc, warp_buf);
            if (!(rz_next > Real(0)) || !finite(rz_next)) {
              break;
            }
            const Real beta_cg = rz_next / rz;
            for (int sidx = 0; sidx < 2; ++sidx) {
              if (t + sidx * threads < count) {
                p_lm[sidx] = z_lm[sidx] + p_lm[sidx] * beta_cg;
              }
            }
            rz = rz_next;
          }
          Real sl_loc = 0;
          for (int sidx = 0; sidx < 2; ++sidx) {
            if (t + sidx * threads < count) {
              sl_loc += dot(g_lm[sidx], delta_bi[sidx]);
            }
          }
          slope = Real(2) * block_sum<warps>(sl_loc, warp_buf);
        }

        // Backtracking line search on ||F(p)||^2.
        bool accepted = false;
        Real step_len = Real(1);
        BasicVector<Real> f_try[2]{};
        const int max_ls = use_lm ? 8 : 5;
        for (int ls = 0; ls < max_ls; ++ls) {
          for (int sidx = 0; sidx < 2; ++sidx) {
            const int i = t + sidx * threads;
            if (i < count) {
              d_vec[i] = r_vec[i] + delta_bi[sidx] * step_len;
            }
          }
          __syncthreads();
          Real try_fn2 = 0, try_pe = 0;
          eval_f(d_vec, f_try, try_fn2, try_pe, false);
          const bool desc_ok =
              use_lm && slope < Real(0)
                  ? (try_fn2 < cur_fn2 + Real(1e-4) * step_len * slope)
                  : (try_fn2 < cur_fn2 * Real(0.99));
          if (finite(try_fn2) && finite(try_pe) &&
              (try_pe <= threshold || desc_ok)) {
            const Real prev_fn2 = cur_fn2;
            for (int i = t; i < count; i += threads) {
              r_vec[i] = d_vec[i];
            }
            __syncthreads();
            eval_f(r_vec, f_cur, cur_fn2, cur_pe, true);
            accepted = true;
            if (try_pe < best_e_ref) {
              best_e_ref = try_pe;
              for (int i = t; i < count; i += threads) {
                scratch.impulses[step.index(slot_s[i])] =
                    (r_vec[i] * scale[i]).template cast<double>();
              }
              __syncthreads();
            }
            if (!use_lm) {
              nshift = (step_len == Real(1) && cur_fn2 < Real(0.25) * prev_fn2)
                           ? ::fmax(nshift * Real(0.2), min_nshift)
                           : (cur_fn2 < Real(0.75) * prev_fn2
                                  ? ::fmax(nshift * Real(0.5), min_nshift)
                                  : ::fmin(nshift * Real(2), Real(1e-1)));
            } else {
              if (step_len == Real(1) && cur_fn2 < Real(0.25) * prev_fn2) {
                lm_lambda = ::fmax(lm_lambda * Real(0.2), min_nshift);
              } else if (cur_fn2 < Real(0.75) * prev_fn2) {
                lm_lambda = ::fmax(lm_lambda * Real(0.5), min_nshift);
              } else if (cur_fn2 > Real(0.95) * prev_fn2) {
                lm_lambda = ::fmin(lm_lambda * Real(2), Real(10));
              }
              // Periodically try GMRES polish once LM drops residual.
              if (cur_pe < Real(5e-3) && (ns & 3) == 3) {
                use_lm = false;
                nshift = ::fmax(min_nshift, Real(1e-7));
              }
            }
            fails = 0;
            break;
          }
          step_len *= Real(0.5);
        }
        if (!accepted) {
          if (!use_lm) {
            use_lm = true;
            lm_lambda = ::fmax(min_nshift, ::fmin(Real(1e-3), nshift));
          } else {
            lm_lambda = ::fmin(lm_lambda * Real(10), Real(1e2));
            if (++fails >= 4) {
              break;
            }
          }
        }
      }
    };

    for (int step_k = 1; !admm_solved && step_k <= admm_budget; ++step_k) {
      ++coupled;
      const Real shift = rho + prox;

      // 1. Matrix-free 3x3 block-Jacobi PCG for (S W S + shift I) x = b.
      apply_scaled_delta(x_vec);
      Real rz_local = 0, rinf_local = 0;
      for (int i = t; i < count; i += threads) {
        const DeviceContact c = world_pts[slot_s[i]];
        const ContactFrame f = frame(c, step.dt, options);
        const Real si = scale[i];
        const BasicVector<Real> ax =
            step.visit_read_delta(c, f) * si + x_vec[i] * shift;
        const Real ds_n =
            Real(c.friction) * rho * ::hypot(u_vec[i].y, u_vec[i].z);
        const BasicVector<Real> b_i =
            free_v[i] * (-si) - BasicVector<Real>{ds_n, Real(0), Real(0)} +
            x_vec[i] * prox + (z_vec[i] - u_vec[i]) * rho;
        const BasicVector<Real> ri = b_i - ax;
        r_vec[i] = ri;
        const BasicVector<Real> zi = inv_sym3_apply(diag_w[i], si, shift, ri);
        d_vec[i] = zi;
        rz_local += dot(ri, zi);
        const Real inv_s = ::fmax(Real(1), Real(1) / si);
        rinf_local = ::fmax(
            rinf_local,
            inv_s * ::fmax(::fabs(ri.x), ::fmax(::fabs(ri.y), ::fabs(ri.z))));
      }
      __syncthreads();
      Real rz = block_sum<warps>(rz_local, warp_buf);
      Real rinf = block_max<warps>(rinf_local, warp_buf);
      const Real pcg_tol =
          force_tight_inner
              ? tight_target
              : ::fmin(Real(1e-3),
                       ::fmax(tight_target, Real(0.1) * last_outer_scale));

      for (int cg = 0;
           cg < inner_limit && rinf > pcg_tol && rz > Real(0) && finite(rz);
           ++cg) {
        apply_scaled_delta(d_vec);
        BasicVector<Real> ad_reg[2]{};
        Real denom_local = 0;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            const DeviceContact c = world_pts[slot_s[i]];
            const ContactFrame f = frame(c, step.dt, options);
            const BasicVector<Real> adi =
                step.visit_read_delta(c, f) * scale[i] + d_vec[i] * shift;
            ad_reg[sidx] = adi;
            denom_local += dot(d_vec[i], adi);
          }
        }
        const Real denom = block_sum<warps>(denom_local, warp_buf);
        if (!(denom > Real(0)) || !finite(denom)) {
          break;
        }
        const Real alpha = rz / denom;
        BasicVector<Real> z_reg[2]{};
        Real rz_next_local = 0, rinf_next_local = 0;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            x_vec[i] = x_vec[i] + d_vec[i] * alpha;
            const BasicVector<Real> ri = r_vec[i] - ad_reg[sidx] * alpha;
            r_vec[i] = ri;
            const BasicVector<Real> zi =
                inv_sym3_apply(diag_w[i], scale[i], shift, ri);
            z_reg[sidx] = zi;
            rz_next_local += dot(ri, zi);
            const Real inv_s = ::fmax(Real(1), Real(1) / scale[i]);
            rinf_next_local = ::fmax(
                rinf_next_local,
                inv_s *
                    ::fmax(::fabs(ri.x), ::fmax(::fabs(ri.y), ::fabs(ri.z))));
          }
        }
        rinf = block_max<warps>(rinf_next_local, warp_buf);
        const Real rz_next = block_sum<warps>(rz_next_local, warp_buf);
        if (rinf <= pcg_tol || !(rz_next > Real(0)) || !finite(rz_next)) {
          break;
        }
        const Real beta = rz_next / rz;
        for (int sidx = 0; sidx < 2; ++sidx) {
          const int i = t + sidx * threads;
          if (i < count) {
            d_vec[i] = z_reg[sidx] + d_vec[i] * beta;
          }
        }
        __syncthreads();
        rz = rz_next;
      }

      // 2. Over-relaxed cone projection, dual update, and residual metrics.
      Real rp_local = 0, rd_local = 0, pe_local = 0, de_local = 0;
      for (int sidx = 0; sidx < 2; ++sidx) {
        const int i = t + sidx * threads;
        if (i < count) {
          const BasicVector<Real> prev_z = z_vec[i];
          const Real mu_i = Real(world_pts[slot_s[i]].friction);
          const BasicVector<Real> x_hat =
              x_vec[i] * alpha_or + prev_z * (Real(1) - alpha_or);
          const BasicVector<Real> z_next = cone(x_hat + u_vec[i], mu_i);
          const BasicVector<Real> dx_or = x_hat - z_next;
          const BasicVector<Real> dz = z_next - prev_z;
          u_vec[i] = u_vec[i] + dx_or;
          z_vec[i] = z_next;
          const Real dxi = ::fmax(
              ::fabs(dx_or.x), ::fmax(::fabs(dx_or.y), ::fabs(dx_or.z)));
          const Real dzi =
              rho * ::fmax(::fabs(dz.x), ::fmax(::fabs(dz.y), ::fabs(dz.z)));
          rp_local = ::fmax(rp_local, dxi);
          rd_local = ::fmax(rd_local, dzi);
          const Real si = scale[i];
          pe_local = ::fmax(pe_local, si * dxi);
          de_local = ::fmax(de_local, dzi / si);
        }
      }
      __syncthreads();
      const Real rp = block_max<warps>(rp_local, warp_buf);
      const Real rd = block_max<warps>(rd_local, warp_buf);
      const Real pe = block_max<warps>(pe_local, warp_buf);
      const Real de = block_max<warps>(de_local, warp_buf);
      last_outer_scale = ::fmax(rp, rd);
      const bool ready = finite(pe) && finite(de) && pe <= threshold &&
                         de <= threshold;

      // 3. Exact physical residual check when primal/dual are ready or
      // periodically (avoids redundant Delassus matvecs mid-solve).
      const bool check_now = ready || (step_k <= 4) || ((step_k & 15) == 0) ||
                             (step_k == admm_budget);
      if (check_now) {
        apply_scaled_delta(z_vec);
        Real cur_e_local = 0;
        for (int i = t; i < count; i += threads) {
          const DeviceContact c = world_pts[slot_s[i]];
          const ContactFrame f = frame(c, step.dt, options);
          const BasicVector<Real> v_phys =
              free_v[i] + step.visit_read_delta(c, f);
          const BasicVector<Real> p_phys = z_vec[i] * scale[i];
          cur_e_local =
              ::fmax(cur_e_local, error(p_phys, v_phys, Real(c.friction)));
        }
        const Real cur_e = block_max<warps>(cur_e_local, warp_buf);
        if (finite(cur_e) && cur_e < best_e) {
          best_e = cur_e;
          for (int i = t; i < count; i += threads) {
            scratch.impulses[step.index(slot_s[i])] =
                (z_vec[i] * scale[i]).template cast<double>();
          }
          __syncthreads();
        }
        if (cur_e <= threshold && finite(cur_e)) {
          admm_solved = true;
          break;
        }
        if (ready) {
          force_tight_inner = true;
        }
      }

      // 4. Periodic matrix-free semismooth Newton polish once ADMM stabilizes
      // the active set (quadratic local convergence on stiff/redundant stacks).
      if (step_k == 24 || step_k == 64 ||
          (step_k >= 128 && (step_k & 127) == 0)) {
        try_mf_newton(best_e, admm_solved);
        if (admm_solved) {
          break;
        }
      }

      // 5. OSQP-style geometric rho balancing.
      const bool early = (step_k == 4 || step_k == 8);
      if (early || step_k % 15 == 0) {
        Real next_rho = rho;
        if (rp > Real(0) && rd > Real(0)) {
          const Real ratio = ::sqrt(rp / rd);
          if (ratio > Real(1.5) || ratio < Real(1) / Real(1.5)) {
            const Real factor = ::fmin(Real(4), ::fmax(Real(0.25), ratio));
            next_rho = ::fmin(Real(1e4), ::fmax(rho_min, rho * factor));
          }
        } else if (rp == Real(0) && rd > Real(0)) {
          next_rho = ::fmax(rho * Real(0.25), rho_min);
        } else if (rd == Real(0) && rp > Real(0)) {
          next_rho = ::fmin(rho * Real(4), Real(1e4));
        }
        if (next_rho != rho) {
          const Real scale_u = rho / next_rho;
          for (int i = t; i < count; i += threads) {
            u_vec[i] = u_vec[i] * scale_u;
          }
          rho = next_rho;
          __syncthreads();
        }
      }
    }

    // Apply best impulses onto step.work in parallel color rounds.
    for (int col = 0; col < num_colors; ++col) {
      const int k0 = color_off[col];
      const int m = color_off[col + 1] - k0;
      for (int k = t; k < m; k += threads) {
        const int s = slot_s[color_pts[k0 + k]];
        const Vector imp = scratch.impulses[step.index(s)];
        if (imp.x != 0 || imp.y != 0 || imp.z != 0) {
          const DeviceContact c = world_pts[s];
          const ContactFrame f = frame(c, step.dt, options);
          step.template visit<true>(c, f.n * imp.x + f.t * imp.y + f.u * imp.z);
        }
      }
      __syncthreads();
    }

    // Exact-cone tree-colored PGS polish if ADMM stopped short of threshold.
    for (; !admm_solved && iterations + coupled < options.max_iterations;) {
      ++iterations;
      for (int col = 0; col < num_colors; ++col) {
        const int k0 = color_off[col];
        const int m = color_off[col + 1] - k0;
        for (int k = t; k < m; k += threads) {
          const int ci = color_pts[k0 + k];
          const int s = slot_s[ci];
          const DeviceContact c = world_pts[s];
          const ContactFrame f = frame(c, step.dt, options);
          const BasicVector<Real> vel = step.visit_frame_vel(c, f);
          const BasicVector<Real> old =
              scratch.impulses[step.index(s)].template cast<Real>();
          const MobilityT<Real> a = diag_w[ci];
          BasicVector<Real> next{};
          if (a.nn > Real(0) && (old.x > Real(0) || vel.x < Real(0))) {
            if (c.friction == 0) {
              next.x = ::fmax(Real(0), old.x - vel.x / a.nn);
            } else {
              next = a.update(old, vel, Real(c.friction));
            }
          }
          if (!finite(next)) {
            bad_flag = 1;
          } else {
            const BasicVector<Real> delta = next - old;
            if (delta.x != Real(0) || delta.y != Real(0) ||
                delta.z != Real(0)) {
              step.template visit<true>(
                  c, f.n * double(delta.x) + f.t * double(delta.y) +
                         f.u * double(delta.z));
              scratch.impulses[step.index(s)] = next.template cast<double>();
            }
          }
        }
        __syncthreads();
      }
      if (bad_flag) {
        break;
      }
      Real local_max_e = 0;
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        const DeviceContact c = world_pts[s];
        const BasicVector<Real> vel =
            step.visit_frame_vel(c, frame(c, step.dt, options));
        const BasicVector<Real> imp =
            scratch.impulses[step.index(s)].template cast<Real>();
        local_max_e = ::fmax(local_max_e, error(imp, vel, Real(c.friction)));
      }
      const Real max_e = block_max<warps>(local_max_e, warp_buf);
      if (!finite(max_e)) {
        if (!t) {
          bad_flag = 1;
        }
        __syncthreads();
        break;
      }
      if (max_e <= threshold) {
        break;
      }
    }

    if (bad_flag) {
      if (!t) {
        atomicExch(&report.iterations, -1);
        if (world_failed) {
          world_failed[step.world] = 1;
        }
        atomicCAS(failure, 0, int(step.world) + 1);
      }
      __syncthreads();
      continue;
    }

    if (scratch.keys) {
      for (int i = t; i < count; i += threads) {
        const int s = slot_s[i];
        scratch.keys[step.index(s)] = make_warm_key(world_pts[s]);
      }
    }
    if (!t) {
      atomicMax(&report.iterations, iterations);
      atomicMax(&report.redistribution_iterations, coupled);
      if (stick_iters > 0 && admm_solved && coupled == 1) {
        atomicMax(&report.sticking_iterations, stick_iters);
      }
    }
    __syncthreads();
  }
}

template <bool do_recover, class Real>
__global__ void finish(StepT<Real> step, DeviceContactBatch contacts,
                       ContactSolverOptions options, Results scratch,
                       const unsigned char *tree_awake, int num_trees,
                       const int *only, const int *only_any, int *world_failed,
                       bool allow_fallback_tol, bool mark_used_fallback,
                       int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world])) {
    return;
  }
  auto &r = scratch.reports[step.world];
  if (r.iterations < 0) {
    return;
  }
  const auto is_awake = [&](int tree) -> bool {
    return tree < 0 || tree_awake[std::size_t(tree) * step.worlds + step.world];
  };
  if constexpr (do_recover) {
    if (!tree_awake) {
      step.recover();
    } else {
      for (int k = 0; k < step.bodies; ++k) {
        const int i = step.nodes[k].order;
        const int parent = step.nodes[i].parent;
        if (parent >= 0) {
          const int tree = step.nodes[i].tree;
          if (tree >= 0 && !is_awake(tree)) {
            continue;
          }
          auto &w = step.body(i);
          const auto &l = w.link;
          const auto x = motion(step.body(parent).velocity, l.offset) + l.bias;
          w.velocity = x + l.axis * (l.speed - inner(l.gain, x));
        }
      }
    }
  }
  const auto *points = contacts.contacts
                           ? contacts.contacts + step.world * contacts.capacity
                           : nullptr;
  bool ok = true;
  for (int i = 0; i < r.contacts; ++i) {
    const auto &c = points[i];
    if (tree_awake) {
      const int ta = step.nodes[c.a].tree;
      const int tb = step.nodes[c.b].tree;
      const bool a_asleep = (ta < 0) || !is_awake(ta);
      const bool b_asleep = (tb < 0) || !is_awake(tb);
      if (a_asleep && b_asleep) {
        continue;
      }
    }
    ok &= step.check_contact(c, frame(c, step.dt, options),
                             scratch.impulses[step.index(i)], r);
  }
  // Always check reconstructed physical velocities. Near the rounding
  // threshold a reduced solve can pass while reconstruction fails.
  const double contact_err =
      ::fmax(r.feasibility_error,
             ::fmax(r.complementarity_error, r.friction_error));
  const bool exact_ok = ok && contact_err <= options.tolerance;
  const bool fallback_ok =
      !exact_ok && ok && allow_fallback_tol &&
      options.fallback_tolerance > 0. &&
      contact_err <= options.fallback_tolerance;
  if (!exact_ok && !fallback_ok) {
    if (world_failed) {
      world_failed[step.world] = 1;
    }
    atomicCAS(failure, 0, int(step.world) + 1);
    return;
  }
  r.accepted_fallback = fallback_ok;
  if (mark_used_fallback) {
    r.used_fallback = true;
  }
}

// Joint rows are independent after recovery. Validate and retract in
// parallel, preserving the maximum original-row error in the report.
template <class Real>
__global__ void integrate(StepT<Real> step, ContactSolverOptions options,
                          Results scratch, const unsigned char *tree_awake,
                          int num_trees, const int *only, const int *only_any,
                          int *world_failed, int *failure) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world >= step.worlds || (only && !only[step.world]) ||
      scratch.reports[step.world].iterations < 0 ||
      (world_failed && world_failed[step.world])) {
    return;
  }
  const int i = blockIdx.y;
  if (tree_awake) {
    const int tree = step.nodes[i].tree;
    if (tree >= 0 && !tree_awake[std::size_t(tree) * step.worlds + step.world]) {
      auto s = step.state(i);
      s.omega = {};
      s.velocity = {};
      store_state(step.candidate, step.bodies * step.worlds, step.index(i), s);
      return;
    }
  }
  double error = 0;
  if (!step.integrate_body(i, options.joint_baumgarte / step.dt,
                           options.tolerance, error)) {
    if (world_failed) {
      world_failed[step.world] = 1;
    }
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

// Update per-(world, tree) equilibrium sleep counters after a successful step.
template <class Real>
__global__ void update_sleep(StepT<Real> step, ContactSolverOptions options,
                             Results scratch, IslandWorkspace ws,
                             const int *only, const int *only_any,
                             const int *world_failed) {
  if (only_any && !*only_any) {
    return;
  }
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  const int tree = blockIdx.y;
  if (step.world >= step.worlds || tree >= ws.num_trees ||
      (only && !only[step.world]) ||
      scratch.reports[step.world].iterations < 0 ||
      (world_failed && world_failed[step.world])) {
    return;
  }
  const std::size_t idx = std::size_t(tree) * step.worlds + step.world;
  if (!ws.tree_awake[idx]) {
    return;
  }
  const double v_tol2 =
      options.sleep_linear_threshold * options.sleep_linear_threshold;
  const double w_tol2 =
      options.sleep_angular_threshold * options.sleep_angular_threshold;
  const int b0 = ws.tree_body_offset[tree];
  const int b1 = ws.tree_body_offset[tree + 1];
  for (int k = b0; k < b1; ++k) {
    const int b = ws.tree_bodies[k];
    if (step.drives && step.drives[b].targets) {
      ws.tree_still[idx] = 0;
      return;
    }
    const Wrench wf =
        load_force(step.forces, step.bodies * step.worlds, step.index(b));
    if (wf.force.x != 0 || wf.force.y != 0 || wf.force.z != 0 ||
        wf.torque.x != 0 || wf.torque.y != 0 || wf.torque.z != 0) {
      ws.tree_still[idx] = 0;
      return;
    }
    const PackedBodyState s =
        load_state(step.candidate, step.bodies * step.worlds, step.index(b));
    if (s.velocity.squared_norm() > v_tol2 ||
        s.omega.squared_norm() > w_tol2) {
      ws.tree_still[idx] = 0;
      return;
    }
  }
  const int next_still = int(ws.tree_still[idx]) + 1;
  if (next_still >= options.sleep_steps) {
    ws.tree_awake[idx] = 0;
    ws.tree_still[idx] =
        static_cast<unsigned char>(options.sleep_steps < 255 ? options.sleep_steps
                                                             : 255);
    for (int k = b0; k < b1; ++k) {
      const int b = ws.tree_bodies[k];
      auto s =
          load_state(step.candidate, step.bodies * step.worlds, step.index(b));
      s.omega = {};
      s.velocity = {};
      store_state(step.candidate, step.bodies * step.worlds, step.index(b), s);
    }
  } else {
    ws.tree_still[idx] = static_cast<unsigned char>(next_still);
  }
}

__global__ void check_drive_limits_kernel(
    const Node *nodes, const HingeDrive *drives, int bodies, std::size_t worlds,
    const double *current, const double *candidate, double dt, const int *only,
    const int *world_failed, Results scratch, int *changed_worlds,
    int *changed_count, bool single_flip) {
  const std::size_t world = blockIdx.x * blockDim.x + threadIdx.x;
  if (world >= worlds) {
    return;
  }
  if ((only && !only[world]) || (world_failed && world_failed[world]) ||
      scratch.reports[world].iterations < 0) {
    changed_worlds[world] = 0;
    return;
  }
  Step step{nodes, nullptr, bodies, worlds, world, current,
            nullptr, const_cast<double *>(candidate), nullptr, dt, {}, drives};
  bool changed = false, held = false;
  int best_child = -1, best_next = 0;
  double best_viol = -1.;
  for (int i = 0; i < bodies; ++i) {
    const auto &drive = drives[i];
    if (!drive.targets || !drive.clamps || !finite(drive.effort_limit)) {
      continue;
    }
    const double impulse = step.drive_requested_impulse(i);
    const double bound = dt * drive.effort_limit;
    const double margin = 1e-7 * bound;
    const int clamp = drive.clamps[world];
    const int side = impulse > 0 ? 1 : -1;
    const int next_clamp =
        ::fabs(impulse) > bound + (clamp == side ? -margin : margin) ? side : 0;
    if (!single_flip) {
      if (next_clamp != clamp) {
        drive.clamps[world] = static_cast<signed char>(next_clamp);
        changed = true;
      }
      held |= next_clamp != 0;
    } else {
      if (next_clamp != clamp) {
        const double viol =
            next_clamp != 0 ? (::fabs(impulse) - bound) / bound
                            : (bound - ::fabs(impulse)) / bound;
        if (viol > best_viol) {
          best_viol = viol;
          best_child = i;
          best_next = next_clamp;
        }
      }
      held |= clamp != 0;
    }
  }
  if (single_flip && best_child >= 0) {
    drives[best_child].clamps[world] = static_cast<signed char>(best_next);
    changed = true;
    held = false;
    for (int i = 0; i < bodies; ++i) {
      const auto &drive = drives[i];
      if (drive.targets && drive.clamps && finite(drive.effort_limit) &&
          drive.clamps[world] != 0) {
        held = true;
        break;
      }
    }
  }
  scratch.reports[world].saturated_drives = held;
  changed_worlds[world] = changed ? 1 : 0;
  if (changed) {
    atomicAdd(changed_count, 1);
  }
}
} // namespace

int configure_wide_limit(int device, bool fp32) {
  int max_optin = 48 * 1024;
  cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                         device);
  const std::size_t fast_smem96 =
      fp32 ? block_fast_smem_bytes<96, 24, float>()
           : block_fast_smem_bytes<96, 24, double>();
  const std::size_t hard_smem96 =
      fp32 ? block_hard_smem_bytes<96, 24, float>()
           : block_hard_smem_bytes<96, 24, double>();
  const std::size_t mf_hard_smem =
      fp32 ? block_mf_hard_smem_bytes<float>()
           : block_mf_hard_smem_bytes<double>();
  if (mf_hard_smem > 48 * 1024 &&
      mf_hard_smem <= static_cast<std::size_t>(max_optin)) {
    if (fp32) {
      cudaFuncSetAttribute(solve_islands_mf_hard<128, float>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(mf_hard_smem));
    } else {
      cudaFuncSetAttribute(solve_islands_mf_hard<128, double>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(mf_hard_smem));
    }
  }
  const std::size_t need =
      fast_smem96 > hard_smem96 ? fast_smem96 : hard_smem96;
  if (need <= 48 * 1024) {
    return 32;
  }
  if (need <= static_cast<std::size_t>(max_optin)) {
    if (fp32) {
      if (fast_smem96 > 48 * 1024) {
        cudaFuncSetAttribute(
            solve_islands_block_fast<96, 128, 24, 2, 1, float>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(fast_smem96));
      }
      if (hard_smem96 > 48 * 1024) {
        cudaFuncSetAttribute(solve_islands_block_hard<96, 128, 24, 1, float>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(hard_smem96));
      }
    } else {
      if (fast_smem96 > 48 * 1024) {
        cudaFuncSetAttribute(
            solve_islands_block_fast<96, 128, 24, 2, 1, double>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(fast_smem96));
      }
      if (hard_smem96 > 48 * 1024) {
        cudaFuncSetAttribute(solve_islands_block_hard<96, 128, 24, 1, double>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(hard_smem96));
      }
    }
    return 32;
  }
  return 16;
}

void check_drive_limits(const Node *nodes, const HingeDrive *drives,
                        int bodies, std::size_t worlds, const double *current,
                        const double *candidate, double dt, const int *only,
                        const int *world_failed, Results scratch,
                        int *changed_worlds, int *changed_count,
                        bool single_flip, cudaStream_t stream) {
  constexpr int threads = 64;
  const int blocks = (worlds + threads - 1) / threads;
  cudaMemsetAsync(changed_count, 0, sizeof(int), stream);
  check_drive_limits_kernel<<<blocks, threads, 0, stream>>>(
      nodes, drives, bodies, worlds, current, candidate, dt, only, world_failed,
      scratch, changed_worlds, changed_count, single_flip);
}

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            const IslandWorkspace &islands, int *failure, cudaStream_t stream,
            LaunchOptions launch_opts) {
  constexpr int threads = 64;
  const int blocks = (step.worlds + threads - 1) / threads;
  const bool sleep_active =
      options.enable_sleeping && islands.tree_awake != nullptr &&
      islands.num_trees > 0;
  const unsigned char *tree_awake = sleep_active ? islands.tree_awake : nullptr;
  const bool use_islands =
      (contacts.capacity > 0 &&
       (islands.num_trees > 1 || contacts.capacity > 8)) ||
      sleep_active;

  const int wide_limit = launch_opts.wide_limit;
  constexpr std::size_t fast_smem48 = block_fast_smem_bytes<48, 24, Real>();
  constexpr std::size_t hard_smem48 = block_hard_smem_bytes<48, 24, Real>();
  constexpr std::size_t fast_smem96 = block_fast_smem_bytes<96, 24, Real>();
  constexpr std::size_t hard_smem96 = block_hard_smem_bytes<96, 24, Real>();
  constexpr std::size_t mf_hard_smem = block_mf_hard_smem_bytes<Real>();
  const int *only = launch_opts.only;
  const int *only_any = launch_opts.only_any;
  int *world_failed = launch_opts.world_failed;

  if (use_islands) {
    cudaMemsetAsync(islands.bucket_counts, 0, 8 * sizeof(int), stream);
    prepare_islands<<<blocks, threads, 0, stream>>>(
        step, contacts, scratch, islands, dofs, wide_limit, sleep_active, only,
        only_any, world_failed, failure);
  } else {
    prepare<<<blocks, threads, 0, stream>>>(step, contacts, scratch, only,
                                            only_any, world_failed, failure);
  }

  for (int i = depth - 1; i >= 0; --i) {
    const dim3 grid(blocks, levels[i + 1] - levels[i]);
    factor<<<grid, threads, 0, stream>>>(
        step, options.joint_baumgarte / step.dt, levels[i], scratch, tree_awake,
        islands.num_trees, only, only_any, world_failed, failure);
  }

  if (contacts.capacity > 0) {
    if (!use_islands) {
      if (contacts.capacity < 2 || contacts.capacity > 4) {
        matrix = nullptr;
      }
      if (contacts.capacity <= 4) {
        solve_contacts_direct<12><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, islands.dof_node,
            islands.tree_dof_offset, matrix, only, only_any);
      } else {
        solve_contacts_direct<24><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, islands.dof_node,
            islands.tree_dof_offset, static_cast<Real *>(nullptr), only,
            only_any);
      }
      if (matrix) {
        sweep<<<blocks, threads, 0, stream>>>(step, contacts, options, scratch,
                                              matrix, only, only_any);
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
            step, contacts, options, scratch, previous, dofs, islands,
            only_any);
      }
      if (contacts.capacity >= 9) {
        const int per_w =
            max_ipw < contacts.capacity / 9 ? max_ipw : contacts.capacity / 9;
        const int grid1_fast = cap_grid(per_w, 1024);
        const int grid1_hard = cap_grid(per_w, 512);
        if (grid1_fast > 0) {
          solve_islands_block_fast<48, 64, 24, 1, 0, Real>
              <<<grid1_fast, 64, fast_smem48, stream>>>(
                  step, contacts, options, scratch, previous, dofs, islands,
                  only_any);
          solve_islands_block_hard<48, 64, 24, 0, Real>
              <<<grid1_hard, 64, hard_smem48, stream>>>(
                  step, contacts, options, scratch, dofs, islands, only_any);
        }
      }
      if (contacts.capacity >= 17 && wide_limit >= 32) {
        const int per_w =
            max_ipw < contacts.capacity / 17 ? max_ipw : contacts.capacity / 17;
        const int grid2_fast = cap_grid(per_w, 1024);
        const int grid2_hard = cap_grid(per_w, wide_newton_blocks);
        if (grid2_fast > 0) {
          solve_islands_block_fast<96, 128, 24, 2, 1, Real>
              <<<grid2_fast, 128, fast_smem96, stream>>>(
                  step, contacts, options, scratch, previous, dofs, islands,
                  only_any);
          solve_islands_block_hard<96, 128, 24, 1, Real>
              <<<grid2_hard, 128, hard_smem96, stream>>>(
                  step, contacts, options, scratch, dofs, islands, only_any);
        }
      }
      if (contacts.capacity > wide_limit) {
        const int per_w = max_ipw < contacts.capacity / (wide_limit + 1)
                              ? max_ipw
                              : contacts.capacity / (wide_limit + 1);
        const int grid3 = cap_grid(per_w, 512);
        if (grid3 > 0) {
          solve_islands_mf_fast<128, Real><<<grid3, 128, 0, stream>>>(
              step, contacts, options, scratch, previous, islands, only_any,
              world_failed, failure);
          solve_islands_mf_hard<128, Real>
              <<<grid3, 128, mf_hard_smem, stream>>>(
                  step, contacts, options, scratch, islands, only_any,
                  world_failed, failure);
        }
      }
    }
  }

  if (step.bodies > 32) {
    for (int i = 0; i < depth; ++i) {
      const dim3 grid(blocks, levels[i + 1] - levels[i]);
      recover_level<<<grid, threads, 0, stream>>>(step, levels[i], scratch,
                                                  tree_awake, islands.num_trees,
                                                  only, only_any);
    }
    finish<false><<<blocks, threads, 0, stream>>>(
        step, contacts, options, scratch, tree_awake, islands.num_trees, only,
        only_any, world_failed, launch_opts.allow_fallback_tol,
        launch_opts.mark_used_fallback, failure);
  } else {
    finish<true><<<blocks, threads, 0, stream>>>(
        step, contacts, options, scratch, tree_awake, islands.num_trees, only,
        only_any, world_failed, launch_opts.allow_fallback_tol,
        launch_opts.mark_used_fallback, failure);
  }
  integrate<<<dim3(blocks, step.bodies), threads, 0, stream>>>(
      step, options, scratch, tree_awake, islands.num_trees, only, only_any,
      world_failed, failure);
  if (sleep_active) {
    update_sleep<<<dim3(blocks, islands.num_trees), threads, 0, stream>>>(
        step, options, scratch, islands, only, only_any, world_failed);
  }
}

template void launch(StepT<double>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, double *,
                     const IslandWorkspace &, int *, cudaStream_t,
                     LaunchOptions);
template void launch(StepT<float>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, float *,
                     const IslandWorkspace &, int *, cudaStream_t,
                     LaunchOptions);
} // namespace rapide::gpu::detail::articulated
