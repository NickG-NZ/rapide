#include "rapide/gpu/articulated_kernels.hpp"
#include "rapide/gpu/warp_ldlt.cuh"
#include <cuda_runtime.h>

namespace rapide::gpu::detail::articulated {
namespace {
template <class Real>
__global__ void advance(StepT<Real> step, DeviceContactBatch contacts,
                        ContactSolverOptions options, Results scratch,
                        int *failure) {
  step.world = blockIdx.x * blockDim.x + threadIdx.x;
  if (step.world < step.worlds &&
      !step.solve(contacts, options, scratch.impulses,
                  scratch.reports[step.world])) {
    atomicCAS(failure, 0, static_cast<int>(step.world) + 1);
  }
}

// A small contact set fits in one warp. Store both the Jacobian and the
// change in ABA speeds per unit impulse. The storage bound is a choice of
// kernel, never a bound on the model or input.
template <int rows, class Real> struct Columns {
  Real *jac, *response;

  __device__ void set(int dof, Real j, Real dv) const {
    jac[dof * rows] = j;
    response[dof * rows] = dv;
  }
};

template <class Real>
__device__ BasicVector<Real> triple(Real value, int start) {
  return {__shfl_sync(0xffffffff, value, start),
          __shfl_sync(0xffffffff, value, start + 1),
          __shfl_sync(0xffffffff, value, start + 2)};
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

template <class Real>
__device__ Real warp_sum(Real x) {
  for (int offset = 16; offset; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffff, x, offset);
  }
  return x;
}

// Several coplanar points on a foot can make W singular. CG on the
// sticking system still works when the velocity target is in its range.
// Reject any candidate outside the cones or with a poor physical residual.
template <int rows, class Real>
__device__ int sticking(const Real (&w)[rows][rows], int n, Real mu,
                        Real tolerance, Real &v, Real &p) {
  const int lane = threadIdx.x;
  constexpr unsigned mask = 0xffffffff;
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
__global__ void prepare(StepT<Real> step, DeviceContactBatch contacts, Results scratch,
                        int *failure) {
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

template <class Real>
__global__ void factor(StepT<Real> step, double beta_dt, int start, Results scratch,
                       int *failure) {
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

// One thread per world for small coupled manifolds. The nonlinear
// projection is serial in contact order. Tiling the reduced matrices
// across worlds lets neighboring threads consume the same matrix element
// without repeating the projection in every lane of a warp.
template <class Real>
struct Tile {
  Real *data;
  size_t stride;

  __device__ Real &at(int row, int col) const {
    return data[(row * 12 + col) * stride];
  }

  __device__ BasicVector<Real> column(int i, int col) const {
    return {at(3 * i, col), at(3 * i + 1, col), at(3 * i + 2, col)};
  }
};

// Leave headroom for rounding when the physical velocities are independently
// reconstructed. Acceptance still uses the exact caller-supplied tolerance.
template <class Real> __device__ Real threshold_for(double tolerance) {
  return Real((std::is_same_v<Real, float> ? .5 : .999) * tolerance);
}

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
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if (k < count) {
      scratch.impulses[step.index(k)] = p[k].template cast<double>();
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
  constexpr unsigned mask = 0xffffffff;
  const int lane = threadIdx.x;
  const int row = lane < n ? lane : 0, base = 3 * (row / 3);
  Real dual = 0, z = p;
  int steps = 0;
  while (steps < budget) {
    const Real rho = (steps / 25) % 2 ? .01 : 1e-5;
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

template <int rows, class Real>
__global__ void solve_contacts(StepT<Real> step, DeviceContactBatch contacts,
                               ContactSolverOptions options, Results scratch,
                               Results previous, int dofs, Real *matrix) {
  constexpr unsigned mask = 0xffffffff;
  const int lane = threadIdx.x;
  step.world = blockIdx.x;
  auto &report = scratch.reports[step.world];
  const int count = report.contacts;
  if (report.iterations < 0 || !count) {
    return;
  }
  const int n = count * 3;
  __shared__ Real jac[32 * rows], response[32 * rows], w[rows][rows];
  const bool active = lane < n;
  const int point = active ? lane / 3 : 0;
  const int axis = lane % 3;
  Real mu = 0, v = 0, p = 0;
  const bool warm =
      options.warm_start && previous.reports[step.world].contacts == count;
  if (active) {
    Columns<rows, Real> cols{jac + lane, response + lane};
    for (int k = 0; k < dofs; ++k) {
      cols.set(k, 0, 0);
    }
    const auto &c = contacts.contacts[step.world * contacts.capacity + point];
    const auto f = frame(c, step.dt, options);
    mu = c.friction;
    const auto dir = axis == 0 ? f.n : axis == 1 ? f.t : f.u;
    v = step.template visit<false>(c, dir, cols).velocity + (axis == 0 ? f.bias : 0.);
    if (warm) {
      p = component(cone(previous.impulses[step.index(point)].template cast<Real>(), mu), axis);
    }
  }
  __syncwarp();
  // W = J M^-1 J'. Rows belonging to both sides of a self-contact
  // already include the common ancestor terms from visit().
  if (active) {
    for (int j = 0; j < n; ++j) {
      Real dot = 0;
#pragma unroll 4
      for (int k = 0; k < dofs; ++k) {
        dot += jac[k * rows + lane] * response[k * rows + j];
      }
      w[j][lane] = dot;
    }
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
      const Tile<Real> tile{matrix + step.world, step.worlds};
      const auto impulse = triple(p, base);
      if (active) {
        for (int j = 0; j < n; ++j) {
          tile.at(row, j) = w[j][row];
        }
        tile.at(12, row) = v;
        if (axis == 0) {
          scratch.impulses[step.index(point)] = impulse.template cast<double>();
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
  // Use the stored ABA responses to apply the converged impulse once.
  // Each lane first sums one independent speed. Reuse the Jacobian
  // buffer now that the reduced solve no longer needs it.
  Real delta = 0;
  for (int j = 0; j < n; ++j) {
    const auto impulse = __shfl_sync(mask, p, j);
    if (lane < dofs) {
      delta += response[lane * rows + j] * impulse;
    }
  }
  jac[lane] = delta;
  __syncwarp();
  if (lane < step.bodies) {
    const auto &node = step.nodes[lane];
    auto &body = step.body(lane);
    const int i = node.dof;
    if (node.kind == Kind::Floating) {
      body.velocity =
          body.velocity + SpatialT<Real>{{jac[i], jac[i + 1], jac[i + 2]},
                                  {jac[i + 3], jac[i + 4], jac[i + 5]}};
    } else if (node.kind == Kind::Hinge || node.kind == Kind::Slider) {
      body.link.speed += jac[i];
    }
  }
  const auto impulse = triple(p, base);
  if (active && axis == 0) {
    scratch.impulses[step.index(point)] = impulse.template cast<double>();
  }
  if (!lane) {
    report.iterations = iterations;
    report.sticking_iterations = predictor;
    report.redistribution_iterations = coupled;
  }
}

template <class Real>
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
  const auto *points = contacts.contacts
                           ? contacts.contacts + step.world * contacts.capacity
                           : nullptr;
  if (contacts.capacity >= 2 && contacts.capacity <= 4 &&
      !r.sticking_iterations) {
    for (int i = 0; i < r.contacts; ++i) {
      const auto &c = points[i];
      const auto f = frame(c, step.dt, options);
      const auto p = scratch.impulses[step.index(i)];
      step.template visit<true>(c, f.n * p.x + f.t * p.y + f.u * p.z);
    }
  }
  step.recover();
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
            int *failure, cudaStream_t stream) {
  constexpr int threads = 64;
  if (contacts.capacity != 1 && contacts.capacity <= 8 && dofs <= 32 &&
      step.bodies <= 32) {
    const int blocks = (step.worlds + threads - 1) / threads;
    prepare<<<blocks, threads, 0, stream>>>(step, contacts, scratch, failure);
    for (int i = depth - 1; i >= 0; --i) {
      const dim3 grid(blocks, levels[i + 1] - levels[i]);
      factor<<<grid, threads, 0, stream>>>(
          step, options.joint_baumgarte / step.dt, levels[i], scratch, failure);
    }
    if (contacts.capacity < 2 || contacts.capacity > 4) {
      matrix = nullptr;
    }
    if (contacts.capacity) {
      if (contacts.capacity <= 4) {
        solve_contacts<12><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, matrix);
      } else {
        solve_contacts<24><<<step.worlds, 32, 0, stream>>>(
            step, contacts, options, scratch, previous, dofs, matrix);
      }
    }
    if (matrix) {
      sweep<<<blocks, threads, 0, stream>>>(step, contacts, options, scratch,
                                            matrix);
    }
    finish<<<blocks, threads, 0, stream>>>(step, contacts, options, scratch,
                                           failure);
    integrate<<<dim3(blocks, step.bodies), threads, 0, stream>>>(
        step, options, scratch, failure);
    return;
  }
  advance<<<(step.worlds + threads - 1) / threads, threads, 0, stream>>>(
      step, contacts, options, scratch, failure);
}

template void launch(StepT<double>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, double *, int *, cudaStream_t);
template void launch(StepT<float>, DeviceContactBatch, ContactSolverOptions,
                     Results, Results, int, const int *, int, float *, int *, cudaStream_t);
} // namespace rapide::gpu::detail::articulated
