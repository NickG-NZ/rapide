#include "rapide/gpu/hinge_layout.hpp"
#include "rapide/gpu/contact_kernels.hpp"
#include "rapide/gpu/scene_kernels.hpp"
#include "rapide/gpu/sparse_factor.cuh"
#include "rapide/gpu/sparse_branch.cuh"
#include "rapide/gpu/sparse_impulse.cuh"
#include "rapide/gpu/warp_cg.cuh"
#include "rapide/gpu/warp_ldlt.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <type_traits>

namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE {
namespace {
constexpr int lanes = max_constraint_rows;
constexpr int warp_rows = 32;
constexpr int max_response_bodies = 32;
// Up to 32 friction cones. A packed 96-row Cholesky factor fits alongside
// the ADMM vectors within the portable 48 KiB shared memory limit.
constexpr int reduced_rows = 96;
static_assert(max_joint_rows + reduced_rows <= lanes);
// Largest rank the low-rank contact solve takes.
constexpr int max_rank = 32;
// Only wide builds need a launch bound. Use each specialization's actual
// block width so warp and compact solves keep their own register budget.
#if RAPIDE_GPU_CONSTRAINT_ROWS > 224
#define RAPIDE_CONTACT_BOUND(width) __launch_bounds__(width)
#else
#define RAPIDE_CONTACT_BOUND(width)
#endif
constexpr unsigned full_warp = 0xffffffffu;

template <int width> __device__ double maximum(double v, double *scratch) {
  if constexpr (width == warp_rows) {
    return warp_max(v);
  }
  const int lane = threadIdx.x;
  static_assert(width % 32 == 0 && width <= 1024);
  const double peak = warp_max(v);
  if (lane % 32 == 0) {
    scratch[lane / 32] = peak;
  }
  __syncthreads();
  const double result =
      warp_max(lane % 32 < width / 32 ? scratch[lane % 32] : 0.);
  __syncthreads();
  return result;
}

// Reduced systems must keep both the response columns and the Schur
// complement in ws.factor until recovery. Store their shifted factor in
// shared memory. Full-system fallback can use the whole global buffer.
template <int width>
__device__ __forceinline__ int lower(int row, int column, int pitch) {
  if constexpr (width == reduced_rows) {
    return row * (row + 1) / 2 + column;
  }
  return row * pitch + column;
}

template <int width>
__device__ bool cholesky(const double *h, double *l, int n, int stride,
                         int pitch, double shift, const bool *active = nullptr) {
  const int row = threadIdx.x;
  // Work on four adjacent columns of the packed Schur block. Each lane
  // reads its earlier row coefficients once and accumulates independent
  // dot products. Finish the dependent part in the original pivot order.
  constexpr int tile = width == reduced_rows ? 4 : 1;
  for (int first = 0; first < n; first += tile) {
    double v[tile]{};
    if (row >= first && row < n) {
#pragma unroll
      for (int t = 0; t < tile; ++t) {
        const int k = first + t;
        if (row >= k) {
          v[t] = !active || (active[row] && active[k]) ? h[row * stride + k]
                                                       : double(row == k);
          if (row == k) {
            v[t] += shift;
          }
        }
      }
      for (int j = 0; j < first; ++j) {
        const double a = l[lower<width>(row, j, pitch)];
#pragma unroll
        for (int t = 0; t < tile; ++t) {
          if (row >= first + t) {
            v[t] -= a * l[lower<width>(first + t, j, pitch)];
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < tile; ++t) {
      const int k = first + t;
      if (k < n) {
        if (row >= k && row < n) {
#pragma unroll
          for (int i = 0; i < t; ++i) {
            v[t] -= v[i] * l[lower<width>(k, first + i, pitch)];
          }
          if (row == k) {
            l[lower<width>(k, k, pitch)] = sqrt(v[t]);
          }
        }
        if (__syncthreads_or(!finite(v[t]) || (row == k && v[t] <= 0))) {
          return false;
        }
        if (row > k && row < n) {
          v[t] /= l[lower<width>(k, k, pitch)];
          l[lower<width>(row, k, pitch)] = v[t];
        }
        if (__syncthreads_or(!finite(v[t]))) {
          return false;
        }
      }
    }
  }
  return true;
}

template <int width>
__device__ bool factor_system(const double *h, double *l, int n, int stride,
                              int pitch, double shift,
                              unsigned active = full_warp) {
  if constexpr (width == warp_rows) {
    if (n == 0) {
      return true;
    }
    if (n <= 8) {
      return warp_ldlt<8>(h, l, n, stride, pitch, shift, active);
    }
    if (n <= 12) {
      return warp_ldlt<12>(h, l, n, stride, pitch, shift, active);
    }
    if (n <= 16) {
      return warp_ldlt<16>(h, l, n, stride, pitch, shift, active);
    }
    if (n <= 24) {
      return warp_ldlt<24>(h, l, n, stride, pitch, shift, active);
    }
    return warp_ldlt<32>(h, l, n, stride, pitch, shift, active);
  } else {
    return cholesky<width>(h, l, n, stride, pitch, shift);
  }
}

// The host groups incident rows in model order. All-hinge plans store
// just the first row of each five-row block. A span can include holes,
// e.g. between two contacting limbs, but can never exclude a coupling.
__device__ ContactEndpoints contact_span(int a, int b, int nb,
                                         const BodyProperties *bodies,
                                         SparseWorkspace plan, int width) {
  ContactEndpoints ids{a, b, nb, 0};
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int body = side == 0 ? a : b;
    if (bodies[body].inverse_mass > 0) {
      const int begin = plan.body_offsets[body],
                end = plan.body_offsets[body + 1];
      if (begin < end) {
        ids.first = min(ids.first, plan.endpoints[begin] / 2);
        ids.end = max(ids.end, plan.endpoints[end - 1] / 2 + width);
      }
    }
  }
  if (ids.end == 0) {
    ids.first = 0;
  }
  return ids;
}

// When a contact has one moving endpoint, only that body contributes
// to the matrix. Keep its signed row and angular response together.
struct ContactResponse {
  Vector angular, linear, response;
  double inverse_mass;
  int body;
};

// A speculative failure stays local to this world. Only the definitive
// solve can invalidate the step for the entire group.
__device__ void reject_contact(ContactSolveReport &report, int *failure) {
  if (failure) {
    atomicExch(failure, 1);
  } else {
    report.used_fallback = true;
  }
}

__device__ bool matching_history(const ContactWorkspace &ws, std::size_t world,
                                 const ContactSolveReport &report) {
  return ws.previous && ws.previous[world].rows == report.rows &&
         ws.previous[world].cones == report.cones;
}

__host__ __device__ __forceinline__ bool
use_mixed_contact_solver(const ContactWorkspace &ws,
                         const ContactSolverOptions &options) {
  if (!options.mixed_elimination ||
      options.precision == ContactPrecision::FP64) {
    return false;
  }
  return options.precision == ContactPrecision::Mixed ||
         options.tolerance >= 1e-5 || ws.prefer_deferred;
}

// Evaluate H z - b in FP64, both for the predictor's starting point and
// for verification of the final, unshifted physical impulses.
__device__ __forceinline__ double contact_residual(
    int lane, int nb, int n, std::size_t base, const double *z,
    const ContactEndpoints *spans, const double *matrix,
    const JointWorkspace &jw, const ContactWorkspace &ws,
    const Vector *velocity = nullptr) {
  const int m = n - nb;
  const double *h = ws.matrix + base * ws.stride + lane;
  double v = -ws.rhs[base + lane];
  // Verify against the original coefficients. Sparse terms contain
  // both endpoints of every physical pair and exclude all factor fill.
  if (lane < nb) {
    if (velocity) {
      // Use the original FP64 axes and physical impulse response.
      // The FP32 joint matrix must never certify its own solution.
      const auto &ref = jw.refinement;
      const auto *jac = ref.angular + 2 * nb * std::size_t(blockIdx.x);
      const double s = ws.scale[base + lane];
      v += s * hinge_velocity(ref, nb, jac, velocity, lane);
      if constexpr (hinge_rows == 6) {
        // z holds scaled impulses.
        v += s * row_compliance(jw, lane, blockIdx.x) * (s * z[lane]);
      }
    } else {
      const auto plan = jw.sparse;
      const auto row = plan.residual_rows[lane];
      for (int i = row.first; i < row.end; i += residual_stride) {
        const auto t = plan.terms[i];
        v += matrix[t.slot] * z[t.other];
      }
    }
    for (int j = 0; j < m; ++j) {
      if (lane >= spans[j].first && lane < spans[j].end) {
        v += h[(nb + j) * ws.stride] * z[nb + j];
      }
    }
  } else {
    const auto span = spans[lane - nb];
    for (int j = span.first; j < span.end; ++j) {
      v += ws.matrix[(base + lane) * ws.stride + j] * z[j];
    }
    for (int j = nb; j < n; ++j) {
      v += h[j * ws.stride] * z[j];
    }
  }
  return v;
}

// The compact predictor reserves 11-24 rows beyond the joint block.
// Its reduced system and RHS occupy m*(m+1) entries starting at row
// nb, leaving the last row free. Only the subsequent FP64 pass may
// overwrite that row, after the prediction has already been checked.
__device__ double *predicted_load(const ContactWorkspace &ws, std::size_t world) {
  return ws.factor + ((world + 1) * ws.stride - 1) * ws.stride;
}

// Prepared batches reuse the same body predictions, joint Jacobians and
// sparse matrix as a joint-only step. Each contact adds only its incident
// joint coefficients and the contact-contact triangle.
template <bool prepared, int threads = lanes, bool predict_delta = false>
__global__ void RAPIDE_CONTACT_BOUND(threads)
assemble_contacts(const BodyProperties *bodies, int body_count,
                  const JointRow *joints, int nb, const double *state,
                  const double *forces, std::size_t worlds, Vector gravity,
                  double dt, DeviceContactBatch input,
                  ContactSolverOptions options, ContactWorkspace ws,
                  JointWorkspace jw, int *failure) {
  const bool sparse = prepared || jw.sparse.wave_count != 0;
  const auto &drives = jw.drives;
  // Prepared assembly already produced the scaled, packed joint block.
  const int pair_count = sparse && !prepared ? jw.pair_count : 0;
  const std::size_t world = blockIdx.x, base = world * ws.stride;
  const int thread = threadIdx.x;
  const std::size_t state_count = worlds * body_count;
  if (ws.only && !ws.only[world]) {
    return;
  }
  __shared__ int invalid, nc, n, cones, longest;
  __shared__ double scale[threads];
  extern __shared__ ContactResponse moving[];

  auto &report = ws.reports[world];
  const bool compact_prediction =
      predict_delta && jw.sparse.serial_rows == serial_long;
  __shared__ bool extrapolate;
  if (thread == 0) {
    if (compact_prediction) {
      // Avoid carrying a sudden impact into the next prediction.
      extrapolate = ws.older_valid && matching_history(ws, world, report) &&
                    report.rows > 0 && report.iterations <= 4 &&
                    ws.previous[world].iterations <= 4;
    }
    invalid = input.status[world] != 0;
    nc = input.counts[world];
    cones = 0;
    longest = 0;
    const bool counted = nc >= 0 && nc <= input.capacity;
    if (!counted || nc > ws.stride - nb) {
      invalid = 1;
    }
    report.status = 1;
    report.rows = report.contacts = report.iterations = 0;
    report.inner_iterations = 0;
    // Let the host say how many rows a world with too many contacts needs.
    // Friction is unknown until the contacts are read: count one row each.
    if (counted && invalid && !input.status[world]) {
      report.contacts = nc;
      report.rows = nb + nc;
    }
    report.cones = report.eliminated_joints = false;
    report.used_mixed_precision = report.used_fallback = false;
    report.accepted_fallback = false;
    report.saturated_drives = false;
    report.primal_error = report.dual_error = report.feasibility_error = 0;
    report.complementarity_error = report.friction_error = report.penalty = 0;
    report.inner_residual = 0;
  }
  if (compact_prediction) {
    __syncthreads();
    // Each lane reads its own old impulse before clearing that slot.
    if (thread < ws.stride) {
      if (ws.previous) {
        const double last = ws.previous[world].impulses[thread];
        const double delta = extrapolate ? last - report.impulses[thread] : 0.;
        predicted_load(ws, world)[thread] = last + delta;
      } else {
        predicted_load(ws, world)[thread] = 0.;
      }
    }
  }
  // Clear the entire report, including slots from a larger manifold.
  for (int r = thread; r < lanes; r += threads) {
    report.impulses[r] = 0;
  }
  __syncthreads();
  if (invalid) {
    if (thread == 0) {
      atomicExch(failure, 1);
    }
    return;
  }
  bool moving_pair = false;
  unsigned touched = 0;
  for (int i = thread; i < nc; i += threads) {
    const auto &c = input.contacts[world * input.capacity + i];
    if (c.a < 0 || c.b < 0 || c.a >= body_count || c.b >= body_count ||
        c.a == c.b || !finite(c.point) || !finite(c.normal) || !finite(c.gap) ||
        !finite(c.friction) || c.friction < 0 || c.friction > 1e6 ||
        fabs(c.normal.squared_norm() - 1) > 1e-5) {
      atomicExch(&invalid, 1);
    } else if (bodies[c.a].inverse_mass == 0 && bodies[c.b].inverse_mass == 0) {
      atomicExch(&invalid, 1);
    } else if (prepared && bodies[c.a].inverse_mass > 0 &&
               bodies[c.b].inverse_mass > 0) {
      moving_pair = true;
    }
    if constexpr (prepared) {
      touched |= (1u << (c.a & 31)) | (1u << (c.b & 31));
    }
    if (c.friction > 0) {
      atomicExch(&cones, 1);
    }
  }
  // Only skip a body's scan when absence is certain. IDs sharing a bit
  // still get exact endpoint checks. Larger lists span multiple warps.
  if (prepared && thread < warp_rows) {
#if __CUDA_ARCH__ >= 800
    touched = __reduce_or_sync(full_warp, touched);
#else
    touched = ~0u;
#endif
    if (thread == 0) {
      ws.body_mask[world] = nc <= warp_rows ? touched : ~0u;
    }
  }
  const bool two_sided = __syncthreads_or(moving_pair);
  if (thread == 0) {
    n = nb + nc * (cones ? 3 : 1);
    if (n > ws.stride) {
      invalid = 1;
    }
    report.rows = n;
    report.contacts = nc;
    report.cones = cones != 0;
  }
  __syncthreads();
  if (invalid) {
    if (thread == 0) {
      atomicExch(failure, 1);
    }
    return;
  }
  // Keep a small contact set in the final warp. Otherwise the hinge
  // count can split the contact work across two partially active warps.
  constexpr int joint_lanes = threads - warp_rows;
  const bool compact = prepared && n - nb <= warp_rows;
  const bool one_body = prepared && n - nb <= reduced_rows && !two_sided;
  const int lane = !compact || thread < nb
                       ? thread
                       : (thread < joint_lanes ? n : nb + thread - joint_lanes);
  double rhs = 0., diagonal = 0.;
  if (prepared && lane < nb) {
    const auto i = world * nb + lane;
    diagonal = jw.scale[i];
    rhs = jw.rhs[i];
    if (!(diagonal > 0) || !finite(diagonal) || !finite(rhs)) {
      atomicExch(&invalid, 1);
    }
  } else if (lane < n) {
    JointRow id{};
    RowValues row{};
    if (!prepared && lane < nb) {
      id = joints[lane];
      row = assemble_row(id,
                         load_state(state, state_count, id.a * worlds + world),
                         load_state(state, state_count, id.b * worlds + world));
    } else {
      const int i = (lane - nb) / (cones ? 3 : 1);
      const int component = cones ? (lane - nb) % 3 : 0;
      const auto &c = input.contacts[world * input.capacity + i];
      id.a = c.a;
      id.b = c.b;
      const auto a = load_state(state, state_count, c.a * worlds + world);
      const auto b = load_state(state, state_count, c.b * worlds + world);
      const Vector normal = c.normal * (1 / sqrt(c.normal.squared_norm()));
      Vector direction = normal;
      if (component) {
        Vector t = (fabs(normal.z) < .9 ? Vector{0, 0, 1} : Vector{0, 1, 0})
                       .cross(normal);
        t = t * (1 / sqrt(t.squared_norm()));
        direction = component == 1 ? t : normal.cross(t);
      }
      row.linear_a = direction * -1;
      row.linear_b = direction;
      row.angular_a = a.orientation.conjugate().rotate(
                          (c.point - a.position).cross(direction)) *
                      -1;
      row.angular_b = b.orientation.conjugate().rotate(
          (c.point - b.position).cross(direction));
      row.residual = component == 0 ? c.gap : 0;
    }
    ContactEndpoints endpoints{id.a, id.b, 0, nb};
    if constexpr (prepared) {
      endpoints = contact_span(id.a, id.b, nb, bodies, jw.sparse,
                               jw.revolute_only ? hinge_rows : 1);
      atomicMax(&longest, endpoints.end - endpoints.first);
    }
    ws.ids[base + lane] = endpoints;
    ws.rows[base + lane] = row;
    const auto ia = id.a * worlds + world, ib = id.b * worlds + world;
    auto a = load_state(state, state_count, ia);
    auto b = load_state(state, state_count, ib);
    // Armature resists the change from the rate before this step's forces.
    const double rate = dot(row.angular_a, a.omega) + dot(row.angular_b, b.omega) +
                        dot(row.linear_a, a.velocity) + dot(row.linear_b, b.velocity);
    if constexpr (!prepared) {
      a = predict(bodies[id.a], a, load_force(forces, state_count, ia), gravity,
                  dt);
      b = predict(bodies[id.b], b, load_force(forces, state_count, ib), gravity,
                  dt);
    }
    rhs = -dot(row.angular_a, a.omega) - dot(row.linear_a, a.velocity) -
          dot(row.angular_b, b.omega) - dot(row.linear_b, b.velocity);
    double compliance = 0.;
    const int drive = lane < nb ? drives.find(lane) : -1;
    if (drive >= 0) {
      compliance = 1 / drives.stiffness(drive, world);
      rhs += drives.bias(drive, row.residual, rate, world, worlds);
    } else if (lane < nb) {
      rhs -= options.joint_baumgarte * row.residual / dt;
    } else if (!cones || (lane - nb) % 3 == 0) {
      rhs -= (options.contact_baumgarte *
                  fmin(row.residual + options.position_slop, 0.) +
              fmax(row.residual - options.position_slop, 0.)) /
             dt;
    }
    if (one_body) {
      const bool left = bodies[id.a].inverse_mass > 0;
      const int body = left ? id.a : id.b;
      const auto w = left ? row.angular_a : row.angular_b;
      const auto v = left ? row.linear_a : row.linear_b;
      const auto u = bodies[body].inverse_inertia * w;
      const double inv = bodies[body].inverse_mass;
      moving[lane - nb] = {w, v, u, inv, body};
      diagonal = dot(w, u) + inv * dot(v, v);
    } else {
      diagonal = delassus(id, row, id, row, bodies) + compliance;
    }
    if (!finite(rhs) || !finite(diagonal) || diagonal < 0) {
      atomicExch(&invalid, 1);
    }
  }
  if (compact) {
    if (cones && thread >= joint_lanes) {
      // Every lane participates, including padding after the last triplet.
      const int first = lane < n ? (thread - joint_lanes) / 3 * 3 : 0;
      const double a = __shfl_sync(full_warp, diagonal, first);
      const double b = __shfl_sync(full_warp, diagonal, first + 1);
      const double c = __shfl_sync(full_warp, diagonal, first + 2);
      diagonal = fmax(a, fmax(b, c));
    }
  } else {
    if (lane < n) {
      scale[lane] = diagonal;
    }
    __syncthreads();
    if (cones && lane >= nb && lane < n && (lane - nb) % 3 == 0) {
      const double d = fmax(scale[lane], fmax(scale[lane + 1], scale[lane + 2]));
      scale[lane] = scale[lane + 1] = scale[lane + 2] = d;
    }
    __syncthreads();
    if (lane < n) {
      diagonal = scale[lane];
    }
  }
  if (lane < n) {
    if (!prepared || lane >= nb) {
      diagonal = diagonal > 0 ? 1 / sqrt(diagonal) : 1;
    }
    scale[lane] = diagonal;
    ws.rhs[base + lane] = rhs * diagonal;
    ws.scale[base + lane] = diagonal;
  }
  __syncthreads();
  double *h = ws.matrix + world * ws.stride * ws.stride;
  // With a sparse joint plan, visit only packed joint pairs and the
  // contact border. Structural zeros of the joint block are fixed for
  // the whole batch. Contact spans can change on every step.
  const int skip = sparse ? nb : 0;
  const int tail = n - skip;
  // Pad spans within this world to the longest incident range. Empty
  // spans have no work. Outside the range, both triangles are implicit zero.
  const int pitch = prepared ? longest : skip;
  const int border = tail * pitch;
  const int entries = pair_count + border + tail * (tail + 1) / 2;
  for (int entry = thread; entry < entries; entry += threads) {
    int r, c;
    if (entry < pair_count) {
      const int pair = jw.pairs[entry];
      r = pair % max_joint_rows;
      c = pair / max_joint_rows;
    } else if (entry < pair_count + border) {
      r = nb + (entry - pair_count) / pitch;
      c = (entry - pair_count) % pitch;
      if constexpr (prepared) {
        const auto span = ws.ids[base + r];
        c += span.first;
        if (c >= span.end) {
          continue;
        }
      }
    } else {
      // Lower triangles of rows r and tail-1-r have tail+1 entries together.
      const int i = entry - pair_count - border;
      const int first = i / (tail + 1), index = i % (tail + 1);
      r = skip + (index <= first ? first : tail - 1 - first);
      c = skip + (index <= first ? index : tail - index);
    }
    double w;
    if (one_body && c < nb && jw.revolute_only &&
        (ws.prefer_deferred || use_mixed_contact_solver(ws, options))) {
      // Apply inverse inertia once per contact direction. A span between
      // two incident hinges can also contain unrelated rows.
      const auto &a = moving[r - nb];
      const auto &joint = joints[c];
      const bool right = joint.b == a.body;
      w = 0.;
      if (right || joint.a == a.body) {
        const auto *jac = jw.refinement.angular;
        const auto axis = jac ? jac[2 * nb * world + c + (right ? nb : 0)]
                              : jw.jacobian.load(world, c, right);
        const int local = c % hinge_rows;
        const double linear = local < 3 ? component(a.linear, local) : 0.;
        w = dot(a.response, axis) + a.inverse_mass * (right ? linear : -linear);
      }
    } else if (prepared && c < nb) {
      RowValues axis;
      if (jw.refinement.angular) {
        const auto *jac = jw.refinement.angular + 2 * world * nb;
        const auto v = basis(c % hinge_rows);
        axis = {jac[c], v * -1., jac[nb + c], v, 0.};
      } else {
        axis = jw.jacobian.expand(world, c, jw.revolute_only ? 0 : nb,
                                  hinge_rows);
      }
      const auto &joint = joints[c];
      const ContactEndpoints id{joint.a, joint.b, 0, nb};
      w = delassus(ws.ids[base + r], ws.rows[base + r], id, axis, bodies);
    } else if (one_body) {
      const auto &a = moving[r - nb], &b = moving[c - nb];
      w = 0.;
      if (a.body == b.body) {
        w = dot(a.angular, b.response) + b.inverse_mass * dot(a.linear, b.linear);
      }
    } else {
      w = delassus(ws.ids[base + r], ws.rows[base + r], ws.ids[base + c],
                   ws.rows[base + c], bodies);
      if (r == c && r < nb && drives.find(r) >= 0) {
        w += 1 / drives.stiffness(drives.find(r), world);
      }
    }
    const double value = scale[r] * scale[c] * w;
    h[r * ws.stride + c] = value;
    // Reduced solves only need the contact-by-joint triangle. A fallback
    // fills its transpose in expand_joints before running full ADMM.
    if (!prepared || c >= nb) {
      h[c * ws.stride + r] = value;
    }
    if (!finite(value)) {
      atomicExch(&invalid, 1);
    }
  }
  __syncthreads();
  if (prepared && predict_delta && !invalid) {
    const bool matched = matching_history(ws, world, report);
    if (matched) {
      // Solve H dz = b - H z0. Form z0 with today's scales, reusing shared
      // storage after the last matrix write. Keep the original RHS intact.
      const auto *prior = compact_prediction ? predicted_load(ws, world)
                                             : ws.previous[world].impulses;
      __shared__ Vector velocity[2 * max_response_bodies];
      if (jw.refinement.angular) {
        const auto *jac = jw.refinement.angular + 2 * world * nb;
        hinge_body_response(jw, nb, jac, prior, velocity);
      }
      if (thread < n) {
        scale[thread] = prior[thread] / scale[thread];
      }
      __syncthreads();
      if (thread < n) {
        ws.impulses[base + thread] = -contact_residual(
            thread, nb, n, base, scale, ws.ids + base + nb,
            jw.matrix + world * jw.pair_count, jw, ws,
            jw.refinement.angular ? velocity : nullptr);
      }
    } else if (thread < n) {
      // Cold / changing-contact world: solve H z = b directly in FP32.
      ws.impulses[base + thread] = ws.rhs[base + thread];
    }
  }
  if (thread == 0) {
    report.status = invalid ? 2 : 0;
    if (invalid) {
      atomicExch(failure, 1);
    }
  }
}

struct PhysicalErrors {
  double feasibility, complementarity, friction;
};

__device__ PhysicalErrors physical_errors(int nb, int n, bool cones, double mu,
                                          ContactFrictionModel model,
                                          const double *residual,
                                          const double *impulses,
                                          double scale) {
  const int lane = threadIdx.x;
  const double impulse = lane < n ? impulses[lane] * scale : 0.;
  double feasibility = 0, complementarity = 0, friction = 0;
  if (lane < nb) {
    feasibility = fabs(residual[lane]);
  } else if (lane < n && !cones) {
    feasibility = fmax(0., -residual[lane]);
    complementarity = fabs(impulse * residual[lane]);
  } else if (lane < n && (lane - nb) % 3 == 0) {
    const Vector p =
        Vector{impulse, impulses[lane + 1] * scale, impulses[lane + 2] * scale};
    Vector v{residual[lane], residual[lane + 1], residual[lane + 2]};
    if (model == ContactFrictionModel::Coulomb) {
      v.x += mu * hypot(v.y, v.z);
    }
    feasibility = fmax(0., mu * hypot(v.y, v.z) - v.x);
    complementarity = fabs(dot(p, v));
    const auto e = p - cone(p - v, mu);
    friction = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
  }
  return {feasibility, complementarity, friction};
}

#include "rapide/gpu/contact_schur.cuh"
#include "rapide/gpu/contact_low_rank.cuh"

// Predict the impulse on a subset of a reduced friction system. A small
// shift stabilizes redundant rows without masking weak load transfers.
// It affects only this guess. ADMM keeps its own proximal shift.
__device__ double predict_sticking(const double *h, double *l, int n,
                                   int stride, int pitch, double rhs,
                                   bool normal, double mu, bool loaded,
                                   double fallback, bool compact_prediction) {
  // The mixed hinge projection can perturb nearly dependent directions
  // by more than the usual shift. Stabilize the change from the last
  // load so that a larger shift does not bias the guess toward zero.
  // Once points have lifted, the larger shift can mask the remaining
  // load transfer. Use the ordinary shift for partial support.
  const bool full_support =
      compact_prediction && !__any_sync(full_warp, normal && !loaded);
  const double shift = full_support ? 1e-5 : 1e-9;
  const double center = compact_prediction ? fallback : 0.;
  unsigned active = __ballot_sync(full_warp, loaded);
  // Speculative points can be present for several steps before impact.
  // If none carried load and a normal is closing, try the full set.
  if (!active && __any_sync(full_warp, normal && rhs > 0.)) {
    active = __ballot_sync(full_warp, threadIdx.x < n);
  }
  // Bound the cost of changing support before returning the last impulse.
  for (int attempt = 0; attempt < 8 && active; ++attempt) {
    if (!factor_system<warp_rows>(h, l, n, stride, pitch, shift, active)) {
      break;
    }
    // Refine once using the active residual of the unshifted equations.
    double y = warp_solve(rhs + shift * center, l, n, pitch);
    y += warp_solve(shift * (y - center), l, n, pitch);
    if (!__all_sync(full_warp, finite(y))) {
      break;
    }
    const double t1 = __shfl_down_sync(full_warp, y, 1);
    const double t2 = __shfl_down_sync(full_warp, y, 2);
    unsigned open = __ballot_sync(full_warp, normal && y < 0.);
    const unsigned outside =
        __ballot_sync(full_warp, normal && hypot(t1, t2) > mu * y);
    if (!(open | outside)) {
      return y;
    }
    // Releasing one point can put the others back in compression.
    // Remove only the most tensile scaled normal, breaking ties by slot.
    if (open) {
      const double peak = warp_max(normal ? -y : 0.);
      const unsigned worst = __ballot_sync(full_warp, normal && -y == peak);
      open = worst & -worst;
    }
    // Each normal is followed by its two tangents. If all points are
    // in compression, release just the tangents outside their cones.
    const unsigned points = open ? open : outside;
    active &= ~(open | (points << 1) | (points << 2));
    // Finish every lane's backward reads before overwriting the factor.
    __syncwarp();
  }
  return fallback;
}

// Along a constant drift, the feasible interval of a sticking point
// ends at its first cone boundary. Ignore points already on the boundary.
__device__ double first_slip(double z, double dz, bool normal, double mu,
                             double margin) {
  const double t1 = __shfl_down_sync(full_warp, z, 1);
  const double t2 = __shfl_down_sync(full_warp, z, 2);
  const double d1 = __shfl_down_sync(full_warp, dz, 1);
  const double d2 = __shfl_down_sync(full_warp, dz, 2);
  constexpr double bound = 1e6;
  double lo = 0., hi = bound;
  if (normal && mu * z - hypot(t1, t2) > margin) {
    for (int i = 0; i < 48; ++i) {
      const double a = .5 * (lo + hi);
      if (mu * (z + a * dz) >= hypot(t1 + a * d1, t2 + a * d2)) {
        lo = a;
      } else {
        hi = a;
      }
    }
  }
  const double limit = -warp_max(-hi);
  return limit < bound ? limit : 0.;
}

// Compare impulses and unscaled duals at the same point in successive
// penalty cycles. Each lane owns one component of the reduced system.
struct ContactHistory {
  double impulse = 0., multiplier = 0., dz = 0., dy = 0.;

  // Return true when a predicted change of contact regime ends the cycles.
  __device__ bool update(int elapsed, double &x, double *z, double *dual,
                         double rho, bool normal, double mu) {
    const int lane = threadIdx.x;
    const double y = rho * dual[lane];
    const double step_z = z[lane] - impulse, step_y = y - multiplier;
    impulse = z[lane];
    multiplier = y;
    // Every third sample, minimize the norm of the predicted change
    // along the secant through the previous two changes. Bound the
    // extrapolation and project the resulting guess back onto the cones.
    if (elapsed % 150 == 100) {
      const double a = step_z - dz, b = step_y - dy;
      const double num = warp_sum(step_z * a + step_y * b);
      const double den = warp_sum(a * a + b * b);
      // Nearly identical changes give an ill-conditioned secant. After
      // the first three samples, try moving to the first slip instead.
      const double drift = warp_sum(step_z * step_z + step_y * step_y);
      double slip = 0.;
      if (elapsed >= 250 && den < 1e-12 * drift && finite(drift)) {
        const double size = warp_sum(impulse * impulse + y * y);
        slip = first_slip(impulse, step_z, normal, mu, 1e-12 * sqrt(size));
      }
      const double secant = den > 0. ? fmin(25., fmax(0., -num / den)) : 0.;
      const double alpha = slip > 0. ? slip : secant;
      const double next_z = z[lane] + alpha * step_z;
      const double next_u = (y + alpha * step_y) / rho;
      if (__all_sync(full_warp, finite(next_z) && finite(next_u))) {
        z[lane] = next_z;
        dual[lane] = next_u;
        __syncwarp();
        if (normal) {
          const auto p = cone({z[lane], z[lane + 1], z[lane + 2]}, mu);
          z[lane] = p.x;
          z[lane + 1] = p.y;
          z[lane + 2] = p.z;
        }
        __syncwarp();
        if (slip > 0.) {
          // Move the proximal reference too. Resume residual balancing
          // while ADMM checks the new load distribution.
          x = next_z;
          return true;
        }
      }
    }
    dz = step_z;
    dy = step_y;
    return false;
  }
};

// Try a semismooth Newton step on the reduced Coulomb equations when
// ADMM stalls. Work in the same scaled triplets as ADMM. Keep the
// iterate private until it solves the local equations. The caller
// refactors after every attempt and checks all physical rows. The
// diagonal shift regularizes redundant rows. Sliding supports need a
// larger shift than grazing impacts, since the slip derivative is
// nonsymmetric and a tiny shift then amplifies the null directions.
template <bool damped>
__device__ __noinline__ bool
refine_grazing(const double *h, double *work, int n, int stride, int pitch,
               double rhs, double mu, double rho, double shift, double &x,
               double *z, double *dual) {
  const int lane = threadIdx.x;
  const int first = lane < n ? lane / 3 * 3 : 0;
  const bool normal = lane == first;
  const double friction = __shfl_sync(full_warp, mu, first);
  double p = z[lane];
  constexpr double sigma = .01;
  auto eval = [&](double pv, double &g_out, double &err_out, double &pn_out,
                  double &u1_out, double &u2_out, double &t_out,
                  double &mag_out, bool &active_out, bool &slip_out) {
    double gv = -rhs;
    for (int j = 0; j < n; ++j) {
      const double pj = __shfl_sync(full_warp, pv, j);
      if (lane < n) {
        gv += h[j * stride + lane] * pj;
      }
    }
    const double pn = __shfl_sync(full_warp, pv, first);
    const double gn = __shfl_sync(full_warp, gv, first);
    const double v = pv - gv / sigma;
    const double b = __shfl_sync(full_warp, v, first + 1);
    const double c = __shfl_sync(full_warp, v, first + 2);
    const double mag = hypot(b, c);
    const bool active = pn > gn / sigma;
    const bool slip = mag > friction * pn && mag > 0.;
    const double u1 = mag > 0. ? b / mag : 0.;
    const double u2 = mag > 0. ? c / mag : 0.;
    const double t = lane == first + 1 ? u1 : u2;
    g_out = gv;
    err_out = !active ? pv : (normal || !slip ? gv : pv - friction * pn * t);
    pn_out = pn;
    u1_out = u1;
    u2_out = u2;
    t_out = t;
    mag_out = mag;
    active_out = active;
    slip_out = slip;
  };
  constexpr int max_steps = damped ? 20 : 12;
  double g = 0., error = 0., pn = 0., u1 = 0., u2 = 0., t = 0., mag = 0.;
  bool active = false, slip = false;
  eval(p, g, error, pn, u1, u2, t, mag, active, slip);
  for (int attempt = 0; attempt <= max_steps; ++attempt) {
    if (!__all_sync(full_warp, finite(error) && finite(p) && finite(g))) {
      return false;
    }
    if (__all_sync(full_warp, lane >= n || fabs(error) < 1e-11)) {
      const double gt1 = __shfl_sync(full_warp, g, first + 1);
      const double gt2 = __shfl_sync(full_warp, g, first + 2);
      const double u = -(g + (normal ? mu * hypot(gt1, gt2) : 0.)) / rho;
      if (!__all_sync(full_warp, finite(u))) {
        return false;
      }
      x = z[lane] = p;
      dual[lane] = u;
      __syncwarp();
      return true;
    }
    if (attempt == max_steps) {
      break;
    }
    // Differentiate the disk projection using du = (I - u u') dv / |v|.
    // A small diagonal shift stabilizes redundant rows in this guess.
    for (int j = 0; j < n; ++j) {
      const double w = lane < n ? h[j * stride + lane] : 0.;
      const double id = lane == j ? 1. : 0.;
      const double dv = id - w / sigma;
      const double dotv = u1 * __shfl_sync(full_warp, dv, first + 1) +
                          u2 * __shfl_sync(full_warp, dv, first + 2);
      double value = active ? w : id;
      if (active && !normal && slip) {
        value = id - friction *
                         ((j == first ? t : 0.) + pn * (dv - t * dotv) / mag);
      }
      work[j * pitch + lane] = value + id * shift;
    }
    // The slip derivative is nonsymmetric. Use Gauss-Jordan on the
    // retired warp factor, abandoning a singular or nonfinite update.
    double delta = -error;
    for (int j = 0; j < n; ++j) {
      const double col = work[j * pitch + lane];
      const double inv = 1. / __shfl_sync(full_warp, col, j);
      if (!finite(inv)) {
        return false;
      }
      if (lane == j) {
        delta *= inv;
      }
      const double pivot = __shfl_sync(full_warp, delta, j);
      if (lane != j) {
        delta -= col * pivot;
      }
      for (int k = j + 1; k < n; ++k) {
        double val = work[k * pitch + lane];
        if (lane == j) {
          val *= inv;
        }
        const double upper = __shfl_sync(full_warp, val, j);
        work[k * pitch + lane] = lane == j ? val : val - col * upper;
      }
    }
    if (!__all_sync(full_warp, lane >= n || finite(delta))) {
      return false;
    }
    if constexpr (!damped) {
      if (lane < n) {
        p += delta;
      }
      eval(p, g, error, pn, u1, u2, t, mag, active, slip);
    } else {
      const double cur_n2 = warp_sum(lane < n ? error * error : 0.);
      double alpha = 1.;
      double p_next = p, g_next = g, e_next = error;
      double pn_next = pn, u1_next = u1, u2_next = u2, t_next = t,
             mag_next = mag;
      bool act_next = active, slip_next = slip;
      for (int ls = 0; ls < 6; ++ls) {
        const double pt = lane < n ? p + alpha * delta : 0.;
        eval(pt, g_next, e_next, pn_next, u1_next, u2_next, t_next, mag_next,
             act_next, slip_next);
        p_next = pt;
        const double try_n2 = warp_sum(lane < n ? e_next * e_next : 0.);
        if (__all_sync(full_warp, finite(e_next) && finite(g_next)) &&
            try_n2 < (1. - 1e-4 * alpha) * cur_n2) {
          break;
        }
        alpha *= .5;
      }
      p = p_next;
      g = g_next;
      error = e_next;
      pn = pn_next;
      u1 = u1_next;
      u2 = u2_next;
      t = t_next;
      mag = mag_next;
      active = act_next;
      slip = slip_next;
    }
  }
  return false;
}

// The same correction for a reduced system wider than a warp, one row per
// lane across the block. The Jacobian and its right-hand side take the
// retired factor's shared storage, n + 1 entries. p and g are shared
// scratch of the block width.
template <bool damped>
__device__ __noinline__ bool
refine_sliding(const double *h, double *pivot, int n, int stride, double rhs,
               double mu, double rho, double shift, double &x, double *z,
               double *dual, double *p, double *g, int *steps = nullptr,
               double sigma = .01, double tolerance = 1e-11, int patience = 0) {
  // Each lane keeps its own row. Only the pivot row is shared.
  double row[reduced_rows + 1];
  const int lane = threadIdx.x;
  const int first = lane < n ? lane / 3 * 3 : 0;
  const bool normal = lane == first;
  __shared__ double sum_warps[reduced_rows / warp_rows];
  auto block_sum = [&](double v) {
    const double s = warp_sum(v);
    if (lane % warp_rows == 0) {
      sum_warps[lane / warp_rows] = s;
    }
    __syncthreads();
    const double total = sum_warps[0] + sum_warps[1] + sum_warps[2];
    __syncthreads();
    return total;
  };
  p[lane] = mu;
  __syncthreads();
  const double friction = p[first];
  __syncthreads();
  auto eval = [&](double pv, double &g_out, double &err_out, double &pn_out,
                  double &u1_out, double &u2_out, double &t_out,
                  double &mag_out, bool &active_out, bool &slip_out) {
    p[lane] = pv;
    __syncthreads();
    double gradient = -rhs;
    if (lane < n) {
      for (int j = 0; j < n; ++j) {
        gradient += h[lane * stride + j] * p[j];
      }
    }
    g[lane] = gradient;
    __syncthreads();
    const double pn = p[first], gn = g[first];
    const double b = p[first + 1] - g[first + 1] / sigma;
    const double c = p[first + 2] - g[first + 2] / sigma;
    const double mag = hypot(b, c);
    const bool active = pn > gn / sigma;
    const bool slip = mag > friction * pn && mag > 0.;
    const double u1 = mag > 0. ? b / mag : 0.;
    const double u2 = mag > 0. ? c / mag : 0.;
    const double t = lane == first + 1 ? u1 : u2;
    g_out = gradient;
    err_out = !active ? pv
                      : (normal || !slip ? gradient : pv - friction * pn * t);
    pn_out = pn;
    u1_out = u1;
    u2_out = u2;
    t_out = t;
    mag_out = mag;
    active_out = active;
    slip_out = slip;
  };
  constexpr int max_steps = damped ? 20 : 12;
  double value = z[lane];
  double gradient = 0., error = 0., pn = 0., u1 = 0., u2 = 0., t = 0., mag = 0.;
  bool active = false, slip = false;
  double start = 0., least = HUGE_VAL;
  eval(value, gradient, error, pn, u1, u2, t, mag, active, slip);
  for (int attempt = 0; attempt <= max_steps; ++attempt) {
    if (!__syncthreads_and(finite(error) && finite(value) && finite(gradient))) {
      return false;
    }
    if (__syncthreads_and(lane >= n || fabs(error) < tolerance)) {
      const double u =
          -(gradient + (normal ? mu * hypot(g[first + 1], g[first + 2]) : 0.)) /
          rho;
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
    // From a poor start the steps cycle among contact regimes. Give up
    // early, since another start or step length costs no more.
    if (patience) {
      const double worst = maximum<reduced_rows>(lane < n ? fabs(error) : 0., pivot);
      start = attempt ? start : worst;
      least = fmin(least, worst);
      if (attempt >= patience && least > .1 * start) {
        break;
      }
    }
    if (steps) {
      ++*steps;
    }
    if (lane < n) {
      for (int j = 0; j < n; ++j) {
        const double w = h[lane * stride + j];
        const double id = lane == j ? 1. : 0.;
        double entry = active ? w : id;
        if (active && !normal && slip) {
          const double dv = id - w / sigma;
          const double dotv =
              u1 * ((first + 1 == j ? 1. : 0.) -
                    h[(first + 1) * stride + j] / sigma) +
              u2 * ((first + 2 == j ? 1. : 0.) -
                    h[(first + 2) * stride + j] / sigma);
          entry = id - friction * ((j == first ? t : 0.) +
                                   pn * (dv - t * dotv) / mag);
        }
        row[j] = entry + id * shift;
      }
      row[n] = -error;
    }
    __syncthreads();
    // Unpivoted Gauss-Jordan. Lane j scales its row, then every other
    // row eliminates column j. A singular pivot abandons the attempt.
    for (int j = 0; j < n; ++j) {
      bool usable = true;
      if (lane == j) {
        const double inv = 1. / row[j];
        usable = finite(inv);
        for (int k = j + 1; k <= n; ++k) {
          pivot[k] = row[k] *= inv;
        }
      }
      if (!__syncthreads_and(usable)) {
        return false;
      }
      if (lane != j && lane < n) {
        const double factor = row[j];
        for (int k = j + 1; k <= n; ++k) {
          row[k] -= factor * pivot[k];
        }
      }
      __syncthreads();
    }
    const double delta = lane < n ? row[n] : 0.;
    if (!__syncthreads_and(lane >= n || finite(delta))) {
      return false;
    }
    if constexpr (!damped) {
      if (lane < n) {
        value += delta;
      }
      eval(value, gradient, error, pn, u1, u2, t, mag, active, slip);
    } else {
      const double cur_n2 = block_sum(lane < n ? error * error : 0.);
      double alpha = 1.;
      double v_next = value, g_next = gradient, e_next = error;
      double pn_next = pn, u1_next = u1, u2_next = u2, t_next = t,
             mag_next = mag;
      bool act_next = active, slip_next = slip;
      for (int ls = 0; ls < 6; ++ls) {
        const double vt = lane < n ? value + alpha * delta : 0.;
        eval(vt, g_next, e_next, pn_next, u1_next, u2_next, t_next, mag_next,
             act_next, slip_next);
        v_next = vt;
        const double try_n2 = block_sum(lane < n ? e_next * e_next : 0.);
        if (__syncthreads_and(lane >= n || (finite(e_next) && finite(g_next))) &&
            try_n2 < (1. - 1e-4 * alpha) * cur_n2) {
          break;
        }
        alpha *= .5;
      }
      value = v_next;
      gradient = g_next;
      error = e_next;
      pn = pn_next;
      u1 = u1_next;
      u2 = u2_next;
      t = t_next;
      mag = mag_next;
      active = act_next;
      slip = slip_next;
    }
  }
  return false;
}

// Rows of the inverse of a packed factor. Every lane solves for its own
// column, so this needs no barriers. One matrix product with one barrier
// then replaces two triangular solves with a barrier at each pivot.
__device__ __noinline__ void invert_packed(const double *l, int n,
                                           double *inverse, int pitch) {
  const int lane = threadIdx.x;
  if (lane < n) {
    double y[reduced_rows];
    for (int i = 0; i < n; ++i) {
      double v = i == lane ? 1. : 0.;
      for (int j = lane; j < i; ++j) {
        v -= l[lower<reduced_rows>(i, j, 0)] * y[j];
      }
      y[i] = i < lane ? 0. : v / l[lower<reduced_rows>(i, i, 0)];
    }
    for (int i = n - 1; i >= 0; --i) {
      double v = y[i];
      for (int j = i + 1; j < n; ++j) {
        v -= l[lower<reduced_rows>(j, i, 0)] * y[j];
      }
      y[i] = v / l[lower<reduced_rows>(i, i, 0)];
    }
    for (int i = 0; i < n; ++i) {
      inverse[lane * pitch + i] = y[i];
    }
  }
  __syncthreads();
}

__device__ double solve_packed(const double *l, int n, double v,
                               double *scratch) {
  const int lane = threadIdx.x;
  for (int k = 0; k < n; ++k) {
    if (lane == k) {
      scratch[k] = v /= l[lower<reduced_rows>(k, k, 0)];
    }
    __syncthreads();
    if (lane > k && lane < n) {
      v -= l[lower<reduced_rows>(lane, k, 0)] * scratch[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    if (lane == k) {
      scratch[k] = v /= l[lower<reduced_rows>(k, k, 0)];
    }
    __syncthreads();
    if (lane < k) {
      v -= l[lower<reduced_rows>(k, lane, 0)] * scratch[k];
    }
  }
  return v;
}

// predict_sticking for up to 96 rows. Return false without a set of points
// that all stick. guess then holds the last estimate, clipped to the cones.
__device__ __noinline__ bool predict_support(const double *h, double *l, int n,
                                             int stride, double rhs, bool normal,
                                             double mu, bool loaded,
                                             double &guess, double *y,
                                             double *scratch) {
  const int lane = threadIdx.x;
  __shared__ bool active[reduced_rows];
  constexpr double shift = 1e-9;
  if (!__syncthreads_or(loaded)) {
    if (!__syncthreads_or(normal && rhs > 0.)) {
      return false;
    }
    loaded = lane < n;
  }
  active[lane] = loaded;
  __syncthreads();
  for (int attempt = 0; attempt < 8; ++attempt) {
    if (!cholesky<reduced_rows>(h, l, n, stride, 0, shift, active)) {
      return false;
    }
    const bool on = active[lane];
    double v = solve_packed(l, n, on ? rhs : 0., scratch);
    v += solve_packed(l, n, on ? shift * v : 0., scratch);
    y[lane] = v;
    if (!__syncthreads_and(finite(v))) {
      return false;
    }
    const double slack =
        normal && on ? mu * v - hypot(y[lane + 1], y[lane + 2]) : 0.;
    const double peak = maximum<reduced_rows>(normal && on ? -v : 0., scratch);
    if (peak <= 0. && __syncthreads_and(slack >= 0.)) {
      guess = v;
      return true;
    }
    if (normal) {
      const auto p = cone({v, y[lane + 1], y[lane + 2]}, mu);
      scratch[lane] = p.x;
      scratch[lane + 1] = p.y;
      scratch[lane + 2] = p.z;
    }
    __syncthreads();
    guess = lane < n ? scratch[lane] : 0.;
    // Release the most tensile points, or else the tangents that slip.
    if (normal && on) {
      if (peak > 0.) {
        if (-v >= .999 * peak) {
          active[lane] = active[lane + 1] = active[lane + 2] = false;
        }
      } else if (slack < 0.) {
        active[lane + 1] = active[lane + 2] = false;
      }
    }
    __syncthreads();
    if (!__syncthreads_or(active[lane])) {
      return false;
    }
  }
  return false;
}

// Route by active rows on the device. A world reserving 96 rows may only
// need a handful this step. Each specialization owns disjoint worlds.
template <int width, bool predict_delta = false>
__global__ void RAPIDE_CONTACT_BOUND(width)
solve_contacts(int nb, DeviceContactBatch input, ContactSolverOptions options,
               ContactWorkspace ws, int *failure, bool compact_prediction = false,
               DriveInput drives = {}) {
  const std::size_t world = blockIdx.x;
  const int lane = threadIdx.x;
  if (ws.only && !ws.only[world]) {
    return;
  }
  auto &report = ws.reports[world];
  if (ws.coupled && ws.coupled[world]) {
    return;
  }
  const int offset = report.eliminated_joints ? nb : 0;
  const bool reduced = offset || ws.reduced;
  const auto base = world * ws.stride + offset;
  const int n = report.rows - offset;
  nb -= offset;
  constexpr bool small = width == warp_rows;
  constexpr bool wide = width == reduced_rows;
  const int active_width =
      n <= warp_rows ? warp_rows
                     : (!nb && n <= reduced_rows ? reduced_rows : lanes);
  if (active_width != width || report.status || report.used_mixed_precision) {
    return;
  }
  const bool cones = report.cones;
  const double proximal = cones ? 1e-6 : 0;
  const double *h =
      offset ? ws.factor + base * ws.stride : ws.matrix + base * ws.stride;
  // Odd pitch avoids shared-memory bank conflicts in column accesses.
  constexpr int padded = warp_rows + 1;
  constexpr int storage = small ? warp_rows * padded
                                : (wide ? width * (width + 1) / 2 : 1);
  __shared__ double local_factor[storage];
  double *l = small || wide ? local_factor
                            : ws.factor + world * ws.stride * ws.stride;
  const int pitch = small ? padded : ws.stride;
  // A warp consumes one column at a time. The reduced block is stored
  // column-major with its RHS last. A full small matrix is symmetric.
  const int stride = small && offset ? n : ws.stride;
  __shared__ double z[width], dual[width], residual[width], scratch[width];
  const double scale = lane < n ? ws.scale[base + lane] : 1.;
  const int rhs_index = small ? n * n + lane : lane * stride + n;
  double rhs =
      lane < n ? (offset ? h[rhs_index] : ws.rhs[base + lane]) : 0.;
  const bool normal = cones && lane >= nb && lane < n && (lane - nb) % 3 == 0;
  const double mu =
      normal ? input.contacts[world * input.capacity + (lane - nb) / 3].friction
             : 0.;
  // Scaled impulse bound of an effort-limited drive row. Such a row
  // holds only while its impulse is inside the bound.
  double bound = HUGE_VAL;
  if (drives.bounded && !offset && lane < nb && drives.find(lane) >= 0) {
    bound = drives.dt * drives.gains[drives.find(lane)].limit / scale;
  }
  constexpr bool can_compress = !small;
  __shared__ double sums[can_compress ? width / warp_rows * max_rank : 1];
  __shared__ double core_storage[can_compress && !wide
                                     ? max_rank * (max_rank + 1)
                                     : 1];
  // The low-rank solve needs no large factor, so the wide block's is free.
  double *core = wide ? local_factor : core_storage;
  double basis[can_compress ? max_rank : 1];
  int rank = 0;
  // Space for a dense n * (n + 1) matrix outside shared memory: the whole
  // factor when no joints were eliminated, else the end of the rows that
  // hold the reduced system.
  double *dense = nullptr;
  if constexpr (wide) {
    if (ws.reduced && n < ws.stride) {
      dense = ws.factor + base * ws.stride;
    }
  }
  if constexpr (can_compress) {
    if (!nb && !dense) {
      rank = low_rank_basis<width>(h, n, stride, !wide && offset, basis, sums,
                                   scratch);
    }
    // The full block's factor would overwrite an eliminated system.
    if (!wide && offset && !rank) {
      if (lane == 0) {
        report.status = 2;
        reject_contact(report, failure);
      }
      return;
    }
  }
  double x = 0, rho = options.penalty, u = 0;
  bool seeded = false;
  if constexpr (small) {
    const bool matched = matching_history(ws, world, report);
    // On first impact there is no usable load pattern. Try all points
    // once, subject to the same cone screen and ADMM acceptance tests.
    const bool fresh =
        (ws.prefer_deferred || use_mixed_contact_solver(ws, options)) &&
        reduced && cones && !matched;
    if (n > nb && (matched || fresh)) {
      bool unloaded = false;
      double guess =
          matched && lane < n ? ws.previous[world].impulses[offset + lane] / scale
                              : 0.;
      if constexpr (predict_delta) {
        if (matched) {
          const double origin =
              compact_prediction && lane < n
                  ? predicted_load(ws, world)[offset + lane] / scale
                  : guess;
          // Project absolute contact impulses, never their differences.
          // The reduced RHS for dz needs S z0 added back for ADMM.
          for (int j = 0; j < n; ++j) {
            const double prior = __shfl_sync(full_warp, origin, j);
            if (lane < n) {
              rhs += h[j * stride + lane] * prior;
            }
          }
        }
      }
      if (fresh || (reduced && cones && matched &&
                    ws.previous[world].eliminated_joints)) {
        // Carry useful penalty reductions across steps. Avoid inheriting
        // the very small shifts used late in a redundant contact solve.
        if (matched) {
          rho = fmin(rho, fmax(1e-4, ws.previous[world].penalty));
        }
        const bool loaded =
            lane < n &&
            (fresh || ws.previous[world].impulses[offset + 3 * (lane / 3)] > 0.);
        unloaded = !__any_sync(full_warp, loaded);
        guess = predict_sticking(h, l, n, stride, pitch, rhs, normal, mu, loaded,
                                  guess, predict_delta && compact_prediction && matched);
      }
      // Compute the scaled dual from the current stationarity equation.
      // Reordering or changing contacts can make an old impulse useless.
      // Test the ADMM fixed point against the new cones before reusing it.
      double gradient = -rhs;
      for (int j = 0; j < n; ++j) {
        const double zj = __shfl_sync(full_warp, guess, j);
        if (lane < n) {
          gradient += h[j * stride + lane] * zj;
        }
      }
      const double v1 = __shfl_down_sync(full_warp, gradient, 1);
      const double v2 = __shfl_down_sync(full_warp, gradient, 2);
      if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
        gradient += mu * hypot(v1, v2);
      }
      const double candidate = guess - gradient / rho;
      const double t1 = __shfl_down_sync(full_warp, candidate, 1);
      const double t2 = __shfl_down_sync(full_warp, candidate, 2);
      const double p1 = __shfl_down_sync(full_warp, guess, 1);
      const double p2 = __shfl_down_sync(full_warp, guess, 2);
      double error = 0;
      if (normal) {
        const auto diff = cone({candidate, t1, t2}, mu) - Vector{guess, p1, p2};
        error = fmax(fabs(diff.x), fmax(fabs(diff.y), fabs(diff.z)));
      } else if (lane < nb || (!cones && lane < n)) {
        error = fabs((lane < nb ? candidate : fmax(0., candidate)) - guess);
      }
      // This relative bound only selects an initializer. Every step must
      // still satisfy all of the original physical stopping tests below.
      // Without a prior load a plausible sticking estimate can send
      // a sliding impact down a slow path. Only seed if the projection
      // already meets the consensus and dual-change tolerances.
      const double limit = unloaded
                               ? fmin(options.impulse_tolerance / scale,
                                      options.tolerance * scale / rho)
                               : .01 * warp_max(fabs(guess));
      seeded = __all_sync(full_warp, finite(candidate) && error <= limit);
      if (seeded) {
        x = guess;
        u = -gradient / rho;
      }
    }
    // Try a sticking solution before starting ADMM. This is a guess only.
    // A sliding or separating contact, singular breakdown or a large residual
    // discards the entire guess. ADMM still checks the full physical problem.
    if (!seeded && options.sticking_predictor && n > nb) {
      const auto cg =
          warp_cg(h, n, 1, stride, rhs, scale, .1 * options.tolerance, 8);
      const double t1 = __shfl_down_sync(full_warp, cg.x, 1);
      const double t2 = __shfl_down_sync(full_warp, cg.x, 2);
      bool admissible = cg.converged;
      if (normal) {
        admissible &= cg.x >= 0 && hypot(t1, t2) <= mu * cg.x;
      } else if (!cones && lane >= nb && lane < n) {
        admissible &= cg.x >= 0;
      }
      if (__all_sync(full_warp, admissible)) {
        x = cg.x;
      }
    }
  }
  if constexpr (can_compress) {
    // Evaluate the same fixed-point test across the block. Triplets
    // may straddle warp boundaries. Never carry over a stale dual.
    if ((wide || rank) && ws.previous && (!offset || ws.previous[world].eliminated_joints) &&
        ws.previous[world].rows == report.rows &&
        ws.previous[world].cones == cones) {
      const auto &last = ws.previous[world];
      rho = fmin(rho, fmax(1e-4, last.penalty));
      const double guess = lane < n ? last.impulses[offset + lane] / scale : 0.;
      z[lane] = guess;
      __syncthreads();
      double gradient = -rhs;
      if (lane < n) {
        for (int j = 0; j < n; ++j) {
          gradient += h[lane * ws.stride + j] * z[j];
        }
      }
      residual[lane] = gradient;
      __syncthreads();
      if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
        gradient += mu * hypot(residual[lane + 1], residual[lane + 2]);
      }
      const double v = guess - gradient / rho;
      dual[lane] = v;
      __syncthreads();
      double error = 0.;
      if (normal) {
        const auto d = cone({v, dual[lane + 1], dual[lane + 2]}, mu) -
                       Vector{guess, z[lane + 1], z[lane + 2]};
        error = fmax(fabs(d.x), fmax(fabs(d.y), fabs(d.z)));
      } else if (!cones) {
        error = fabs(fmax(0., v) - guess);
      }
      const double limit = .01 * maximum<width>(fabs(guess), scratch);
      seeded = __syncthreads_and(finite(v) && error <= limit);
      if (seeded) {
        x = guess;
        u = -gradient / rho;
      }
    }
  }
  if constexpr (wide && !predict_delta) {
    // Look for a set of sticking points, then for a sliding solution near
    // it or near the last step's impulses. ADMM checks either in full.
    if (dense && cones &&
        options.friction_model == ContactFrictionModel::Coulomb) {
      const bool matched = matching_history(ws, world, report);
      const auto *last = matched ? ws.previous[world].impulses + offset : nullptr;
      if (matched) {
        rho = fmin(rho, fmax(1e-4, ws.previous[world].penalty));
      }
      const double old = matched && lane < n ? last[lane] / scale : 0.;
      const bool loaded = lane < n && (!matched || last[lane / 3 * 3] > 0.);
      double guess = old;
      const bool plausible = seeded;
      const double held = x, pull = u;
      seeded = false;
      int steps = 0;
      const auto newton = [&](double from) {
        for (double sigma : {1., .01}) {
          if (!seeded) {
            z[lane] = from;
            dual[lane] = 0;
            __syncthreads();
            seeded = refine_sliding<false>(h, l, n, stride, rhs, mu, rho, 1e-7,
                                           x, z, dual, scratch, residual, &steps,
                                           sigma, 1e-9, 3);
          }
        }
        if (seeded) {
          u = dual[lane];
        }
      };
      if (matched) {
        newton(old);
      }
      const bool sticks =
          !seeded && predict_support(h, l, n, stride, rhs, normal, mu, loaded,
                                     guess, residual, scratch);
      if (sticks) {
        z[lane] = guess;
        __syncthreads();
        double gradient = -rhs;
        for (int j = 0; lane < n && j < n; ++j) {
          gradient += h[lane * stride + j] * z[j];
        }
        residual[lane] = gradient;
        __syncthreads();
        if (normal) {
          gradient += mu * hypot(residual[lane + 1], residual[lane + 2]);
        }
        // An open point must separate and a loaded one must not move.
        const double v = guess - gradient / rho;
        dual[lane] = v;
        __syncthreads();
        double error = 0.;
        if (normal) {
          const auto d = cone({v, dual[lane + 1], dual[lane + 2]}, mu) -
                         Vector{guess, z[lane + 1], z[lane + 2]};
          error = fmax(fabs(d.x), fmax(fabs(d.y), fabs(d.z)));
        }
        const double limit = .01 * maximum<width>(fabs(guess), scratch);
        seeded = __syncthreads_and(finite(v) && error <= limit);
        if (seeded) {
          x = guess;
          u = -gradient / rho;
        }
      }
      if (!seeded) {
        newton(guess);
      }
      if (lane == 0) {
        report.inner_iterations = steps;
      }
      if (!seeded) {
        x = plausible ? held : old;
        u = plausible ? pull : 0;
        seeded = plausible;
      }
    }
  }
  z[lane] = x;
  dual[lane] = u;
  __syncthreads();
  if (lane == 0) {
    report.status = 3;
  }
  ContactHistory history;
  bool grazing = false;
  bool transfer = false;
  bool need_factor = true;
  bool exact = false; // x = z and the dual solve the shifted system
  double best_z = 0;
  double best_pe = 0, best_de = 0, best_fe = 0, best_ce = 0, best_fre = 0;
  __shared__ double best_phys;
  __shared__ int take_best;
  if (lane == 0) {
    best_phys = HUGE_VAL;
  }
  __syncthreads();
  constexpr int passes = predict_delta ? 1 : 2;
  // The penalty schedule below is tuned to finish common contact patterns
  // early, but on redundant supports its restarts can settle into a cycle
  // that no iteration budget ends. A solve that exhausts its budget gets a
  // second one from zero with residual balancing alone, which does converge
  // on those. A rejected FP32 trial is retried in FP64 instead.
  for (int pass = 0; pass < passes; ++pass) {
  const bool plain = pass > 0;
  if (plain) {
    x = 0;
    rho = 1;
    z[lane] = dual[lane] = 0;
    seeded = grazing = transfer = false;
    need_factor = true;
    __syncthreads();
  }
  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    // With the stationarity dual above, x = z already solves the first
    // shifted system. Project and check it before spending time factoring.
    // An approximate CG seed must still go through the linear solve.
    const bool reuse = (seeded && iteration == 1) || exact;
    exact = false;
    if (need_factor && !reuse) {
      bool factored = false;
      if (rank && !dense) {
        factored = factor_low_rank<width>(basis, rank, rho + proximal, core, sums);
      } else {
        factored = factor_system<width>(h, l, n, stride, pitch, rho + proximal);
      }
      if (!factored) {
        if (lane == 0) {
          report.status = 2;
          reject_contact(report, failure);
        }
        return;
      }
      need_factor = false;
      if constexpr (wide) {
        if (dense) {
          invert_packed(l, n, dense, ws.stride);
        }
      }
    }
    double correction = 0;
    if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
      correction = mu * rho * hypot(dual[lane + 1], dual[lane + 2]);
    }
    const double v =
        rhs - correction + proximal * x + rho * (z[lane] - dual[lane]);
    const double previous = z[lane];
    if constexpr (small) {
      if (!reuse) {
        x = warp_solve(v, l, n, pitch);
      }
    } else if (!reuse && dense) {
      residual[lane] = lane < n ? v : 0.;
      __syncthreads();
      x = 0;
      for (int j = 0; lane < n && j < n; ++j) {
        x += dense[lane * ws.stride + j] * residual[j];
      }
      __syncthreads();
    } else if (!reuse && rank) {
      x = solve_low_rank<width>(basis, rank, rho + proximal, core,
                                lane < n ? v : 0., sums);
    } else if (!reuse) {
      // Each pivot broadcasts once. Keep the incomplete dot product in
      // its owning lane, so no second barrier is needed per pivot.
      x = v;
      for (int k = 0; k < n; ++k) {
        if (lane == k) {
          x /= l[lower<width>(k, k, pitch)];
          residual[k] = x;
        }
        __syncthreads();
        if (lane > k && lane < n) {
          x -= l[lower<width>(lane, k, pitch)] * residual[k];
        }
      }
      for (int k = n - 1; k >= 0; --k) {
        if (lane == k) {
          x /= l[lower<width>(k, k, pitch)];
          residual[k] = x;
        }
        __syncthreads();
        if (lane < k) {
          x -= l[lower<width>(k, lane, pitch)] * residual[k];
        }
      }
    }
    z[lane] = fmin(fmax(x + dual[lane], -bound), bound);
    __syncthreads();
    if (lane >= nb && lane < n) {
      if (!cones) {
        z[lane] = fmax(0., z[lane]);
      } else if ((lane - nb) % 3 == 0) {
        const auto p = cone({z[lane], z[lane + 1], z[lane + 2]}, mu);
        z[lane] = p.x;
        z[lane + 1] = p.y;
        z[lane + 2] = p.z;
      }
    }
    __syncthreads();
    const double diff = x - z[lane];
    dual[lane] += diff;
    const double delta = rho * (z[lane] - previous);
    const double primal = fabs(scale * diff), change = fabs(delta / scale);
    const bool bad = !finite(dual[lane]) || !finite(primal) || !finite(change);
    // Consensus and dual change are necessary for acceptance. Defer the
    // physical matrix product and cone checks until both pass, or until
    // failure diagnostics are needed. Never skip a possible stopping point.
    const bool ready = __syncthreads_and(primal <= options.impulse_tolerance &&
                                         change <= options.tolerance);
    const bool invalid = __syncthreads_or(bad);
    const bool sample_best =
        options.fallback_tolerance > 0. && failure != nullptr &&
        iteration >= 25 && iteration % 25 == 0;
    if (ready || sample_best || iteration == options.max_iterations ||
        invalid) {
      bool bad_residual = false;
      if (lane < n) {
        double r = -rhs;
        for (int j = 0; j < n; ++j) {
          r += h[small ? j * stride + lane : lane * stride + j] * z[j];
        }
        residual[lane] = r / scale;
        bad_residual = !finite(r) || !finite(residual[lane]);
      }
      __syncthreads();
      const auto errors = physical_errors(nb, n, cones, mu,
                                          options.friction_model, residual, z,
                                          scale);
      const double complementarity = errors.complementarity;
      const double friction = errors.friction;
      double feasibility = errors.feasibility;
      if (bound < HUGE_VAL) {
        // A saturated row may leave a residual that pushes into its bound.
        const double step = z[lane] - residual[lane] * scale;
        feasibility = fabs(z[lane] - fmin(fmax(step, -bound), bound)) / scale;
      }
      const bool failed =
          __syncthreads_or(invalid || bad_residual || !finite(feasibility) ||
                           !finite(complementarity) || !finite(friction));
      const double pe = maximum<width>(primal, scratch),
                   de = maximum<width>(change, scratch);
      const double fe = maximum<width>(feasibility, scratch),
                   ce = maximum<width>(complementarity, scratch);
      const double fre = maximum<width>(friction, scratch);
      if (lane == 0) {
        report.iterations = iteration + pass * options.max_iterations;
        report.penalty = rho;
        report.primal_error = pe;
        report.dual_error = de;
        report.feasibility_error = fe;
        report.complementarity_error = ce;
        report.friction_error = fre;
      }
      if (failed) {
        if (lane == 0) {
          reject_contact(report, failure);
        }
        return;
      }
      if (pe <= options.impulse_tolerance && de <= options.tolerance &&
          fe <= options.tolerance && ce <= options.tolerance &&
          fre <= options.tolerance) {
        if (lane == 0) {
          report.status = 0;
        }
        if (lane < n) {
          ws.impulses[base + lane] = scale * z[lane];
          report.impulses[offset + lane] = ws.impulses[base + lane];
        }
        return;
      }
      if (options.fallback_tolerance > 0. && failure != nullptr) {
        if (lane == 0) {
          const double phys = fmax(fe, fmax(ce, fre));
          take_best = phys < best_phys ? 1 : 0;
          if (take_best) {
            best_phys = phys;
            best_pe = pe;
            best_de = de;
            best_fe = fe;
            best_ce = ce;
            best_fre = fre;
          }
        }
        __syncthreads();
        if (take_best && lane < n) {
          best_z = z[lane];
        }
        if (pass + 1 == passes && iteration == options.max_iterations &&
            best_phys <= options.fallback_tolerance) {
          if (lane == 0) {
            report.status = 0;
            report.accepted_fallback = true;
            report.iterations = iteration + pass * options.max_iterations;
            report.primal_error = best_pe;
            report.dual_error = best_de;
            report.feasibility_error = best_fe;
            report.complementarity_error = best_ce;
            report.friction_error = best_fre;
          }
          if (lane < n) {
            ws.impulses[base + lane] = scale * best_z;
            report.impulses[offset + lane] = ws.impulses[base + lane];
          }
          return;
        }
      }
    }
    // A reduced sticking contact can already have consensus while the
    // impulse is still changing. Balance twice before the usual cadence
    // so a large initial shift does not dominate these short solves.
    const bool early =
        !plain && reduced && cones && (iteration == 4 || iteration == 8);
    if (early || iteration % 25 == 0) {
      const double rp = maximum<width>(fabs(diff), scratch),
                   rd = maximum<width>(fabs(delta), scratch);
      const double old = rho;
      if constexpr (can_compress) {
        // Newton steps are cheap at low rank and have no limit on points.
        if (rank && cones && iteration % 100 == 0 &&
            iteration < options.max_iterations &&
            options.friction_model == ContactFrictionModel::Coulomb) {
          need_factor = true;
          bool solved = false;
          for (double shift : {1e-7, 1e-6, 1e-5, 1e-4}) {
            solved = solved || refine_low_rank<width>(
                                   basis, rank, n, rhs, mu, rho, shift, core,
                                   sums, x, z, dual, scratch, residual);
          }
          if (solved) {
            continue;
          }
        }
      }
      if constexpr (wide && !predict_delta) {
        // A fallen robot rests on a few sliding points among many that
        // only hover inside the margin, which puts it past a warp. Its
        // redundant sliding pairs trade load too slowly for ADMM alone.
        const bool local = n * (n + 1) <= storage;
        if ((dense || !rank) && !nb && cones &&
            (dense ? iteration % 25 == 0 : iteration >= 200 && iteration % 100 == 0) &&
            iteration < options.max_iterations && (local || dense) &&
            options.friction_model == ContactFrictionModel::Coulomb) {
          // A linked solve keeps its inverse elsewhere.
          need_factor = need_factor || !dense;
          bool solved = false;
          for (double sigma : {1., .01}) {
            solved = solved ||
                     (dense && refine_sliding<false>(
                                   h, l, n, stride, rhs, mu, rho, 1e-7, x, z,
                                   dual, scratch, residual, nullptr, sigma,
                                   1e-9, 3));
          }
          const bool more = !dense || iteration % 100 == 0;
          for (double shift : {1e-7, 1e-6, 1e-5, 1e-4}) {
            solved = solved || !more ? solved :
                     refine_sliding<false>(h, l, n, stride, rhs, mu, rho, shift,
                                           x, z, dual, scratch, residual);
          }
          for (double shift : {1e-7, 1e-6}) {
            solved = solved || !more ? solved :
                     refine_sliding<true>(h, l, n, stride, rhs, mu, rho, shift,
                                          x, z, dual, scratch, residual);
          }
          exact = solved && dense;
          if (solved) {
            continue;
          }
        }
      }
      if (plain) {
        if (rp > 10 * rd) {
          rho = fmin(2 * rho, 1e8);
        } else if (rd > 10 * rp) {
          rho = fmax(rho / 2, 1e-8);
        }
      } else {
      // Give an already loaded contact set one early interval to move
      // load between points. A first impact can have similar residuals
      // but still needs the ordinary penalty to establish contact.
      if (small && reduced && cones && iteration == 100 && ws.previous &&
          options.friction_model == ContactFrictionModel::Coulomb) {
        const auto &last = ws.previous[world];
        if (last.eliminated_joints && last.cones && last.rows == report.rows) {
          transfer = __any_sync(full_warp,
                                normal && last.impulses[offset + lane] > 0.);
        }
      }
      // Slow load transfer among sliding and sticking points can stall
      // even with balanced residuals. Alternate 25 steps of redistribution
      // with 25 steps restoring consensus. No acceptance tests change.
      constexpr int restart = 200;
      if (small && reduced && cones && iteration == restart &&
          options.friction_model == ContactFrictionModel::Coulomb) {
        // Test for a grazing impact on every point. Each triplet shares
        // one row scale. The following step can still be transferring
        // load even though its closing velocity is now much larger.
        const double t1 = __shfl_down_sync(full_warp, rhs, 1);
        const double t2 = __shfl_down_sync(full_warp, rhs, 2);
        const bool shallow = __all_sync(
            full_warp, !normal || (rhs > 0. && mu * hypot(t1, t2) > 10 * rhs));
        grazing =
            shallow || (ws.previous && ws.previous[world].eliminated_joints &&
                        ws.previous[world].iterations >= restart);
      }
      if constexpr (small && !predict_delta) {
        // After 600 iterations try a correction every two penalty cycles.
        // Leave at least one ADMM iteration to verify the new guess.
        const bool late = grazing && iteration >= 600;
        // A sliding support couples the light feet to the whole robot.
        // The reduced system is then too ill-conditioned for ADMM, which
        // can need 1e5 iterations. Try the correction after ADMM has had
        // 25 iterations to find the sliding set, then every 100 from 200.
        // An attempt at 100 disturbs the load transfer of grazing landings.
        const bool sliding =
            !grazing && (reduced || nb == 0) && cones &&
            (iteration == 25 || (iteration >= 200 && iteration % 100 == 0)) &&
            options.friction_model == ContactFrictionModel::Coulomb;
        if ((sliding || (late && iteration % 100 == 0)) &&
            iteration < options.max_iterations) {
          need_factor = true;
          // No one shift suits every support, so try each in turn. A flat
          // foot rolling onto its edge while the other lands leaves half
          // the reduced rows redundant and needs the largest. An arm lying
          // on two rim points needs the one below it. Hold both back until
          // iteration 200: used earlier they pick another of the equivalent
          // load splits on grazing landings, and later steps of those then
          // stall.
          if ((late && refine_grazing<false>(h, l, n, stride, pitch, rhs, mu,
                                             rho, 1e-9, x, z, dual)) ||
              refine_grazing<false>(h, l, n, stride, pitch, rhs, mu, rho, 1e-7,
                                    x, z, dual) ||
              refine_grazing<false>(h, l, n, stride, pitch, rhs, mu, rho, 1e-6,
                                    x, z, dual) ||
              (iteration >= 200 &&
               (refine_grazing<false>(h, l, n, stride, pitch, rhs, mu, rho,
                                      1e-5, x, z, dual) ||
                refine_grazing<false>(h, l, n, stride, pitch, rhs, mu, rho,
                                      1e-4, x, z, dual) ||
                refine_grazing<true>(h, l, n, stride, pitch, rhs, mu, rho, 1e-7,
                                     x, z, dual) ||
                refine_grazing<true>(h, l, n, stride, pitch, rhs, mu, rho, 1e-6,
                                     x, z, dual)))) {
            continue;
          }
        }
      }
      if (grazing) {
        if ((iteration - restart) % 50 == 0) {
          if (history.update(iteration - restart, x, z, dual, rho, normal, mu)) {
            grazing = false;
          }
          rho = 1e-4;
        } else {
          rho = .1;
        }
      } else if ((transfer && iteration == 100) ||
                 (reduced && cones && iteration >= 1200 && iteration % 100 == 0)) {
        // Other persistent mixed contacts can need a brief reduction
        // before they settle. Rebalance normally between these intervals.
        rho = 1e-5;
      } else if ((transfer && iteration == 125) ||
                 (reduced && cones && iteration >= 1200 && iteration % 100 == 25)) {
        rho = .2;
      } else if (rp > 10 * rd) {
        // Always restore consensus first, including during sliding.
        rho = fmin(2 * rho, 1e8);
      } else if (reduced && cones && iteration >= 200 &&
                 rp <= 10 * options.impulse_tolerance &&
                 rd <= 10 * options.tolerance) {
        // Redundant points can have small changes but still fail the
        // friction check. A small shift lets them redistribute load.
        rho = 1e-5;
      } else if (rd > 10 * rp) {
        rho = fmax(rho / (early ? 4. : 2.), 1e-8);
      }
      }
      if (rho != old) {
        if (lane < n) {
          dual[lane] *= old / rho;
        }
        __syncthreads();
        need_factor = true;
      }
    }
  }
  }
  if (lane == 0) {
    reject_contact(report, failure);
  }
}

template <bool grouped>
__global__ void apply_contacts(const BodyProperties *bodies, int body_count,
                               int nb, const double *state,
                               const double *forces, double *next,
                               std::size_t worlds, Vector gravity, double dt,
                               ContactWorkspace ws, JointWorkspace jw,
                               bool prepared, int *failure) {
  if (*failure) {
    return;
  }
  const auto count = worlds * body_count;
  for (std::size_t id = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       id < (grouped ? jw.jacobian.worlds : count);
       id += std::size_t(blockDim.x) * gridDim.x) {
    const auto body = grouped ? blockIdx.y : id / worlds;
    const auto world = grouped ? id : id % worlds, base = world * ws.stride;
    const auto i = grouped ? body * worlds + world : id;
    if (ws.only && !ws.only[world]) {
      continue;
    }
    auto &report = ws.reports[world];
    auto result = prepared ? load_state(next, count, i)
                           : predict(bodies[body], load_state(state, count, i),
                                     load_force(forces, count, i), gravity, dt);
    if (bodies[body].inverse_mass > 0) {
      Vector angular{}, linear{};
      if (prepared) {
        const double *p = ws.impulses + base;
        if (jw.refinement.angular && report.used_mixed_precision) {
          const auto *loads = reinterpret_cast<const Vector *>(
              jw.matrix + world * jw.pair_count);
          angular = loads[body];
          linear = loads[body + body_count];
        } else if (jw.refinement.angular) {
          const auto *jac = jw.refinement.angular + 2 * nb * world;
          accumulate_joint_impulses<true, true>(jw, world, body, nb, p, angular,
                                                linear, jac);
        } else if (jw.revolute_only) {
          accumulate_joint_impulses<true>(jw, world, body, nb, p, angular,
                                          linear);
        } else {
          accumulate_joint_impulses<false>(jw, world, body, nb, p, angular,
                                           linear);
        }
      }
      const bool touched =
          !prepared || (ws.body_mask[world] & (1u << (body & 31)));
      const int end = touched ? report.rows : 0;
      for (int j = prepared ? nb : 0; j < end; ++j) {
        const auto &id = ws.ids[base + j];
        const auto &row = ws.rows[base + j];
        const double impulse = ws.impulses[base + j];
        if (id.a == body) {
          angular = angular + row.angular_a * impulse;
          linear = linear + row.linear_a * impulse;
        }
        if (id.b == body) {
          angular = angular + row.angular_b * impulse;
          linear = linear + row.linear_b * impulse;
        }
      }
      result.omega = result.omega + bodies[body].inverse_inertia * angular;
      result.velocity = result.velocity + linear * bodies[body].inverse_mass;
      result = retract(result, dt);
    }
    if (!finite(result)) {
      atomicExch(failure, 1);
      atomicExch(&report.status, 4);
    }
    store_state(next, count, i, result);
    if (body == 0 && jw.reports && !report.eliminated_joints) {
      JointSolveReport out{};
      out.rank = -1;
      out.iterations = report.iterations;
      out.used_fallback = report.used_fallback;
      for (int j = 0; j < nb; ++j) {
        out.impulses[j] = report.impulses[j];
      }
      out.stabilization_error = report.feasibility_error;
      jw.reports[world] = out;
    }
  }
}

// Update which servos hold an effort limit from the candidate rates, and
// flag the worlds where that set changed and the step must be solved again.
// A free servo is held once its impulse leaves the limit. A held servo is
// released once the servo law asks for less than the limit. rows and
// drives use the layout of the fast pass.
__global__ void check_drive_limits(const JointRow *rows, int count,
                                   DriveInput drives, int body_count,
                                   const double *state, const double *next,
                                   std::size_t worlds, std::size_t active,
                                   ContactWorkspace ws, int *flags,
                                   int *saturated) {
  const std::size_t world = blockIdx.x;
  const std::size_t state_count = worlds * body_count;
  // A world that already failed stays failed. It needs no second solve.
  const bool live = world < active && !ws.reports[world].status;
  bool changed = false, held = false;
  for (int r = threadIdx.x; live && r < count; r += blockDim.x) {
    const int entry = drives.find(r);
    if (entry < 0 || !finite(drives.gains[entry].limit)) {
      continue;
    }
    const auto &g = drives.gains[entry];
    const auto &id = rows[r];
    const auto ia = id.a * worlds + world, ib = id.b * worlds + world;
    const auto row = assemble_row(id, load_state(state, state_count, ia),
                                  load_state(state, state_count, ib));
    const auto a = load_state(next, state_count, ia), b = load_state(next, state_count, ib);
    const double rate = dot(row.angular_a, a.omega) + dot(row.angular_b, b.omega) +
                        dot(row.linear_a, a.velocity) + dot(row.linear_b, b.velocity);
    const double error =
        g.error(row.residual, drives.targets[g.drive * worlds + world]);
    // What the servo law asks for at the candidate rate.
    const double impulse =
        -drives.dt * (g.stiffness * error +
                      (drives.dt * g.stiffness + g.damping) * rate);
    auto &clamp = drives.clamps[g.drive * drives.pitch + world];
    // The margin keeps rounding at the limit from switching a servo back
    // and forth between passes.
    const double bound = drives.dt * g.limit, margin = 1e-7 * bound;
    const int side = impulse > 0 ? 1 : -1;
    const int next_clamp =
        fabs(impulse) > bound + (clamp == side ? -margin : margin) ? side : 0;
    changed |= next_clamp != clamp;
    held |= next_clamp != 0;
    clamp = static_cast<signed char>(next_clamp);
  }
  const bool any = __syncthreads_or(changed);
  const bool holding = __syncthreads_or(held);
  if (threadIdx.x == 0) {
    // Also keep how this pass laid out the world's report.
    flags[world] = any ? 1 | (ws.reports[world].eliminated_joints ? 2 : 0) : 0;
    if (any) {
      atomicAdd(saturated, 1);
    }
    if (live) {
      ws.reports[world].saturated_drives = holding;
    }
  }
}

// Return a bounded solve's report to the row order of the unbounded pass,
// so later steps and the host read one layout. map gives the place of each
// bounded joint row among the fast joint rows.
__global__ void restore_drive_layout(const int *map, int bounded, int fast,
                                     ContactWorkspace ws) {
  const std::size_t world = blockIdx.x;
  auto &report = ws.reports[world];
  if (!ws.only[world] || report.status) {
    return;
  }
  __shared__ double moved[max_constraint_rows];
  const int thread = threadIdx.x, n = report.rows;
  for (int r = thread; r < max_constraint_rows; r += blockDim.x) {
    moved[r] = 0;
  }
  __syncthreads();
  if (thread == 0) {
    for (int r = 0; r < bounded; ++r) {
      moved[map[r]] += report.impulses[r];
    }
  }
  for (int r = bounded + thread; r < n; r += blockDim.x) {
    moved[r - bounded + fast] = report.impulses[r];
  }
  __syncthreads();
  for (int r = thread; r < max_constraint_rows; r += blockDim.x) {
    report.impulses[r] = moved[r];
  }
  if (thread == 0) {
    report.rows = n - bounded + fast;
    report.eliminated_joints = (ws.only[world] & 2) != 0;
    report.saturated_drives = true;
  }
}

// Use one lane per active row. For a small contact set, assembly also
// needs a whole final warp disjoint from the joint rows. The allocation
// stride accounts for full manifolds, even when the active count changes.
template <class Launch>
void launch_contact_rows(int joints, int stride, Launch launch) {
  if (joints + warp_rows <= 96 && stride <= 96) {
    launch.template operator()<96>();
  } else if (stride <= 160 && joints + warp_rows <= 160) {
    launch.template operator()<160>();
  } else {
    launch.template operator()<lanes>();
  }
}

constexpr std::size_t shared_limit = 48 * 1024;

template <bool compact>
void launch_responses(unsigned count, int rows, JointWorkspace jw,
                      ContactWorkspace ws, ContactSolverOptions options,
                      std::size_t bytes, cudaStream_t stream) {
  constexpr int threads = warp_rows * max_branches;
  const auto cached = bytes + jw.pair_count * sizeof(RowIndex);
  if (defer_substitution(rows, jw, ws, options)) {
    if (jw.sparse.serial_rows == serial_long) {
      eliminate_contacts<false, compact, true, serial_long, true>
          <<<count, threads, bytes, stream>>>(rows, jw, ws);
    } else {
      eliminate_contacts<false, compact, true, serial_short, true>
          <<<count, threads, bytes, stream>>>(rows, jw, ws);
    }
  } else if (jw.sparse.forward_paths) {
    // Reserve a lane for the free response in each half warp. The
    // compact path always uses ten columns regardless of capacity.
    static_assert(HingeBasis::columns < warp_rows / 2);
    const int width =
        compact || ws.stride - rows < warp_rows / 2 ? warp_rows / 2 : warp_rows;
    if (jw.sparse.serial_rows == serial_long) {
      eliminate_contacts<false, compact, true, serial_long>
          <<<count, width * max_branches, bytes, stream>>>(rows, jw, ws);
    } else if (jw.sparse.serial_rows == serial_short) {
      eliminate_contacts<false, compact, true, serial_short>
          <<<count, width * max_branches, bytes, stream>>>(rows, jw, ws);
    } else {
      eliminate_contacts<false, compact, true>
          <<<count, width * max_branches, bytes, stream>>>(rows, jw, ws);
    }
  } else if (cached <= shared_limit) {
    eliminate_contacts<true, compact>
        <<<count, threads, cached, stream>>>(rows, jw, ws);
  } else {
    eliminate_contacts<false, compact>
        <<<count, threads, bytes, stream>>>(rows, jw, ws);
  }
}
__device__ __forceinline__ float warp_max_f(float value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(full_warp, value, offset));
  }
  return __shfl_sync(full_warp, value, 0);
}

__device__ __forceinline__ BasicVector<float> cone_f(BasicVector<float> value,
                                                     float mu) {
  const float tangent = hypotf(value.y, value.z);
  if (mu == 0.f) {
    return {fmaxf(0.f, value.x), 0.f, 0.f};
  }
  if (value.x >= 0.f && tangent <= mu * value.x) {
    return value;
  }
  const float normal = (value.x + mu * tangent) / (1.f + mu * mu);
  if (normal <= 0.f) {
    return {0.f, 0.f, 0.f};
  }
  const float k = mu * normal / tangent;
  return {normal, k * value.y, k * value.z};
}

__device__ bool factor_system_f(const float *h, float *l, int n, int stride,
                                int pitch, float shift,
                                unsigned active = full_warp) {
  if (n == 0) {
    return true;
  }
  if (n <= 8) {
    return warp_ldlt<8, float>(h, l, n, stride, pitch, shift, active);
  }
  if (n <= 12) {
    return warp_ldlt<12, float>(h, l, n, stride, pitch, shift, active);
  }
  if (n <= 16) {
    return warp_ldlt<16, float>(h, l, n, stride, pitch, shift, active);
  }
  if (n <= 24) {
    return warp_ldlt<24, float>(h, l, n, stride, pitch, shift, active);
  }
  return warp_ldlt<32, float>(h, l, n, stride, pitch, shift, active);
}

__device__ float predict_sticking_f(const float *h, float *l, int n, int stride,
                                    int pitch, float rhs, bool normal, float mu,
                                    bool loaded, float fallback,
                                    bool compact_prediction) {
  const bool full_support =
      compact_prediction && !__any_sync(full_warp, normal && !loaded);
  const float shift = full_support ? 1e-5f : 1e-6f;
  const float center = compact_prediction ? fallback : 0.f;
  unsigned active = __ballot_sync(full_warp, loaded);
  if (!active && __any_sync(full_warp, normal && rhs > 0.f)) {
    active = __ballot_sync(full_warp, threadIdx.x < n);
  }
  for (int attempt = 0; attempt < 8 && active; ++attempt) {
    if (!factor_system_f(h, l, n, stride, pitch, shift, active)) {
      break;
    }
    float y = warp_solve<float>(rhs + shift * center, l, n, pitch);
    y += warp_solve<float>(shift * (y - center), l, n, pitch);
    if (!__all_sync(full_warp, finite(y))) {
      break;
    }
    const float t1 = __shfl_down_sync(full_warp, y, 1);
    const float t2 = __shfl_down_sync(full_warp, y, 2);
    unsigned open = __ballot_sync(full_warp, normal && y < 0.f);
    const unsigned outside =
        __ballot_sync(full_warp, normal && hypotf(t1, t2) > mu * y);
    if (!(open | outside)) {
      return y;
    }
    if (open) {
      const float peak = warp_max_f(normal ? -y : 0.f);
      const unsigned worst = __ballot_sync(full_warp, normal && -y == peak);
      open = worst & -worst;
    }
    const unsigned points = open ? open : outside;
    active &= ~(open | (points << 1) | (points << 2));
    __syncwarp();
  }
  return fallback;
}

// Speculative FP32 warp ADMM for reduced contact systems (<=32 rows) with
// the Schur complement cached in shared memory. Final uncondensed physical
// verification in recover_contacts remains exact FP64.
__global__ void RAPIDE_CONTACT_BOUND(warp_rows)
solve_contacts_fp32(int nb, DeviceContactBatch input,
                    ContactSolverOptions options, ContactWorkspace ws,
                    bool compact_prediction, float tol_override) {
  const std::size_t world = blockIdx.x;
  const int lane = threadIdx.x;
  if (ws.only && !ws.only[world]) {
    return;
  }
  auto &report = ws.reports[world];
  if (report.status || report.used_mixed_precision || !report.eliminated_joints) {
    return;
  }
  const int offset = nb;
  const int n = report.rows - offset;
  if (n > warp_rows) {
    return;
  }
  if (n == 0) {
    if (lane == 0) {
      report.status = 0;
      report.iterations = 1;
      report.primal_error = 0.;
      report.dual_error = 0.;
    }
    return;
  }
  const auto base = world * ws.stride + offset;
  const bool cones = report.cones;
  const float proximal = cones ? 1e-6f : 0.f;
  const double *h_global = ws.factor + base * ws.stride;
  constexpr int padded = warp_rows + 1;
  __shared__ float hs[warp_rows * padded];
  __shared__ float l[warp_rows * padded];
  __shared__ float z[warp_rows], dual[warp_rows], residual[warp_rows];

  const double scale_d = lane < n ? ws.scale[base + lane] : 1.;
  const float scale = float(scale_d);
  double rhs_d = lane < n ? h_global[n * n + lane] : 0.;
  // Cache reduced Schur block once into shared memory (column-major, padded).
  for (int j = 0; j < n; ++j) {
    if (lane < n) {
      hs[j * padded + lane] = float(h_global[j * n + lane]);
    }
  }
  const bool normal = cones && lane < n && (lane % 3 == 0);
  const float mu =
      normal
          ? float(input.contacts[world * input.capacity + lane / 3].friction)
          : 0.f;

  const bool matched = matching_history(ws, world, report);
  const bool fresh =
      (ws.prefer_deferred || use_mixed_contact_solver(ws, options)) &&
      cones && !matched;
  float x = 0.f, rho = float(options.penalty), u = 0.f;
  bool seeded = false;

  if (matched || fresh) {
    bool unloaded = false;
    double guess_d =
        matched && lane < n ? ws.previous[world].impulses[offset + lane] / scale_d
                            : 0.;
    if (matched) {
      const double origin_d =
          compact_prediction && lane < n
              ? predicted_load(ws, world)[offset + lane] / scale_d
              : guess_d;
      // Add S * z0 back in FP64 once before entering FP32 ADMM.
      for (int j = 0; j < n; ++j) {
        const double prior = __shfl_sync(full_warp, origin_d, j);
        if (lane < n) {
          rhs_d += h_global[j * n + lane] * prior;
        }
      }
    }
    const float rhs_init = float(rhs_d);
    float guess = float(guess_d);
    if (fresh || (cones && matched && ws.previous[world].eliminated_joints)) {
      if (matched) {
        rho = fminf(rho, fmaxf(1e-4f, float(ws.previous[world].penalty)));
      }
      const bool loaded =
          lane < n &&
          (fresh || ws.previous[world].impulses[offset + 3 * (lane / 3)] > 0.);
      unloaded = !__any_sync(full_warp, loaded);
      guess = predict_sticking_f(hs, l, n, padded, padded, rhs_init, normal, mu,
                                 loaded, guess, compact_prediction && matched);
    }
    float gradient = -rhs_init;
    for (int j = 0; j < n; ++j) {
      const float zj = __shfl_sync(full_warp, guess, j);
      if (lane < n) {
        gradient += hs[j * padded + lane] * zj;
      }
    }
    const float v1 = __shfl_down_sync(full_warp, gradient, 1);
    const float v2 = __shfl_down_sync(full_warp, gradient, 2);
    if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
      gradient += mu * hypotf(v1, v2);
    }
    const float candidate = guess - gradient / rho;
    const float t1 = __shfl_down_sync(full_warp, candidate, 1);
    const float t2 = __shfl_down_sync(full_warp, candidate, 2);
    const float p1 = __shfl_down_sync(full_warp, guess, 1);
    const float p2 = __shfl_down_sync(full_warp, guess, 2);
    float error = 0.f;
    if (normal) {
      const auto diff = cone_f({candidate, t1, t2}, mu) -
                        BasicVector<float>{guess, p1, p2};
      error = fmaxf(fabsf(diff.x), fmaxf(fabsf(diff.y), fabsf(diff.z)));
    } else if (!cones && lane < n) {
      error = fabsf(fmaxf(0.f, candidate) - guess);
    }
    const float tol = tol_override > 0.f ? tol_override : float(options.tolerance);
    const float imp_tol =
        tol_override > 0.f ? tol_override : float(options.impulse_tolerance);
    const float limit = unloaded ? fminf(imp_tol / scale, tol * scale / rho)
                                 : .01f * warp_max_f(fabsf(guess));
    seeded = __all_sync(full_warp, finite(candidate) && error <= limit);
    if (seeded) {
      x = guess;
      u = -gradient / rho;
    }
  }
  const float rhs = float(rhs_d);
  const float tol = tol_override > 0.f ? tol_override : float(options.tolerance);
  const float imp_tol =
      tol_override > 0.f ? tol_override : float(options.impulse_tolerance);
  z[lane] = x;
  dual[lane] = u;
  __syncwarp();
  if (lane == 0) {
    report.status = 3;
  }
  bool need_factor = true;
  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    const bool reuse = seeded && iteration == 1;
    if (need_factor && !reuse) {
      if (!factor_system_f(hs, l, n, padded, padded, rho + proximal)) {
        if (lane == 0) {
          report.status = 2;
          report.used_fallback = true;
        }
        return;
      }
      need_factor = false;
    }
    float correction = 0.f;
    if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
      correction = mu * rho * hypotf(dual[lane + 1], dual[lane + 2]);
    }
    const float v =
        rhs - correction + proximal * x + rho * (z[lane] - dual[lane]);
    const float previous = z[lane];
    if (!reuse) {
      x = warp_solve<float>(v, l, n, padded);
    }
    z[lane] = x + dual[lane];
    __syncwarp();
    if (lane < n) {
      if (!cones) {
        z[lane] = fmaxf(0.f, z[lane]);
      } else if (lane % 3 == 0) {
        const auto p = cone_f({z[lane], z[lane + 1], z[lane + 2]}, mu);
        z[lane] = p.x;
        z[lane + 1] = p.y;
        z[lane + 2] = p.z;
      }
    }
    __syncwarp();
    const float diff = x - z[lane];
    dual[lane] += diff;
    const float delta = rho * (z[lane] - previous);
    const float primal = fabsf(scale * diff), change = fabsf(delta / scale);
    const bool bad = !finite(dual[lane]) || !finite(primal) || !finite(change);
    const bool ready =
        __all_sync(full_warp, primal <= imp_tol && change <= tol);
    const bool invalid = __any_sync(full_warp, bad);
    if (ready || iteration == options.max_iterations || invalid) {
      bool bad_residual = false;
      if (lane < n) {
        float r = -rhs;
        for (int j = 0; j < n; ++j) {
          r += hs[j * padded + lane] * z[j];
        }
        residual[lane] = r / scale;
        bad_residual = !finite(r) || !finite(residual[lane]);
      }
      __syncwarp();
      float feasibility = 0.f, complementarity = 0.f, friction = 0.f;
      if (lane < n && !cones) {
        const float impulse = z[lane] * scale;
        feasibility = fmaxf(0.f, -residual[lane]);
        complementarity = fabsf(impulse * residual[lane]);
      } else if (normal) {
        const BasicVector<float> p{z[lane] * scale, z[lane + 1] * scale,
                                   z[lane + 2] * scale};
        BasicVector<float> rv{residual[lane], residual[lane + 1],
                              residual[lane + 2]};
        if (options.friction_model == ContactFrictionModel::Coulomb) {
          rv.x += mu * hypotf(rv.y, rv.z);
        }
        feasibility = fmaxf(0.f, mu * hypotf(rv.y, rv.z) - rv.x);
        complementarity = fabsf(p.x * rv.x + p.y * rv.y + p.z * rv.z);
        const auto e = p - cone_f(p - rv, mu);
        friction = fmaxf(fabsf(e.x), fmaxf(fabsf(e.y), fabsf(e.z)));
      }
      const bool failed = __any_sync(
          full_warp, invalid || bad_residual || !finite(feasibility) ||
                         !finite(complementarity) || !finite(friction));
      const float pe = warp_max_f(primal), de = warp_max_f(change);
      const float fe = warp_max_f(feasibility),
                  ce = warp_max_f(complementarity),
                  fre = warp_max_f(friction);
      if (lane == 0) {
        report.iterations = iteration;
        report.penalty = double(rho);
        report.primal_error = double(pe);
        report.dual_error = double(de);
        report.feasibility_error = double(fe);
        report.complementarity_error = double(ce);
        report.friction_error = double(fre);
      }
      if (failed) {
        if (lane == 0) {
          report.used_fallback = true;
        }
        return;
      }
      if (pe <= imp_tol && de <= tol && fe <= tol && ce <= tol && fre <= tol) {
        if (lane == 0) {
          report.status = 0;
        }
        if (lane < n) {
          const double imp = scale_d * double(z[lane]);
          ws.impulses[base + lane] = imp;
          report.impulses[offset + lane] = imp;
        }
        return;
      }
    }
    const bool early = cones && (iteration == 4 || iteration == 8);
    if (early || iteration % 25 == 0) {
      const float rp = warp_max_f(fabsf(diff));
      const float rd = warp_max_f(fabsf(delta));
      const float old = rho;
      if (rp > 10.f * rd) {
        rho = fminf(2.f * rho, 1e6f);
      } else if (rd > 10.f * rp) {
        rho = fmaxf(rho * .5f, 1e-4f);
      }
      if (rho != old) {
        dual[lane] *= old / rho;
        need_factor = true;
      }
    }
  }
  if (lane == 0) {
    report.used_fallback = true;
  }
}

// Fast Pass-2 refinement contact solve in delta coordinates (dz_c ~ 1e-5)
// around Pass 1's solution z_c^(1). Stage 1 attempts a 1-shot FP32 active-set
// linear solve (0 ADMM iterations for sticking/open contacts). Stage 2 runs
// delta-shifted FP32 warp ADMM with FP64 dual/RHS cancellation for sliding
// contacts so both sticking and sliding converge cleanly to exact 1e-8.
__global__ void RAPIDE_CONTACT_BOUND(warp_rows)
solve_contacts_refine_fp32(int nb, DeviceContactBatch input,
                           ContactSolverOptions options, ContactWorkspace ws) {
  const std::size_t world = blockIdx.x;
  const int lane = threadIdx.x;
  if (ws.only && !ws.only[world]) {
    return;
  }
  auto &report = ws.reports[world];
  if (report.status || report.used_mixed_precision || !report.eliminated_joints) {
    return;
  }
  const int offset = nb;
  const int n = report.rows - offset;
  if (n > warp_rows) {
    return;
  }
  if (n == 0) {
    if (lane == 0) {
      report.status = 0;
      report.iterations = 1;
      report.primal_error = 0.;
      report.dual_error = 0.;
    }
    return;
  }
  const auto base = world * ws.stride + offset;
  const bool cones = report.cones;
  const float proximal = cones ? 1e-6f : 0.f;
  const double *h_global = ws.factor + base * ws.stride;
  constexpr int padded = warp_rows + 1;
  __shared__ float hs[warp_rows * padded];
  __shared__ float l[warp_rows * padded];
  __shared__ float dz_s[warp_rows];
  __shared__ double dual_d[warp_rows], z_abs[warp_rows], res_d[warp_rows];

  const double scale_d = lane < n ? ws.scale[base + lane] : 1.;
  const double origin_d =
      lane < n ? predicted_load(ws, world)[offset + lane] / scale_d : 0.;
  const double r_red_d = lane < n ? h_global[n * n + lane] : 0.;
  for (int j = 0; j < n; ++j) {
    if (lane < n) {
      hs[j * padded + lane] = float(h_global[j * n + lane]);
    }
  }
  const bool normal = cones && lane < n && (lane % 3 == 0);
  const double mu_d =
      normal ? input.contacts[world * input.capacity + lane / 3].friction : 0.;

  // Stage 1: 1-shot FP32 active-set solve when no contact is sliding/grazing.
  {
    bool sliding = false;
    bool active_lane = false;
    if (cones) {
      const double p_t1 = __shfl_down_sync(full_warp, origin_d, 1);
      const double p_t2 = __shfl_down_sync(full_warp, origin_d, 2);
      if (normal) {
        if (origin_d > 0.) {
          const double tang = hypot(p_t1, p_t2);
          if (tang < 0.999 * mu_d * origin_d) {
            active_lane = true;
          } else {
            sliding = true;
          }
        }
      }
    } else if (lane < n && origin_d > 0.) {
      active_lane = true;
    }
    if (!__any_sync(full_warp, sliding)) {
      unsigned active = __ballot_sync(full_warp, active_lane);
      if (cones) {
        active |= (active << 1) | (active << 2);
      }
      float dz = 0.f;
      bool factored = true;
      if (active) {
        // Use 1e-5f so redundant flat-sole manifolds (zero eigenvalues with
        // FP32 noise ~1e-6) stay positive definite. Since ||dz|| ~ 1e-5, the
        // shift bias is ~1e-10 << 1e-8 without amplifying null-space modes.
        constexpr float shift = 1e-5f;
        factored = factor_system_f(hs, l, n, padded, padded, shift, active);
        if (factored) {
          dz = warp_solve<float>(float(r_red_d), l, n, padded);
          if (!(active & (1u << lane))) {
            dz = 0.f;
          }
        }
      }
      if (factored && __all_sync(full_warp, finite(dz))) {
        dz_s[lane] = dz;
        z_abs[lane] = origin_d + double(dz);
        __syncwarp();
        double r = -r_red_d;
        if (lane < n) {
          for (int j = 0; j < n; ++j) {
            r += double(hs[j * padded + lane]) * double(dz_s[j]);
          }
          res_d[lane] = r / scale_d;
        } else {
          res_d[lane] = 0.;
        }
        __syncwarp();
        const auto errors = physical_errors(0, n, cones, mu_d,
                                            options.friction_model, res_d,
                                            z_abs, scale_d);
        const bool ok = __all_sync(
            full_warp,
            finite(z_abs[lane]) && finite(res_d[lane]) &&
                errors.feasibility <= options.tolerance &&
                errors.complementarity <= options.tolerance &&
                errors.friction <= options.tolerance);
        if (ok) {
          if (lane == 0) {
            report.status = 0;
            report.iterations += 1;
            report.primal_error = 0.;
            report.dual_error = 0.;
          }
          if (lane < n) {
            const double imp = scale_d * z_abs[lane];
            ws.impulses[base + lane] = imp;
            report.impulses[offset + lane] = imp;
          }
          return;
        }
      }
    }
  }

  // Stage 2: Delta-shifted FP32 ADMM with FP64 dual/RHS cancellation.
  float rho = fminf(1.f, fmaxf(1e-3f, float(report.penalty > 0. ? report.penalty : 1.)));
  float dx = 0.f;
  dz_s[lane] = 0.f;
  z_abs[lane] = origin_d;
  // Seed dual from Pass 1's stationarity equation at dz = 0.
  {
    double grad = -r_red_d;
    const double v1 = __shfl_down_sync(full_warp, grad, 1);
    const double v2 = __shfl_down_sync(full_warp, grad, 2);
    if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
      grad += mu_d * hypot(v1, v2);
    }
    const double u0 = -grad / double(rho);
    dual_d[lane] = __all_sync(full_warp, finite(u0)) ? u0 : 0.;
  }
  __syncwarp();
  if (lane == 0) {
    report.status = 3;
  }
  bool need_factor = true;
  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    if (need_factor) {
      if (!factor_system_f(hs, l, n, padded, padded, rho + proximal)) {
        if (lane == 0) {
          report.status = 2;
          report.used_fallback = true;
        }
        return;
      }
      need_factor = false;
    }
    double correction = 0.;
    if (normal && options.friction_model == ContactFrictionModel::Coulomb) {
      correction = mu_d * double(rho) * hypot(dual_d[lane + 1], dual_d[lane + 2]);
    }
    const float v = float(r_red_d - correction + double(proximal * dx) +
                          double(rho) * (double(dz_s[lane]) - dual_d[lane]));
    const double prev_z = z_abs[lane];
    dx = warp_solve<float>(v, l, n, padded);
    const double trial_z = origin_d + double(dx) + dual_d[lane];
    z_abs[lane] = trial_z;
    __syncwarp();
    if (lane < n) {
      if (!cones) {
        z_abs[lane] = fmax(0., z_abs[lane]);
      } else if (lane % 3 == 0) {
        const auto p = cone({z_abs[lane], z_abs[lane + 1], z_abs[lane + 2]}, mu_d);
        z_abs[lane] = p.x;
        z_abs[lane + 1] = p.y;
        z_abs[lane + 2] = p.z;
      }
    }
    __syncwarp();
    const double new_dz = z_abs[lane] - origin_d;
    dz_s[lane] = float(new_dz);
    const double diff = (origin_d + double(dx)) - z_abs[lane];
    dual_d[lane] += diff;
    const double delta = double(rho) * (z_abs[lane] - prev_z);
    const double primal = fabs(scale_d * diff);
    const double change = fabs(delta / scale_d);
    const bool bad = !finite(dual_d[lane]) || !finite(primal) || !finite(change);
    const bool ready = __all_sync(full_warp, primal <= options.impulse_tolerance &&
                                                 change <= options.tolerance);
    const bool invalid = __any_sync(full_warp, bad);
    if (ready || iteration == options.max_iterations || invalid) {
      bool bad_residual = false;
      if (lane < n) {
        double r = -r_red_d;
        for (int j = 0; j < n; ++j) {
          r += double(hs[j * padded + lane]) * double(dz_s[j]);
        }
        res_d[lane] = r / scale_d;
        bad_residual = !finite(r) || !finite(res_d[lane]);
      } else {
        res_d[lane] = 0.;
      }
      __syncwarp();
      const auto errors = physical_errors(0, n, cones, mu_d,
                                          options.friction_model, res_d, z_abs,
                                          scale_d);
      const bool failed = __any_sync(
          full_warp, invalid || bad_residual || !finite(errors.feasibility) ||
                         !finite(errors.complementarity) ||
                         !finite(errors.friction));
      const double pe = warp_max(primal), de = warp_max(change);
      const double fe = warp_max(errors.feasibility),
                   ce = warp_max(errors.complementarity),
                   fre = warp_max(errors.friction);
      if (lane == 0) {
        report.iterations += iteration;
        report.penalty = double(rho);
        report.primal_error = pe;
        report.dual_error = de;
        report.feasibility_error = fe;
        report.complementarity_error = ce;
        report.friction_error = fre;
      }
      if (failed) {
        if (lane == 0) {
          report.used_fallback = true;
        }
        return;
      }
      if (pe <= options.impulse_tolerance && de <= options.tolerance &&
          fe <= options.tolerance && ce <= options.tolerance &&
          fre <= options.tolerance) {
        if (lane == 0) {
          report.status = 0;
        }
        if (lane < n) {
          const double imp = scale_d * z_abs[lane];
          ws.impulses[base + lane] = imp;
          report.impulses[offset + lane] = imp;
        }
        return;
      }
    }
    const bool early = cones && (iteration == 4 || iteration == 8);
    if (early || iteration % 25 == 0) {
      const double rp = warp_max(fabs(diff));
      const double rd = warp_max(fabs(delta));
      const float old = rho;
      if (rp > 10. * rd) {
        rho = fminf(2.f * rho, 1e6f);
      } else if (rd > 10. * rp) {
        rho = fmaxf(rho * .5f, 1e-4f);
      }
      if (rho != old) {
        dual_d[lane] *= double(old) / double(rho);
        need_factor = true;
      }
    }
  }
  if (lane == 0) {
    report.used_fallback = true;
  }
}

} // namespace

cudaError_t launch_drive_limits(const JointRow *rows, int count,
                                DriveInput drives, int body_count,
                                const double *state, const double *next,
                                std::size_t worlds, std::size_t active,
                                ContactWorkspace ws, int *flags, int *saturated,
                                cudaStream_t stream) {
  check_drive_limits<<<static_cast<unsigned>(active), 128, 0, stream>>>(
      rows, count, drives, body_count, state, next, worlds, active, ws, flags,
      saturated);
  return cudaGetLastError();
}

cudaError_t launch_drive_layout(const int *map, int bounded, int fast,
                                std::size_t active, ContactWorkspace ws,
                                cudaStream_t stream) {
  restore_drive_layout<<<static_cast<unsigned>(active), 128, 0, stream>>>(
      map, bounded, fast, ws);
  return cudaGetLastError();
}

cudaError_t launch_contact_step(
    const BodyProperties *bodies, int body_count, const JointRow *joints,
    int joint_rows, const double *state, const double *forces, double *next,
    std::size_t worlds, Vector gravity, double dt, DeviceContactBatch contacts,
    ContactSolverOptions options, ContactWorkspace ws, JointWorkspace jw,
    int *failure, cudaStream_t stream, cudaEvent_t *events, int &event_count) {
  event_count = 0;
  const auto &drives = jw.drives;
  if (drives.bounded) {
    // A bounded row cannot be eliminated with the hard joint rows.
    options.eliminate_joints = false;
  }
  const auto mark = [&]() {
    return events ? cudaEventRecord(events[event_count++], stream) : cudaSuccess;
  };
  cudaError_t status;
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  // State and force fields retain the original pitch. Scratch and inputs
  // start at the group's first world and all grid indices are local.
  const auto count = static_cast<unsigned>(
      jw.sparse.columns ? jw.jacobian.worlds : worlds);
  const int columns = std::min(ws.stride - joint_rows, warp_rows);
  const auto entries = jw.pair_count + joint_rows * (columns + 1);
  const auto bytes = entries * sizeof(double);
  const bool recovering = ws.stage == ContactWorkspace::Stage::Recover;
  const bool eliminate = options.eliminate_joints && joint_rows > 0 &&
                         jw.sparse.wave_count && (wide_joints || bytes <= shared_limit);
  const bool use_mixed = use_mixed_contact_solver(ws, options);
  const bool use_fast_refine = use_mixed && options.tolerance < 1e-5;
  // Use direct columns for small systems. With a 25/30-row tail the
  // factor kernel checks for a compact contact basis in each world.
  const bool compact_prediction =
      jw.sparse.serial_rows == serial_long && jw.revolute_only &&
      (columns > HingeBasis::columns || (use_mixed && columns > 0)) &&
      columns <= 24;
  const bool deferred = defer_substitution(joint_rows, jw, ws, options);
  const bool predict_delta =
      use_mixed && eliminate && deferred &&
      ((jw.sparse.serial_rows == serial_short && columns <= 12) ||
       compact_prediction);
  if (eliminate) {
    jw.sparse.scale_matrix = true;
    jw.sparse.paired_contacts =
        (ws.prefer_deferred || use_mixed) && jw.revolute_only;
    // FP32 assembly requires a world-major hinge Jacobian. The factor's
    // scratch must also hold two FP64 load vectors per body after recovery.
    if (predict_delta && jw.revolute_only && body_count <= max_response_bodies &&
        jw.pair_count >= 6 * body_count) {
      jw.refinement = {reinterpret_cast<Vector *>(jw.jacobian.data), bodies,
                       joints, body_count};
    }
  }
  if (eliminate && !recovering) {
    JointSolverOptions config;
    config.baumgarte_factor = options.joint_baumgarte;
    status = launch_joint_system(bodies, joints, joint_rows, state, forces,
                                 next, worlds * body_count, worlds, gravity, dt,
                                 config, jw, stream);
    if (status != cudaSuccess) {
      return status;
    }
    const auto shared = std::min(ws.stride - joint_rows, reduced_rows) *
                        sizeof(ContactResponse);
    launch_contact_rows(joint_rows, ws.stride, [&]<int threads>() {
      if (predict_delta) {
        assemble_contacts<true, threads, true><<<count, threads, shared, stream>>>(
            bodies, body_count, joints, joint_rows, next, forces, worlds, gravity,
            dt, contacts, options, ws, jw, failure);
      } else {
        assemble_contacts<true, threads><<<count, threads, shared, stream>>>(
            bodies, body_count, joints, joint_rows, next, forces, worlds, gravity,
            dt, contacts, options, ws, jw, failure);
      }
    });
  } else if (!recovering) {
    // The packed joint pairs omit couplings with appended drive rows.
    auto dense = jw;
    if (drives.bounded) {
      dense.sparse.wave_count = 0;
    }
    assemble_contacts<false><<<count, lanes, 0, stream>>>(
        bodies, body_count, joints, joint_rows, state, forces, worlds, gravity,
        dt, contacts, options, ws, dense, failure);
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if (eliminate && !recovering) {
    const auto factor_bytes = (jw.pair_count + joint_rows) * sizeof(double);
    if (predict_delta) {
      // Bound wasted work on hard impacts. The FP64 fallback below skips
      // every world that passes exact FP64 verification in recover_contacts.
      auto trial = options;
      trial.max_iterations = std::min(200, trial.max_iterations);
      const auto float_bytes = (jw.pair_count + joint_rows) * sizeof(float);
      factor_contact_joints<float><<<count, warp_rows, float_bytes, stream>>>(
          joint_rows, jw, ws, nullptr, reduced_rows, /*allow_cold=*/true);
      constexpr int workers = warp_rows * max_branches;
      if (compact_prediction) {
        const auto basis_bytes =
            float_bytes + joint_rows * HingeBasis::columns * sizeof(float);
        eliminate_contacts<false, true, true, serial_long, true, float>
            <<<count, workers, basis_bytes, stream>>>(joint_rows, jw, ws);
      } else {
        eliminate_contacts<false, false, true, serial_short, true, float>
            <<<count, workers, entries * sizeof(float), stream>>>(
                joint_rows, jw, ws);
      }
      if ((status = mark()) != cudaSuccess) {
        return status;
      }
      const float tol_override =
          use_fast_refine ? std::max(float(trial.tolerance), 2e-5f) : 0.f;
      solve_contacts_fp32<<<count, warp_rows, 0, stream>>>(
          joint_rows, contacts, trial, ws, compact_prediction, tol_override);
      if ((status = mark()) != cudaSuccess) {
        return status;
      }
      if (use_fast_refine) {
        launch_contact_rows(joint_rows, ws.stride, [&]<int threads>() {
          recover_contacts<threads, true, true, 1>
              <<<count, threads, 0, stream>>>(joint_rows, contacts, trial, jw,
                                              ws, nullptr);
        });
        auto refine_trial = options;
        refine_trial.max_iterations = std::min(200, options.max_iterations);
        solve_contacts_refine_fp32<<<count, warp_rows, 0, stream>>>(
            joint_rows, contacts, refine_trial, ws);
        launch_contact_rows(joint_rows, ws.stride, [&]<int threads>() {
          recover_contacts<threads, true, true, 2>
              <<<count, threads, 0, stream>>>(joint_rows, contacts,
                                              refine_trial, jw, ws, nullptr);
        });
      } else {
        launch_contact_rows(joint_rows, ws.stride, [&]<int threads>() {
          recover_contacts<threads, true, true, 0>
              <<<count, threads, 0, stream>>>(joint_rows, contacts, trial, jw,
                                              ws, nullptr);
        });
      }
      if ((status = mark()) != cudaSuccess) {
        return status;
      }
    }
    // More contacts than the packed factor holds need the low-rank solve.
    // Joints of full rank leave at most this many degrees of freedom. Servo
    // rows, at most one per hinge layout, are compliant and remove none.
    // Body 0 is the fixed world.
    const int freedoms = 6 * (body_count - 1) - joint_rows +
                         (drives.rows ? joint_rows / hinge_rows : 0);
    const int limit = freedoms <= max_rank ? lanes : reduced_rows;
    factor_contact_joints<double><<<count, warp_rows, factor_bytes, stream>>>(
        joint_rows, jw, ws, failure, limit);
    // Choose per world on device. A separate launch lets the compact
    // path reserve shared memory for only the ten/twelve basis columns.
    if (jw.revolute_only && columns > HingeBasis::columns && basis_fits(jw)) {
      const auto compact_bytes =
          factor_bytes + joint_rows * HingeBasis::columns * sizeof(double);
      launch_responses<true>(count, joint_rows, jw, ws, options, compact_bytes,
                             stream);
    }
    if (bytes > shared_limit) {
      const auto tile = tile_layout(joint_rows, jw);
      const auto need = ((tile.global ? 0 : jw.pair_count) + joint_rows * (tile.columns + 1)) * sizeof(double);
      constexpr int threads = warp_rows * max_branches;
      // Forward paths leave the serial tail to its own kernel.
      if (jw.sparse.forward_paths && jw.sparse.serial_rows == serial_long) {
        eliminate_contacts<false, false, true, serial_long><<<count, threads, need, stream>>>(joint_rows, jw, ws);
      } else if (jw.sparse.forward_paths && jw.sparse.serial_rows == serial_short) {
        eliminate_contacts<false, false, true, serial_short><<<count, threads, need, stream>>>(joint_rows, jw, ws);
      } else if (jw.sparse.forward_paths) {
        eliminate_contacts<false, false, true><<<count, threads, need, stream>>>(joint_rows, jw, ws);
      } else {
        eliminate_contacts<false, false><<<count, threads, need, stream>>>(joint_rows, jw, ws);
      }
    } else {
      launch_responses<false>(count, joint_rows, jw, ws, options, bytes, stream);
    }
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if (!recovering) {
  solve_contacts<warp_rows><<<count, warp_rows, 0, stream>>>(
      joint_rows, contacts, options, ws, failure, false, drives);
  if ((eliminate || !joint_rows) && ws.stride - joint_rows > warp_rows) {
    solve_contacts<reduced_rows><<<count, reduced_rows, 0, stream>>>(
        joint_rows, contacts, options, ws, failure);
  }
  if (ws.stride > warp_rows) {
    solve_contacts<lanes><<<count, lanes, 0, stream>>>(
        joint_rows, contacts, options, ws, failure, false, drives);
  }
  }
  if (ws.stage == ContactWorkspace::Stage::Reduce) {
    return cudaGetLastError();
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if (eliminate) {
    launch_contact_rows(joint_rows, ws.stride, [&]<int threads>() {
      if (deferred) {
        recover_contacts<threads, true><<<count, threads, 0, stream>>>(
            joint_rows, contacts, options, jw, ws, failure);
      } else {
        recover_contacts<threads, false><<<count, threads, 0, stream>>>(
            joint_rows, contacts, options, jw, ws, failure);
      }
    });
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((worlds * body_count + 127) / 128, 65535));
  if (count < worlds) {
    const dim3 grid((count + 127) / 128, body_count);
    apply_contacts<true><<<grid, 128, 0, stream>>>(
        bodies, body_count, joint_rows, state, forces, next, worlds, gravity, dt,
        ws, jw, eliminate, failure);
    return mark();
  }
  apply_contacts<false><<<blocks, 128, 0, stream>>>(
      bodies, body_count, joint_rows, state, forces, next, worlds, gravity, dt,
      ws, jw, eliminate, failure);
  return mark();
}

#if RAPIDE_HINGE_ROWS == 5
void launch_reduced_contacts(std::size_t worlds, DeviceContactBatch contacts,
                             ContactSolverOptions options, ContactWorkspace ws,
                             int *failure, cudaStream_t stream) {
  const auto count = static_cast<unsigned>(worlds);
  ws.reduced = true;
  solve_contacts<warp_rows><<<count, warp_rows, 0, stream>>>(
      0, contacts, options, ws, failure, false, DriveInput{});
  if (ws.stride - 1 > warp_rows) {
    solve_contacts<reduced_rows><<<count, reduced_rows, 0, stream>>>(
        0, contacts, options, ws, failure);
  }
  if (ws.stride - 1 > reduced_rows) {
    solve_contacts<lanes><<<count, lanes, 0, stream>>>(
        0, contacts, options, ws, failure, false, DriveInput{});
  }
}
#endif
} // namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE
