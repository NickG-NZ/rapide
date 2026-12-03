#include "rapide/gpu/contact_kernels.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
namespace {
constexpr int lanes = max_contact_solver_rows;

__device__ Vector cone(Vector value, double mu) {
  const double tangent = hypot(value.y, value.z);
  if (mu == 0) {
    return {fmax(0., value.x), 0, 0};
  }
  if (value.x >= 0 && tangent <= mu * value.x) {
    return value;
  }
  const double normal = (value.x + mu * tangent) / (1 + mu * mu);
  if (normal <= 0) {
    return {};
  }
  const double k = mu * normal / tangent;
  return {normal, k * value.y, k * value.z};
}

__device__ double maximum(double v, double *scratch) {
  const int lane = threadIdx.x;
  scratch[lane] = v;
  __syncthreads();
  for (int offset = lanes / 2; offset; offset /= 2) {
    if (lane < offset) {
      scratch[lane] = fmax(scratch[lane], scratch[lane + offset]);
    }
    __syncthreads();
  }
  const double result = scratch[0];
  __syncthreads();
  return result;
}

__device__ bool cholesky(const double *h, double *l, int n, int stride,
                         double shift, int *invalid) {
  const int row = threadIdx.x;
  for (int k = 0; k < n; ++k) {
    if (row == k) {
      double d = h[k * stride + k] + shift;
      for (int j = 0; j < k; ++j) {
        d -= l[k * stride + j] * l[k * stride + j];
      }
      if (!finite(d) || d <= 0) {
        atomicExch(invalid, 1);
      }
      l[k * stride + k] = sqrt(d);
    }
    __syncthreads();
    if (*invalid) {
      return false;
    }
    if (row > k && row < n) {
      double v = h[row * stride + k];
      for (int j = 0; j < k; ++j) {
        v -= l[row * stride + j] * l[k * stride + j];
      }
      l[row * stride + k] = v / l[k * stride + k];
      if (!finite(l[row * stride + k])) {
        atomicExch(invalid, 1);
      }
    }
    __syncthreads();
    if (*invalid) {
      return false;
    }
  }
  return true;
}

__global__ void solve_contacts(const BodyProperties *bodies, int body_count,
                               const JointRow *joints, int nb,
                               const double *state, const double *forces,
                               std::size_t worlds, Vector gravity, double dt,
                               DeviceContactBatch input,
                               ContactSolverOptions options,
                               ContactWorkspace ws, int *failure) {
  const std::size_t world = blockIdx.x, base = world * ws.stride;
  const int lane = threadIdx.x;
  const std::size_t state_count = worlds * body_count;
  __shared__ int invalid, nc, n, cones;
  __shared__ double rho;
  __shared__ double x[lanes], z[lanes], dual[lanes], previous[lanes];
  __shared__ double scale[lanes], rhs[lanes], residual[lanes], scratch[lanes];
  auto &report = ws.reports[world];
  if (lane == 0) {
    invalid = input.status[world] != 0;
    nc = input.counts[world];
    cones = 0;
    if (nc < 0 || nc > input.capacity) {
      invalid = 1;
    }
    report = {};
    report.status = 1;
    rho = options.penalty;
  }
  __syncthreads();
  if (invalid) {
    if (lane == 0) {
      atomicExch(failure, 1);
    }
    return;
  }
  for (int i = lane; i < nc; i += lanes) {
    const auto &c = input.contacts[world * input.capacity + i];
    if (c.a < 0 || c.b < 0 || c.a >= body_count || c.b >= body_count ||
        c.a == c.b || !finite(c.point) || !finite(c.normal) || !finite(c.gap) ||
        !finite(c.friction) || c.friction < 0 || c.friction > 1e6 ||
        fabs(c.normal.squared_norm() - 1) > 1e-5) {
      atomicExch(&invalid, 1);
    } else if (bodies[c.a].inverse_mass == 0 && bodies[c.b].inverse_mass == 0) {
      atomicExch(&invalid, 1);
    }
    if (c.friction > 0) {
      atomicExch(&cones, 1);
    }
  }
  __syncthreads();
  if (lane == 0) {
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
    if (lane == 0) {
      atomicExch(failure, 1);
    }
    return;
  }
  if (lane < n) {
    JointRow id{};
    RowValues row{};
    if (lane < nb) {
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
    ws.ids[base + lane] = id;
    ws.rows[base + lane] = row;
    const auto ia = id.a * worlds + world, ib = id.b * worlds + world;
    const auto a = predict(bodies[id.a], load_state(state, state_count, ia),
                           load_force(forces, state_count, ia), gravity, dt);
    const auto b = predict(bodies[id.b], load_state(state, state_count, ib),
                           load_force(forces, state_count, ib), gravity, dt);
    double value = -dot(row.angular_a, a.omega) -
                   dot(row.linear_a, a.velocity) - dot(row.angular_b, b.omega) -
                   dot(row.linear_b, b.velocity);
    if (lane < nb) {
      value -= options.joint_baumgarte * row.residual / dt;
    } else if (!cones || (lane - nb) % 3 == 0) {
      value -= (options.contact_baumgarte *
                    fmin(row.residual + options.position_slop, 0.) +
                fmax(row.residual - options.position_slop, 0.)) /
               dt;
    }
    rhs[lane] = value;
    scale[lane] =
        delassus(id, row, id, row, bodies); // diagonal, before scaling
    if (!finite(value) || !finite(scale[lane]) || scale[lane] < 0) {
      atomicExch(&invalid, 1);
    }
  }
  __syncthreads();
  if (cones && lane >= nb && lane < n && (lane - nb) % 3 == 0) {
    const double d = fmax(scale[lane], fmax(scale[lane + 1], scale[lane + 2]));
    scale[lane] = scale[lane + 1] = scale[lane + 2] = d;
  }
  __syncthreads();
  if (lane < n) {
    scale[lane] = scale[lane] > 0 ? 1 / sqrt(scale[lane]) : 1;
    rhs[lane] *= scale[lane];
    x[lane] = z[lane] = dual[lane] = 0;
    ws.scale[base + lane] = scale[lane];
    ws.rhs[base + lane] = rhs[lane];
  }
  __syncthreads();
  double *h = ws.matrix + world * ws.stride * ws.stride;
  double *l = ws.factor + world * ws.stride * ws.stride;
  for (int entry = lane; entry < n * n; entry += lanes) {
    const int r = entry / n, c = entry % n;
    const double value = scale[r] * scale[c] *
                         delassus(ws.ids[base + r], ws.rows[base + r],
                                  ws.ids[base + c], ws.rows[base + c], bodies);
    h[r * ws.stride + c] = value;
    if (!finite(value)) {
      atomicExch(&invalid, 1);
    }
  }
  __syncthreads();
  const double proximal = cones ? 1e-6 : 0;
  if (lane == 0) {
    report.status = 2;
  }
  if (invalid || !cholesky(h, l, n, ws.stride, rho + proximal, &invalid)) {
    if (lane == 0) {
      atomicExch(failure, 1);
    }
    return;
  }
  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    if (lane == 0) {
      report.status = 3;
    }
    if (lane < n) {
      double correction = 0;
      if (cones && lane >= nb && (lane - nb) % 3 == 0 &&
          options.friction_model == ContactFrictionModel::Coulomb) {
        correction =
            input.contacts[world * input.capacity + (lane - nb) / 3].friction *
            rho * hypot(dual[lane + 1], dual[lane + 2]);
      }
      residual[lane] = rhs[lane] - correction + proximal * x[lane] +
                       rho * (z[lane] - dual[lane]);
      previous[lane] = z[lane];
    }
    __syncthreads();
    // Unconstrained quadratic step: two triangular solves, no projection here.
    for (int k = 0; k < n; ++k) {
      if (lane == k) {
        residual[k] /= l[k * ws.stride + k];
      }
      __syncthreads();
      if (lane > k && lane < n) {
        residual[lane] -= l[lane * ws.stride + k] * residual[k];
      }
      __syncthreads();
    }
    for (int k = n - 1; k >= 0; --k) {
      if (lane == k) {
        residual[k] /= l[k * ws.stride + k];
      }
      __syncthreads();
      if (lane < k) {
        residual[lane] -= l[k * ws.stride + lane] * residual[k];
      }
      __syncthreads();
    }
    if (lane < n) {
      x[lane] = residual[lane];
      z[lane] = x[lane] + dual[lane];
    }
    __syncthreads();
    if (lane >= nb && lane < n) {
      if (!cones) {
        z[lane] = fmax(0., z[lane]);
      } else if ((lane - nb) % 3 == 0) {
        const auto p = cone(
            {z[lane], z[lane + 1], z[lane + 2]},
            input.contacts[world * input.capacity + (lane - nb) / 3].friction);
        z[lane] = p.x;
        z[lane + 1] = p.y;
        z[lane + 2] = p.z;
      }
    }
    __syncthreads();
    double primal = 0, change = 0, raw_primal = 0, raw_dual = 0;
    if (lane < n) {
      dual[lane] += x[lane] - z[lane];
      double r = -rhs[lane];
      for (int j = 0; j < n; ++j) {
        r += h[lane * ws.stride + j] * z[j];
      }
      residual[lane] = r / scale[lane];
      primal = fabs(scale[lane] * (x[lane] - z[lane]));
      change = fabs(rho * (z[lane] - previous[lane]) / scale[lane]);
      raw_primal = fabs(x[lane] - z[lane]);
      raw_dual = fabs(rho * (z[lane] - previous[lane]));
      if (!finite(r) || !finite(dual[lane]) || !finite(primal) ||
          !finite(change)) {
        atomicExch(&invalid, 1);
      }
    }
    __syncthreads();
    double feasibility = 0, complementarity = 0, friction = 0;
    if (lane < nb) {
      feasibility = fabs(residual[lane]);
    } else if (lane < n && !cones) {
      feasibility = fmax(0., -residual[lane]);
      complementarity = fabs(scale[lane] * z[lane] * residual[lane]);
    } else if (lane < n && (lane - nb) % 3 == 0) {
      const double mu =
          input.contacts[world * input.capacity + (lane - nb) / 3].friction;
      const Vector p = Vector{z[lane], z[lane + 1], z[lane + 2]} * scale[lane];
      Vector v{residual[lane], residual[lane + 1], residual[lane + 2]};
      if (options.friction_model == ContactFrictionModel::Coulomb) {
        v.x += mu * hypot(v.y, v.z);
      }
      feasibility = fmax(0., mu * hypot(v.y, v.z) - v.x);
      complementarity = fabs(dot(p, v));
      const auto e = p - cone(p - v, mu);
      friction = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
    }
    if (!finite(feasibility) || !finite(complementarity) || !finite(friction)) {
      atomicExch(&invalid, 1);
    }
    const double pe = maximum(primal, scratch), de = maximum(change, scratch);
    const double fe = maximum(feasibility, scratch),
                 ce = maximum(complementarity, scratch);
    const double fre = maximum(friction, scratch);
    if (lane == 0) {
      report.iterations = iteration;
      report.penalty = rho;
      report.primal_error = pe;
      report.dual_error = de;
      report.feasibility_error = fe;
      report.complementarity_error = ce;
      report.friction_error = fre;
    }
    if (invalid) {
      if (lane == 0) {
        atomicExch(failure, 1);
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
        ws.impulses[base + lane] = scale[lane] * z[lane];
        report.impulses[lane] = ws.impulses[base + lane];
      }
      return;
    }
    if (iteration % 25 == 0) {
      const double rp = maximum(raw_primal, scratch),
                   rd = maximum(raw_dual, scratch);
      const double old = rho;
      __syncthreads();
      if (lane == 0) {
        if (rp > 10 * rd) {
          rho = fmin(2 * rho, 1e8);
        } else if (rd > 10 * rp) {
          rho = fmax(rho / 2, 1e-8);
        }
      }
      __syncthreads();
      if (rho != old) {
        if (lane < n) {
          dual[lane] *= old / rho;
        }
        __syncthreads();
        if (!cholesky(h, l, n, ws.stride, rho + proximal, &invalid)) {
          if (lane == 0) {
            atomicExch(failure, 1);
          }
          return;
        }
      }
    }
  }
  if (lane == 0) {
    atomicExch(failure, 1);
  }
}

__global__ void apply_contacts(const BodyProperties *bodies, int body_count,
                               int nb, const double *state,
                               const double *forces, double *next,
                               std::size_t worlds, Vector gravity, double dt,
                               ContactWorkspace ws,
                               JointSolveReport *joint_reports, int *failure) {
  if (*failure) {
    return;
  }
  const auto count = worlds * body_count;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(blockDim.x) * gridDim.x) {
    const auto body = i / worlds, world = i % worlds, base = world * ws.stride;
    auto &report = ws.reports[world];
    auto result = predict(bodies[body], load_state(state, count, i),
                          load_force(forces, count, i), gravity, dt);
    if (bodies[body].inverse_mass > 0) {
      Vector angular{}, linear{};
      for (int j = 0; j < report.rows; ++j) {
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
    if (body == 0 && joint_reports) {
      JointSolveReport out{};
      out.rank = -1;
      out.iterations = report.iterations;
      for (int j = 0; j < nb; ++j) {
        out.impulses[j] = report.impulses[j];
      }
      out.stabilization_error = report.feasibility_error;
      joint_reports[world] = out;
    }
  }
}
} // namespace

void launch_contact_step(const BodyProperties *bodies, int body_count,
                         const JointRow *joints, int joint_rows,
                         const double *state, const double *forces,
                         double *next, std::size_t worlds, Vector gravity,
                         double dt, DeviceContactBatch contacts,
                         ContactSolverOptions options, ContactWorkspace ws,
                         JointSolveReport *joint_reports, int *failure,
                         cudaStream_t stream) {
  solve_contacts<<<static_cast<unsigned>(worlds), lanes, 0, stream>>>(
      bodies, body_count, joints, joint_rows, state, forces, worlds, gravity,
      dt, contacts, options, ws, failure);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((worlds * body_count + 127) / 128, 65535));
  apply_contacts<<<blocks, 128, 0, stream>>>(
      bodies, body_count, joint_rows, state, forces, next, worlds, gravity, dt,
      ws, joint_reports, failure);
}
} // namespace rapide::gpu::detail
