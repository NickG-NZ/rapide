#include "rapide/gpu/kernels.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
__global__ void integrate_batch(const BodyProperties *bodies,
                                const double *state, const double *forces,
                                double *next, std::size_t count,
                                std::size_t worlds, Vector gravity, double dt,
                                int *failure) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const auto result =
        integrate(bodies[i / worlds], load_state(state, count, i),
                  load_force(forces, count, i), gravity, dt);
    if (!finite(result)) {
      atomicExch(failure, 1);
    }
    store_state(next, count, i, result);
  }
}

void launch_integrate(const BodyProperties *bodies, const double *state,
                      const double *forces, double *next, std::size_t count,
                      std::size_t worlds, Vector gravity, double dt,
                      int *failure, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto needed = (count + threads - 1) / threads;
  const auto blocks = static_cast<unsigned>(needed < 65535 ? needed : 65535);
  integrate_batch<<<blocks, threads, 0, stream>>>(
      bodies, state, forces, next, count, worlds, gravity, dt, failure);
}

__global__ void
assemble_joint_rows(const BodyProperties *bodies, const JointRow *joints,
                    int rows, const double *state, const double *forces,
                    std::size_t count, std::size_t worlds, Vector gravity,
                    double dt, JointSolverOptions options, JointWorkspace ws) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < worlds * rows; i += stride) {
    const auto world = i / rows;
    const auto &joint = joints[i % rows];
    const auto ia = joint.a * worlds + world, ib = joint.b * worlds + world;
    const auto a = load_state(state, count, ia),
               b = load_state(state, count, ib);
    const auto row = assemble_row(joint, a, b);
    ws.rows[i] = row;
    const auto va =
        predict(bodies[joint.a], a, load_force(forces, count, ia), gravity, dt);
    const auto vb =
        predict(bodies[joint.b], b, load_force(forces, count, ib), gravity, dt);
    ws.rhs[i] = -dot(row.angular_a, va.omega) - dot(row.linear_a, va.velocity) -
                dot(row.angular_b, vb.omega) - dot(row.linear_b, vb.velocity) -
                options.baumgarte_factor / dt * row.residual;
    const double diagonal = delassus(joint, row, joint, row, bodies);
    ws.scale[i] = diagonal > 0 ? 1 / sqrt(diagonal) : 1;
  }
}

__global__ void assemble_joint_matrix(const BodyProperties *bodies,
                                      const JointRow *joints, int rows,
                                      std::size_t worlds, JointWorkspace ws) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < worlds * rows * rows; i += stride) {
    const auto world = i / (rows * rows);
    const int a = i % rows, b = (i / rows) % rows;
    const auto o = world * rows;
    ws.matrix[i] =
        ws.scale[o + a] * ws.scale[o + b] *
        delassus(joints[a], ws.rows[o + a], joints[b], ws.rows[o + b], bodies);
  }
}

__global__ void solve_joint_impulses(const BodyProperties *bodies,
                                     const JointRow *joints, int rows,
                                     std::size_t worlds,
                                     JointSolverOptions options,
                                     JointWorkspace ws, int *failure) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t w = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       w < worlds; w += stride) {
    const auto o = w * rows;
    const auto *vectors = ws.matrix + w * rows * rows;
    const double largest = ws.eigenvalues[o + rows - 1];
    double coefficients[max_joint_rows] = {};
    JointSolveReport report{};
    bool valid = ws.info[w] == 0 && finite(largest);
    for (int k = 0; k < rows; ++k) {
      const double eigenvalue = ws.eigenvalues[o + k];
      valid = valid && finite(eigenvalue) &&
              eigenvalue >= -options.rank_threshold * largest;
      if (eigenvalue > options.rank_threshold * largest && eigenvalue > 0) {
        ++report.rank;
        for (int i = 0; i < rows; ++i) {
          coefficients[k] +=
              vectors[i + k * rows] * ws.scale[o + i] * ws.rhs[o + i];
        }
        coefficients[k] /= eigenvalue;
      }
    }
    for (int i = 0; i < rows; ++i) {
      double value = 0;
      for (int k = 0; k < rows; ++k) {
        value += vectors[i + k * rows] * coefficients[k];
      }
      ws.impulses[o + i] = value * ws.scale[o + i];
      report.impulses[i] = ws.impulses[o + i];
      valid = valid && finite(ws.impulses[o + i]);
    }
    // Check the original, unscaled physical equation, including dropped modes.
    for (int i = 0; i < rows; ++i) {
      double residual = -ws.rhs[o + i];
      for (int j = 0; j < rows; ++j) {
        residual += delassus(joints[i], ws.rows[o + i], joints[j],
                             ws.rows[o + j], bodies) *
                    ws.impulses[o + j];
      }
      valid = valid && finite(residual);
      report.stabilization_error =
          fmax(report.stabilization_error, fabs(residual));
    }
    ws.reports[w] = report;
    if (!valid || report.stabilization_error > options.velocity_tolerance) {
      atomicExch(failure, 1);
    }
  }
}

__global__ void apply_joint_impulses(const BodyProperties *bodies,
                                     const JointRow *joints, int rows,
                                     const double *state, const double *forces,
                                     double *next, std::size_t count,
                                     std::size_t worlds, Vector gravity,
                                     double dt, JointWorkspace ws,
                                     int *failure) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const auto body = i / worlds, world = i % worlds;
    auto result = predict(bodies[body], load_state(state, count, i),
                          load_force(forces, count, i), gravity, dt);
    if (bodies[body].inverse_mass > 0) {
      Vector angular{}, linear{};
      for (int j = 0; j < rows; ++j) {
        const auto o = world * rows + j;
        if (joints[j].a == body) {
          angular = angular + ws.rows[o].angular_a * ws.impulses[o];
          linear = linear + ws.rows[o].linear_a * ws.impulses[o];
        }
        if (joints[j].b == body) {
          angular = angular + ws.rows[o].angular_b * ws.impulses[o];
          linear = linear + ws.rows[o].linear_b * ws.impulses[o];
        }
      }
      result.omega = result.omega + bodies[body].inverse_inertia * angular;
      result.velocity = result.velocity + linear * bodies[body].inverse_mass;
      result = retract(result, dt);
    }
    if (!finite(result)) {
      atomicExch(failure, 1);
    }
    store_state(next, count, i, result);
  }
}

static unsigned blocks_for(std::size_t count) {
  return static_cast<unsigned>(
      std::min<std::size_t>((count + 127) / 128, 65535));
}

void launch_joint_system(const BodyProperties *bodies, const JointRow *joints,
                         int rows, const double *state, const double *forces,
                         std::size_t count, std::size_t worlds, Vector gravity,
                         double dt, JointSolverOptions options,
                         JointWorkspace ws, cudaStream_t stream) {
  assemble_joint_rows<<<blocks_for(worlds * rows), 128, 0, stream>>>(
      bodies, joints, rows, state, forces, count, worlds, gravity, dt, options,
      ws);
  assemble_joint_matrix<<<blocks_for(worlds * rows * rows), 128, 0, stream>>>(
      bodies, joints, rows, worlds, ws);
}

void launch_joint_solution(const BodyProperties *bodies, const JointRow *joints,
                           int rows, const double *state, const double *forces,
                           double *next, std::size_t count, std::size_t worlds,
                           Vector gravity, double dt,
                           JointSolverOptions options, JointWorkspace ws,
                           int *failure, cudaStream_t stream) {
  solve_joint_impulses<<<blocks_for(worlds), 128, 0, stream>>>(
      bodies, joints, rows, worlds, options, ws, failure);
  apply_joint_impulses<<<blocks_for(count), 128, 0, stream>>>(
      bodies, joints, rows, state, forces, next, count, worlds, gravity, dt, ws,
      failure);
}
} // namespace rapide::gpu::detail
