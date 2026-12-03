#include "rapide/gpu/kernels.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace rapide::gpu::detail {
__global__ void copy_pair_poses(const double *state, std::size_t count,
                                std::size_t worlds, int a, int b,
                                double *destination) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t world =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       world < worlds; world += stride) {
    for (int side = 0; side < 2; ++side) {
      const auto body = static_cast<std::size_t>(side == 0 ? a : b);
      const auto pose = load_state(state, count, body * worlds + world);
      double *out = destination + world * 14 + side * 7;
      out[0] = pose.position.x;
      out[1] = pose.position.y;
      out[2] = pose.position.z;
      out[3] = pose.orientation.x;
      out[4] = pose.orientation.y;
      out[5] = pose.orientation.z;
      out[6] = pose.orientation.w;
    }
  }
}

void launch_copy_pair_poses(const double *state, std::size_t count,
                            std::size_t worlds, int a, int b,
                            double *destination, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto needed = (worlds + threads - 1) / threads;
  const auto blocks =
      static_cast<unsigned>(std::min(needed, std::size_t{65535}));
  copy_pair_poses<<<blocks, threads, 0, stream>>>(state, count, worlds, a, b,
                                                  destination);
}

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
    report.used_fallback = options.solver == JointSolver::PCG;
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

// Every active world owns a full warp. Inactive row lanes still participate in
// all shuffles and votes; no shared memory or cross-warp synchronization
// needed.
__global__ void solve_joint_impulses_warp(const BodyProperties *bodies,
                                          const JointRow *joints, int rows,
                                          std::size_t worlds,
                                          JointSolverOptions options,
                                          JointWorkspace ws, int *failure) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const std::size_t stride = std::size_t(blockDim.x / 32) * gridDim.x;
  for (std::size_t w =
           std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
       w < worlds; w += stride) {
    const auto o = w * rows;
    const auto *vectors = ws.matrix + w * rows * rows;
    const double largest = ws.eigenvalues[o + rows - 1];
    bool valid = ws.info[w] == 0 && finite(largest);
    bool retained = false;
    double coefficient = 0;
    if (lane < rows) {
      const double eigenvalue = ws.eigenvalues[o + lane];
      valid = valid && finite(eigenvalue) &&
              eigenvalue >= -options.rank_threshold * largest;
      retained =
          eigenvalue > options.rank_threshold * largest && eigenvalue > 0;
      if (retained) {
        for (int i = 0; i < rows; ++i) {
          coefficient +=
              vectors[i + lane * rows] * ws.scale[o + i] * ws.rhs[o + i];
        }
        coefficient /= eigenvalue;
      }
    }
    double impulse = 0;
    for (int k = 0; k < rows; ++k) {
      const double c = __shfl_sync(mask, coefficient, k);
      if (lane < rows) {
        impulse += vectors[lane + k * rows] * c;
      }
    }
    if (lane < rows) {
      impulse *= ws.scale[o + lane];
      ws.impulses[o + lane] = impulse;
      valid = valid && finite(impulse);
    }
    ws.reports[w].impulses[lane] = impulse;
    double residual = lane < rows ? -ws.rhs[o + lane] : 0;
    for (int j = 0; j < rows; ++j) {
      const double p = __shfl_sync(mask, impulse, j);
      if (lane < rows) {
        residual += delassus(joints[lane], ws.rows[o + lane], joints[j],
                             ws.rows[o + j], bodies) *
                    p;
      }
    }
    valid = valid && finite(residual);
    const bool all_valid = __all_sync(mask, valid);
    const int rank = __popc(__ballot_sync(mask, retained));
    double error = fabs(residual);
    for (int offset = 16; offset > 0; offset /= 2) {
      error = fmax(error, __shfl_down_sync(mask, error, offset));
    }
    if (lane == 0) {
      ws.reports[w].rank = rank;
      ws.reports[w].iterations = 0;
      ws.reports[w].used_fallback = options.solver == JointSolver::PCG;
      ws.reports[w].stabilization_error = error;
      if (!all_valid || error > options.velocity_tolerance) {
        atomicExch(failure, 1);
      }
    }
  }
}

__device__ double warp_sum(double value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

__device__ double warp_max(double value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value = fmax(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return __shfl_sync(0xffffffffu, value, 0);
}

// Jacobi-preconditioned CG is ordinary CG on A = S W S. Zero start, no
// regularization: a consistent PSD system can be solved despite redundant rows.
// A true physical residual, not a recursive residual alone, gates acceptance.
__global__ void solve_joint_pcg(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                std::size_t worlds, JointSolverOptions options,
                                JointWorkspace ws, int *failure) {
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const std::size_t stride = std::size_t(blockDim.x / 32) * gridDim.x;
  for (std::size_t w =
           std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
       w < worlds; w += stride) {
    const auto o = w * rows;
    const auto *a = ws.matrix + w * rows * rows;
    const double scale = lane < rows ? ws.scale[o + lane] : 1;
    const double b = lane < rows ? ws.rhs[o + lane] * scale : 0;
    double x = 0, r = b, direction = r;
    double rr = warp_sum(r * r);
    bool valid =
        __all_sync(mask, finite(b) && finite(scale) && scale > 0) && finite(rr);
    int iterations = 0;
    for (; valid && iterations < options.pcg_max_iterations;) {
      // Recompute A*x for a reliable physical stopping condition.
      double exact = b;
      for (int j = 0; j < rows; ++j) {
        const double xj = __shfl_sync(mask, x, j);
        if (lane < rows) {
          exact -= a[lane + j * rows] * xj;
        }
      }
      if (warp_max(fabs(exact / scale)) <= .1 * options.velocity_tolerance) {
        break;
      }
      double ad = 0;
      for (int j = 0; j < rows; ++j) {
        const double dj = __shfl_sync(mask, direction, j);
        if (lane < rows) {
          ad += a[lane + j * rows] * dj;
        }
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
      const double beta = next_rr / rr;
      direction = r + beta * direction;
      rr = next_rr;
      // Restart periodically with the true residual to control roundoff drift.
      if (iterations % 32 == 0) {
        r = b;
        for (int j = 0; j < rows; ++j) {
          const double xj = __shfl_sync(mask, x, j);
          if (lane < rows) {
            r -= a[lane + j * rows] * xj;
          }
        }
        direction = r;
        rr = warp_sum(r * r);
        valid = valid && finite(rr);
      }
    }
    const double impulse = lane < rows ? x * scale : 0;
    if (lane < rows) {
      ws.impulses[o + lane] = impulse;
    }
    ws.reports[w].impulses[lane] = impulse;
    double residual = lane < rows ? -ws.rhs[o + lane] : 0;
    for (int j = 0; j < rows; ++j) {
      const double pj = __shfl_sync(mask, impulse, j);
      if (lane < rows) {
        residual += delassus(joints[lane], ws.rows[o + lane], joints[j],
                             ws.rows[o + j], bodies) *
                    pj;
      }
    }
    valid = __all_sync(mask, valid && finite(impulse) && finite(residual));
    const double error = warp_max(fabs(residual));
    if (lane == 0) {
      ws.reports[w].rank = -1;
      ws.reports[w].iterations = iterations;
      ws.reports[w].used_fallback = false;
      ws.reports[w].stabilization_error = error;
      if (!valid || error > options.velocity_tolerance) {
        atomicExch(failure, 1);
      }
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

void launch_joint_pcg(const BodyProperties *bodies, const JointRow *joints,
                      int rows, std::size_t worlds, JointSolverOptions options,
                      JointWorkspace ws, int *failure, cudaStream_t stream) {
  solve_joint_pcg<<<blocks_for(worlds * 32), 128, 0, stream>>>(
      bodies, joints, rows, worlds, options, ws, failure);
}

void launch_joint_apply(const BodyProperties *bodies, const JointRow *joints,
                        int rows, const double *state, const double *forces,
                        double *next, std::size_t count, std::size_t worlds,
                        Vector gravity, double dt, JointWorkspace ws,
                        int *failure, cudaStream_t stream) {
  apply_joint_impulses<<<blocks_for(count), 128, 0, stream>>>(
      bodies, joints, rows, state, forces, next, count, worlds, gravity, dt, ws,
      failure);
}

cudaError_t launch_joint_system(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                const double *state, const double *forces,
                                std::size_t count, std::size_t worlds,
                                Vector gravity, double dt,
                                JointSolverOptions options, JointWorkspace ws,
                                cudaStream_t stream, cudaEvent_t rows_done) {
  assemble_joint_rows<<<blocks_for(worlds * rows), 128, 0, stream>>>(
      bodies, joints, rows, state, forces, count, worlds, gravity, dt, options,
      ws);
  if (rows_done) {
    const auto status = cudaEventRecord(rows_done, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  assemble_joint_matrix<<<blocks_for(worlds * rows * rows), 128, 0, stream>>>(
      bodies, joints, rows, worlds, ws);
  return cudaSuccess;
}

cudaError_t launch_joint_solution(const BodyProperties *bodies,
                                  const JointRow *joints, int rows,
                                  const double *state, const double *forces,
                                  double *next, std::size_t count,
                                  std::size_t worlds, Vector gravity, double dt,
                                  JointSolverOptions options, JointWorkspace ws,
                                  int *failure, cudaStream_t stream,
                                  cudaEvent_t impulses_done) {
  if (options.reconstruction == ImpulseReconstruction::WarpPerWorld) {
    solve_joint_impulses_warp<<<blocks_for(worlds * 32), 128, 0, stream>>>(
        bodies, joints, rows, worlds, options, ws, failure);
  } else {
    solve_joint_impulses<<<blocks_for(worlds), 128, 0, stream>>>(
        bodies, joints, rows, worlds, options, ws, failure);
  }
  if (impulses_done) {
    const auto status = cudaEventRecord(impulses_done, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  apply_joint_impulses<<<blocks_for(count), 128, 0, stream>>>(
      bodies, joints, rows, state, forces, next, count, worlds, gravity, dt, ws,
      failure);
  return cudaSuccess;
}
} // namespace rapide::gpu::detail
