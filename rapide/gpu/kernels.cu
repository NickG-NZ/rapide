#include "rapide/gpu/hinge_layout.hpp"
#include "rapide/gpu/sparse_factor.cuh"
#include "rapide/gpu/sparse_branch.cuh"
#include "rapide/gpu/sparse_impulse.cuh"
#include "rapide/gpu/kernels.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <type_traits>

namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE {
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

__global__ void copy_poses(const double *state, std::size_t count,
                           std::size_t worlds, std::size_t bodies,
                           double *destination) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < worlds * bodies; i += stride) {
    const std::size_t world = i / bodies, body = i % bodies;
    const auto pose = load_state(state, count, body * worlds + world);
    double *out = destination + i * 7;
    out[0] = pose.position.x;
    out[1] = pose.position.y;
    out[2] = pose.position.z;
    out[3] = pose.orientation.x;
    out[4] = pose.orientation.y;
    out[5] = pose.orientation.z;
    out[6] = pose.orientation.w;
  }
}

void launch_copy_poses(const double *state, std::size_t count,
                       std::size_t worlds, std::size_t bodies,
                       double *destination, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto needed = (worlds * bodies + threads - 1) / threads;
  const auto blocks =
      static_cast<unsigned>(std::min(needed, std::size_t{65535}));
  copy_poses<<<blocks, threads, 0, stream>>>(state, count, worlds, bodies,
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

// Store predicted velocities in the uncommitted state. Rollback only needs
// to discard this buffer. Assembly and integration both reuse the prediction.
// A group uses local world indices in the workspace. State and force
// pointers start at its first world, with the original field and body strides.
template <bool grouped = false>
__global__ void predict_bodies(const BodyProperties *bodies, const double *state,
                               const double *forces, double *next,
                               std::size_t count, std::size_t worlds,
                               Vector gravity, double dt,
                               std::size_t active = 0) {
  for (std::size_t id = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       id < (grouped ? active : count); id += std::size_t(blockDim.x) * gridDim.x) {
    const auto body = grouped ? blockIdx.y : id / worlds;
    const auto i = grouped ? body * worlds + id : id;
    store_state(next, count, i,
                predict(bodies[body], load_state(state, count, i),
                        load_force(forces, count, i), gravity, dt));
  }
}

template <bool revolute, bool compact = false, bool sparse_hinges = false,
          bool grouped = false>
__global__ void
assemble_joint_rows(const BodyProperties *bodies, const JointRow *joints,
                    int rows, const double *predicted, std::size_t count,
                    std::size_t worlds, double bias, JointWorkspace ws,
                    const double *incoming = nullptr, double half_dt = 0,
                    const double *before = nullptr) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < (grouped ? ws.jacobian.worlds : worlds * ws.joint_count);
       i += stride) {
    // Assign adjacent threads to worlds for coalesced state loads on
    // the compact path, even when the solver needs world-major rows.
    constexpr bool by_world = revolute && !compact;
    const auto world = grouped ? i : (by_world ? i / ws.joint_count : i % worlds);
    const auto joint = grouped ? blockIdx.y
                               : (by_world ? i % ws.joint_count : i / worlds);
    const int first = revolute ? hinge_rows * joint : ws.offsets[joint];
    const int n = revolute ? hinge_rows : ws.offsets[joint + 1] - first;
    const auto &id = joints[first];
    const auto a = load_state(predicted, count, id.a * worlds + world);
    const auto b = load_state(predicted, count, id.b * worlds + world);
    const bool angular = revolute || joints[first + n - 1].angular;
    const auto g = joint_geometry(id, a, b, angular);
    // Match hinge_curvature_bias using the original world angular velocities.
    // Project the angular commutator with the existing log Jacobian below.
    Vector chord{}, bend{};
    if (revolute && incoming) {
      const auto wa = g.a.to_world(load_state(incoming, count, id.a * worlds + world).omega);
      const auto wb = g.b.to_world(load_state(incoming, count, id.b * worlds + world).omega);
      chord = (wb.cross(wb.cross(g.arm_b)) - wa.cross(wa.cross(g.arm_a))) * half_dt;
      bend = g.b.to_body(wb.cross(wa)) * half_dt;
    }
#pragma unroll
    for (int j = 0; j < n; ++j) {
      const auto k = world * rows + first + j;
      auto descriptor = joints[first + j];
      if constexpr (revolute) {
        // Three translation axes followed by the first two rotation axes,
        // then the hinge axis for a drive row.
        descriptor.prismatic = false;
        descriptor.angular = j >= 3;
        descriptor.axis = j % 3;
      }
      const auto row = assemble_row<sparse_hinges>(descriptor, g);
      if constexpr (compact) {
        if (sparse_hinges && ws.refinement.angular) {
          auto *jac = ws.refinement.angular + 2 * world * rows;
          jac[first + j] = row.angular_a;
          jac[rows + first + j] = row.angular_b;
        } else {
          ws.jacobian.store(world, first + j, 0, row.angular_a);
          ws.jacobian.store(world, first + j, 1, row.angular_b);
        }
        if constexpr (!revolute) {
          ws.jacobian.store_direction(world, first + j, rows, row.linear_b);
        }
      } else {
        ws.rows[k] = row;
      }
      // Store the right-hand side once. This loop is unrolled per row.
      double value;
      if constexpr (sparse_hinges) {
        static_assert(revolute && compact);
        double rhs = -dot(row.angular_a, a.omega);
        if (j < 3) {
          rhs += component(a.velocity, j);
        }
        rhs -= dot(row.angular_b, b.omega);
        if (j < 3) {
          rhs -= component(b.velocity, j);
        }
        value = rhs;
      } else {
        value = -dot(row.angular_a, a.omega) - dot(row.linear_a, a.velocity) -
                dot(row.angular_b, b.omega) - dot(row.linear_b, b.velocity);
      }
      // A hinge's sixth row is its drive. Other layouts look each row up.
      const int drive = revolute ? (j == 5 ? ws.drives.find(first + j) : -1)
                                 : ws.drives.find(first + j);
      if (drive >= 0) {
        // Armature resists the change from the rate before this step.
        const auto old_a = load_state(before, count, id.a * worlds + world);
        const auto old_b = load_state(before, count, id.b * worlds + world);
        double rate = dot(row.angular_a, old_a.omega) + dot(row.angular_b, old_b.omega);
        if constexpr (!revolute) {
          rate += dot(row.linear_a, old_a.velocity) + dot(row.linear_b, old_b.velocity);
        }
        value += ws.drives.bias(drive, row.residual, rate, world, worlds);
      } else {
        value -= bias * row.residual;
        if (revolute && incoming) {
          value -= j < 3 ? component(chord, j) : dot(row.angular_b, bend);
        }
      }
      ws.rhs[k] = value;
      // The compact matrix block can reuse the same angular response for
      // scaling and the physical matrix.
      if constexpr (compact) {
        continue;
      }
      double diagonal;
      if constexpr (revolute) {
        const auto &pa = bodies[id.a], &pb = bodies[id.b];
        diagonal = dot(row.angular_a, pa.inverse_inertia * row.angular_a) +
                   (j < 3 ? pa.inverse_mass : 0.);
        diagonal += dot(row.angular_b, pb.inverse_inertia * row.angular_b) +
                    (j < 3 ? pb.inverse_mass : 0.);
      } else {
        diagonal = delassus(id, row, id, row, bodies);
      }
      if (drive >= 0) {
        diagonal += 1 / ws.drives.stiffness(drive, world);
      }
      ws.scale[k] = diagonal > 0 ? 1 / sqrt(diagonal) : 1;
    }
  }
}

__device__ inline float3 float_response(const Matrix &m, float3 v) {
  const double *a = m.values;
  return make_float3(float(a[0]) * v.x + float(a[1]) * v.y + float(a[2]) * v.z,
                     float(a[3]) * v.x + float(a[4]) * v.y + float(a[5]) * v.z,
                     float(a[6]) * v.x + float(a[7]) * v.y + float(a[8]) * v.z);
}

// Paired lanes process the same row in neighboring worlds.
// Share only the model's inverse masses between worlds. All pose-dependent
// values have separate, interleaved slots, including the angular responses.
template <bool sparse, bool explicit_axes, int group, bool float_matrix,
          bool paired_contacts = false>
__device__ __forceinline__ void
assemble_entries(const BodyProperties *bodies, const JointRow *joints, int rows,
                 const JointWorkspace &ws) {
  // Pairs of the plan number the rows of the second body from capacity on.
  // Shared memory holds room rows per body.
  constexpr int capacity = sparse ? max_joint_rows : HingeBand::rows;
  constexpr int room = explicit_axes ? (capacity < max_axis_rows ? capacity : max_axis_rows) : capacity;
  static_assert(group == 1 || (sparse && group == 2));
  static_assert(!float_matrix || (sparse && !explicit_axes && group == 2));
  using Real = std::conditional_t<float_matrix, float, double>;
  using Triple = std::conditional_t<float_matrix, float3, double3>;
  const int lane = threadIdx.x % group, i = threadIdx.x / group;
  const auto world = std::size_t(blockIdx.x) * group + lane;
  const auto o = world * rows;
  __shared__ Triple angular[2 * room * group], response[2 * room * group];
  __shared__ Real inverse_mass[2 * room];
  __shared__ int body[sparse ? 1 : 2 * capacity];
  __shared__ Real scale[room * (float_matrix || paired_contacts ? group : 1)];
  __shared__ double3 axes[explicit_axes ? room * group : 1];
  const bool active = group == 1 || world < ws.jacobian.worlds;
  if (active && i < rows) {
    Real linear_norm2 = i % hinge_rows < 3 ? 1 : 0;
    if constexpr (explicit_axes) {
      const auto v = ws.jacobian.direction(world, i, rows);
      axes[i * group + lane] = make_double3(v.x, v.y, v.z);
      linear_norm2 = dot(v, v);
    }
    Real diagonal = 0;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      const int k = i + side * room;
      const int id = side == 0 ? joints[i].a : joints[i].b;
      const auto exact = float_matrix
                             ? ws.refinement.angular[2 * o + side * rows + i]
                             : ws.jacobian.load(world, i, side);
      const Triple v{Real(exact.x), Real(exact.y), Real(exact.z)};
      Triple u;
      if constexpr (float_matrix) {
        u = float_response(bodies[id].inverse_inertia, v);
      } else {
        const auto b = bodies[id].inverse_inertia * exact;
        u = make_double3(b.x, b.y, b.z);
      }
      angular[k * group + lane] = v;
      response[k * group + lane] = u;
      const Real mass = Real(bodies[id].inverse_mass);
      if (lane == 0) {
        inverse_mass[k] = mass;
      }
      if constexpr (!sparse) {
        body[k] = id;
      }
      diagonal += (v.x * u.x + v.y * u.y + v.z * u.z) + linear_norm2 * mass;
    }
    if constexpr (explicit_axes || hinge_rows == 6) {
      // A drive row's compliance is part of its diagonal.
      diagonal += Real(row_compliance(ws, i, world));
    }
    Real s = diagonal > 0 ? Real(1) / sqrt(diagonal) : Real(1);
    if constexpr (float_matrix) {
      // An overflowing diagonal will reject the float factor. Keep
      // a usable scale for the double reconstruction in that world.
      if (!(s > 0) || !finite(s)) {
        s = 1;
      }
    }
    if constexpr (group == 1 || float_matrix || paired_contacts) {
      scale[i * group + lane] = s;
    }
    ws.scale[o + i] = s;
  }
  __syncthreads();
  // In an odd-sized batch the last block still needs the whole barrier.
  if (!active) {
    return;
  }
  const int entries = sparse ? ws.pair_count : HingeBand::entries;
  for (int slot = i; slot < entries; slot += blockDim.x / group) {
    Real w = 0;
    if constexpr (sparse) {
      // The model determines which moving bodies contribute, including
      // pairs with two common endpoints and fill with no contribution.
      const auto pair = ws.sparse.couplings[slot];
      const int a = pair.p % capacity, b = pair.q % capacity;
      Real translation = pair.linear;
      if constexpr (explicit_axes) {
        const auto x = axes[a * group + lane], y = axes[b * group + lane];
        translation *= x.x * y.x + x.y * y.y + x.z * y.z;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (j < pair.count) {
          // The second common body is at the other end of both rows.
          const auto flip = [j](int k) {
            if constexpr (room != capacity) {
              return k % capacity + (k / capacity ^ j) * room;
            } else if constexpr ((capacity & (capacity - 1)) == 0) {
              return k ^ (j * capacity);
            } else {
              return !j ? k : k < capacity ? k + capacity : k - capacity;
            }
          };
          const int p = flip(pair.p), q = flip(pair.q);
          const auto v = angular[p * group + lane], u = response[q * group + lane];
          w += (v.x * u.x + v.y * u.y + v.z * u.z) +
               translation * inverse_mass[p];
        }
      }
      if constexpr (explicit_axes || hinge_rows == 6) {
        if (a == b) {
          w += Real(row_compliance(ws, a, world));
        }
      }
      if constexpr (float_matrix) {
        // Each world retains its full double stride for an in-place retry.
        auto *scaled = reinterpret_cast<float *>(ws.matrix + world * entries);
        scaled[slot] = w * scale[a * group + lane] * scale[b * group + lane];
      } else {
        if constexpr (paired_contacts) {
          w = scale[a * group + lane] * scale[b * group + lane] * w;
        } else if constexpr (group == 1) {
          if (ws.sparse.scale_matrix) {
            w = scale[a] * scale[b] * w;
          }
        }
        ws.matrix[world * entries + slot] = w;
      }
    } else {
      const int pair = ws.pairs[slot];
      const int a = pair % capacity, b = pair / capacity;
      const bool same_axis = a % 5 < 3 && a % 5 == b % 5;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int p = a + s * rows, q = b + t * rows;
          if (body[p] == body[q]) {
            const auto v = angular[p], u = response[q];
            const double linear = s == t ? inverse_mass[p] : -inverse_mass[p];
            w += (v.x * u.x + v.y * u.y + v.z * u.z) +
                 (same_axis ? linear : 0.);
          }
        }
      }
      auto *scaled = ws.matrix + blockIdx.x * (2 * HingeBand::entries);
      scaled[slot] = scale[a] * scale[b] * w;
      scaled[HingeBand::entries + slot] = w;
    }
  }
}

template <bool sparse, bool explicit_axes = false>
__global__ void assemble_packed(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                JointWorkspace ws) {
  assemble_entries<sparse, explicit_axes, 1, false>(bodies, joints, rows, ws);
}

// Only the two-world launch has 512 threads. On Blackwell, going from
// 40 to 42 registers per thread can displace the third block on an SM.
template <bool explicit_axes, bool float_matrix = false,
          bool paired_contacts = false>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__launch_bounds__(512, 3)
#endif
assemble_paired(const BodyProperties *bodies, const JointRow *joints, int rows,
                JointWorkspace ws) {
  assemble_entries<true, explicit_axes, 2, float_matrix, paired_contacts>(
      bodies, joints, rows, ws);
}

// Eigen retries reuse the same compact angular coefficients and recover
// the fixed linear axes only for the rows they need.
__device__ __forceinline__ RowValues read_joint_row(const JointWorkspace &ws,
                                                    std::size_t world,
                                                    int rows, int j) {
  return ws.compact_hinges ? ws.jacobian.expand(world, j)
                           : ws.rows[world * rows + j];
}

__global__ void assemble_joint_matrix(const BodyProperties *bodies,
                                      const JointRow *joints, int rows,
                                      std::size_t worlds, JointWorkspace ws) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < worlds * ws.pair_count; i += stride) {
    const auto slot = i / ws.pair_count;
    const auto world = ws.selection ? ws.selection[slot] : slot;
    const int entry = ws.pairs[i % ws.pair_count];
    const int a = entry % rows, b = entry / rows;
    const auto o = world * rows;
    const auto m = slot * rows * rows;
    const double w = delassus(joints[a], read_joint_row(ws, world, rows, a),
                              joints[b], read_joint_row(ws, world, rows, b),
                              bodies);
    const double scaled = ws.scale[o + a] * ws.scale[o + b] * w;
    ws.matrix[m + entry] = scaled;
    ws.matrix[m + b + rows * a] = scaled;
    if (ws.physical) {
      ws.physical[m + entry] = w;
      ws.physical[m + b + rows * a] = w;
    }
  }
}

__global__ void solve_joint_impulses(const BodyProperties *bodies,
                                     const JointRow *joints, int rows,
                                     std::size_t worlds,
                                     JointSolverOptions options,
                                     JointWorkspace ws, int *failure) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t slot = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       slot < worlds; slot += stride) {
    const auto w = ws.selection ? ws.selection[slot] : slot;
    const auto o = w * rows;
    const auto *vectors = ws.matrix + slot * rows * rows;
    const double largest = ws.eigenvalues[slot * rows + rows - 1];
    double coefficients[warp_joint_rows] = {};
    JointSolveReport report{};
    report.used_fallback = options.solver != JointSolver::Eigen;
    bool valid = ws.info[slot] == 0 && finite(largest);
    for (int k = 0; k < rows; ++k) {
      const double eigenvalue = ws.eigenvalues[slot * rows + k];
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
        residual += delassus(joints[i], read_joint_row(ws, w, rows, i),
                             joints[j], read_joint_row(ws, w, rows, j),
                             bodies) *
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
  for (std::size_t slot =
           std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
       slot < worlds; slot += stride) {
    const auto w = ws.selection ? ws.selection[slot] : slot;
    const auto o = w * rows;
    const auto *vectors = ws.matrix + slot * rows * rows;
    const double largest = ws.eigenvalues[slot * rows + rows - 1];
    bool valid = ws.info[slot] == 0 && finite(largest);
    bool retained = false;
    double coefficient = 0;
    if (lane < rows) {
      const double eigenvalue = ws.eigenvalues[slot * rows + lane];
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
        residual += delassus(joints[lane], read_joint_row(ws, w, rows, lane),
                             joints[j], read_joint_row(ws, w, rows, j),
                             bodies) *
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
      ws.reports[w].used_fallback = options.solver != JointSolver::Eigen;
      ws.reports[w].stabilization_error = error;
      if (!all_valid || error > options.velocity_tolerance) {
        atomicExch(failure, 1);
      }
    }
  }
}

#include "rapide/gpu/sparse.cuh"

// Apply the original, unscaled equations, including any dependent rows.
// All 32 lanes participate in the broadcasts even for a partial system.
__device__ __forceinline__ double
physical_residual(const double *physical, int rows, double impulse, double rhs) {
  const int lane = threadIdx.x % 32;
  double residual = -rhs;
  for (int j = 0; j < rows; ++j) {
    const double pj = __shfl_sync(0xffffffffu, impulse, j);
    if (lane < rows) {
      residual += physical[lane + j * rows] * pj;
    }
  }
  return residual;
}

// Each lane owns a row. Keep the upper triangle for back substitution.
// The FP32 path also saves lower multipliers to solve for a correction.
template <int capacity, bool banded, class Scalar, bool packed>
__device__ __forceinline__ double direct_impulse(
    const double *matrix, const double *physical, int rows, double rhs,
    double scale, double threshold, int &rank, bool &valid, double &residual) {
  static_assert(!banded || capacity == 20);
  static_assert(!packed || banded);
  constexpr bool mixed = std::is_same_v<Scalar, float>;
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  Scalar row[capacity];
  double original[capacity];
#pragma unroll
  for (int j = 0; j < capacity; ++j) {
    if constexpr (packed) {
      const int index = HingeBand::index(lane, j);
      row[j] = index >= 0 ? Scalar(matrix[index]) : 0;
      original[j] = index >= 0 ? physical[index] : 0;
    } else {
      row[j] = lane < rows && j < rows ? Scalar(matrix[lane + j * rows]) : 0;
    }
  }
  const Scalar cutoff = mixed ? fmax(threshold, 1e-4) : threshold;
  Scalar value = rhs * scale;
  Scalar inverse = 0;
  rank = 0;
#pragma unroll
  for (int k = 0; k < capacity; ++k) {
    const Scalar column = row[k];
    const Scalar pivot = __shfl_sync(mask, column, k);
    const bool keep = pivot > cutoff;
    valid = valid && finite(pivot) && pivot >= -cutoff;
    rank += keep;
    const Scalar reciprocal = keep ? Scalar(1) / pivot : 0;
    if (lane == k) {
      inverse = reciprocal;
    }
    const Scalar multiplier = lane > k ? column * reciprocal : 0;
    value -= multiplier * __shfl_sync(mask, value, k);
    if constexpr (mixed) {
      if (lane > k) {
        row[k] = multiplier;
      }
    }
#pragma unroll
    for (int j = k + 1; j < capacity; ++j) {
      // Eliminating from the end of a block tridiagonal chain preserves
      // the band. Each pivot touches only its own and the next block.
      if (!banded || j < 5 * (k / 5 + 2)) {
        row[j] -= multiplier * __shfl_sync(mask, column, j);
      }
    }
  }
  double impulse = 0;
#pragma unroll
  for (int pass = 0; pass < (mixed ? 2 : 1); ++pass) {
    if (pass != 0) {
      value = -residual * scale;
#pragma unroll
      for (int k = 0; k < capacity; ++k) {
        const Scalar delta = __shfl_sync(mask, value, k);
        if (lane > k) {
          value -= row[k] * delta;
        }
      }
    }
#pragma unroll
    for (int k = capacity - 1; k >= 0; --k) {
      if (lane == k) {
        value *= inverse;
      }
      const Scalar x = __shfl_sync(mask, value, k);
      if (lane < k) {
        value -= row[k] * x;
      }
    }
    if (lane < rows) {
      impulse += double(value) * scale;
    }
    if constexpr (packed) {
      // Decode the band once, then reuse it for refinement and acceptance.
      residual = -rhs;
#pragma unroll
      for (int j = 0; j < capacity; ++j) {
        residual += original[j] * __shfl_sync(mask, impulse, j);
      }
    } else {
      residual = physical_residual(physical, rows, impulse, rhs);
    }
  }
  return impulse;
}

// capacity == 0 selects PCG. All paths preserve the scaled matrix for retry.
template <int capacity, bool banded = false, class Scalar = double,
          bool packed = false>
__global__ void solve_joint_warp(int rows, std::size_t worlds,
                                 JointSolverOptions options, JointWorkspace ws,
                                 StepStatus *failure) {
  constexpr bool mixed = std::is_same_v<Scalar, float>;
  const bool retry = capacity != 0 && !mixed && ws.selection;
  // Stream ordering makes both the count and the IDs visible. Empty
  // queues return before reading any matrix or touching a report.
  if (retry) {
    worlds = failure->mixed;
  }
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const std::size_t stride = std::size_t(blockDim.x / 32) * gridDim.x;
  for (std::size_t slot =
           std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
       slot < worlds; slot += stride) {
    const auto w = retry ? ws.selection[slot] : slot;
    const auto o = w * rows;
    const auto *a =
        ws.matrix + (packed ? w * (2 * HingeBand::entries) : o * rows);
    const auto *physical =
        packed ? a + HingeBand::entries : ws.physical + o * rows;
    const double scale = lane < rows ? ws.scale[o + lane] : 1;
    const double rhs = lane < rows ? ws.rhs[o + lane] : 0;
    bool valid = finite(scale) && scale > 0 && finite(rhs);
    int iterations = 0, rank = -1;
    double impulse, residual;
    if constexpr (capacity == 0) {
      const auto cg = warp_cg(a, rows, 1, rows, rhs * scale, scale,
                              .1 * options.velocity_tolerance,
                              options.pcg_max_iterations);
      valid = valid && cg.valid;
      iterations = cg.iterations;
      impulse = lane < rows ? cg.x * scale : 0;
      residual = physical_residual(physical, rows, impulse, rhs);
    } else {
      impulse = direct_impulse<capacity, banded, Scalar, packed>(
          a, physical, rows, rhs, scale, options.rank_threshold, rank, valid,
          residual);
    }
    if (lane < rows) {
      ws.impulses[o + lane] = impulse;
    }
    ws.reports[w].impulses[lane] = impulse;
    valid = __all_sync(mask, valid && finite(impulse) && finite(residual));
    const double error = warp_max(fabs(residual));
    if (lane == 0) {
      ws.reports[w].rank = rank;
      ws.reports[w].iterations = iterations;
      ws.reports[w].used_fallback = retry;
      ws.reports[w].stabilization_error = error;
      if (!valid || error > options.velocity_tolerance) {
        // A warp owns exactly one world at a time. Only its leader
        // allocates a retry slot, and only on numerical rejection.
        int *count = mixed && options.direct_fallback ? &failure->mixed
                                                      : &failure->solve;
        const int index = atomicAdd(count, 1);
        if (ws.rejected) {
          ws.rejected[index] = static_cast<int>(w);
        }
      }
    }
  }
}

template <bool compact, bool sparse = false, bool grouped = false,
          bool reuse_response = false>
__global__ void apply_joint_impulses(const BodyProperties *bodies,
                                     const JointRow *joints, int rows,
                                     double *next, std::size_t count,
                                     std::size_t worlds, double dt,
                                     JointWorkspace ws,
                                     StepStatus *failure) {
  // The solve finished earlier in this stream. On rejection leave every
  // predicted velocity intact until all rejected systems have been solved.
  if (failure->solve) {
    return;
  }
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t id = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       id < (grouped ? ws.jacobian.worlds : count); id += stride) {
    const auto body = grouped ? blockIdx.y : id / worlds;
    const auto world = grouped ? id : id % worlds;
    const auto i = grouped ? body * worlds + world : id;
    auto result = load_state(next, count, i);
    if (bodies[body].inverse_mass > 0) {
      Vector angular{}, linear{};
      if constexpr (reuse_response) {
        static_assert(compact && sparse && grouped);
        const auto *delta = hinge_deltas(ws, world);
        angular = delta[body];
        linear = delta[body + ws.refinement.body_count];
      } else if constexpr (sparse) {
        accumulate_joint_impulses<compact>(ws, world, body, rows,
                                           ws.impulses + world * rows,
                                           angular, linear);
      } else if constexpr (compact) {
        // The compact four-hinge layout has no sparse incidence list.
        for (int j = 0; j < HingeBand::rows; j += 5) {
          const bool left = joints[j].a == body;
          if (!left && joints[j].b != body) {
            continue;
          }
          const auto *p = ws.impulses + world * HingeBand::rows + j;
          const Vector impulse{p[0], p[1], p[2]};
          linear = left ? linear - impulse : linear + impulse;
#pragma unroll
          for (int k = 0; k < 5; ++k) {
            angular = angular + ws.jacobian.load(world, j + k, !left) * p[k];
          }
        }
      } else {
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
      }
      if constexpr (!reuse_response) {
        angular = bodies[body].inverse_inertia * angular;
        linear = linear * bodies[body].inverse_mass;
      }
      result.omega = result.omega + angular;
      result.velocity = result.velocity + linear;
      result = retract(result, dt);
    }
    if (!finite(result)) {
      atomicExch(&failure->integration, 1);
    }
    store_state(next, count, i, result);
  }
}

// Each block reads a complete forest for a tile of adjacent worlds. Build
// child-to-parent transforms from the original integrated orientations before
// any thread replaces its pose. Roots include the static parent's world pose.
struct HingeTransform {
  Quaternion q;
  Vector p;
};

__global__ void project_hinge_trees(const JointRow *joints, HingeTree tree,
                                    double *next, std::size_t count,
                                    std::size_t worlds, std::size_t active,
                                    StepStatus *failure) {
  extern __shared__ double storage[];
  auto *local = reinterpret_cast<HingeTransform *>(storage);
  const int edge = threadIdx.y;
  const std::size_t w = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w >= active || failure->solve) {
    return;
  }
  const auto &j = joints[5 * edge];
  const bool reverse = tree.reversed[edge];
  const auto a = (reverse ? j.b : j.a) * worlds + w;
  const auto b = (reverse ? j.a : j.b) * worlds + w;
  const auto parent = load_state(next, count, a);
  auto body = load_state(next, count, b);
  const auto fa = reverse ? j.frame_b : j.frame_a;
  const auto fb = reverse ? j.frame_a : j.frame_b;
  const auto relative = (parent.orientation * fa).conjugate() *
                        (body.orientation * fb);
  if (!(relative.w * relative.w + relative.z * relative.z > 1e-24)) {
    atomicExch(&failure->integration, 1);
  }
  const auto twist = Quaternion{relative.w, 0, 0, relative.z}.normalized();
  auto q = fa * twist * fb.conjugate();
  auto p = (reverse ? j.arm_b : j.arm_a) - q.rotate(reverse ? j.arm_a : j.arm_b);
  if (tree.parent[edge] < 0) {
    p = parent.position + parent.orientation.rotate(p);
    q = parent.orientation * q;
  }
  local[edge * blockDim.x + threadIdx.x] = {q, p};
  __syncthreads();
  for (int i = tree.parent[edge]; i >= 0; i = tree.parent[i]) {
    const auto t = local[i * blockDim.x + threadIdx.x];
    p = t.p + t.q.rotate(p);
    q = t.q * q;
  }
  q = q.normalized();
  body.omega = q.conjugate().rotate(body.orientation.rotate(body.omega));
  body.orientation = q;
  body.position = p;
  if (!finite(body)) {
    atomicExch(&failure->integration, 1);
  }
  store_state(next, count, b, body);
}

void launch_hinge_projection(const JointRow *joints, HingeTree tree,
                             double *next, std::size_t count,
                             std::size_t worlds, std::size_t active,
                             StepStatus *failure, cudaStream_t stream) {
  constexpr int tile = 16;
  const auto bytes = sizeof(HingeTransform) * tile * tree.count;
  project_hinge_trees<<<(active + tile - 1) / tile, dim3(tile, tree.count),
                        bytes, stream>>>(joints, tree, next, count, worlds,
                                         active, failure);
}

static unsigned blocks_for(std::size_t count) {
  return static_cast<unsigned>(
      std::min<std::size_t>((count + 127) / 128, 65535));
}

template <class Scalar>
static void launch_direct(int rows, std::size_t worlds, JointSolverOptions options,
                          JointWorkspace ws, StepStatus *failure,
                          cudaStream_t stream) {
  // Spread sparse retries across SMs with one warp per block. Cap the
  // empty-queue launch cost and use the grid stride for longer queues.
  const unsigned threads = ws.selection ? 32 : 128;
  const unsigned blocks = ws.selection ? std::min<std::size_t>(512, worlds)
                                       : blocks_for(worlds * 32);
  if (rows <= 16) {
    solve_joint_warp<16, false, Scalar><<<blocks, threads, 0, stream>>>(
        rows, worlds, options, ws, failure);
  } else if (ws.compact_hinges) {
    solve_joint_warp<20, true, Scalar, true><<<blocks, threads, 0, stream>>>(
        20, worlds, options, ws, failure);
  } else if (rows == 20 && ws.block_tridiagonal) {
    solve_joint_warp<20, true, Scalar><<<blocks, threads, 0, stream>>>(
        20, worlds, options, ws, failure);
  } else if (rows == 20) {
    solve_joint_warp<20, false, Scalar><<<blocks, threads, 0, stream>>>(
        20, worlds, options, ws, failure);
  } else if (rows <= 24) {
    solve_joint_warp<24, false, Scalar><<<blocks, threads, 0, stream>>>(
        rows, worlds, options, ws, failure);
  } else {
    solve_joint_warp<32, false, Scalar><<<blocks, threads, 0, stream>>>(
        rows, worlds, options, ws, failure);
  }
}

void launch_joint_warp(int rows, std::size_t worlds, JointSolverOptions options,
                       JointWorkspace ws, StepStatus *failure,
                       cudaStream_t stream) {
  if (ws.sparse.wave_count) {
    launch_sparse(rows, worlds, options, ws, failure, stream);
    return;
  }
  if (options.solver == JointSolver::PCG) {
    solve_joint_warp<0><<<blocks_for(worlds * 32), 128, 0, stream>>>(
        rows, worlds, options, ws, failure);
    return;
  }
  if (options.solver == JointSolver::MixedDirect) {
    // cuSOLVER info is idle until Direct finishes. Its input queue must
    // be separate from the IDs Direct leaves for Eigen reconstruction.
    auto mixed = ws;
    mixed.rejected = ws.info;
    launch_direct<float>(rows, worlds, options, mixed, failure, stream);
    if (!options.direct_fallback) {
      return;
    }
    ws.selection = mixed.rejected;
  }
  launch_direct<double>(rows, worlds, options, ws, failure, stream);
}

void launch_joint_apply(const BodyProperties *bodies, const JointRow *joints,
                        int rows, double *next, std::size_t count,
                        std::size_t worlds, double dt, JointWorkspace ws,
                        StepStatus *failure, cudaStream_t stream) {
  if (ws.sparse.columns && ws.jacobian.worlds < worlds) {
    const dim3 grid(blocks_for(ws.jacobian.worlds), count / worlds);
    if (ws.refinement.angular) {
      apply_joint_impulses<true, true, true, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, next, count, worlds, dt, ws, failure);
    } else if (ws.revolute_only) {
      apply_joint_impulses<true, true, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, next, count, worlds, dt, ws, failure);
    } else {
      apply_joint_impulses<false, true, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, next, count, worlds, dt, ws, failure);
    }
    return;
  }
  const auto blocks = blocks_for(count);
  if (ws.sparse.columns && ws.revolute_only) {
    apply_joint_impulses<true, true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, next, count, worlds, dt, ws, failure);
  } else if (ws.sparse.columns) {
    apply_joint_impulses<false, true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, next, count, worlds, dt, ws, failure);
  } else if (ws.compact_hinges) {
    apply_joint_impulses<true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, next, count, worlds, dt, ws, failure);
  } else {
    apply_joint_impulses<false><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, next, count, worlds, dt, ws, failure);
  }
}

cudaError_t launch_joint_system(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                const double *state, const double *forces,
                                double *predicted, std::size_t count,
                                std::size_t worlds, Vector gravity, double dt,
                                JointSolverOptions options, JointWorkspace ws,
                                cudaStream_t stream, cudaEvent_t rows_done) {
  const bool grouped = ws.sparse.columns && ws.jacobian.worlds < worlds;
  if (grouped) {
    const dim3 grid(blocks_for(ws.jacobian.worlds), count / worlds);
    predict_bodies<true><<<grid, 128, 0, stream>>>(
        bodies, state, forces, predicted, count, worlds, gravity, dt,
        ws.jacobian.worlds);
  } else {
    predict_bodies<false><<<blocks_for(count), 128, 0, stream>>>(
        bodies, state, forces, predicted, count, worlds, gravity, dt);
  }
  const auto blocks = blocks_for(worlds * ws.joint_count);
  const double bias = options.baumgarte_factor / dt;
  const auto *incoming = options.hinge_integration == HingeIntegration::Standard
                             ? nullptr
                             : state;
  const bool paired = ws.sparse.columns &&
                      (!ws.sparse.scale_matrix || ws.sparse.paired_contacts);
  if (grouped) {
    const dim3 grid(blocks_for(ws.jacobian.worlds), ws.joint_count);
    if (ws.revolute_only && ws.sparse.scale_matrix && !ws.refinement.angular) {
      assemble_joint_rows<true, true, false, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, predicted, count, worlds, bias, ws, incoming, .5 * dt, state);
    } else if (ws.revolute_only) {
      assemble_joint_rows<true, true, true, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, predicted, count, worlds, bias, ws, incoming, .5 * dt, state);
    } else {
      assemble_joint_rows<false, true, false, true><<<grid, 128, 0, stream>>>(
          bodies, joints, rows, predicted, count, worlds, bias, ws, nullptr, 0, state);
    }
  } else if (paired && ws.revolute_only) {
    assemble_joint_rows<true, true, true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, predicted, count, worlds, bias, ws, incoming, .5 * dt, state);
  } else if (ws.jacobian.data && !ws.revolute_only) {
    assemble_joint_rows<false, true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, predicted, count, worlds, bias, ws, nullptr, 0, state);
  } else if (ws.jacobian.data) {
    assemble_joint_rows<true, true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, predicted, count, worlds, bias, ws, incoming, .5 * dt, state);
  } else if (ws.revolute_only) {
    assemble_joint_rows<true><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, predicted, count, worlds, bias, ws, incoming, .5 * dt, state);
  } else {
    assemble_joint_rows<false><<<blocks, 128, 0, stream>>>(
        bodies, joints, rows, predicted, count, worlds, bias, ws, nullptr, 0, state);
  }
  if (rows_done) {
    const auto status = cudaEventRecord(rows_done, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  if constexpr (!wide_joints) if (paired) {
    const auto grid = (ws.jacobian.worlds + 1) / 2;
    if (ws.refinement.angular) {
      assemble_paired<false, true><<<grid, 512, 0, stream>>>(
          bodies, joints, rows, ws);
    } else if (ws.sparse.scale_matrix) {
      assemble_paired<false, false, true><<<grid, 512, 0, stream>>>(
          bodies, joints, rows, ws);
    } else if (ws.revolute_only) {
      assemble_paired<false><<<grid, 512, 0, stream>>>(
          bodies, joints, rows, ws);
    } else {
      assemble_paired<true><<<grid, 512, 0, stream>>>(
          bodies, joints, rows, ws);
    }
    return cudaSuccess;
  }
  if (ws.sparse.columns && ws.revolute_only) {
    assemble_packed<true><<<ws.jacobian.worlds, 384, 0, stream>>>(
        bodies, joints, rows, ws);
    return cudaSuccess;
  }
  if (ws.sparse.columns) {
    assemble_packed<true, true><<<ws.jacobian.worlds, 384, 0, stream>>>(
        bodies, joints, rows, ws);
    return cudaSuccess;
  }
  if (ws.compact_hinges) {
    constexpr int threads = ((HingeBand::entries + 31) / 32) * 32;
    assemble_packed<false><<<worlds, threads, 0, stream>>>(
        bodies, joints, rows, ws);
    return cudaSuccess;
  }
  return launch_dense_joint_matrix(bodies, joints, rows, worlds, ws, stream);
}

cudaError_t launch_dense_joint_matrix(const BodyProperties *bodies,
                                      const JointRow *joints, int rows,
                                      std::size_t worlds, JointWorkspace ws,
                                      cudaStream_t stream) {
  if (ws.clear_prefix) {
    const auto clear = cudaMemsetAsync(
        ws.matrix, 0, ws.clear_prefix * rows * rows * sizeof(double), stream);
    if (clear != cudaSuccess) {
      return clear;
    }
  }
  assemble_joint_matrix<<<blocks_for(worlds * ws.pair_count), 128, 0, stream>>>(
      bodies, joints, rows, worlds, ws);
  return cudaSuccess;
}

void launch_joint_solution(const BodyProperties *bodies, const JointRow *joints,
                           int rows, std::size_t active,
                           JointSolverOptions options, JointWorkspace ws,
                           int *failure, cudaStream_t stream) {
  if (options.reconstruction == ImpulseReconstruction::WarpPerWorld) {
    solve_joint_impulses_warp<<<blocks_for(active * 32), 128, 0, stream>>>(
        bodies, joints, rows, active, options, ws, failure);
  } else {
    solve_joint_impulses<<<blocks_for(active), 128, 0, stream>>>(
        bodies, joints, rows, active, options, ws, failure);
  }
}
} // namespace rapide::gpu::detail::RAPIDE_HINGE_NAMESPACE
