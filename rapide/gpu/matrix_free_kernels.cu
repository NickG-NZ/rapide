#include "rapide/gpu/matrix_free_kernels.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace rapide::gpu::detail {
namespace {

constexpr std::size_t dv_shared_limit = 36 * 1024;
constexpr std::size_t warp_block_smem_limit = 46 * 1024;
constexpr unsigned full_warp_mask = 0xffffffffu;

__device__ __forceinline__ float warp_sum_f(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(full_warp_mask, value, offset);
  }
  return __shfl_sync(full_warp_mask, value, 0);
}

__device__ __forceinline__ float warp_max_f(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(full_warp_mask, value, offset));
  }
  return __shfl_sync(full_warp_mask, value, 0);
}

__device__ __forceinline__ double block_sum(double val, double *warp_buf) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  val = warp_sum(val);
  if (lane == 0) {
    warp_buf[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    double total = lane < num_warps ? warp_buf[lane] : 0.;
    total = warp_sum(total);
    if (lane == 0) {
      warp_buf[32] = total;
    }
  }
  __syncthreads();
  return warp_buf[32];
}

__device__ __forceinline__ double block_max(double val, double *warp_buf) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  val = warp_max(val);
  if (lane == 0) {
    warp_buf[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    double best = lane < num_warps ? warp_buf[lane] : 0.;
    best = warp_max(best);
    if (lane == 0) {
      warp_buf[32] = best;
    }
  }
  __syncthreads();
  return warp_buf[32];
}

__global__ void mf_predict_bodies(const BodyProperties *bodies,
                                  const double *state, const double *forces,
                                  double *next, std::size_t count,
                                  std::size_t worlds, Vector gravity,
                                  double dt) {
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    store_state(next, count, i,
                predict(bodies[i / worlds], load_state(state, count, i),
                        load_force(forces, count, i), gravity, dt));
  }
}

template <bool RevoluteOnly>
__global__ void mf_assemble_rows(const JointRow *joint_rows,
                                 const double *predicted, std::size_t count,
                                 std::size_t worlds, double bias,
                                 MatrixFreeWorkspace ws,
                                 const double *incoming, double half_dt) {
  const std::size_t total = worlds * static_cast<std::size_t>(ws.joint_count);
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::size_t world = idx % worlds;
    const int j = static_cast<int>(idx / worlds);
    const auto desc = ws.joints[j];
    const int first = desc.first_row;
    const int n = desc.row_count;
    const auto &first_row = joint_rows[first];
    const auto a = load_state(
        predicted, count, static_cast<std::size_t>(desc.a) * worlds + world);
    const auto b = load_state(
        predicted, count, static_cast<std::size_t>(desc.b) * worlds + world);
    const auto g = joint_geometry(first_row, a, b, desc.angular);
    Vector chord{}, bend{};
    if constexpr (RevoluteOnly) {
      if (incoming) {
        const auto wa = g.a.to_world(
            load_state(incoming, count,
                       static_cast<std::size_t>(desc.a) * worlds + world)
                .omega);
        const auto wb = g.b.to_world(
            load_state(incoming, count,
                       static_cast<std::size_t>(desc.b) * worlds + world)
                .omega);
        chord = (wb.cross(wb.cross(g.arm_b)) - wa.cross(wa.cross(g.arm_a))) *
                half_dt;
        bend = g.b.to_body(wb.cross(wa)) * half_dt;
      }
    }
    const std::size_t row_base = world * static_cast<std::size_t>(ws.row_count);
    for (int k = 0; k < n; ++k) {
      const int r = first + k;
      const auto rv = assemble_row<RevoluteOnly>(joint_rows[r], g);
      const std::size_t o = row_base + r;
      ws.jac_ang_a[o] = rv.angular_a;
      ws.jac_ang_b[o] = rv.angular_b;
      if constexpr (!RevoluteOnly) {
        ws.jac_lin_b[o] = rv.linear_b;
      }
      double rhs = -dot(rv.angular_a, a.omega) - dot(rv.linear_a, a.velocity) -
                   dot(rv.angular_b, b.omega) - dot(rv.linear_b, b.velocity) -
                   bias * rv.residual;
      if constexpr (RevoluteOnly) {
        if (incoming) {
          rhs -= k < 3 ? component(chord, k) : dot(rv.angular_b, bend);
        }
      }
      ws.rhs[o] = rhs;
    }
  }
}

template <bool RevoluteOnly, bool BuildBlocks>
__global__ void mf_setup_preconditioner(const BodyProperties *bodies,
                                        std::size_t worlds,
                                        MatrixFreeWorkspace ws) {
  const std::size_t total = worlds * static_cast<std::size_t>(ws.joint_count);
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::size_t world = idx % worlds;
    const int j = static_cast<int>(idx / worlds);
    const auto desc = ws.joints[j];
    const std::size_t row_base = world * static_cast<std::size_t>(ws.row_count);
    const Vector *ja = ws.jac_ang_a + row_base;
    const Vector *jb = ws.jac_ang_b + row_base;
    const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
    if constexpr (BuildBlocks) {
      double *inv = ws.inv_blocks +
                    world * static_cast<std::size_t>(ws.block_entries) +
                    desc.block_offset;
      compute_joint_inv_block<RevoluteOnly>(desc, bodies, ja, jb, jl, inv);
    } else {
      const auto &ba = bodies[desc.a];
      const auto &bb = bodies[desc.b];
      for (int k = 0; k < desc.row_count; ++k) {
        const int r = desc.first_row + k;
        const Vector wa = ja[r], wb = jb[r];
        const double lin_norm2 =
            RevoluteOnly ? (k < 3 ? 1. : 0.) : dot(jl[r], jl[r]);
        double diag = 0.;
        if (ba.inverse_mass > 0.) {
          diag +=
              dot(wa, ba.inverse_inertia * wa) + ba.inverse_mass * lin_norm2;
        }
        if (bb.inverse_mass > 0.) {
          diag +=
              dot(wb, bb.inverse_inertia * wb) + bb.inverse_mass * lin_norm2;
        }
        ws.diag_inv[row_base + r] =
            (finite(diag) && diag > 0.) ? 1. / diag : 0.;
      }
    }
  }
}

template <bool RevoluteOnly, bool BuildBlocks>
__global__ void mf_setup_preconditioner_f(const BodyProperties *bodies,
                                          std::size_t worlds,
                                          MatrixFreeWorkspace ws) {
  const std::size_t total = worlds * static_cast<std::size_t>(ws.joint_count);
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    const std::size_t world = idx % worlds;
    const int j = static_cast<int>(idx / worlds);
    const auto desc = ws.joints[j];
    const std::size_t row_base = world * static_cast<std::size_t>(ws.row_count);
    const Vector *ja = ws.jac_ang_a + row_base;
    const Vector *jb = ws.jac_ang_b + row_base;
    const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
    if constexpr (BuildBlocks) {
      float *inv = ws.inv_blocks_f +
                   world * static_cast<std::size_t>(ws.block_entries) +
                   desc.block_offset;
      compute_joint_inv_block_f<RevoluteOnly>(desc, bodies, ja, jb, jl, inv);
    } else {
      const auto &ba = bodies[desc.a];
      const auto &bb = bodies[desc.b];
      const float ima = static_cast<float>(ba.inverse_mass);
      const float imb = static_cast<float>(bb.inverse_mass);
      for (int k = 0; k < desc.row_count; ++k) {
        const int r = desc.first_row + k;
        const VectorF wa = to_float(ja[r]), wb = to_float(jb[r]);
        const float lin_norm2 = RevoluteOnly
                                    ? (k < 3 ? 1.f : 0.f)
                                    : dotf(to_float(jl[r]), to_float(jl[r]));
        float diag = 0.f;
        if (ima > 0.f) {
          diag +=
              dotf(wa, mat3f_mul(ba.inverse_inertia, wa)) + ima * lin_norm2;
        }
        if (imb > 0.f) {
          diag +=
              dotf(wb, mat3f_mul(bb.inverse_inertia, wb)) + imb * lin_norm2;
        }
        ws.diag_inv_f[row_base + r] =
            (finitef(diag) && diag > 0.f) ? 1.f / diag : 0.f;
      }
    }
  }
}

// Benchmark control kernel: assemble the full R x R Delassus matrix W = J M^-1
// J^T in global memory so the tiled assembled control uses the identical
// strided PCG mapping as MatrixFree while reading an assembled matrix.
template <bool RevoluteOnly>
__global__ void mf_assemble_dense_control(const BodyProperties *bodies,
                                          const JointRow *joint_rows,
                                          std::size_t worlds,
                                          MatrixFreeWorkspace ws) {
  const std::size_t world = blockIdx.x;
  if (world >= worlds) {
    return;
  }
  const int R = ws.row_count;
  const std::size_t row_base = world * static_cast<std::size_t>(R);
  double *W = ws.assembled_matrix +
              world * static_cast<std::size_t>(R) * static_cast<std::size_t>(R);
  const Vector *ja = ws.jac_ang_a + row_base;
  const Vector *jb = ws.jac_ang_b + row_base;
  const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
  const int total = R * R;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int i = idx / R;
    const int j = idx % R;
    const auto ri = joint_rows[i];
    const auto rj = joint_rows[j];
    const Vector lbi =
        RevoluteOnly ? ((i % 5) < 3 ? basis(i % 5) : Vector{}) : jl[i];
    const Vector lbj =
        RevoluteOnly ? ((j % 5) < 3 ? basis(j % 5) : Vector{}) : jl[j];
    double val = 0.;
    if (ri.a == rj.a && bodies[ri.a].inverse_mass > 0.) {
      val += dot(ja[i], bodies[ri.a].inverse_inertia * ja[j]) +
             bodies[ri.a].inverse_mass * dot(lbi, lbj);
    }
    if (ri.a == rj.b && bodies[ri.a].inverse_mass > 0.) {
      val += dot(ja[i], bodies[ri.a].inverse_inertia * jb[j]) -
             bodies[ri.a].inverse_mass * dot(lbi, lbj);
    }
    if (ri.b == rj.a && bodies[ri.b].inverse_mass > 0.) {
      val += dot(jb[i], bodies[ri.b].inverse_inertia * ja[j]) -
             bodies[ri.b].inverse_mass * dot(lbi, lbj);
    }
    if (ri.b == rj.b && bodies[ri.b].inverse_mass > 0.) {
      val += dot(jb[i], bodies[ri.b].inverse_inertia * jb[j]) +
             bodies[ri.b].inverse_mass * dot(lbi, lbj);
    }
    W[idx] = val;
  }
}

// ============================================================================
// Warp-per-world (32-thread, ZERO __syncthreads()) bilateral fast paths for
// B <= 32, R <= 128. Four independent worlds run concurrently per 128-thread
// block with register-resident PCG vectors and shared body twists.
// ============================================================================

inline std::size_t align_up(std::size_t v, std::size_t align) {
  return (v + align - 1) & ~(align - 1);
}

inline std::size_t warp_f64_bytes_per_warp(int B, int R,
                                           MatrixFreePreconditioner mode) {
  std::size_t b = static_cast<std::size_t>(2) * B * sizeof(Vector);
  b += static_cast<std::size_t>(mode == MatrixFreePreconditioner::Diagonal ? 1
                                                                           : 2) *
       R * sizeof(double);
  return align_up(b, 16);
}

inline std::size_t warp_mixed_bytes_per_warp(int B, int R, int block_entries,
                                             bool revolute_only,
                                             MatrixFreePreconditioner mode) {
  // FP64 region (dv_ang_d[B], dv_lin_d[B], buf_d[R], optional z_d[R] for
  // fallback)
  std::size_t d_bytes = static_cast<std::size_t>(2) * B * sizeof(Vector) +
                        static_cast<std::size_t>(
                            mode == MatrixFreePreconditioner::Diagonal ? 1 : 2) *
                            R * sizeof(double);
  d_bytes = align_up(d_bytes, 16);
  // FP32 region (dv_ang_f[B], dv_lin_f[B], ja_f[R], jb_f[R], [jl_f[R]],
  // p_f[R], r_f[R], [z_f[R]], precond_f)
  std::size_t f_bytes =
      static_cast<std::size_t>(2) * B * sizeof(VectorF) +
      static_cast<std::size_t>(revolute_only ? 2 : 3) * R * sizeof(VectorF) +
      static_cast<std::size_t>(mode == MatrixFreePreconditioner::Diagonal ? 1
                                                                          : 3) *
          R * sizeof(float);
  if (mode == MatrixFreePreconditioner::Diagonal) {
    f_bytes += static_cast<std::size_t>(R) * sizeof(float);
  } else {
    f_bytes += static_cast<std::size_t>(block_entries) * sizeof(float);
  }
  return align_up(d_bytes + f_bytes, 16);
}

template <bool RevoluteOnly>
__device__ __forceinline__ void apply_W64_warp(
    int lane, int B, int R, const BodyProperties *bodies,
    const JointRow *joint_rows, const MatrixFreeWorkspace &ws, const Vector *ja,
    const Vector *jb, const Vector *jl, const double p_reg[4], double q_reg[4],
    double *p_buf, Vector *dv_ang, Vector *dv_lin) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      p_buf[r] = p_reg[k];
    }
  }
  __syncwarp(full_warp_mask);
  if (lane < B) {
    mf_body_gather<RevoluteOnly>(lane, bodies[lane], ws.joints, ws.body_offsets,
                                 ws.body_endpoints, ja, jb, jl, p_buf,
                                 dv_ang[lane], dv_lin[lane]);
  }
  __syncwarp(full_warp_mask);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    q_reg[k] = r < R ? mf_row_project<RevoluteOnly>(r, joint_rows[r], ja, jb,
                                                    jl, dv_ang, dv_lin)
                     : 0.;
  }
  __syncwarp(full_warp_mask);
}

template <bool RevoluteOnly>
__device__ __forceinline__ void apply_W32_warp(
    int lane, int B, int R, const BodyProperties *bodies,
    const JointRow *joint_rows, const MatrixFreeWorkspace &ws,
    const VectorF *ja, const VectorF *jb, const VectorF *jl,
    const float p_reg[4], float q_reg[4], float *p_buf, VectorF *dv_ang,
    VectorF *dv_lin) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      p_buf[r] = p_reg[k];
    }
  }
  __syncwarp(full_warp_mask);
  if (lane < B) {
    mf_body_gather_f<RevoluteOnly>(lane, bodies[lane], ws.joints,
                                   ws.body_offsets, ws.body_endpoints, ja, jb,
                                   jl, p_buf, dv_ang[lane], dv_lin[lane]);
  }
  __syncwarp(full_warp_mask);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      const auto desc = joint_rows[r];
      const int a = desc.a, b = desc.b;
      float v = dotf(ja[r], dv_ang[a]) + dotf(jb[r], dv_ang[b]);
      if constexpr (RevoluteOnly) {
        const int axis = r % 5;
        if (axis < 3) {
          v += componentf(dv_lin[b] - dv_lin[a], axis);
        }
      } else {
        v += dotf(jl[r], dv_lin[b] - dv_lin[a]);
      }
      q_reg[k] = v;
    } else {
      q_reg[k] = 0.f;
    }
  }
  __syncwarp(full_warp_mask);
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool FromFloat>
__device__ __forceinline__ void apply_P64_warp(
    int lane, int B, int J, int R, const BodyProperties *bodies,
    const MatrixFreeWorkspace &ws, const Vector *ja, const Vector *jb,
    const Vector *jl, const void *diag_inv, const void *inv_blocks,
    const double r_reg[4], double z_reg[4], double *r_buf, double *z_buf,
    Vector *dv_ang, Vector *dv_lin, double ssor_omega) {
  if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        const double d = FromFloat
                             ? static_cast<double>(
                                   static_cast<const float *>(diag_inv)[r])
                             : static_cast<const double *>(diag_inv)[r];
        z_reg[k] = d * r_reg[k];
      } else {
        z_reg[k] = 0.;
      }
    }
  } else if constexpr (Mode == MatrixFreePreconditioner::BlockJacobi) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        r_buf[r] = r_reg[k];
      }
    }
    __syncwarp(full_warp_mask);
    for (int j = lane; j < J; j += 32) {
      const auto desc = ws.joints[j];
      const int n = desc.row_count;
      const int first = desc.first_row;
      for (int i = 0; i < n; ++i) {
        double sum = 0.;
        for (int m = 0; m < n; ++m) {
          const double inv_im =
              FromFloat
                  ? static_cast<double>(static_cast<const float *>(
                        inv_blocks)[desc.block_offset + i * n + m])
                  : static_cast<const double *>(
                        inv_blocks)[desc.block_offset + i * n + m];
          sum += inv_im * r_buf[first + m];
        }
        z_buf[first + i] = sum;
      }
    }
    __syncwarp(full_warp_mask);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < R ? z_buf[r] : 0.;
    }
    __syncwarp(full_warp_mask);
  } else {
    // Symmetric Colored Block SSOR in FP64 (casts float inv_blocks if fallback)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        r_buf[r] = r_reg[k];
        z_buf[r] = 0.;
      }
    }
    if (lane < B) {
      dv_ang[lane] = {};
      dv_lin[lane] = {};
    }
    __syncwarp(full_warp_mask);
    const int C = ws.color_count;
    auto sweep_color = [&](int c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + lane; idx < end; idx += 32) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        if constexpr (!FromFloat) {
          mf_ssor_update_joint<RevoluteOnly>(
              desc, bodies, ja, jb, jl,
              static_cast<const double *>(inv_blocks), r_buf, ssor_omega, z_buf,
              dv_ang, dv_lin);
        } else {
          double inv_d[36];
          const int k2 = desc.row_count * desc.row_count;
          const float *src =
              static_cast<const float *>(inv_blocks) + desc.block_offset;
          for (int t = 0; t < k2; ++t) {
            inv_d[t] = static_cast<double>(src[t]);
          }
          auto local_desc = desc;
          local_desc.block_offset = 0;
          mf_ssor_update_joint<RevoluteOnly>(local_desc, bodies, ja, jb, jl,
                                             inv_d, r_buf, ssor_omega, z_buf,
                                             dv_ang, dv_lin);
        }
      }
      __syncwarp(full_warp_mask);
    };
    for (int c = 0; c < C; ++c) {
      sweep_color(c);
    }
    const int last_back = (ssor_omega == 1.0) ? C - 2 : C - 1;
    for (int c = last_back; c >= 0; --c) {
      sweep_color(c);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < R ? z_buf[r] : 0.;
    }
    __syncwarp(full_warp_mask);
  }
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode>
__device__ __forceinline__ void apply_P32_warp(
    int lane, int B, int J, int R, const BodyProperties *bodies,
    const MatrixFreeWorkspace &ws, const VectorF *ja, const VectorF *jb,
    const VectorF *jl, const float *diag_inv_f, const float *inv_blocks_f,
    const float r_reg[4], float z_reg[4], float *r_buf, float *z_buf,
    VectorF *dv_ang, VectorF *dv_lin, float ssor_omega) {
  if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < R ? diag_inv_f[r] * r_reg[k] : 0.f;
    }
  } else if constexpr (Mode == MatrixFreePreconditioner::BlockJacobi) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        r_buf[r] = r_reg[k];
      }
    }
    __syncwarp(full_warp_mask);
    for (int j = lane; j < J; j += 32) {
      const auto desc = ws.joints[j];
      const int n = desc.row_count;
      const int first = desc.first_row;
      const float *inv = inv_blocks_f + desc.block_offset;
      for (int i = 0; i < n; ++i) {
        float sum = 0.f;
        for (int m = 0; m < n; ++m) {
          sum += inv[i * n + m] * r_buf[first + m];
        }
        z_buf[first + i] = sum;
      }
    }
    __syncwarp(full_warp_mask);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < R ? z_buf[r] : 0.f;
    }
    __syncwarp(full_warp_mask);
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        r_buf[r] = r_reg[k];
        z_buf[r] = 0.f;
      }
    }
    if (lane < B) {
      dv_ang[lane] = {};
      dv_lin[lane] = {};
    }
    __syncwarp(full_warp_mask);
    const int C = ws.color_count;
    for (int c = 0; c < C; ++c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + lane; idx < end; idx += 32) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        mf_ssor_update_joint_f<RevoluteOnly>(desc, bodies, ja, jb, jl,
                                             inv_blocks_f, r_buf, ssor_omega,
                                             z_buf, dv_ang, dv_lin);
      }
      __syncwarp(full_warp_mask);
    }
    const int last_back = (ssor_omega == 1.f) ? C - 2 : C - 1;
    for (int c = last_back; c >= 0; --c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + lane; idx < end; idx += 32) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        mf_ssor_update_joint_f<RevoluteOnly>(desc, bodies, ja, jb, jl,
                                             inv_blocks_f, r_buf, ssor_omega,
                                             z_buf, dv_ang, dv_lin);
      }
      __syncwarp(full_warp_mask);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < R ? z_buf[r] : 0.f;
    }
    __syncwarp(full_warp_mask);
  }
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool Assembled>
__global__ void mf_solve_bilateral_warp_f64(
    const BodyProperties *bodies, const JointRow *joint_rows,
    std::size_t worlds, JointSolverOptions options, MatrixFreeWorkspace ws,
    StepStatus *failure, std::size_t bytes_per_warp) {
  extern __shared__ char smem_raw[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::size_t world =
      static_cast<std::size_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (world >= worlds) {
    return;
  }

  const int B = ws.body_count;
  const int J = ws.joint_count;
  const int R = ws.row_count;
  const std::size_t row_base = world * static_cast<std::size_t>(R);
  const std::size_t body_base = world * static_cast<std::size_t>(B);

  char *w_mem = smem_raw + static_cast<std::size_t>(warp) * bytes_per_warp;
  Vector *dv_ang = reinterpret_cast<Vector *>(w_mem);
  Vector *dv_lin = dv_ang + B;
  double *buf_d = reinterpret_cast<double *>(dv_lin + B);
  double *z_buf = Mode == MatrixFreePreconditioner::Diagonal ? nullptr : buf_d + R;

  const Vector *ja = ws.jac_ang_a + row_base;
  const Vector *jb = ws.jac_ang_b + row_base;
  const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
  const double *diag_inv =
      Mode == MatrixFreePreconditioner::Diagonal ? ws.diag_inv + row_base : nullptr;
  const double *inv_blocks =
      Mode != MatrixFreePreconditioner::Diagonal
          ? ws.inv_blocks + world * static_cast<std::size_t>(ws.block_entries)
          : nullptr;
  const double *W_asm =
      Assembled
          ? ws.assembled_matrix + world * static_cast<std::size_t>(R) *
                                      static_cast<std::size_t>(R)
          : nullptr;

  double x_r[4] = {}, r_r[4] = {}, z_r[4] = {}, p_r[4] = {}, q_r[4] = {},
         rhs_r[4] = {};
  double local_bmax = 0.;
  bool bad_rhs = false;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      const double b = ws.rhs[row_base + r];
      rhs_r[k] = b;
      r_r[k] = b;
      if (!finite(b)) {
        bad_rhs = true;
      } else {
        local_bmax = fmax(local_bmax, fabs(b));
      }
    }
  }
  if (lane < B) {
    dv_ang[lane] = {};
    dv_lin[lane] = {};
  }
  __syncwarp(full_warp_mask);

  bool valid = !__any_sync(full_warp_mask, bad_rhs);
  const double b_inf = warp_max(local_bmax);
  bool converged = valid && (b_inf <= options.velocity_tolerance);
  double exact_err = valid ? b_inf : CUDART_INF;
  int iterations = 0;

  auto apply_op = [&](const double pv[4], double qv[4]) {
    if constexpr (Assembled) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          buf_d[r] = pv[k];
        }
      }
      __syncwarp(full_warp_mask);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          const double *row = W_asm + r * R;
          double sum = 0.;
          for (int c = 0; c < R; ++c) {
            sum += row[c] * buf_d[c];
          }
          qv[k] = sum;
        } else {
          qv[k] = 0.;
        }
      }
      __syncwarp(full_warp_mask);
    } else {
      apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                   jl, pv, qv, buf_d, dv_ang, dv_lin);
    }
  };

  if (valid && !converged) {
    apply_P64_warp<RevoluteOnly, Mode, false>(
        lane, B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_r, z_r,
        buf_d, z_buf, dv_ang, dv_lin, options.matrix_free_ssor_omega);
    double local_rho = 0.;
    bool z_bad = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      p_r[k] = z_r[k];
      if (!finite(z_r[k])) {
        z_bad = true;
      }
      local_rho += r_r[k] * z_r[k];
    }
    if (__any_sync(full_warp_mask, z_bad)) {
      valid = false;
    }
    double rho = warp_sum(local_rho);
    if (!finite(rho) || rho <= 0.) {
      valid = false;
    }
    const double tol = options.velocity_tolerance;
    const double trigger = .5 * tol;
    const int max_iters = options.matrix_free_max_iterations;

    for (int iter = 1; valid && iter <= max_iters; ++iter) {
      apply_op(p_r, q_r);
      double local_gamma = 0.;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        local_gamma += p_r[k] * q_r[k];
      }
      const double gamma = warp_sum(local_gamma);
      if (!finite(gamma) || gamma <= 0.) {
        break;
      }
      const double alpha = rho / gamma;
      double local_max = 0.;
      bool step_bad = !finite(alpha);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          x_r[k] += alpha * p_r[k];
          r_r[k] -= alpha * q_r[k];
          if (!finite(x_r[k]) || !finite(r_r[k])) {
            step_bad = true;
          } else {
            local_max = fmax(local_max, fabs(r_r[k]));
          }
        }
      }
      if (__any_sync(full_warp_mask, step_bad)) {
        valid = false;
        iterations = iter;
        break;
      }
      const double r_inf = warp_max(local_max);
      iterations = iter;

      if (r_inf <= trigger || iter == max_iters) {
        // Always certify exact matrix-free FP64 residual and compute dv!
        apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                     jl, x_r, q_r, buf_d, dv_ang, dv_lin);
        double local_ex = 0.;
        bool ex_bad = false;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = lane + 32 * k;
          if (r < R) {
            const double er = rhs_r[k] - q_r[k];
            if (!finite(er)) {
              ex_bad = true;
            } else {
              local_ex = fmax(local_ex, fabs(er));
            }
          }
        }
        exact_err = warp_max(local_ex);
        if (__any_sync(full_warp_mask, ex_bad) || !finite(exact_err)) {
          valid = false;
          break;
        }
        if (exact_err <= tol) {
          converged = true;
          break;
        }
        if (iter == max_iters) {
          break;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = lane + 32 * k;
          r_r[k] = r < R ? rhs_r[k] - q_r[k] : 0.;
        }
        apply_P64_warp<RevoluteOnly, Mode, false>(
            lane, B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_r,
            z_r, buf_d, z_buf, dv_ang, dv_lin, options.matrix_free_ssor_omega);
        double local_rr = 0.;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          p_r[k] = z_r[k];
          local_rr += r_r[k] * z_r[k];
        }
        rho = warp_sum(local_rr);
        if (!finite(rho) || rho <= 0.) {
          break;
        }
        continue;
      }

      apply_P64_warp<RevoluteOnly, Mode, false>(
          lane, B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_r, z_r,
          buf_d, z_buf, dv_ang, dv_lin, options.matrix_free_ssor_omega);
      double local_nrho = 0.;
      bool nz_bad = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (!finite(z_r[k])) {
          nz_bad = true;
        }
        local_nrho += r_r[k] * z_r[k];
      }
      const double next_rho = warp_sum(local_nrho);
      if (__any_sync(full_warp_mask, nz_bad) || !finite(next_rho) ||
          next_rho <= 0.) {
        break;
      }
      const double beta = next_rho / rho;
      if (!finite(beta)) {
        valid = false;
        break;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        p_r[k] = z_r[k] + beta * p_r[k];
      }
      rho = next_rho;
    }

    if (valid && !converged) {
      apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                   jl, x_r, q_r, buf_d, dv_ang, dv_lin);
      double local_ex = 0.;
      bool ex_bad = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          const double er = rhs_r[k] - q_r[k];
          if (!finite(er)) {
            ex_bad = true;
          } else {
            local_ex = fmax(local_ex, fabs(er));
          }
        }
      }
      exact_err = warp_max(local_ex);
      if (__any_sync(full_warp_mask, ex_bad) || !finite(exact_err)) {
        valid = false;
      } else if (exact_err <= tol) {
        converged = true;
      }
    }
  }

  bool dv_bad = false;
  if (lane < B) {
    if (!finite(dv_ang[lane]) || !finite(dv_lin[lane])) {
      dv_bad = true;
    }
    ws.dv_ang[body_base + lane] = dv_ang[lane];
    ws.dv_lin[body_base + lane] = dv_lin[lane];
  }
  if (__any_sync(full_warp_mask, dv_bad)) {
    valid = false;
    converged = false;
  }

  auto &report = ws.reports[world];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      ws.impulses[row_base + r] = x_r[k];
    }
    if (r < max_joint_rows) {
      report.impulses[r] = r < R ? x_r[k] : 0.;
    }
  }
  if (lane == 0) {
    report.rank = -1;
    report.iterations = iterations;
    report.used_fallback = false;
    report.stabilization_error = valid ? exact_err : CUDART_INF;
    if (!valid || !converged || exact_err > options.velocity_tolerance) {
      atomicExch(&failure->solve, 1);
    }
  }
}

// Mixed-precision iterative-refinement warp-per-world solver (B <= 32, R <= 128):
// - Runs inner matrix-free PCG entirely in FP32 inside shared memory & registers
//   with zero __syncthreads().
// - Certifies exact unscaled FP64 physical residual W_64 x_d = b_d after each
//   outer round; accepts ONLY when max |b_d - W_64 x_d| <= velocity_tolerance.
// - If FP32 refinement ever stalls on an ill-conditioned world, seamlessly
//   finishes in exact FP64 matrix-free PCG inside the same warp (zero dense
//   allocation/retry!).
template <bool RevoluteOnly, MatrixFreePreconditioner Mode>
__global__ void mf_solve_bilateral_warp_mixed(
    const BodyProperties *bodies, const JointRow *joint_rows,
    std::size_t worlds, JointSolverOptions options, MatrixFreeWorkspace ws,
    StepStatus *failure, std::size_t bytes_per_warp) {
  extern __shared__ char smem_raw[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::size_t world =
      static_cast<std::size_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (world >= worlds) {
    return;
  }

  const int B = ws.body_count;
  const int J = ws.joint_count;
  const int R = ws.row_count;
  const std::size_t row_base = world * static_cast<std::size_t>(R);
  const std::size_t body_base = world * static_cast<std::size_t>(B);

  // Partition per-warp shared memory: FP64 section first, then FP32 section.
  char *w_mem = smem_raw + static_cast<std::size_t>(warp) * bytes_per_warp;
  Vector *dv_ang_d = reinterpret_cast<Vector *>(w_mem);
  Vector *dv_lin_d = dv_ang_d + B;
  double *buf_d = reinterpret_cast<double *>(dv_lin_d + B);
  double *z_buf_d =
      Mode == MatrixFreePreconditioner::Diagonal ? nullptr : buf_d + R;
  std::size_t d_off = static_cast<std::size_t>(2) * B * sizeof(Vector) +
                      static_cast<std::size_t>(
                          Mode == MatrixFreePreconditioner::Diagonal ? 1 : 2) *
                          R * sizeof(double);
  d_off = (d_off + 15) & ~std::size_t(15);

  VectorF *dv_ang_f = reinterpret_cast<VectorF *>(w_mem + d_off);
  VectorF *dv_lin_f = dv_ang_f + B;
  VectorF *ja_f = dv_lin_f + B;
  VectorF *jb_f = ja_f + R;
  VectorF *jl_f = RevoluteOnly ? nullptr : jb_f + R;
  float *f_ptr = reinterpret_cast<float *>(RevoluteOnly ? jb_f + R : jl_f + R);
  float *p_buf_f = f_ptr;
  float *r_buf_f =
      Mode == MatrixFreePreconditioner::Diagonal ? nullptr : p_buf_f + R;
  float *z_buf_f =
      Mode == MatrixFreePreconditioner::Diagonal ? nullptr : r_buf_f + R;
  float *precond_f =
      Mode == MatrixFreePreconditioner::Diagonal ? p_buf_f + R : z_buf_f + R;

  const Vector *ja = ws.jac_ang_a + row_base;
  const Vector *jb = ws.jac_ang_b + row_base;
  const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;

  // Stage FP32 Jacobians and preconditioner into per-warp shared memory once.
  double x_d[4] = {}, r_d[4] = {}, rhs_d[4] = {}, q_d[4] = {};
  double local_bmax = 0.;
  bool bad_rhs = false;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      const double b = ws.rhs[row_base + r];
      rhs_d[k] = b;
      r_d[k] = b;
      if (!finite(b)) {
        bad_rhs = true;
      } else {
        local_bmax = fmax(local_bmax, fabs(b));
      }
      ja_f[r] = to_float(ja[r]);
      jb_f[r] = to_float(jb[r]);
      if constexpr (!RevoluteOnly) {
        jl_f[r] = to_float(jl[r]);
      }
      if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
        precond_f[r] = ws.diag_inv_f[row_base + r];
      }
    }
  }
  if constexpr (Mode != MatrixFreePreconditioner::Diagonal) {
    const float *src_inv =
        ws.inv_blocks_f + world * static_cast<std::size_t>(ws.block_entries);
    for (int i = lane; i < ws.block_entries; i += 32) {
      precond_f[i] = src_inv[i];
    }
  }
  if (lane < B) {
    dv_ang_d[lane] = {};
    dv_lin_d[lane] = {};
  }
  __syncwarp(full_warp_mask);

  bool valid = !__any_sync(full_warp_mask, bad_rhs);
  const double tol = options.velocity_tolerance;
  double exact_err = valid ? warp_max(local_bmax) : CUDART_INF;
  bool converged = valid && (exact_err <= tol);
  bool used_fallback = false;
  int total_iters = 0;
  const int max_iters = options.matrix_free_max_iterations;
  const float omega_f = static_cast<float>(options.matrix_free_ssor_omega);

  // Outer FP32 iterative refinement rounds (typically 1-2 rounds to <1e-8!).
  for (int round = 0; valid && !converged && round < 4 && total_iters < max_iters;
       ++round) {
    const double scale = exact_err;
    if (!finite(scale) || scale <= 0.) {
      break;
    }
    const double inv_scale = 1. / scale;
    float x_f[4] = {}, r_f[4] = {}, z_f[4] = {}, p_f[4] = {}, q_f[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      r_f[k] = r < R ? static_cast<float>(r_d[k] * inv_scale) : 0.f;
    }
    apply_P32_warp<RevoluteOnly, Mode>(lane, B, J, R, bodies, ws, ja_f, jb_f,
                                       jl_f, precond_f, precond_f, r_f, z_f,
                                       r_buf_f, z_buf_f, dv_ang_f, dv_lin_f,
                                       omega_f);
    float local_rr = 0.f;
    bool z_bad = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      p_f[k] = z_f[k];
      if (!finitef(z_f[k])) {
        z_bad = true;
      }
      local_rr += r_f[k] * z_f[k];
    }
    float rr = warp_sum_f(local_rr);
    if (__any_sync(full_warp_mask, z_bad) || !finitef(rr) || rr <= 0.f) {
      break;
    }
    const float f_tol = fmaxf(5e-6f, static_cast<float>(0.25 * tol * inv_scale));
    const int budget = max_iters - total_iters;
    const int round_cap = budget < (3 * R + 64) ? budget : (3 * R + 64);

    for (int k = 1; k <= round_cap; ++k) {
      apply_W32_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja_f,
                                   jb_f, jl_f, p_f, q_f, p_buf_f, dv_ang_f,
                                   dv_lin_f);
      float local_gamma = 0.f;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        local_gamma += p_f[m] * q_f[m];
      }
      const float gamma = warp_sum_f(local_gamma);
      if (!finitef(gamma) || gamma <= 0.f) {
        break;
      }
      const float alpha = rr / gamma;
      if (!finitef(alpha)) {
        break;
      }
      float local_rmax = 0.f;
      bool step_bad = false;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int r = lane + 32 * m;
        if (r < R) {
          x_f[m] += alpha * p_f[m];
          r_f[m] -= alpha * q_f[m];
          if (!finitef(x_f[m]) || !finitef(r_f[m])) {
            step_bad = true;
          } else {
            local_rmax = fmaxf(local_rmax, fabsf(r_f[m]));
          }
        }
      }
      if (__any_sync(full_warp_mask, step_bad)) {
        break;
      }
      ++total_iters;
      const float r_inf = warp_max_f(local_rmax);
      if (r_inf <= f_tol || k == round_cap) {
        break;
      }
      apply_P32_warp<RevoluteOnly, Mode>(lane, B, J, R, bodies, ws, ja_f, jb_f,
                                         jl_f, precond_f, precond_f, r_f, z_f,
                                         r_buf_f, z_buf_f, dv_ang_f, dv_lin_f,
                                         omega_f);
      float local_nrr = 0.f;
      bool nz_bad = false;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        if (!finitef(z_f[m])) {
          nz_bad = true;
        }
        local_nrr += r_f[m] * z_f[m];
      }
      const float nrr = warp_sum_f(local_nrr);
      if (__any_sync(full_warp_mask, nz_bad) || !finitef(nrr) || nrr <= 0.f) {
        break;
      }
      const float beta = nrr / rr;
      if (!finitef(beta)) {
        break;
      }
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        p_f[m] = z_f[m] + beta * p_f[m];
      }
      rr = nrr;
    }

    // Accumulate FP32 correction in FP64 and certify exact FP64 residual!
    bool acc_bad = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        x_d[k] += scale * static_cast<double>(x_f[k]);
        if (!finite(x_d[k])) {
          acc_bad = true;
        }
      }
    }
    if (__any_sync(full_warp_mask, acc_bad)) {
      valid = false;
      break;
    }
    apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb, jl,
                                 x_d, q_d, buf_d, dv_ang_d, dv_lin_d);
    double local_ex = 0.;
    bool ex_bad = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + 32 * k;
      if (r < R) {
        r_d[k] = rhs_d[k] - q_d[k];
        if (!finite(r_d[k])) {
          ex_bad = true;
        } else {
          local_ex = fmax(local_ex, fabs(r_d[k]));
        }
      }
    }
    const double new_err = warp_max(local_ex);
    if (__any_sync(full_warp_mask, ex_bad) || !finite(new_err)) {
      valid = false;
      break;
    }
    exact_err = new_err;
    if (exact_err <= tol) {
      converged = true;
      break;
    }
    if (new_err > 0.5 * scale) {
      // FP32 stalled due to extreme conditioning -> hand off to FP64 fallback.
      break;
    }
  }

  // Selective in-kernel FP64 matrix-free fallback (warm-started from x_d,
  // ZERO dense allocation or retry!).
  if (valid && !converged && total_iters < max_iters) {
    used_fallback = true;
    double z_d[4] = {}, p_d[4] = {};
    apply_P64_warp<RevoluteOnly, Mode, true>(
        lane, B, J, R, bodies, ws, ja, jb, jl, precond_f, precond_f, r_d, z_d,
        buf_d, z_buf_d, dv_ang_d, dv_lin_d, options.matrix_free_ssor_omega);
    double local_rho = 0.;
    bool z_bad = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      p_d[k] = z_d[k];
      if (!finite(z_d[k])) {
        z_bad = true;
      }
      local_rho += r_d[k] * z_d[k];
    }
    double rho = warp_sum(local_rho);
    if (__any_sync(full_warp_mask, z_bad) || !finite(rho) || rho <= 0.) {
      rho = 0.;
    }
    const double trigger = .5 * tol;
    while (valid && rho > 0. && total_iters < max_iters) {
      apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                   jl, p_d, q_d, buf_d, dv_ang_d, dv_lin_d);
      double local_gamma = 0.;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        local_gamma += p_d[k] * q_d[k];
      }
      const double gamma = warp_sum(local_gamma);
      if (!finite(gamma) || gamma <= 0.) {
        break;
      }
      const double alpha = rho / gamma;
      double local_max = 0.;
      bool step_bad = !finite(alpha);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          x_d[k] += alpha * p_d[k];
          r_d[k] -= alpha * q_d[k];
          if (!finite(x_d[k]) || !finite(r_d[k])) {
            step_bad = true;
          } else {
            local_max = fmax(local_max, fabs(r_d[k]));
          }
        }
      }
      if (__any_sync(full_warp_mask, step_bad)) {
        valid = false;
        break;
      }
      ++total_iters;
      const double r_inf = warp_max(local_max);
      if (r_inf <= trigger || total_iters == max_iters) {
        apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                     jl, x_d, q_d, buf_d, dv_ang_d, dv_lin_d);
        double local_ex = 0.;
        bool ex_bad = false;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int r = lane + 32 * k;
          if (r < R) {
            r_d[k] = rhs_d[k] - q_d[k];
            if (!finite(r_d[k])) {
              ex_bad = true;
            } else {
              local_ex = fmax(local_ex, fabs(r_d[k]));
            }
          }
        }
        exact_err = warp_max(local_ex);
        if (__any_sync(full_warp_mask, ex_bad) || !finite(exact_err)) {
          valid = false;
          break;
        }
        if (exact_err <= tol) {
          converged = true;
          break;
        }
        if (total_iters == max_iters) {
          break;
        }
        apply_P64_warp<RevoluteOnly, Mode, true>(
            lane, B, J, R, bodies, ws, ja, jb, jl, precond_f, precond_f, r_d,
            z_d, buf_d, z_buf_d, dv_ang_d, dv_lin_d,
            options.matrix_free_ssor_omega);
        double local_rr = 0.;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          p_d[k] = z_d[k];
          local_rr += r_d[k] * z_d[k];
        }
        rho = warp_sum(local_rr);
        continue;
      }
      apply_P64_warp<RevoluteOnly, Mode, true>(
          lane, B, J, R, bodies, ws, ja, jb, jl, precond_f, precond_f, r_d, z_d,
          buf_d, z_buf_d, dv_ang_d, dv_lin_d, options.matrix_free_ssor_omega);
      double local_nrho = 0.;
      bool nz_bad = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (!finite(z_d[k])) {
          nz_bad = true;
        }
        local_nrho += r_d[k] * z_d[k];
      }
      const double next_rho = warp_sum(local_nrho);
      if (__any_sync(full_warp_mask, nz_bad) || !finite(next_rho) ||
          next_rho <= 0.) {
        break;
      }
      const double beta = next_rho / rho;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        p_d[k] = z_d[k] + beta * p_d[k];
      }
      rho = next_rho;
    }
    if (valid && !converged) {
      apply_W64_warp<RevoluteOnly>(lane, B, R, bodies, joint_rows, ws, ja, jb,
                                   jl, x_d, q_d, buf_d, dv_ang_d, dv_lin_d);
      double local_ex = 0.;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = lane + 32 * k;
        if (r < R) {
          local_ex = fmax(local_ex, fabs(rhs_d[k] - q_d[k]));
        }
      }
      exact_err = warp_max(local_ex);
      if (finite(exact_err) && exact_err <= tol) {
        converged = true;
      }
    }
  }

  bool dv_bad = false;
  if (lane < B) {
    if (!finite(dv_ang_d[lane]) || !finite(dv_lin_d[lane])) {
      dv_bad = true;
    }
    ws.dv_ang[body_base + lane] = dv_ang_d[lane];
    ws.dv_lin[body_base + lane] = dv_lin_d[lane];
  }
  if (__any_sync(full_warp_mask, dv_bad)) {
    valid = false;
    converged = false;
  }

  auto &report = ws.reports[world];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int r = lane + 32 * k;
    if (r < R) {
      ws.impulses[row_base + r] = x_d[k];
    }
    if (r < max_joint_rows) {
      report.impulses[r] = r < R ? x_d[k] : 0.;
    }
  }
  if (lane == 0) {
    report.rank = -1;
    report.iterations = total_iters;
    report.used_fallback = used_fallback;
    report.stabilization_error = valid ? exact_err : CUDART_INF;
    if (!valid || !converged || exact_err > tol) {
      atomicExch(&failure->solve, 1);
    }
  }
}

// ============================================================================
// Unbounded strided block-per-world bilateral kernels (arbitrary R, B > 128).
// ============================================================================

template <bool RevoluteOnly>
__device__ __forceinline__ void
apply_W_block(int B, int R, const BodyProperties *bodies,
              const JointRow *joint_rows, const MatrixFreeWorkspace &ws,
              const Vector *ja, const Vector *jb, const Vector *jl,
              const double *p, double *q, Vector *dv_ang, Vector *dv_lin) {
  for (int b = threadIdx.x; b < B; b += blockDim.x) {
    mf_body_gather<RevoluteOnly>(b, bodies[b], ws.joints, ws.body_offsets,
                                 ws.body_endpoints, ja, jb, jl, p, dv_ang[b],
                                 dv_lin[b]);
  }
  __syncthreads();
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    q[r] = mf_row_project<RevoluteOnly>(r, joint_rows[r], ja, jb, jl, dv_ang,
                                        dv_lin);
  }
  __syncthreads();
}

template <bool RevoluteOnly>
__device__ __forceinline__ void
apply_W32_block(int B, int R, const BodyProperties *bodies,
                const JointRow *joint_rows, const MatrixFreeWorkspace &ws,
                const Vector *ja, const Vector *jb, const Vector *jl,
                const float *p, float *q, VectorF *dv_ang, VectorF *dv_lin) {
  for (int b = threadIdx.x; b < B; b += blockDim.x) {
    const auto &body = bodies[b];
    const float inv_m = static_cast<float>(body.inverse_mass);
    if (inv_m == 0.f) {
      dv_ang[b] = {};
      dv_lin[b] = {};
      continue;
    }
    VectorF angular{}, linear{};
    const int begin = ws.body_offsets[b];
    const int end = ws.body_offsets[b + 1];
    for (int k = begin; k < end; ++k) {
      const auto ep = ws.body_endpoints[k];
      const auto desc = ws.joints[ep.index];
      const int first = desc.first_row;
      const bool left = (ep.side == 0);
      const Vector *jac_ang = left ? ja : jb;
      if constexpr (RevoluteOnly) {
        const VectorF f{p[first], p[first + 1], p[first + 2]};
        linear = left ? (linear - f) : (linear + f);
#pragma unroll
        for (int t = 0; t < 5; ++t) {
          angular = angular + to_float(jac_ang[first + t]) * p[first + t];
        }
      } else {
        for (int t = 0; t < desc.row_count; ++t) {
          const int r = first + t;
          const float pr = p[r];
          angular = angular + to_float(jac_ang[r]) * pr;
          const VectorF f = to_float(jl[r]) * pr;
          linear = left ? (linear - f) : (linear + f);
        }
      }
    }
    dv_ang[b] = mat3f_mul(body.inverse_inertia, angular);
    dv_lin[b] = linear * inv_m;
  }
  __syncthreads();
  for (int r = threadIdx.x; r < R; r += blockDim.x) {
    const auto desc = joint_rows[r];
    const int a = desc.a, b = desc.b;
    float v =
        dotf(to_float(ja[r]), dv_ang[a]) + dotf(to_float(jb[r]), dv_ang[b]);
    if constexpr (RevoluteOnly) {
      const int axis = r % 5;
      if (axis < 3) {
        v += componentf(dv_lin[b] - dv_lin[a], axis);
      }
    } else {
      v += dotf(to_float(jl[r]), dv_lin[b] - dv_lin[a]);
    }
    q[r] = v;
  }
  __syncthreads();
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool FromFloat = false>
__device__ __forceinline__ void apply_preconditioner_block(
    int B, int J, int R, const BodyProperties *bodies,
    const MatrixFreeWorkspace &ws, const Vector *ja, const Vector *jb,
    const Vector *jl, const void *diag_inv, const void *inv_blocks,
    const double *r_vec, double *z_vec, Vector *dv_ang, Vector *dv_lin,
    double ssor_omega) {
  if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      const double d = FromFloat
                           ? static_cast<double>(
                                 static_cast<const float *>(diag_inv)[i])
                           : static_cast<const double *>(diag_inv)[i];
      z_vec[i] = d * r_vec[i];
    }
    __syncthreads();
  } else if constexpr (Mode == MatrixFreePreconditioner::BlockJacobi) {
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
      const auto desc = ws.joints[j];
      const int n = desc.row_count;
      const int first = desc.first_row;
      for (int i = 0; i < n; ++i) {
        double sum = 0.;
        for (int k = 0; k < n; ++k) {
          const double inv_ik =
              FromFloat
                  ? static_cast<double>(static_cast<const float *>(
                        inv_blocks)[desc.block_offset + i * n + k])
                  : static_cast<const double *>(
                        inv_blocks)[desc.block_offset + i * n + k];
          sum += inv_ik * r_vec[first + k];
        }
        z_vec[first + i] = sum;
      }
    }
    __syncthreads();
  } else {
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      z_vec[i] = 0.;
    }
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
      dv_ang[b] = {};
      dv_lin[b] = {};
    }
    __syncthreads();
    const int C = ws.color_count;
    auto sweep_color = [&](int c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        if constexpr (!FromFloat) {
          mf_ssor_update_joint<RevoluteOnly>(
              desc, bodies, ja, jb, jl,
              static_cast<const double *>(inv_blocks), r_vec, ssor_omega, z_vec,
              dv_ang, dv_lin);
        } else {
          double inv_d[36];
          const int k2 = desc.row_count * desc.row_count;
          const float *src =
              static_cast<const float *>(inv_blocks) + desc.block_offset;
          for (int t = 0; t < k2; ++t) {
            inv_d[t] = static_cast<double>(src[t]);
          }
          auto local_desc = desc;
          local_desc.block_offset = 0;
          mf_ssor_update_joint<RevoluteOnly>(local_desc, bodies, ja, jb, jl,
                                             inv_d, r_vec, ssor_omega, z_vec,
                                             dv_ang, dv_lin);
        }
      }
      __syncthreads();
    };
    for (int c = 0; c < C; ++c) {
      sweep_color(c);
    }
    const int last_back = (ssor_omega == 1.0) ? C - 2 : C - 1;
    for (int c = last_back; c >= 0; --c) {
      sweep_color(c);
    }
  }
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode>
__device__ __forceinline__ void apply_P32_block(
    int B, int J, int R, const BodyProperties *bodies,
    const MatrixFreeWorkspace &ws, const Vector *ja, const Vector *jb,
    const Vector *jl, const float *diag_inv_f, const float *inv_blocks_f,
    const float *r_vec, float *z_vec, VectorF *dv_ang, VectorF *dv_lin,
    float ssor_omega) {
  if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      z_vec[i] = diag_inv_f[i] * r_vec[i];
    }
    __syncthreads();
  } else if constexpr (Mode == MatrixFreePreconditioner::BlockJacobi) {
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
      const auto desc = ws.joints[j];
      const int n = desc.row_count;
      const int first = desc.first_row;
      const float *inv = inv_blocks_f + desc.block_offset;
      for (int i = 0; i < n; ++i) {
        float sum = 0.f;
        for (int k = 0; k < n; ++k) {
          sum += inv[i * n + k] * r_vec[first + k];
        }
        z_vec[first + i] = sum;
      }
    }
    __syncthreads();
  } else {
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      z_vec[i] = 0.f;
    }
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
      dv_ang[b] = {};
      dv_lin[b] = {};
    }
    __syncthreads();
    const int C = ws.color_count;
    auto sweep_color = [&](int c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        const int n = desc.row_count;
        const int first = desc.first_row;
        const int a = desc.a, b = desc.b;
        const VectorF va_ang = dv_ang[a], va_lin = dv_lin[a];
        const VectorF vb_ang = dv_ang[b], vb_lin = dv_lin[b];
        const VectorF dlin = vb_lin - va_lin;
        float res[6], delta[6];
        for (int i = 0; i < n; ++i) {
          const int r = first + i;
          float jv = dotf(to_float(ja[r]), va_ang) +
                     dotf(to_float(jb[r]), vb_ang);
          if constexpr (RevoluteOnly) {
            if (i < 3) {
              jv += componentf(dlin, i);
            }
          } else {
            jv += dotf(to_float(jl[r]), dlin);
          }
          res[i] = r_vec[r] - jv;
        }
        const float *inv = inv_blocks_f + desc.block_offset;
        for (int i = 0; i < n; ++i) {
          float sum = 0.f;
          for (int k = 0; k < n; ++k) {
            sum += inv[i * n + k] * res[k];
          }
          delta[i] = ssor_omega * sum;
          z_vec[first + i] += delta[i];
        }
        const float ima = static_cast<float>(bodies[a].inverse_mass);
        const float imb = static_cast<float>(bodies[b].inverse_mass);
        if (ima > 0.f) {
          VectorF ang{}, lin{};
          if constexpr (RevoluteOnly) {
            lin = {-delta[0], -delta[1], -delta[2]};
            for (int i = 0; i < 5; ++i) {
              ang = ang + to_float(ja[first + i]) * delta[i];
            }
          } else {
            for (int i = 0; i < n; ++i) {
              ang = ang + to_float(ja[first + i]) * delta[i];
              lin = lin - to_float(jl[first + i]) * delta[i];
            }
          }
          dv_ang[a] = va_ang + mat3f_mul(bodies[a].inverse_inertia, ang);
          dv_lin[a] = va_lin + lin * ima;
        }
        if (imb > 0.f) {
          VectorF ang{}, lin{};
          if constexpr (RevoluteOnly) {
            lin = {delta[0], delta[1], delta[2]};
            for (int i = 0; i < 5; ++i) {
              ang = ang + to_float(jb[first + i]) * delta[i];
            }
          } else {
            for (int i = 0; i < n; ++i) {
              ang = ang + to_float(jb[first + i]) * delta[i];
              lin = lin + to_float(jl[first + i]) * delta[i];
            }
          }
          dv_ang[b] = vb_ang + mat3f_mul(bodies[b].inverse_inertia, ang);
          dv_lin[b] = vb_lin + lin * imb;
        }
      }
      __syncthreads();
    };
    for (int c = 0; c < C; ++c) {
      sweep_color(c);
    }
    const int last_back = (ssor_omega == 1.f) ? C - 2 : C - 1;
    for (int c = last_back; c >= 0; --c) {
      sweep_color(c);
    }
  }
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool SharedWork,
          bool SharedDV, bool Assembled = false>
__global__ void mf_solve_bilateral(const BodyProperties *bodies,
                                   const JointRow *joint_rows,
                                   JointSolverOptions options,
                                   MatrixFreeWorkspace ws,
                                   StepStatus *failure) {
  extern __shared__ double smem[];
  const std::size_t world = blockIdx.x;
  const int tid = threadIdx.x;
  const int B = ws.body_count;
  const int J = ws.joint_count;
  const int R = ws.row_count;
  const std::size_t row_base = world * static_cast<std::size_t>(R);
  const std::size_t body_base = world * static_cast<std::size_t>(B);

  double *warp_buf = smem;
  double *ptr = smem + mf_warp_buf_doubles;

  Vector *dv_ang = ws.dv_ang + body_base;
  Vector *dv_lin = ws.dv_lin + body_base;
  if constexpr (SharedWork || SharedDV) {
    dv_ang = reinterpret_cast<Vector *>(ptr);
    dv_lin = dv_ang + B;
    ptr = reinterpret_cast<double *>(dv_lin + B);
  }

  double *x_vec = ws.impulses + row_base;
  double *r_vec = nullptr;
  double *z_vec = nullptr;
  double *p_vec = nullptr;
  double *q_vec = nullptr;
  const double *rhs_vec = ws.rhs + row_base;
  const Vector *ja = ws.jac_ang_a + row_base;
  const Vector *jb = ws.jac_ang_b + row_base;
  const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
  const double *diag_inv =
      Mode == MatrixFreePreconditioner::Diagonal ? ws.diag_inv + row_base : nullptr;
  const double *inv_blocks =
      Mode != MatrixFreePreconditioner::Diagonal
          ? ws.inv_blocks + world * static_cast<std::size_t>(ws.block_entries)
          : nullptr;
  const double *W_asm =
      Assembled
          ? ws.assembled_matrix + world * static_cast<std::size_t>(R) *
                                      static_cast<std::size_t>(R)
          : nullptr;

  if constexpr (SharedWork) {
    x_vec = ptr;
    r_vec = x_vec + R;
    z_vec = r_vec + R;
    p_vec = z_vec + R;
    q_vec = p_vec + R;
    double *rhs_s = q_vec + R;
    ptr = rhs_s + R;

    Vector *ja_s = reinterpret_cast<Vector *>(ptr);
    Vector *jb_s = ja_s + R;
    Vector *jl_s = nullptr;
    if constexpr (RevoluteOnly) {
      ptr = reinterpret_cast<double *>(jb_s + R);
    } else {
      jl_s = jb_s + R;
      ptr = reinterpret_cast<double *>(jl_s + R);
    }
    for (int i = tid; i < R; i += blockDim.x) {
      rhs_s[i] = ws.rhs[row_base + i];
      ja_s[i] = ws.jac_ang_a[row_base + i];
      jb_s[i] = ws.jac_ang_b[row_base + i];
      if constexpr (!RevoluteOnly) {
        jl_s[i] = ws.jac_lin_b[row_base + i];
      }
    }
    rhs_vec = rhs_s;
    ja = ja_s;
    jb = jb_s;
    jl = jl_s;
    if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
      double *d_s = ptr;
      for (int i = tid; i < R; i += blockDim.x) {
        d_s[i] = ws.diag_inv[row_base + i];
      }
      diag_inv = d_s;
    } else {
      double *inv_s = ptr;
      const double *src =
          ws.inv_blocks + world * static_cast<std::size_t>(ws.block_entries);
      for (int i = tid; i < ws.block_entries; i += blockDim.x) {
        inv_s[i] = src[i];
      }
      inv_blocks = inv_s;
    }
  } else {
    double *w = ws.work + row_base * 4;
    r_vec = w;
    z_vec = w + R;
    p_vec = w + 2 * R;
    q_vec = w + 3 * R;
  }

  double local_b_max = 0.;
  bool local_bad = false;
  for (int i = tid; i < R; i += blockDim.x) {
    const double b = rhs_vec[i];
    x_vec[i] = 0.;
    r_vec[i] = b;
    if (!finite(b)) {
      local_bad = true;
    } else {
      local_b_max = fmax(local_b_max, fabs(b));
    }
  }
  for (int b = tid; b < B; b += blockDim.x) {
    dv_ang[b] = {};
    dv_lin[b] = {};
  }
  const bool any_bad_rhs = __syncthreads_or(local_bad);
  const double b_inf = block_max(local_b_max, warp_buf);

  bool valid = !any_bad_rhs;
  bool converged = valid && (b_inf <= options.velocity_tolerance);
  double exact_err = valid ? b_inf : CUDART_INF;
  int iterations = 0;

  auto apply_op = [&](const double *p_in, double *q_out) {
    if constexpr (Assembled) {
      for (int r = tid; r < R; r += blockDim.x) {
        const double *row = W_asm + r * R;
        double sum = 0.;
        for (int c = 0; c < R; ++c) {
          sum += row[c] * p_in[c];
        }
        q_out[r] = sum;
      }
      __syncthreads();
    } else {
      apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                  p_in, q_out, dv_ang, dv_lin);
    }
  };

  if (valid && !converged) {
    apply_preconditioner_block<RevoluteOnly, Mode>(
        B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_vec, z_vec,
        dv_ang, dv_lin, options.matrix_free_ssor_omega);
    double local_rho = 0.;
    bool z_bad = false;
    for (int i = tid; i < R; i += blockDim.x) {
      const double zi = z_vec[i];
      p_vec[i] = zi;
      if (!finite(zi)) {
        z_bad = true;
      }
      local_rho += r_vec[i] * zi;
    }
    const bool bad_z = __syncthreads_or(z_bad);
    double rho = block_sum(local_rho, warp_buf);
    if (bad_z || !finite(rho) || rho <= 0.) {
      valid = false;
    }

    const double tol = options.velocity_tolerance;
    const double trigger = .5 * tol;
    const int max_iters = options.matrix_free_max_iterations;

    for (int iter = 1; valid && iter <= max_iters; ++iter) {
      apply_op(p_vec, q_vec);
      double local_gamma = 0.;
      for (int i = tid; i < R; i += blockDim.x) {
        local_gamma += p_vec[i] * q_vec[i];
      }
      const double gamma = block_sum(local_gamma, warp_buf);
      if (!finite(gamma) || gamma <= 0.) {
        break;
      }

      const double alpha = rho / gamma;
      double local_max = 0.;
      bool step_bad = !finite(alpha);
      for (int i = tid; i < R; i += blockDim.x) {
        const double xi = x_vec[i] + alpha * p_vec[i];
        const double ri = r_vec[i] - alpha * q_vec[i];
        x_vec[i] = xi;
        r_vec[i] = ri;
        if (!finite(xi) || !finite(ri)) {
          step_bad = true;
        } else {
          local_max = fmax(local_max, fabs(ri));
        }
      }
      if (__syncthreads_or(step_bad)) {
        valid = false;
        iterations = iter;
        break;
      }
      const double r_inf = block_max(local_max, warp_buf);
      iterations = iter;

      if (r_inf <= trigger || iter == max_iters) {
        apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                    x_vec, q_vec, dv_ang, dv_lin);
        double local_exact = 0.;
        bool ex_bad = false;
        for (int i = tid; i < R; i += blockDim.x) {
          const double er = rhs_vec[i] - q_vec[i];
          if (!finite(er)) {
            ex_bad = true;
          } else {
            local_exact = fmax(local_exact, fabs(er));
          }
        }
        const bool bad_ex = __syncthreads_or(ex_bad);
        exact_err = block_max(local_exact, warp_buf);
        if (bad_ex || !finite(exact_err)) {
          valid = false;
          break;
        }
        if (exact_err <= tol) {
          converged = true;
          break;
        }
        if (iter == max_iters) {
          break;
        }
        for (int i = tid; i < R; i += blockDim.x) {
          r_vec[i] = rhs_vec[i] - q_vec[i];
        }
        __syncthreads();
        apply_preconditioner_block<RevoluteOnly, Mode>(
            B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_vec, z_vec,
            dv_ang, dv_lin, options.matrix_free_ssor_omega);
        double local_rr = 0.;
        bool rz_bad = false;
        for (int i = tid; i < R; i += blockDim.x) {
          const double zi = z_vec[i];
          p_vec[i] = zi;
          if (!finite(zi)) {
            rz_bad = true;
          }
          local_rr += r_vec[i] * zi;
        }
        const bool bad_rz = __syncthreads_or(rz_bad);
        rho = block_sum(local_rr, warp_buf);
        if (bad_rz || !finite(rho) || rho <= 0.) {
          break;
        }
        continue;
      }

      apply_preconditioner_block<RevoluteOnly, Mode>(
          B, J, R, bodies, ws, ja, jb, jl, diag_inv, inv_blocks, r_vec, z_vec,
          dv_ang, dv_lin, options.matrix_free_ssor_omega);
      double local_next_rho = 0.;
      bool nz_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        const double zi = z_vec[i];
        if (!finite(zi)) {
          nz_bad = true;
        }
        local_next_rho += r_vec[i] * zi;
      }
      const bool bad_nz = __syncthreads_or(nz_bad);
      const double next_rho = block_sum(local_next_rho, warp_buf);
      if (bad_nz || !finite(next_rho) || next_rho <= 0.) {
        break;
      }
      const double beta = next_rho / rho;
      if (!finite(beta)) {
        valid = false;
        break;
      }
      for (int i = tid; i < R; i += blockDim.x) {
        p_vec[i] = z_vec[i] + beta * p_vec[i];
      }
      __syncthreads();
      rho = next_rho;
    }

    if (valid && !converged) {
      apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                  x_vec, q_vec, dv_ang, dv_lin);
      double local_exact = 0.;
      bool ex_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        const double er = rhs_vec[i] - q_vec[i];
        if (!finite(er)) {
          ex_bad = true;
        } else {
          local_exact = fmax(local_exact, fabs(er));
        }
      }
      const bool bad_ex = __syncthreads_or(ex_bad);
      exact_err = block_max(local_exact, warp_buf);
      if (bad_ex || !finite(exact_err)) {
        valid = false;
      } else if (exact_err <= options.velocity_tolerance) {
        converged = true;
      }
    }
  }

  bool dv_bad = false;
  for (int b = tid; b < B; b += blockDim.x) {
    if (!finite(dv_ang[b]) || !finite(dv_lin[b])) {
      dv_bad = true;
    }
    if constexpr (SharedWork || SharedDV) {
      ws.dv_ang[body_base + b] = dv_ang[b];
      ws.dv_lin[body_base + b] = dv_lin[b];
    }
  }
  if (__syncthreads_or(dv_bad)) {
    valid = false;
    converged = false;
  }

  if constexpr (SharedWork) {
    for (int i = tid; i < R; i += blockDim.x) {
      ws.impulses[row_base + i] = x_vec[i];
    }
  }
  auto &report = ws.reports[world];
  for (int i = tid; i < max_joint_rows; i += blockDim.x) {
    report.impulses[i] = (i < R) ? x_vec[i] : 0.;
  }
  if (tid == 0) {
    report.rank = -1;
    report.iterations = iterations;
    report.used_fallback = false;
    report.stabilization_error = valid ? exact_err : CUDART_INF;
    if (!valid || !converged || exact_err > options.velocity_tolerance) {
      atomicExch(&failure->solve, 1);
    }
  }
}

// Unbounded strided block-per-world mixed-precision IR-PCG kernel (R > 128).
// Uses FP32 inner PCG with FP64 dot products for long-chain Krylov stability,
// certifies exact FP64 physical residual, and falls back in-kernel to FP64
// matrix-free PCG if needed (zero dense allocation/retry).
template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool SharedDV>
__global__ void mf_solve_bilateral_block_mixed(
    const BodyProperties *bodies, const JointRow *joint_rows,
    JointSolverOptions options, MatrixFreeWorkspace ws, StepStatus *failure) {
  extern __shared__ double smem[];
  const std::size_t world = blockIdx.x;
  const int tid = threadIdx.x;
  const int B = ws.body_count;
  const int J = ws.joint_count;
  const int R = ws.row_count;
  const std::size_t row_base = world * static_cast<std::size_t>(R);
  const std::size_t body_base = world * static_cast<std::size_t>(B);

  double *warp_buf = smem;
  Vector *dv_ang_d = ws.dv_ang + body_base;
  Vector *dv_lin_d = ws.dv_lin + body_base;
  VectorF *dv_ang_f = reinterpret_cast<VectorF *>(dv_ang_d);
  VectorF *dv_lin_f = reinterpret_cast<VectorF *>(dv_lin_d);
  if constexpr (SharedDV) {
    dv_ang_d = reinterpret_cast<Vector *>(smem + mf_warp_buf_doubles);
    dv_lin_d = dv_ang_d + B;
    dv_ang_f = reinterpret_cast<VectorF *>(dv_ang_d);
    dv_lin_f = dv_ang_f + B;
  }

  double *x_d = ws.impulses + row_base;
  double *w_d = ws.work + row_base * 4;
  double *r_d = w_d;
  double *z_d = w_d + R;
  double *p_d = w_d + 2 * R;
  double *q_d = w_d + 3 * R;

  float *w_f = ws.work_f + row_base * 5;
  float *x_f = w_f;
  float *r_f = w_f + R;
  float *z_f = w_f + 2 * R;
  float *p_f = w_f + 3 * R;
  float *q_f = w_f + 4 * R;

  const double *rhs_vec = ws.rhs + row_base;
  const Vector *ja = ws.jac_ang_a + row_base;
  const Vector *jb = ws.jac_ang_b + row_base;
  const Vector *jl = RevoluteOnly ? nullptr : ws.jac_lin_b + row_base;
  const float *diag_inv_f = Mode == MatrixFreePreconditioner::Diagonal
                                ? ws.diag_inv_f + row_base
                                : nullptr;
  const float *inv_blocks_f =
      Mode != MatrixFreePreconditioner::Diagonal
          ? ws.inv_blocks_f + world * static_cast<std::size_t>(ws.block_entries)
          : nullptr;

  double local_b_max = 0.;
  bool local_bad = false;
  for (int i = tid; i < R; i += blockDim.x) {
    const double b = rhs_vec[i];
    x_d[i] = 0.;
    r_d[i] = b;
    if (!finite(b)) {
      local_bad = true;
    } else {
      local_b_max = fmax(local_b_max, fabs(b));
    }
  }
  for (int b = tid; b < B; b += blockDim.x) {
    dv_ang_d[b] = {};
    dv_lin_d[b] = {};
  }
  const bool any_bad = __syncthreads_or(local_bad);
  const double tol = options.velocity_tolerance;
  double exact_err = any_bad ? CUDART_INF : block_max(local_b_max, warp_buf);
  bool valid = !any_bad;
  bool converged = valid && (exact_err <= tol);
  bool used_fallback = false;
  int total_iters = 0;
  const int max_iters = options.matrix_free_max_iterations;
  const float omega_f = static_cast<float>(options.matrix_free_ssor_omega);

  for (int round = 0; valid && !converged && round < 4 && total_iters < max_iters;
       ++round) {
    const double scale = exact_err;
    if (!finite(scale) || scale <= 0.) {
      break;
    }
    const double inv_scale = 1. / scale;
    for (int i = tid; i < R; i += blockDim.x) {
      x_f[i] = 0.f;
      r_f[i] = static_cast<float>(r_d[i] * inv_scale);
    }
    __syncthreads();
    apply_P32_block<RevoluteOnly, Mode>(B, J, R, bodies, ws, ja, jb, jl,
                                        diag_inv_f, inv_blocks_f, r_f, z_f,
                                        dv_ang_f, dv_lin_f, omega_f);
    double local_rr = 0.;
    bool z_bad = false;
    for (int i = tid; i < R; i += blockDim.x) {
      p_f[i] = z_f[i];
      if (!finitef(z_f[i])) {
        z_bad = true;
      }
      local_rr += static_cast<double>(r_f[i]) * static_cast<double>(z_f[i]);
    }
    const bool bad_z = __syncthreads_or(z_bad);
    double rr = block_sum(local_rr, warp_buf);
    if (bad_z || !finite(rr) || rr <= 0.) {
      break;
    }
    const float f_tol = fmaxf(5e-6f, static_cast<float>(0.25 * tol * inv_scale));
    const int budget = max_iters - total_iters;
    const int round_cap = budget < (3 * R + 64) ? budget : (3 * R + 64);

    for (int k = 1; k <= round_cap; ++k) {
      apply_W32_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                    p_f, q_f, dv_ang_f, dv_lin_f);
      double local_gamma = 0.;
      for (int i = tid; i < R; i += blockDim.x) {
        local_gamma +=
            static_cast<double>(p_f[i]) * static_cast<double>(q_f[i]);
      }
      const double gamma = block_sum(local_gamma, warp_buf);
      if (!finite(gamma) || gamma <= 0.) {
        break;
      }
      const float alpha = static_cast<float>(rr / gamma);
      if (!finitef(alpha)) {
        break;
      }
      double local_rmax = 0.;
      bool step_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        const float xi = x_f[i] + alpha * p_f[i];
        const float ri = r_f[i] - alpha * q_f[i];
        x_f[i] = xi;
        r_f[i] = ri;
        if (!finitef(xi) || !finitef(ri)) {
          step_bad = true;
        } else {
          local_rmax = fmax(local_rmax, fabs(static_cast<double>(ri)));
        }
      }
      if (__syncthreads_or(step_bad)) {
        break;
      }
      ++total_iters;
      const double r_inf = block_max(local_rmax, warp_buf);
      if (r_inf <= static_cast<double>(f_tol) || k == round_cap) {
        break;
      }
      apply_P32_block<RevoluteOnly, Mode>(B, J, R, bodies, ws, ja, jb, jl,
                                          diag_inv_f, inv_blocks_f, r_f, z_f,
                                          dv_ang_f, dv_lin_f, omega_f);
      double local_nrr = 0.;
      bool nz_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        if (!finitef(z_f[i])) {
          nz_bad = true;
        }
        local_nrr += static_cast<double>(r_f[i]) * static_cast<double>(z_f[i]);
      }
      const bool bad_nz = __syncthreads_or(nz_bad);
      const double nrr = block_sum(local_nrr, warp_buf);
      if (bad_nz || !finite(nrr) || nrr <= 0.) {
        break;
      }
      const float beta = static_cast<float>(nrr / rr);
      if (!finitef(beta)) {
        break;
      }
      for (int i = tid; i < R; i += blockDim.x) {
        p_f[i] = z_f[i] + beta * p_f[i];
      }
      __syncthreads();
      rr = nrr;
    }

    // Accumulate in FP64 and compute exact FP64 residual.
    bool acc_bad = false;
    for (int i = tid; i < R; i += blockDim.x) {
      x_d[i] += scale * static_cast<double>(x_f[i]);
      if (!finite(x_d[i])) {
        acc_bad = true;
      }
    }
    if (__syncthreads_or(acc_bad)) {
      valid = false;
      break;
    }
    apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl, x_d,
                                q_d, dv_ang_d, dv_lin_d);
    double local_ex = 0.;
    bool ex_bad = false;
    for (int i = tid; i < R; i += blockDim.x) {
      const double er = rhs_vec[i] - q_d[i];
      r_d[i] = er;
      if (!finite(er)) {
        ex_bad = true;
      } else {
        local_ex = fmax(local_ex, fabs(er));
      }
    }
    const bool bad_ex = __syncthreads_or(ex_bad);
    const double new_err = block_max(local_ex, warp_buf);
    if (bad_ex || !finite(new_err)) {
      valid = false;
      break;
    }
    exact_err = new_err;
    if (exact_err <= tol) {
      converged = true;
      break;
    }
    if (new_err > 0.5 * scale) {
      break;
    }
  }

  // Selective in-kernel FP64 matrix-free fallback (warm-started from x_d).
  if (valid && !converged && total_iters < max_iters) {
    used_fallback = true;
    apply_preconditioner_block<RevoluteOnly, Mode, true>(
        B, J, R, bodies, ws, ja, jb, jl, diag_inv_f, inv_blocks_f, r_d, z_d,
        dv_ang_d, dv_lin_d, options.matrix_free_ssor_omega);
    double local_rho = 0.;
    bool z_bad = false;
    for (int i = tid; i < R; i += blockDim.x) {
      p_d[i] = z_d[i];
      if (!finite(z_d[i])) {
        z_bad = true;
      }
      local_rho += r_d[i] * z_d[i];
    }
    const bool bad_z = __syncthreads_or(z_bad);
    double rho = block_sum(local_rho, warp_buf);
    if (bad_z || !finite(rho) || rho <= 0.) {
      rho = 0.;
    }
    const double trigger = .5 * tol;
    while (valid && rho > 0. && total_iters < max_iters) {
      apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl, p_d,
                                  q_d, dv_ang_d, dv_lin_d);
      double local_gamma = 0.;
      for (int i = tid; i < R; i += blockDim.x) {
        local_gamma += p_d[i] * q_d[i];
      }
      const double gamma = block_sum(local_gamma, warp_buf);
      if (!finite(gamma) || gamma <= 0.) {
        break;
      }
      const double alpha = rho / gamma;
      double local_max = 0.;
      bool step_bad = !finite(alpha);
      for (int i = tid; i < R; i += blockDim.x) {
        const double xi = x_d[i] + alpha * p_d[i];
        const double ri = r_d[i] - alpha * q_d[i];
        x_d[i] = xi;
        r_d[i] = ri;
        if (!finite(xi) || !finite(ri)) {
          step_bad = true;
        } else {
          local_max = fmax(local_max, fabs(ri));
        }
      }
      if (__syncthreads_or(step_bad)) {
        valid = false;
        break;
      }
      ++total_iters;
      const double r_inf = block_max(local_max, warp_buf);
      if (r_inf <= trigger || total_iters == max_iters) {
        apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                    x_d, q_d, dv_ang_d, dv_lin_d);
        double local_ex = 0.;
        bool ex_bad = false;
        for (int i = tid; i < R; i += blockDim.x) {
          const double er = rhs_vec[i] - q_d[i];
          r_d[i] = er;
          if (!finite(er)) {
            ex_bad = true;
          } else {
            local_ex = fmax(local_ex, fabs(er));
          }
        }
        const bool bad_ex = __syncthreads_or(ex_bad);
        exact_err = block_max(local_ex, warp_buf);
        if (bad_ex || !finite(exact_err)) {
          valid = false;
          break;
        }
        if (exact_err <= tol) {
          converged = true;
          break;
        }
        if (total_iters == max_iters) {
          break;
        }
        apply_preconditioner_block<RevoluteOnly, Mode, true>(
            B, J, R, bodies, ws, ja, jb, jl, diag_inv_f, inv_blocks_f, r_d, z_d,
            dv_ang_d, dv_lin_d, options.matrix_free_ssor_omega);
        double local_rr = 0.;
        for (int i = tid; i < R; i += blockDim.x) {
          p_d[i] = z_d[i];
          local_rr += r_d[i] * z_d[i];
        }
        rho = block_sum(local_rr, warp_buf);
        continue;
      }
      apply_preconditioner_block<RevoluteOnly, Mode, true>(
          B, J, R, bodies, ws, ja, jb, jl, diag_inv_f, inv_blocks_f, r_d, z_d,
          dv_ang_d, dv_lin_d, options.matrix_free_ssor_omega);
      double local_nrho = 0.;
      bool nz_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        if (!finite(z_d[i])) {
          nz_bad = true;
        }
        local_nrho += r_d[i] * z_d[i];
      }
      const bool bad_nz = __syncthreads_or(nz_bad);
      const double next_rho = block_sum(local_nrho, warp_buf);
      if (bad_nz || !finite(next_rho) || next_rho <= 0.) {
        break;
      }
      const double beta = next_rho / rho;
      for (int i = tid; i < R; i += blockDim.x) {
        p_d[i] = z_d[i] + beta * p_d[i];
      }
      __syncthreads();
      rho = next_rho;
    }
    if (valid && !converged) {
      apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl, x_d,
                                  q_d, dv_ang_d, dv_lin_d);
      double local_ex = 0.;
      for (int i = tid; i < R; i += blockDim.x) {
        local_ex = fmax(local_ex, fabs(rhs_vec[i] - q_d[i]));
      }
      exact_err = block_max(local_ex, warp_buf);
      if (finite(exact_err) && exact_err <= tol) {
        converged = true;
      }
    }
  }

  bool dv_bad = false;
  for (int b = tid; b < B; b += blockDim.x) {
    if (!finite(dv_ang_d[b]) || !finite(dv_lin_d[b])) {
      dv_bad = true;
    }
    if constexpr (SharedDV) {
      ws.dv_ang[body_base + b] = dv_ang_d[b];
      ws.dv_lin[body_base + b] = dv_lin_d[b];
    }
  }
  if (__syncthreads_or(dv_bad)) {
    valid = false;
    converged = false;
  }

  auto &report = ws.reports[world];
  for (int i = tid; i < max_joint_rows; i += blockDim.x) {
    report.impulses[i] = (i < R) ? x_d[i] : 0.;
  }
  if (tid == 0) {
    report.rank = -1;
    report.iterations = total_iters;
    report.used_fallback = used_fallback;
    report.stabilization_error = valid ? exact_err : CUDART_INF;
    if (!valid || !converged || exact_err > tol) {
      atomicExch(&failure->solve, 1);
    }
  }
}

__global__ void mf_apply_impulses(const BodyProperties *bodies, double *next,
                                  std::size_t count, std::size_t worlds,
                                  double dt, MatrixFreeWorkspace ws,
                                  StepStatus *failure) {
  if (failure->solve) {
    return;
  }
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  const int B = ws.body_count;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    const std::size_t body = i / worlds;
    const std::size_t world = i % worlds;
    auto result = load_state(next, count, i);
    if (bodies[body].inverse_mass > 0.) {
      const std::size_t o = world * static_cast<std::size_t>(B) + body;
      result.omega = result.omega + ws.dv_ang[o];
      result.velocity = result.velocity + ws.dv_lin[o];
      result = retract(result, dt);
    }
    if (!finite(result)) {
      atomicExch(&failure->integration, 1);
    }
    store_state(next, count, i, result);
  }
}

unsigned grid_blocks(std::size_t work, unsigned threads = 256) {
  const std::size_t needed = (work + threads - 1) / threads;
  return static_cast<unsigned>(std::min<std::size_t>(needed, 65535));
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode>
void dispatch_bilateral_solve(const BodyProperties *bodies,
                              const JointRow *joint_rows, std::size_t worlds,
                              JointSolverOptions options,
                              MatrixFreeWorkspace ws, StepStatus *failure,
                              cudaStream_t stream) {
  const bool allow_warp = options.matrix_free_block_threads == 0 &&
                          ws.body_count <= mf_warp_max_bodies &&
                          ws.row_count <= mf_warp_max_rows;

  // Benchmark-only tiled assembled control.
  if (options.matrix_free_assembled_control && ws.assembled_matrix) {
    if (allow_warp) {
      const std::size_t per_warp =
          warp_f64_bytes_per_warp(ws.body_count, ws.row_count, Mode);
      const int wpb = (mf_warps_per_block * per_warp <= warp_block_smem_limit)
                          ? mf_warps_per_block
                          : 2;
      if (static_cast<std::size_t>(wpb) * per_warp <= warp_block_smem_limit) {
        const unsigned grid =
            static_cast<unsigned>((worlds + wpb - 1) / wpb);
        mf_solve_bilateral_warp_f64<RevoluteOnly, Mode, true>
            <<<grid, 32 * wpb, static_cast<std::size_t>(wpb) * per_warp,
               stream>>>(bodies, joint_rows, worlds, options, ws, failure,
                         per_warp);
        return;
      }
    }
    int threads = options.matrix_free_block_threads;
    if (threads <= 0) {
      threads = ws.row_count > 256 ? 256 : 128;
    }
    const std::size_t dv_bytes =
        mf_warp_buf_doubles * sizeof(double) +
        static_cast<std::size_t>(2) * ws.body_count * sizeof(Vector);
    const unsigned grid = static_cast<unsigned>(worlds);
    if (dv_bytes <= dv_shared_limit) {
      mf_solve_bilateral<RevoluteOnly, Mode, false, true, true>
          <<<grid, threads, dv_bytes, stream>>>(bodies, joint_rows, options, ws,
                                                failure);
    } else {
      mf_solve_bilateral<RevoluteOnly, Mode, false, false, true>
          <<<grid, threads, mf_warp_buf_doubles * sizeof(double), stream>>>(
              bodies, joint_rows, options, ws, failure);
    }
    return;
  }

  // Mixed-precision iterative refinement path (FP32 inner PCG + FP64 check +
  // seamless FP64 matrix-free fallback).
  if (options.matrix_free_mixed_precision) {
    if (allow_warp) {
      const std::size_t per_warp = warp_mixed_bytes_per_warp(
          ws.body_count, ws.row_count, ws.block_entries, RevoluteOnly, Mode);
      int wpb = mf_warps_per_block;
      while (wpb > 1 &&
             static_cast<std::size_t>(wpb) * per_warp > warp_block_smem_limit) {
        wpb /= 2;
      }
      if (static_cast<std::size_t>(wpb) * per_warp <= warp_block_smem_limit) {
        const unsigned grid =
            static_cast<unsigned>((worlds + wpb - 1) / wpb);
        mf_solve_bilateral_warp_mixed<RevoluteOnly, Mode>
            <<<grid, 32 * wpb, static_cast<std::size_t>(wpb) * per_warp,
               stream>>>(bodies, joint_rows, worlds, options, ws, failure,
                         per_warp);
        return;
      }
    }
    int threads = options.matrix_free_block_threads;
    if (threads <= 0) {
      threads = ws.row_count > 256 ? 256 : 128;
    }
    const unsigned grid = static_cast<unsigned>(worlds);
    const std::size_t dv_bytes =
        mf_warp_buf_doubles * sizeof(double) +
        static_cast<std::size_t>(2) * ws.body_count * sizeof(Vector);
    if (dv_bytes <= dv_shared_limit) {
      mf_solve_bilateral_block_mixed<RevoluteOnly, Mode, true>
          <<<grid, threads, dv_bytes, stream>>>(bodies, joint_rows, options, ws,
                                                failure);
    } else {
      mf_solve_bilateral_block_mixed<RevoluteOnly, Mode, false>
          <<<grid, threads, mf_warp_buf_doubles * sizeof(double), stream>>>(
              bodies, joint_rows, options, ws, failure);
    }
    return;
  }

  // Pure FP64 warp-per-world fast path (B <= 32, R <= 128).
  if (allow_warp) {
    const std::size_t per_warp =
        warp_f64_bytes_per_warp(ws.body_count, ws.row_count, Mode);
    const int wpb = (mf_warps_per_block * per_warp <= warp_block_smem_limit)
                        ? mf_warps_per_block
                        : 2;
    if (static_cast<std::size_t>(wpb) * per_warp <= warp_block_smem_limit) {
      const unsigned grid = static_cast<unsigned>((worlds + wpb - 1) / wpb);
      mf_solve_bilateral_warp_f64<RevoluteOnly, Mode, false>
          <<<grid, 32 * wpb, static_cast<std::size_t>(wpb) * per_warp,
             stream>>>(bodies, joint_rows, worlds, options, ws, failure,
                       per_warp);
      return;
    }
  }

  // Pure FP64 strided block-per-world path (arbitrary R, B).
  int threads = options.matrix_free_block_threads;
  if (threads <= 0) {
    threads = ws.row_count > 256 ? 256 : 128;
  }
  const unsigned grid = static_cast<unsigned>(worlds);
  if (ws.shared_work) {
    const std::size_t smem = mf_bilateral_shared_bytes(
        ws.body_count, ws.row_count, ws.block_entries, RevoluteOnly, Mode,
        true);
    mf_solve_bilateral<RevoluteOnly, Mode, true, true, false>
        <<<grid, threads, smem, stream>>>(bodies, joint_rows, options, ws,
                                          failure);
    return;
  }
  const std::size_t dv_bytes =
      mf_warp_buf_doubles * sizeof(double) +
      static_cast<std::size_t>(2) * ws.body_count * sizeof(Vector);
  if (dv_bytes <= dv_shared_limit) {
    mf_solve_bilateral<RevoluteOnly, Mode, false, true, false>
        <<<grid, threads, dv_bytes, stream>>>(bodies, joint_rows, options, ws,
                                              failure);
  } else {
    mf_solve_bilateral<RevoluteOnly, Mode, false, false, false>
        <<<grid, threads, mf_warp_buf_doubles * sizeof(double), stream>>>(
            bodies, joint_rows, options, ws, failure);
  }
}

} // namespace

cudaError_t launch_matrix_free_assemble(
    const BodyProperties *bodies, const JointRow *joint_rows,
    const double *state, const double *forces, double *predicted,
    std::size_t count, std::size_t worlds, Vector gravity, double dt,
    JointSolverOptions options, MatrixFreeWorkspace ws, cudaStream_t stream,
    cudaEvent_t rows_done) {
  mf_predict_bodies<<<grid_blocks(count), 256, 0, stream>>>(
      bodies, state, forces, predicted, count, worlds, gravity, dt);
  const std::size_t total_joints =
      worlds * static_cast<std::size_t>(ws.joint_count);
  const double bias = options.baumgarte_factor / dt;
  const double *incoming =
      options.hinge_integration == HingeIntegration::Standard ? nullptr : state;
  if (ws.revolute_only) {
    mf_assemble_rows<true><<<grid_blocks(total_joints), 256, 0, stream>>>(
        joint_rows, predicted, count, worlds, bias, ws, incoming, .5 * dt);
  } else {
    mf_assemble_rows<false><<<grid_blocks(total_joints), 256, 0, stream>>>(
        joint_rows, predicted, count, worlds, bias, ws, nullptr, 0.);
  }
  if (rows_done) {
    const auto status = cudaEventRecord(rows_done, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  if (options.matrix_free_assembled_control && ws.assembled_matrix) {
    const unsigned grid = static_cast<unsigned>(worlds);
    if (ws.revolute_only) {
      mf_assemble_dense_control<true><<<grid, 256, 0, stream>>>(
          bodies, joint_rows, worlds, ws);
    } else {
      mf_assemble_dense_control<false><<<grid, 256, 0, stream>>>(
          bodies, joint_rows, worlds, ws);
    }
  }
  const bool build_blocks =
      options.matrix_free_preconditioner != MatrixFreePreconditioner::Diagonal;
  const bool use_f32_precond = options.matrix_free_mixed_precision &&
                               !options.matrix_free_assembled_control;
  if (use_f32_precond) {
    if (ws.revolute_only && build_blocks) {
      mf_setup_preconditioner_f<true, true>
          <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
    } else if (ws.revolute_only) {
      mf_setup_preconditioner_f<true, false>
          <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
    } else if (build_blocks) {
      mf_setup_preconditioner_f<false, true>
          <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
    } else {
      mf_setup_preconditioner_f<false, false>
          <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
    }
    return cudaSuccess;
  }
  if (ws.revolute_only && build_blocks) {
    mf_setup_preconditioner<true, true>
        <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
  } else if (ws.revolute_only) {
    mf_setup_preconditioner<true, false>
        <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
  } else if (build_blocks) {
    mf_setup_preconditioner<false, true>
        <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
  } else {
    mf_setup_preconditioner<false, false>
        <<<grid_blocks(total_joints), 256, 0, stream>>>(bodies, worlds, ws);
  }
  return cudaSuccess;
}

void launch_matrix_free_solve(const BodyProperties *bodies,
                              const JointRow *joint_rows, std::size_t worlds,
                              JointSolverOptions options,
                              MatrixFreeWorkspace ws, StepStatus *failure,
                              cudaStream_t stream) {
  const auto mode = options.matrix_free_preconditioner;
  if (ws.revolute_only) {
    if (mode == MatrixFreePreconditioner::Diagonal) {
      dispatch_bilateral_solve<true, MatrixFreePreconditioner::Diagonal>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    } else if (mode == MatrixFreePreconditioner::BlockJacobi) {
      dispatch_bilateral_solve<true, MatrixFreePreconditioner::BlockJacobi>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    } else {
      dispatch_bilateral_solve<true, MatrixFreePreconditioner::BlockSSOR>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    }
  } else {
    if (mode == MatrixFreePreconditioner::Diagonal) {
      dispatch_bilateral_solve<false, MatrixFreePreconditioner::Diagonal>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    } else if (mode == MatrixFreePreconditioner::BlockJacobi) {
      dispatch_bilateral_solve<false, MatrixFreePreconditioner::BlockJacobi>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    } else {
      dispatch_bilateral_solve<false, MatrixFreePreconditioner::BlockSSOR>(
          bodies, joint_rows, worlds, options, ws, failure, stream);
    }
  }
}

void launch_matrix_free_apply(const BodyProperties *bodies, double *next,
                              std::size_t count, std::size_t worlds, double dt,
                              MatrixFreeWorkspace ws, StepStatus *failure,
                              cudaStream_t stream) {
  mf_apply_impulses<<<grid_blocks(count), 256, 0, stream>>>(
      bodies, next, count, worlds, dt, ws, failure);
}

} // namespace rapide::gpu::detail
