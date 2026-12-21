#include "rapide/gpu/matrix_free_kernels.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace rapide::gpu::detail {
namespace {

constexpr std::size_t dv_shared_limit = 36 * 1024;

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
    const auto a =
        load_state(predicted, count, static_cast<std::size_t>(desc.a) * worlds + world);
    const auto b =
        load_state(predicted, count, static_cast<std::size_t>(desc.b) * worlds + world);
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
          diag += dot(wa, ba.inverse_inertia * wa) + ba.inverse_mass * lin_norm2;
        }
        if (bb.inverse_mass > 0.) {
          diag += dot(wb, bb.inverse_inertia * wb) + bb.inverse_mass * lin_norm2;
        }
        ws.diag_inv[row_base + r] =
            (finite(diag) && diag > 0.) ? 1. / diag : 0.;
      }
    }
  }
}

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

template <bool RevoluteOnly, MatrixFreePreconditioner Mode>
__device__ __forceinline__ void
apply_preconditioner_block(int B, int J, int R, const BodyProperties *bodies,
                           const MatrixFreeWorkspace &ws, const Vector *ja,
                           const Vector *jb, const Vector *jl,
                           const double *diag_inv, const double *inv_blocks,
                           const double *r_vec, double *z_vec, Vector *dv_ang,
                           Vector *dv_lin, double ssor_omega) {
  if constexpr (Mode == MatrixFreePreconditioner::Diagonal) {
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      z_vec[i] = diag_inv[i] * r_vec[i];
    }
    __syncthreads();
  } else if constexpr (Mode == MatrixFreePreconditioner::BlockJacobi) {
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
      const auto desc = ws.joints[j];
      const int n = desc.row_count;
      const int first = desc.first_row;
      const double *inv = inv_blocks + desc.block_offset;
      for (int i = 0; i < n; ++i) {
        double sum = 0.;
        for (int k = 0; k < n; ++k) {
          sum += inv[i * n + k] * r_vec[first + k];
        }
        z_vec[first + i] = sum;
      }
    }
    __syncthreads();
  } else {
    // Symmetric Colored Block SSOR (exact SPD preconditioner for 0 < omega < 2).
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
      z_vec[i] = 0.;
    }
    for (int b = threadIdx.x; b < B; b += blockDim.x) {
      dv_ang[b] = {};
      dv_lin[b] = {};
    }
    __syncthreads();
    const int C = ws.color_count;
    for (int c = 0; c < C; ++c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        mf_ssor_update_joint<RevoluteOnly>(desc, bodies, ja, jb, jl, inv_blocks,
                                           r_vec, ssor_omega, z_vec, dv_ang,
                                           dv_lin);
      }
      __syncthreads();
    }
    const int last_back = (ssor_omega == 1.0) ? C - 2 : C - 1;
    for (int c = last_back; c >= 0; --c) {
      const int begin = ws.color_offsets[c];
      const int end = ws.color_offsets[c + 1];
      for (int idx = begin + threadIdx.x; idx < end; idx += blockDim.x) {
        const auto desc = ws.joints[ws.color_joints[idx]];
        mf_ssor_update_joint<RevoluteOnly>(desc, bodies, ja, jb, jl, inv_blocks,
                                           r_vec, ssor_omega, z_vec, dv_ang,
                                           dv_lin);
      }
      __syncthreads();
    }
  }
}

template <bool RevoluteOnly, MatrixFreePreconditioner Mode, bool SharedWork,
          bool SharedDV>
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
    double *wptr = ws.work + row_base * 4;
    r_vec = wptr;
    z_vec = wptr + R;
    p_vec = wptr + 2 * R;
    q_vec = wptr + 3 * R;
  }

  // Initialize x = 0, r = rhs, check finiteness of rhs and Jacobians.
  bool local_bad = false;
  double local_r_inf = 0.;
  for (int i = tid; i < R; i += blockDim.x) {
    const double bi = rhs_vec[i];
    x_vec[i] = 0.;
    r_vec[i] = bi;
    if (!finite(bi) || !finite(ja[i]) || !finite(jb[i]) ||
        (!RevoluteOnly && !finite(jl[i]))) {
      local_bad = true;
    } else {
      local_r_inf = fmax(local_r_inf, fabs(bi));
    }
  }
  const bool init_bad = __syncthreads_or(local_bad);
  const double init_err = block_max(local_r_inf, warp_buf);

  bool converged = false;
  bool valid = !init_bad && finite(init_err);
  int iterations = 0;
  double exact_err = init_err;

  if (valid && init_err <= options.velocity_tolerance) {
    // Zero-RHS / already-satisfied fast path.
    for (int b = tid; b < B; b += blockDim.x) {
      dv_ang[b] = {};
      dv_lin[b] = {};
    }
    __syncthreads();
    converged = true;
  } else if (valid) {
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
    const bool bad_z0 = __syncthreads_or(z_bad);
    double rho = block_sum(local_rho, warp_buf);
    if (bad_z0 || !finite(rho) || rho <= 0.) {
      valid = false;
    }

    const int max_iters = options.matrix_free_max_iterations;
    const double tol = options.velocity_tolerance;
    const double trigger = .5 * tol;

    for (int iter = 1; valid && iter <= max_iters; ++iter) {
      apply_W_block<RevoluteOnly>(B, R, bodies, joint_rows, ws, ja, jb, jl,
                                  p_vec, q_vec, dv_ang, dv_lin);
      double local_gamma = 0.;
      bool q_bad = false;
      for (int i = tid; i < R; i += blockDim.x) {
        const double qi = q_vec[i];
        if (!finite(qi)) {
          q_bad = true;
        }
        local_gamma += p_vec[i] * qi;
      }
      const bool bad_q = __syncthreads_or(q_bad);
      const double gamma = block_sum(local_gamma, warp_buf);
      if (bad_q || !finite(gamma) || gamma <= 0.) {
        // On consistent PSD systems curvature can hit zero near the solution.
        // Break out and certify via the exact unscaled physical residual below.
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
      const bool bad_step = __syncthreads_or(step_bad);
      if (bad_step) {
        valid = false;
        iterations = iter;
        break;
      }
      const double r_inf = block_max(local_max, warp_buf);
      iterations = iter;

      if (r_inf <= trigger || iter == max_iters) {
        // Fresh FP64 physical residual check: r_exact = b - J (M^{-1} J^T x).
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
        // Recursive residual drifted; restart Krylov basis from exact residual.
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

    // If loop terminated early (e.g. curvature hit nullspace), certify exact
    // physical residual before deciding acceptance vs failure.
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

  // Verify body velocity deltas are finite before storing.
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
  const bool bad_dv = __syncthreads_or(dv_bad);
  if (bad_dv) {
    valid = false;
    converged = false;
  }

  // Store full variable-length impulses and bounded legacy report prefix.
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
  int threads = options.matrix_free_block_threads;
  if (threads <= 0) {
    threads = ws.row_count > 256 ? 256 : 128;
  }
  const unsigned grid = static_cast<unsigned>(worlds);
  if (ws.shared_work) {
    const std::size_t smem = mf_bilateral_shared_bytes(
        ws.body_count, ws.row_count, ws.block_entries, RevoluteOnly, Mode,
        true);
    mf_solve_bilateral<RevoluteOnly, Mode, true, true>
        <<<grid, threads, smem, stream>>>(bodies, joint_rows, options, ws,
                                          failure);
    return;
  }
  const std::size_t dv_bytes =
      mf_warp_buf_doubles * sizeof(double) +
      static_cast<std::size_t>(2) * ws.body_count * sizeof(Vector);
  if (dv_bytes <= dv_shared_limit) {
    mf_solve_bilateral<RevoluteOnly, Mode, false, true>
        <<<grid, threads, dv_bytes, stream>>>(bodies, joint_rows, options, ws,
                                              failure);
  } else {
    mf_solve_bilateral<RevoluteOnly, Mode, false, false>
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
  const bool build_blocks =
      options.matrix_free_preconditioner != MatrixFreePreconditioner::Diagonal;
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
