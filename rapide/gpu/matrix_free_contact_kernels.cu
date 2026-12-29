#include "rapide/gpu/matrix_free_contact.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace rapide::gpu::detail {
namespace {

constexpr std::size_t contact_dv_shared_limit = 32 * 1024;
constexpr std::size_t contact_warp_smem_limit = 46 * 1024;
constexpr int contact_warp_buf_doubles = 36;
constexpr unsigned c_full_warp = 0xffffffffu;

__device__ __forceinline__ float c_warp_sum_f(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(c_full_warp, value, offset);
  }
  return __shfl_sync(c_full_warp, value, 0);
}

__device__ __forceinline__ float c_warp_max_f(float value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down_sync(c_full_warp, value, offset));
  }
  return __shfl_sync(c_full_warp, value, 0);
}

__device__ __forceinline__ double c_block_sum(double val, double *warp_buf) {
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

__device__ __forceinline__ double c_block_max(double val, double *warp_buf) {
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

__device__ __forceinline__ Vector mf_project_cone(Vector value, double mu) {
  const double tangent = hypot(value.y, value.z);
  if (mu == 0.) {
    return {fmax(0., value.x), 0., 0.};
  }
  if (value.x >= 0. && tangent <= mu * value.x) {
    return value;
  }
  const double normal = (value.x + mu * tangent) / (1. + mu * mu);
  if (normal <= 0.) {
    return {};
  }
  const double k = mu * normal / tangent;
  return {normal, k * value.y, k * value.z};
}

__device__ __forceinline__ void invert_shifted_contact_3x3(
    const double *wblk, double s, double sigma, double *inv) {
  const double s2 = s * s;
  const double a00 = s2 * wblk[0] + sigma;
  const double a01 = s2 * wblk[1];
  const double a02 = s2 * wblk[2];
  const double a11 = s2 * wblk[4] + sigma;
  const double a12 = s2 * wblk[5];
  const double a22 = s2 * wblk[8] + sigma;
  const double c00 = a11 * a22 - a12 * a12;
  const double c01 = a02 * a12 - a01 * a22;
  const double c02 = a01 * a12 - a02 * a11;
  const double c11 = a00 * a22 - a02 * a02;
  const double c12 = a01 * a02 - a00 * a12;
  const double c22 = a00 * a11 - a01 * a01;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  if (finite(det) && det > 1e-30 * a00 * a11 * a22) {
    const double inv_det = 1. / det;
    inv[0] = c00 * inv_det;
    inv[1] = inv[3] = c01 * inv_det;
    inv[2] = inv[6] = c02 * inv_det;
    inv[4] = c11 * inv_det;
    inv[5] = inv[7] = c12 * inv_det;
    inv[8] = c22 * inv_det;
  } else {
    double shifted[9] = {a00, a01, a02, a01, a11, a12, a02, a12, a22};
    invert_symmetric_block<3>(shifted, inv, 3);
  }
}

__global__ void mf_contact_predict(const BodyProperties *bodies,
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

// One block per world: validates contacts, assembles joint + contact rows,
// builds the per-world contact-only body CSR incidence list, computes diagonal
// scales D and unscaled local blocks W_jj and W_cc.
template <bool RevoluteOnly>
__global__ void mf_assemble_contacts_kernel(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, const double *predicted, std::size_t worlds, double dt,
    DeviceContactBatch input, ContactSolverOptions options,
    MatrixFreeContactWorkspace ws, MatrixFreeWorkspace jw, int *failure) {
  const std::size_t world = blockIdx.x;
  const int tid = threadIdx.x;
  const std::size_t state_count =
      worlds * static_cast<std::size_t>(body_count);
  const std::size_t base = world * static_cast<std::size_t>(ws.stride);
  const std::size_t j_base = world * static_cast<std::size_t>(nb);
  const std::size_t cap = static_cast<std::size_t>(ws.capacity);
  const std::size_t c_base = world * cap;
  const std::size_t c_row_base = world * (3 * cap);

  __shared__ int invalid, nc, n, cones;
  auto &report = ws.reports[world];
  if (tid == 0) {
    invalid = input.status[world] != 0;
    nc = input.counts[world];
    cones = 0;
    if (nc < 0 || nc > input.capacity || nc > ws.capacity) {
      invalid = 1;
    }
    report.status = 1;
    report.rows = report.contacts = report.iterations = 0;
    report.inner_iterations = 0;
    report.cones = report.eliminated_joints = false;
    report.used_mixed_precision = report.used_fallback = false;
    report.primal_error = report.dual_error = report.feasibility_error = 0.;
    report.complementarity_error = report.friction_error = report.penalty = 0.;
    report.inner_residual = 0.;
  }
  for (int r = tid; r < max_contact_solver_rows; r += blockDim.x) {
    report.impulses[r] = 0.;
  }
  for (int r = tid; r < ws.stride; r += blockDim.x) {
    ws.impulses[base + r] = 0.;
  }
  __syncthreads();
  if (invalid) {
    if (tid == 0) {
      atomicExch(failure, 1);
    }
    return;
  }

  for (int i = tid; i < nc; i += blockDim.x) {
    const auto &c =
        input.contacts[world * static_cast<std::size_t>(input.capacity) + i];
    if (c.a < 0 || c.b < 0 || c.a >= body_count || c.b >= body_count ||
        c.a == c.b || !finite(c.point) || !finite(c.normal) || !finite(c.gap) ||
        !finite(c.friction) || c.friction < 0. || c.friction > 1e6 ||
        fabs(c.normal.squared_norm() - 1.) > 1e-5 ||
        (bodies[c.a].inverse_mass == 0. && bodies[c.b].inverse_mass == 0.)) {
      atomicExch(&invalid, 1);
    }
    if (c.friction > 0.) {
      atomicExch(&cones, 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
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
    if (tid == 0) {
      atomicExch(failure, 1);
    }
    return;
  }

  // Rebuild ONLY the contact part of the body-to-row CSR incidence list.
  int *c_offsets =
      ws.c_body_offsets + world * static_cast<std::size_t>(body_count + 1);
  int *c_cursor =
      ws.c_body_cursor + world * static_cast<std::size_t>(body_count);
  MatrixFreeEndpoint *c_endpoints = ws.c_body_endpoints + world * (2 * cap);

  for (int b = tid; b <= body_count; b += blockDim.x) {
    c_offsets[b] = 0;
  }
  __syncthreads();
  for (int i = tid; i < nc; i += blockDim.x) {
    const auto &c =
        input.contacts[world * static_cast<std::size_t>(input.capacity) + i];
    if (bodies[c.a].inverse_mass > 0.) {
      atomicAdd(&c_offsets[c.a + 1], 1);
    }
    if (bodies[c.b].inverse_mass > 0.) {
      atomicAdd(&c_offsets[c.b + 1], 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int b = 0; b < body_count; ++b) {
      c_offsets[b] = sum;
      c_cursor[b] = sum;
      sum += c_offsets[b + 1];
    }
    c_offsets[body_count] = sum;
  }
  __syncthreads();
  for (int i = tid; i < nc; i += blockDim.x) {
    const auto &c =
        input.contacts[world * static_cast<std::size_t>(input.capacity) + i];
    if (bodies[c.a].inverse_mass > 0.) {
      const int pos = atomicAdd(&c_cursor[c.a], 1);
      c_endpoints[pos] = {i, 0};
    }
    if (bodies[c.b].inverse_mass > 0.) {
      const int pos = atomicAdd(&c_cursor[c.b], 1);
      c_endpoints[pos] = {i, 1};
    }
  }

  // Assemble bilateral joint rows and their unscaled local blocks W_jj.
  const double j_bias = options.joint_baumgarte / dt;
  for (int j = tid; j < jw.joint_count; j += blockDim.x) {
    const auto desc = jw.joints[j];
    const int first = desc.first_row;
    const int k_rows = desc.row_count;
    const auto a = load_state(
        predicted, state_count,
        static_cast<std::size_t>(desc.a) * worlds + world);
    const auto b = load_state(
        predicted, state_count,
        static_cast<std::size_t>(desc.b) * worlds + world);
    const auto g = joint_geometry(joint_rows[first], a, b, desc.angular);
    const auto &ba = bodies[desc.a];
    const auto &bb = bodies[desc.b];
    for (int k = 0; k < k_rows; ++k) {
      const int r = first + k;
      const auto rv = assemble_row<RevoluteOnly>(joint_rows[r], g);
      jw.jac_ang_a[j_base + r] = rv.angular_a;
      jw.jac_ang_b[j_base + r] = rv.angular_b;
      if constexpr (!RevoluteOnly) {
        jw.jac_lin_b[j_base + r] = rv.linear_b;
      }
      const double b_phys =
          -dot(rv.angular_a, a.omega) - dot(rv.linear_a, a.velocity) -
          dot(rv.angular_b, b.omega) - dot(rv.linear_b, b.velocity) -
          j_bias * rv.residual;
      const double lin_norm2 = RevoluteOnly
                                   ? (k < 3 ? 1. : 0.)
                                   : dot(rv.linear_b, rv.linear_b);
      double diag = 0.;
      if (ba.inverse_mass > 0.) {
        diag += dot(rv.angular_a, ba.inverse_inertia * rv.angular_a) +
                ba.inverse_mass * lin_norm2;
      }
      if (bb.inverse_mass > 0.) {
        diag += dot(rv.angular_b, bb.inverse_inertia * rv.angular_b) +
                bb.inverse_mass * lin_norm2;
      }
      if (!finite(b_phys) || !finite(diag) || diag < 0.) {
        atomicExch(&invalid, 1);
      }
      const double s = diag > 0. ? 1. / sqrt(diag) : 1.;
      ws.rhs_phys[base + r] = b_phys;
      ws.scale[base + r] = s;
      ws.rhs[base + r] = s * b_phys;
      ws.diag_h[base + r] = s * s * diag;
    }
    double *wblk = ws.j_blocks +
                   world * static_cast<std::size_t>(jw.block_entries) +
                   desc.block_offset;
    const Vector *ja = jw.jac_ang_a + j_base;
    const Vector *jb = jw.jac_ang_b + j_base;
    const Vector *jl = RevoluteOnly ? nullptr : jw.jac_lin_b + j_base;
    for (int i = 0; i < k_rows; ++i) {
      const int ri = first + i;
      const Vector ua = ba.inverse_inertia * ja[ri];
      const Vector ub = bb.inverse_inertia * jb[ri];
      const Vector lbi =
          RevoluteOnly ? (i < 3 ? basis(i) : Vector{}) : jl[ri];
      for (int m = i; m < k_rows; ++m) {
        const int rm = first + m;
        const double ldot = RevoluteOnly ? ((i < 3 && i == m) ? 1. : 0.)
                                         : dot(lbi, jl[rm]);
        double val = 0.;
        if (ba.inverse_mass > 0.) {
          val += dot(ja[rm], ua) + ba.inverse_mass * ldot;
        }
        if (bb.inverse_mass > 0.) {
          val += dot(jb[rm], ub) + bb.inverse_mass * ldot;
        }
        wblk[i * k_rows + m] = val;
        wblk[m * k_rows + i] = val;
      }
    }
  }

  // Assemble active contact rows, orthonormal frames, uniform triplet scales
  // and unscaled physical local blocks W_cc.
  for (int i = tid; i < nc; i += blockDim.x) {
    const auto &c =
        input.contacts[world * static_cast<std::size_t>(input.capacity) + i];
    ws.c_a[c_base + i] = c.a;
    ws.c_b[c_base + i] = c.b;
    ws.c_mu[c_base + i] = c.friction;
    const auto a = load_state(
        predicted, state_count,
        static_cast<std::size_t>(c.a) * worlds + world);
    const auto b = load_state(
        predicted, state_count,
        static_cast<std::size_t>(c.b) * worlds + world);
    const auto &ba = bodies[c.a];
    const auto &bb = bodies[c.b];

    const Vector normal = c.normal * (1. / sqrt(c.normal.squared_norm()));
    Vector dirs[3];
    dirs[0] = normal;
    const int k_rows = cones ? 3 : 1;
    if (cones) {
      Vector t = (fabs(normal.z) < .9 ? Vector{0., 0., 1.} : Vector{0., 1., 0.})
                     .cross(normal);
      t = t * (1. / sqrt(t.squared_norm()));
      dirs[1] = t;
      dirs[2] = normal.cross(t);
    }
    const Vector arm_a = c.point - a.position;
    const Vector arm_b = c.point - b.position;
    Vector ang_a[3], ang_b[3];
    double b_phys[3];
    for (int k = 0; k < k_rows; ++k) {
      const Vector d = dirs[k];
      ang_a[k] = a.orientation.conjugate().rotate(arm_a.cross(d)) * -1.;
      ang_b[k] = b.orientation.conjugate().rotate(arm_b.cross(d));
      const std::size_t ci =
          c_row_base + static_cast<std::size_t>(k_rows) * i + k;
      ws.c_jac_ang_a[ci] = ang_a[k];
      ws.c_jac_ang_b[ci] = ang_b[k];
      ws.c_jac_lin_b[ci] = d;
      double r_val = -dot(ang_a[k], a.omega) + dot(d, a.velocity) -
                     dot(ang_b[k], b.omega) - dot(d, b.velocity);
      if (k == 0) {
        r_val -= (options.contact_baumgarte *
                      fmin(c.gap + options.position_slop, 0.) +
                  fmax(c.gap - options.position_slop, 0.)) /
                 dt;
      }
      b_phys[k] = r_val;
    }

    double *wblk = ws.c_blocks + world * (9 * cap) + 9 * i;
    double max_diag = 0.;
    for (int r = 0; r < k_rows; ++r) {
      const Vector ua = ba.inverse_inertia * ang_a[r];
      const Vector ub = bb.inverse_inertia * ang_b[r];
      for (int col = r; col < k_rows; ++col) {
        const double ldot = (r == col) ? 1. : 0.;
        double val = 0.;
        if (ba.inverse_mass > 0.) {
          val += dot(ang_a[col], ua) + ba.inverse_mass * ldot;
        }
        if (bb.inverse_mass > 0.) {
          val += dot(ang_b[col], ub) + bb.inverse_mass * ldot;
        }
        wblk[r * k_rows + col] = val;
        wblk[col * k_rows + r] = val;
        if (r == col) {
          max_diag = fmax(max_diag, val);
        }
      }
    }
    const double s = max_diag > 0. ? 1. / sqrt(max_diag) : 1.;
    if (!finite(max_diag) || max_diag < 0. || !finite(s)) {
      atomicExch(&invalid, 1);
    }
    const int row0 = nb + k_rows * i;
    for (int k = 0; k < k_rows; ++k) {
      if (!finite(b_phys[k])) {
        atomicExch(&invalid, 1);
      }
      ws.rhs_phys[base + row0 + k] = b_phys[k];
      ws.scale[base + row0 + k] = s;
      ws.rhs[base + row0 + k] = s * b_phys[k];
      ws.diag_h[base + row0 + k] = s * s * wblk[k * k_rows + k];
    }
  }
  __syncthreads();
  if (tid == 0) {
    report.status = invalid ? 2 : 0;
    if (invalid) {
      atomicExch(failure, 1);
    }
  }
}

// ============================================================================
// Warp-per-world (32-thread, ZERO __syncthreads()) fast path for coupled
// contact ADMM (B <= 32, stride <= 160 -> covers four_bar, anymal_c, h1, g1!).
// Uses contact-only ADMM splitting (sigma_b = proximal, sigma_c = rho+proximal)
// and optional FP32 defect-correction inner PCG + coupled Block-SSOR, always
// certifying exact unshifted FP64 physical residuals <= tolerance.
// ============================================================================

template <bool RevoluteOnly, bool Scaled>
__device__ __forceinline__ void apply_coupled_W64_warp(
    int lane, int B, int nb, int nc, int n, bool cones,
    const BodyProperties *bodies, const JointRow *joint_rows,
    const MatrixFreeWorkspace &jw, const Vector *j_ja, const Vector *j_jb,
    const Vector *j_jl, const int *c_a, const int *c_b, const Vector *c_ja,
    const Vector *c_jb, const Vector *c_jl, const int *c_offsets,
    const MatrixFreeEndpoint *c_endpoints, const double *scale, double sigma_b,
    double sigma_c, const double p_reg[5], double q_reg[5], double *p_buf,
    Vector *dv_ang, Vector *dv_lin) {
  const int stride_c = cones ? 3 : 1;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    if (r < n) {
      p_buf[r] = Scaled ? scale[r] * p_reg[k] : p_reg[k];
    }
  }
  __syncwarp(c_full_warp);
  if (lane < B) {
    const auto &body = bodies[lane];
    if (body.inverse_mass == 0.) {
      dv_ang[lane] = {};
      dv_lin[lane] = {};
    } else {
      Vector angular{}, linear{};
      if (nb > 0) {
        const int j_begin = jw.body_offsets[lane];
        const int j_end = jw.body_offsets[lane + 1];
        for (int k = j_begin; k < j_end; ++k) {
          const auto ep = jw.body_endpoints[k];
          const auto desc = jw.joints[ep.index];
          const int first = desc.first_row;
          const bool left = (ep.side == 0);
          const Vector *jac_ang = left ? j_ja : j_jb;
          if constexpr (RevoluteOnly) {
            const Vector f{p_buf[first], p_buf[first + 1], p_buf[first + 2]};
            linear = left ? (linear - f) : (linear + f);
#pragma unroll
            for (int t = 0; t < 5; ++t) {
              angular = angular + jac_ang[first + t] * p_buf[first + t];
            }
          } else {
            for (int t = 0; t < desc.row_count; ++t) {
              const int r = first + t;
              const double pr = p_buf[r];
              angular = angular + jac_ang[r] * pr;
              const Vector f = j_jl[r] * pr;
              linear = left ? (linear - f) : (linear + f);
            }
          }
        }
      }
      const int c_begin = c_offsets[lane];
      const int c_end = c_offsets[lane + 1];
      for (int k = c_begin; k < c_end; ++k) {
        const auto ep = c_endpoints[k];
        const int ci = ep.index;
        const bool left = (ep.side == 0);
        const Vector *jac_ang = left ? c_ja : c_jb;
        const int c_off = stride_c * ci;
        const int r_off = nb + c_off;
        for (int t = 0; t < stride_c; ++t) {
          const double pr = p_buf[r_off + t];
          angular = angular + jac_ang[c_off + t] * pr;
          const Vector f = c_jl[c_off + t] * pr;
          linear = left ? (linear - f) : (linear + f);
        }
      }
      dv_ang[lane] = body.inverse_inertia * angular;
      dv_lin[lane] = linear * body.inverse_mass;
    }
  }
  __syncwarp(c_full_warp);
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    if (r < n) {
      double v;
      if (r < nb) {
        v = mf_row_project<RevoluteOnly>(r, joint_rows[r], j_ja, j_jb, j_jl,
                                         dv_ang, dv_lin);
      } else {
        const int cr = r - nb;
        const int ci = cones ? cr / 3 : cr;
        v = dot(c_ja[cr], dv_ang[c_a[ci]]) + dot(c_jb[cr], dv_ang[c_b[ci]]) +
            dot(c_jl[cr], dv_lin[c_b[ci]] - dv_lin[c_a[ci]]);
      }
      if constexpr (Scaled) {
        const double sig = r < nb ? sigma_b : sigma_c;
        q_reg[k] = scale[r] * v + sig * p_reg[k];
      } else {
        q_reg[k] = v;
      }
    } else {
      q_reg[k] = 0.;
    }
  }
  __syncwarp(c_full_warp);
}

template <bool RevoluteOnly>
__device__ __forceinline__ void apply_coupled_W32_warp(
    int lane, int B, int nb, int nc, int n, bool cones,
    const BodyProperties *bodies, const JointRow *joint_rows,
    const MatrixFreeWorkspace &jw, const VectorF *j_ja, const VectorF *j_jb,
    const VectorF *j_jl, const int *c_a, const int *c_b, const VectorF *c_ja,
    const VectorF *c_jb, const VectorF *c_jl, const int *c_offsets,
    const MatrixFreeEndpoint *c_endpoints, const float *scale_f, float sigma_b,
    float sigma_c, const float p_reg[5], float q_reg[5], float *p_buf,
    VectorF *dv_ang, VectorF *dv_lin) {
  const int stride_c = cones ? 3 : 1;
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    if (r < n) {
      p_buf[r] = scale_f[r] * p_reg[k];
    }
  }
  __syncwarp(c_full_warp);
  if (lane < B) {
    const auto &body = bodies[lane];
    const float inv_m = static_cast<float>(body.inverse_mass);
    if (inv_m == 0.f) {
      dv_ang[lane] = {};
      dv_lin[lane] = {};
    } else {
      VectorF angular{}, linear{};
      if (nb > 0) {
        const int j_begin = jw.body_offsets[lane];
        const int j_end = jw.body_offsets[lane + 1];
        for (int k = j_begin; k < j_end; ++k) {
          const auto ep = jw.body_endpoints[k];
          const auto desc = jw.joints[ep.index];
          const int first = desc.first_row;
          const bool left = (ep.side == 0);
          const VectorF *jac_ang = left ? j_ja : j_jb;
          if constexpr (RevoluteOnly) {
            const VectorF f{p_buf[first], p_buf[first + 1], p_buf[first + 2]};
            linear = left ? (linear - f) : (linear + f);
#pragma unroll
            for (int t = 0; t < 5; ++t) {
              angular = angular + jac_ang[first + t] * p_buf[first + t];
            }
          } else {
            for (int t = 0; t < desc.row_count; ++t) {
              const int r = first + t;
              const float pr = p_buf[r];
              angular = angular + jac_ang[r] * pr;
              const VectorF f = j_jl[r] * pr;
              linear = left ? (linear - f) : (linear + f);
            }
          }
        }
      }
      const int c_begin = c_offsets[lane];
      const int c_end = c_offsets[lane + 1];
      for (int k = c_begin; k < c_end; ++k) {
        const auto ep = c_endpoints[k];
        const int ci = ep.index;
        const bool left = (ep.side == 0);
        const VectorF *jac_ang = left ? c_ja : c_jb;
        const int c_off = stride_c * ci;
        const int r_off = nb + c_off;
        for (int t = 0; t < stride_c; ++t) {
          const float pr = p_buf[r_off + t];
          angular = angular + jac_ang[c_off + t] * pr;
          const VectorF f = c_jl[c_off + t] * pr;
          linear = left ? (linear - f) : (linear + f);
        }
      }
      dv_ang[lane] = mat3f_mul(body.inverse_inertia, angular);
      dv_lin[lane] = linear * inv_m;
    }
  }
  __syncwarp(c_full_warp);
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    if (r < n) {
      float v;
      if (r < nb) {
        const auto desc = joint_rows[r];
        v = dotf(j_ja[r], dv_ang[desc.a]) + dotf(j_jb[r], dv_ang[desc.b]);
        if constexpr (RevoluteOnly) {
          const int axis = r % 5;
          if (axis < 3) {
            v += componentf(dv_lin[desc.b] - dv_lin[desc.a], axis);
          }
        } else {
          v += dotf(j_jl[r], dv_lin[desc.b] - dv_lin[desc.a]);
        }
      } else {
        const int cr = r - nb;
        const int ci = cones ? cr / 3 : cr;
        v = dotf(c_ja[cr], dv_ang[c_a[ci]]) + dotf(c_jb[cr], dv_ang[c_b[ci]]) +
            dotf(c_jl[cr], dv_lin[c_b[ci]] - dv_lin[c_a[ci]]);
      }
      const float sig = r < nb ? sigma_b : sigma_c;
      q_reg[k] = scale_f[r] * v + sig * p_reg[k];
    } else {
      q_reg[k] = 0.f;
    }
  }
  __syncwarp(c_full_warp);
}

template <bool RevoluteOnly, bool UseSSOR>
__device__ __forceinline__ void apply_P32_contact_warp(
    int lane, int B, int J, int nb, int nc, int n, bool cones, bool use_blocks,
    float sigma_b, float sigma_c, const BodyProperties *bodies,
    const MatrixFreeWorkspace &jw, const VectorF *j_ja, const VectorF *j_jb,
    const VectorF *j_jl, const int *c_a, const int *c_b, const VectorF *c_ja,
    const VectorF *c_jb, const VectorF *c_jl, const float *scale_f,
    const double *diag_h, const float *j_inv_f, const float *c_inv_f,
    const float r_reg[5], float z_reg[5], float *r_buf, float *z_buf,
    VectorF *dv_ang, VectorF *dv_lin) {
  if (!use_blocks) {
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int r = lane + 32 * k;
      if (r < n) {
        const float sig = r < nb ? sigma_b : sigma_c;
        const float d = static_cast<float>(diag_h[r]) + sig;
        z_reg[k] = d > 0.f ? r_reg[k] / d : 0.f;
      } else {
        z_reg[k] = 0.f;
      }
    }
    return;
  }
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    if (r < n) {
      r_buf[r] = r_reg[k];
      if constexpr (UseSSOR) {
        z_buf[r] = 0.f;
      }
    }
  }
  if constexpr (!UseSSOR) {
    __syncwarp(c_full_warp);
    for (int j = lane; j < J; j += 32) {
      const auto desc = jw.joints[j];
      const int k = desc.row_count;
      const int first = desc.first_row;
      const float *inv = j_inv_f + desc.block_offset;
      for (int a = 0; a < k; ++a) {
        float sum = 0.f;
        for (int b = 0; b < k; ++b) {
          sum += inv[a * k + b] * r_buf[first + b];
        }
        z_buf[first + a] = sum;
      }
    }
    for (int i = lane; i < nc; i += 32) {
      const float *inv = c_inv_f + 9 * i;
      if (!cones) {
        z_buf[nb + i] = inv[0] * r_buf[nb + i];
      } else {
        const int r0 = nb + 3 * i;
        const float r0v = r_buf[r0], r1v = r_buf[r0 + 1], r2v = r_buf[r0 + 2];
        z_buf[r0] = inv[0] * r0v + inv[1] * r1v + inv[2] * r2v;
        z_buf[r0 + 1] = inv[3] * r0v + inv[4] * r1v + inv[5] * r2v;
        z_buf[r0 + 2] = inv[6] * r0v + inv[7] * r1v + inv[8] * r2v;
      }
    }
    __syncwarp(c_full_warp);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int r = lane + 32 * k;
      z_reg[k] = r < n ? z_buf[r] : 0.f;
    }
    __syncwarp(c_full_warp);
    return;
  }

  // Symmetric Coupled Block-SSOR in FP32 inside warp shared memory!
  if (lane < B) {
    dv_ang[lane] = {};
    dv_lin[lane] = {};
  }
  __syncwarp(c_full_warp);
  auto upd_joint = [&](const MatrixFreeJointDesc &desc) {
    const int k = desc.row_count;
    const int first = desc.first_row;
    const int a = desc.a, b = desc.b;
    const VectorF va_a = dv_ang[a], va_l = dv_lin[a];
    const VectorF vb_a = dv_ang[b], vb_l = dv_lin[b];
    const VectorF dlin = vb_l - va_l;
    float res[6], dz[6];
    for (int i = 0; i < k; ++i) {
      const int r = first + i;
      float v = dotf(j_ja[r], va_a) + dotf(j_jb[r], vb_a);
      if constexpr (RevoluteOnly) {
        if (i < 3) {
          v += componentf(dlin, i);
        }
      } else {
        v += dotf(j_jl[r], dlin);
      }
      res[i] = r_buf[r] - (scale_f[r] * v + sigma_b * z_buf[r]);
    }
    const float *inv = j_inv_f + desc.block_offset;
    for (int i = 0; i < k; ++i) {
      float s = 0.f;
      for (int m = 0; m < k; ++m) {
        s += inv[i * k + m] * res[m];
      }
      dz[i] = s;
      z_buf[first + i] += s;
    }
    const float ima = static_cast<float>(bodies[a].inverse_mass);
    const float imb = static_cast<float>(bodies[b].inverse_mass);
    if (ima > 0.f) {
      VectorF ang{}, lin{};
      if constexpr (RevoluteOnly) {
        const float d0 = scale_f[first] * dz[0];
        const float d1 = scale_f[first + 1] * dz[1];
        const float d2 = scale_f[first + 2] * dz[2];
        lin = {-d0, -d1, -d2};
        for (int i = 0; i < 5; ++i) {
          ang = ang + j_ja[first + i] * (scale_f[first + i] * dz[i]);
        }
      } else {
        for (int i = 0; i < k; ++i) {
          const float dp = scale_f[first + i] * dz[i];
          ang = ang + j_ja[first + i] * dp;
          lin = lin - j_jl[first + i] * dp;
        }
      }
      dv_ang[a] = va_a + mat3f_mul(bodies[a].inverse_inertia, ang);
      dv_lin[a] = va_l + lin * ima;
    }
    if (imb > 0.f) {
      VectorF ang{}, lin{};
      if constexpr (RevoluteOnly) {
        const float d0 = scale_f[first] * dz[0];
        const float d1 = scale_f[first + 1] * dz[1];
        const float d2 = scale_f[first + 2] * dz[2];
        lin = {d0, d1, d2};
        for (int i = 0; i < 5; ++i) {
          ang = ang + j_jb[first + i] * (scale_f[first + i] * dz[i]);
        }
      } else {
        for (int i = 0; i < k; ++i) {
          const float dp = scale_f[first + i] * dz[i];
          ang = ang + j_jb[first + i] * dp;
          lin = lin + j_jl[first + i] * dp;
        }
      }
      dv_ang[b] = vb_a + mat3f_mul(bodies[b].inverse_inertia, ang);
      dv_lin[b] = vb_l + lin * imb;
    }
  };
  auto upd_contact = [&](int ci) {
    const int k_rows = cones ? 3 : 1;
    const int cr = k_rows * ci;
    const int r0 = nb + cr;
    const int a = c_a[ci], b = c_b[ci];
    const float s = scale_f[r0];
    const VectorF dlin = dv_lin[b] - dv_lin[a];
    float res[3], dz[3];
    for (int k = 0; k < k_rows; ++k) {
      const float v = dotf(c_ja[cr + k], dv_ang[a]) +
                      dotf(c_jb[cr + k], dv_ang[b]) +
                      dotf(c_jl[cr + k], dlin);
      res[k] = r_buf[r0 + k] - (s * v + sigma_c * z_buf[r0 + k]);
    }
    const float *inv = c_inv_f + 9 * ci;
    if (!cones) {
      dz[0] = inv[0] * res[0];
      z_buf[r0] += dz[0];
    } else {
      for (int k = 0; k < 3; ++k) {
        dz[k] = inv[3 * k] * res[0] + inv[3 * k + 1] * res[1] +
                inv[3 * k + 2] * res[2];
        z_buf[r0 + k] += dz[k];
      }
    }
    const float ima = static_cast<float>(bodies[a].inverse_mass);
    const float imb = static_cast<float>(bodies[b].inverse_mass);
    if (ima > 0.f) {
      VectorF ang{}, lin{};
      for (int k = 0; k < k_rows; ++k) {
        const float dp = s * dz[k];
        ang = ang + c_ja[cr + k] * dp;
        lin = lin - c_jl[cr + k] * dp;
      }
      dv_ang[a] = dv_ang[a] + mat3f_mul(bodies[a].inverse_inertia, ang);
      dv_lin[a] = dv_lin[a] + lin * ima;
    }
    if (imb > 0.f) {
      VectorF ang{}, lin{};
      for (int k = 0; k < k_rows; ++k) {
        const float dp = s * dz[k];
        ang = ang + c_jb[cr + k] * dp;
        lin = lin + c_jl[cr + k] * dp;
      }
      dv_ang[b] = dv_ang[b] + mat3f_mul(bodies[b].inverse_inertia, ang);
      dv_lin[b] = dv_lin[b] + lin * imb;
    }
  };

  // Forward colored joints -> contacts -> backward contacts -> backward joints.
  for (int c = 0; c < jw.color_count; ++c) {
    const int begin = jw.color_offsets[c], end = jw.color_offsets[c + 1];
    for (int idx = begin + lane; idx < end; idx += 32) {
      upd_joint(jw.joints[jw.color_joints[idx]]);
    }
    __syncwarp(c_full_warp);
  }
  if (lane == 0) {
    for (int i = 0; i < nc; ++i) {
      upd_contact(i);
    }
    for (int i = nc - 1; i >= 0; --i) {
      upd_contact(i);
    }
  }
  __syncwarp(c_full_warp);
  for (int c = jw.color_count - 1; c >= 0; --c) {
    const int begin = jw.color_offsets[c], end = jw.color_offsets[c + 1];
    for (int idx = begin + lane; idx < end; idx += 32) {
      upd_joint(jw.joints[jw.color_joints[idx]]);
    }
    __syncwarp(c_full_warp);
  }
#pragma unroll
  for (int k = 0; k < 5; ++k) {
    const int r = lane + 32 * k;
    z_reg[k] = r < n ? z_buf[r] : 0.f;
  }
  __syncwarp(c_full_warp);
}

template <bool RevoluteOnly, bool MixedInner, bool UseSSOR>
__global__ void mf_solve_contacts_admm_warp(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, std::size_t worlds, ContactSolverOptions options,
    MatrixFreeContactWorkspace ws, MatrixFreeWorkspace jw, int *failure,
    std::size_t bytes_per_warp) {
  extern __shared__ char smem_raw[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::size_t world =
      static_cast<std::size_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
  if (world >= worlds) {
    return;
  }
  auto &report = ws.reports[world];
  if (report.status != 0) {
    return;
  }

  const int n = report.rows;
  const int nc = report.contacts;
  const bool cones = report.cones;
  const int J = jw.joint_count;
  const int cap = ws.capacity;
  const int stride = ws.stride;
  const std::size_t base = world * static_cast<std::size_t>(stride);
  const std::size_t j_base = world * static_cast<std::size_t>(nb);
  const std::size_t c_base = world * static_cast<std::size_t>(cap);
  const std::size_t c_row_base = world * static_cast<std::size_t>(3 * cap);
  const std::size_t body_base = world * static_cast<std::size_t>(body_count);

  if (n == 0) {
    if (lane < body_count) {
      ws.dv_ang[body_base + lane] = {};
      ws.dv_lin[body_base + lane] = {};
    }
    if (lane == 0) {
      report.status = 0;
      report.iterations = 1;
      report.inner_iterations = 0;
      report.penalty = options.penalty;
    }
    return;
  }

  // Partition per-warp shared memory matching mf_contact_warp_bytes_per_warp.
  char *w_mem = smem_raw + static_cast<std::size_t>(warp) * bytes_per_warp;
  std::size_t off = 0;
  auto align16 = [](std::size_t v) { return (v + 15) & ~std::size_t(15); };

  Vector *dv_ang_d = reinterpret_cast<Vector *>(w_mem + off);
  off += static_cast<std::size_t>(body_count) * sizeof(Vector);
  Vector *dv_lin_d = reinterpret_cast<Vector *>(w_mem + off);
  off += static_cast<std::size_t>(body_count) * sizeof(Vector);
  double *buf_d = reinterpret_cast<double *>(w_mem + off);
  off += static_cast<std::size_t>(stride) * sizeof(double);
  off = align16(off);

  double *z_buf_d = nullptr;
  VectorF *dv_ang_f = nullptr, *dv_lin_f = nullptr;
  VectorF *j_ja_f = nullptr, *j_jb_f = nullptr, *j_jl_f = nullptr;
  VectorF *c_ja_f = nullptr, *c_jb_f = nullptr, *c_jl_f = nullptr;
  float *scale_f = nullptr, *p_buf_f = nullptr, *r_buf_f = nullptr,
        *z_buf_f = nullptr;
  float *j_inv_f = nullptr, *c_inv_f = nullptr;

  if constexpr (!MixedInner) {
    z_buf_d = reinterpret_cast<double *>(w_mem + off);
    off += static_cast<std::size_t>(stride) * sizeof(double);
    off = align16(off);
  } else {
    dv_ang_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(body_count) * sizeof(VectorF);
    dv_lin_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(body_count) * sizeof(VectorF);
    j_ja_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(nb) * sizeof(VectorF);
    j_jb_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(nb) * sizeof(VectorF);
    if constexpr (!RevoluteOnly) {
      j_jl_f = reinterpret_cast<VectorF *>(w_mem + off);
      off += static_cast<std::size_t>(nb) * sizeof(VectorF);
    }
    c_ja_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(3 * cap) * sizeof(VectorF);
    c_jb_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(3 * cap) * sizeof(VectorF);
    c_jl_f = reinterpret_cast<VectorF *>(w_mem + off);
    off += static_cast<std::size_t>(3 * cap) * sizeof(VectorF);
    scale_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(stride) * sizeof(float);
    p_buf_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(stride) * sizeof(float);
    r_buf_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(stride) * sizeof(float);
    z_buf_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(stride) * sizeof(float);
    j_inv_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(jw.block_entries) * sizeof(float);
    c_inv_f = reinterpret_cast<float *>(w_mem + off);
    off += static_cast<std::size_t>(9 * cap) * sizeof(float);
    off = align16(off);
  }

  int *c_a_s = reinterpret_cast<int *>(w_mem + off);
  off += static_cast<std::size_t>(cap) * sizeof(int);
  int *c_b_s = reinterpret_cast<int *>(w_mem + off);
  off += static_cast<std::size_t>(cap) * sizeof(int);
  int *c_off_s = reinterpret_cast<int *>(w_mem + off);
  off += static_cast<std::size_t>(body_count + 1) * sizeof(int);
  MatrixFreeEndpoint *c_ep_s =
      reinterpret_cast<MatrixFreeEndpoint *>(w_mem + off);

  const Vector *j_ja = nb ? jw.jac_ang_a + j_base : nullptr;
  const Vector *j_jb = nb ? jw.jac_ang_b + j_base : nullptr;
  const Vector *j_jl = (nb && !RevoluteOnly) ? jw.jac_lin_b + j_base : nullptr;
  const Vector *c_ja = ws.c_jac_ang_a + c_row_base;
  const Vector *c_jb = ws.c_jac_ang_b + c_row_base;
  const Vector *c_jl = ws.c_jac_lin_b + c_row_base;
  const double *c_mu = ws.c_mu + c_base;
  const double *j_blocks =
      nb ? ws.j_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  double *j_inv_blocks =
      nb ? ws.j_inv_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  const double *c_blocks = ws.c_blocks + world * static_cast<std::size_t>(9 * cap);
  double *c_inv_blocks =
      ws.c_inv_blocks + world * static_cast<std::size_t>(9 * cap);
  const double *rhs_phys = ws.rhs_phys + base;
  const double *rhs = ws.rhs + base;
  const double *scale = ws.scale + base;
  const double *diag_h = ws.diag_h + base;

  // Stage contact CSR + (for MixedInner) FP32 Jacobians and scale into shared!
  const int *g_c_off =
      ws.c_body_offsets + world * static_cast<std::size_t>(body_count + 1);
  const MatrixFreeEndpoint *g_c_ep =
      ws.c_body_endpoints + world * static_cast<std::size_t>(2 * cap);
  for (int i = lane; i < nc; i += 32) {
    c_a_s[i] = ws.c_a[c_base + i];
    c_b_s[i] = ws.c_b[c_base + i];
  }
  for (int b = lane; b <= body_count; b += 32) {
    c_off_s[b] = g_c_off[b];
  }
  __syncwarp(c_full_warp);
  const int ep_count = c_off_s[body_count];
  for (int i = lane; i < ep_count; i += 32) {
    c_ep_s[i] = g_c_ep[i];
  }
  if constexpr (MixedInner) {
    for (int r = lane; r < nb; r += 32) {
      j_ja_f[r] = to_float(j_ja[r]);
      j_jb_f[r] = to_float(j_jb[r]);
      if constexpr (!RevoluteOnly) {
        j_jl_f[r] = to_float(j_jl[r]);
      }
    }
    const int c_rows = nc * (cones ? 3 : 1);
    for (int r = lane; r < c_rows; r += 32) {
      c_ja_f[r] = to_float(c_ja[r]);
      c_jb_f[r] = to_float(c_jb[r]);
      c_jl_f[r] = to_float(c_jl[r]);
    }
    for (int r = lane; r < n; r += 32) {
      scale_f[r] = static_cast<float>(scale[r]);
    }
  }
  __syncwarp(c_full_warp);

  // Register-resident outer ADMM vectors (5 doubles/lane -> up to 160 rows!).
  double x_r[5] = {}, z_r[5] = {}, dual_r[5] = {};
  const double proximal = (cones || nb > 0) ? 1e-6 : 0.;
  double rho = options.penalty;
  bool seeded = false;

  // Invert constant bilateral joint blocks ONCE (contact-only ADMM splitting:
  // sigma_b = proximal never changes when rho adapts!).
  const bool use_blocks = options.matrix_free_contact_blocks;
  if (use_blocks && nb > 0) {
    for (int j = lane; j < J; j += 32) {
      const auto desc = jw.joints[j];
      const int k = desc.row_count;
      const int first = desc.first_row;
      const double *wblk = j_blocks + desc.block_offset;
      double shifted[36];
      for (int a = 0; a < k; ++a) {
        const double sa = scale[first + a];
        for (int b = 0; b < k; ++b) {
          const double sb = scale[first + b];
          shifted[a * k + b] =
              sa * sb * wblk[a * k + b] + (a == b ? proximal : 0.);
        }
      }
      invert_symmetric_block<6>(shifted, j_inv_blocks + desc.block_offset, k);
      if constexpr (MixedInner) {
        const double *src = j_inv_blocks + desc.block_offset;
        float *dst = j_inv_f + desc.block_offset;
        for (int t = 0; t < k * k; ++t) {
          dst[t] = static_cast<float>(src[t]);
        }
      }
    }
    __syncwarp(c_full_warp);
  }

  const bool matched_prev =
      options.warm_start && ws.previous && ws.previous_impulses &&
      ws.previous[world].rows == n && ws.previous[world].cones == cones &&
      ws.previous[world].status == 0;
  const double *prev_imp =
      matched_prev
          ? ws.previous_impulses +
                world * static_cast<std::size_t>(ws.previous_stride)
          : nullptr;

  int stick_iters = 0;

  // Matrix-free sticking predictor (mixed-precision IR-PCG with isotropic
  // contact preconditioning so redundant foot contacts split load without
  // spurious internal tangent forces, followed by exact unshifted FP64
  // physical certification). Aborts in ~8 iters on sliding/separating steps.
  if constexpr (MixedInner) {
    if ((options.warm_start || options.sticking_predictor) && nc > 0) {
      bool local_any_loaded = false;
      for (int i = lane; i < nc; i += 32) {
        const int nr = nb + (cones ? 3 * i : i);
        if (matched_prev && prev_imp[nr] > 0.) {
          local_any_loaded = true;
        }
      }
      const bool use_prev_mask = __any_sync(c_full_warp, local_any_loaded);

      bool active_r[5] = {};
      bool seed_bad = false;
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const int r = lane + 32 * m;
        if (r < nb) {
          active_r[m] = true;
        } else if (r < n) {
          const int ci = cones ? (r - nb) / 3 : (r - nb);
          const int nr = nb + (cones ? 3 * ci : ci);
          active_r[m] = use_prev_mask
                            ? (prev_imp[nr] > 0. || rhs_phys[nr] > 0.)
                            : (rhs_phys[nr] > 0.);
        }
        if (active_r[m] && use_prev_mask) {
          const double v = prev_imp[r] / scale[r];
          x_r[m] = v;
          if (!finite(v)) {
            seed_bad = true;
          }
        } else {
          x_r[m] = 0.;
        }
      }
      if (__any_sync(c_full_warp, seed_bad)) {
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          x_r[m] = 0.;
        }
      }

      auto apply_stick_p32 = [&](const float rv[5], float zv[5]) {
        if (!use_blocks || nb == 0) {
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            zv[m] = active_r[m] ? rv[m] : 0.f;
          }
          return;
        }
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          if (r < nb) {
            r_buf_f[r] = rv[m];
          }
        }
        __syncwarp(c_full_warp);
        for (int j = lane; j < J; j += 32) {
          const auto desc = jw.joints[j];
          const int kk = desc.row_count, first = desc.first_row;
          const float *inv = j_inv_f + desc.block_offset;
          for (int a = 0; a < kk; ++a) {
            float s = 0.f;
            for (int b = 0; b < kk; ++b) {
              s += inv[a * kk + b] * r_buf_f[first + b];
            }
            z_buf_f[first + a] = s;
          }
        }
        __syncwarp(c_full_warp);
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          if (r < nb) {
            zv[m] = z_buf_f[r];
          } else {
            zv[m] = active_r[m] ? rv[m] : 0.f;
          }
        }
        __syncwarp(c_full_warp);
      };

      double *imp_out = ws.impulses + base;
      double prev_r_inf = 1e30;
      constexpr float stick_shift_c = 5e-7f;
      for (int round = 0; round < 6; ++round) {
        double imp_r[5] = {}, q_phys[5] = {};
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          imp_r[m] = (r < n && active_r[m]) ? scale[r] * x_r[m] : 0.;
          if (r < n) {
            imp_out[r] = imp_r[m];
          }
        }
        apply_coupled_W64_warp<RevoluteOnly, false>(
            lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
            j_jb, j_jl, c_a_s, c_b_s, c_ja, c_jb, c_jl, c_off_s, c_ep_s, scale,
            0., 0., imp_r, q_phys, buf_d, dv_ang_d, dv_lin_d);
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          if (r < n) {
            buf_d[r] = q_phys[m] - rhs_phys[r];
          }
        }
        __syncwarp(c_full_warp);

        double local_fe = 0., local_ce = 0., local_fre = 0.;
        bool err_bad = false;
        for (int r = lane; r < n; r += 32) {
          const double res = buf_d[r];
          const double p_r = imp_out[r];
          if (!finite(res) || !finite(p_r)) {
            err_bad = true;
            continue;
          }
          if (r < nb) {
            local_fe = fmax(local_fe, fabs(res));
          } else if (!cones) {
            local_fe = fmax(local_fe, fmax(0., -res));
            local_ce = fmax(local_ce, fabs(p_r * res));
          } else if ((r - nb) % 3 == 0) {
            const int ci = (r - nb) / 3;
            const double mu = c_mu[ci];
            const Vector pv{p_r, imp_out[r + 1], imp_out[r + 2]};
            Vector vv{res, buf_d[r + 1], buf_d[r + 2]};
            if (!finite(pv) || !finite(vv)) {
              err_bad = true;
              continue;
            }
            if (options.friction_model == ContactFrictionModel::Coulomb) {
              vv.x += mu * hypot(vv.y, vv.z);
            }
            const double fi = fmax(0., mu * hypot(vv.y, vv.z) - vv.x);
            const double ci_e = fabs(dot(pv, vv));
            const Vector e = pv - mf_project_cone(pv - vv, mu);
            const double fri = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
            if (!finite(fi) || !finite(ci_e) || !finite(fri)) {
              err_bad = true;
            } else {
              local_fe = fmax(local_fe, fi);
              local_ce = fmax(local_ce, ci_e);
              local_fre = fmax(local_fre, fri);
            }
          }
        }
        const bool any_err_bad = __any_sync(c_full_warp, err_bad);
        const double fe = warp_max(local_fe);
        const double ce = warp_max(local_ce);
        const double fre = warp_max(local_fre);
        if (!any_err_bad && finite(fe) && finite(ce) && finite(fre) &&
            fe <= options.tolerance && ce <= options.tolerance &&
            fre <= options.tolerance) {
          for (int r = lane; r < n && r < max_contact_solver_rows; r += 32) {
            report.impulses[r] = imp_out[r];
          }
          if (lane < body_count) {
            ws.dv_ang[body_base + lane] = dv_ang_d[lane];
            ws.dv_lin[body_base + lane] = dv_lin_d[lane];
          }
          if (lane == 0) {
            report.status = 0;
            report.iterations = 1;
            report.inner_iterations = stick_iters;
            report.inner_residual = fe;
            report.penalty = rho;
            report.primal_error = 0.;
            report.dual_error = 0.;
            report.feasibility_error = fe;
            report.complementarity_error = ce;
            report.friction_error = fre;
            report.used_mixed_precision = true;
            report.used_fallback = false;
          }
          return;
        }
        if (round == 5) {
          break;
        }

        double r0_r[5] = {};
        double local_r_inf = 0.;
        bool r_bad = false;
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          if (r < n && active_r[m]) {
            const double ri = -scale[r] * buf_d[r];
            r0_r[m] = ri;
            if (!finite(ri)) {
              r_bad = true;
            } else {
              local_r_inf = fmax(local_r_inf, fabs(ri));
            }
          }
        }
        const double r_inf = warp_max(local_r_inf);
        if (__any_sync(c_full_warp, r_bad) || !finite(r_inf) || r_inf <= 0. ||
            (round > 0 && r_inf > 0.5 * prev_r_inf)) {
          break;
        }
        prev_r_inf = r_inf;

        const double inv_rs = 1. / r_inf;
        float dx_f[5] = {}, r_f[5] = {}, z_f[5] = {}, p_f[5] = {}, q_f[5] = {};
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          r_f[m] = active_r[m] ? static_cast<float>(r0_r[m] * inv_rs) : 0.f;
        }
        apply_stick_p32(r_f, z_f);
        double local_rr = 0.;
        bool z_bad = false;
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          p_f[m] = z_f[m];
          if (!finitef(z_f[m])) {
            z_bad = true;
          }
          local_rr += static_cast<double>(r_f[m]) * static_cast<double>(z_f[m]);
        }
        double rr = warp_sum(local_rr);
        if (__any_sync(c_full_warp, z_bad) || !finite(rr) || rr <= 1e-30) {
          break;
        }
        const double ftol = (round == 0)
                                ? fmax(1e-4, 1e-10 * inv_rs)
                                : fmax(1e-5, 1e-11 * inv_rs);
        const int kmax = (round == 0) ? 160 : 180;
        for (int k = 1; k <= kmax; ++k) {
          apply_coupled_W32_warp<RevoluteOnly>(
              lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw,
              j_ja_f, j_jb_f, j_jl_f, c_a_s, c_b_s, c_ja_f, c_jb_f, c_jl_f,
              c_off_s, c_ep_s, scale_f, 0.f, stick_shift_c, p_f, q_f, p_buf_f,
              dv_ang_f, dv_lin_f);
          double local_g = 0.;
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            if (!active_r[m]) {
              q_f[m] = 0.f;
            }
            local_g += static_cast<double>(p_f[m]) * static_cast<double>(q_f[m]);
          }
          const double gamma = warp_sum(local_g);
          if (!finite(gamma) || gamma <= 1e-30) {
            break;
          }
          const float alpha = static_cast<float>(rr / gamma);
          if (!finitef(alpha)) {
            break;
          }
          float local_e = 0.f;
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            if (active_r[m]) {
              dx_f[m] += alpha * p_f[m];
              r_f[m] -= alpha * q_f[m];
              local_e = fmaxf(local_e, fabsf(r_f[m]));
            }
          }
          ++stick_iters;
          const float emax = c_warp_max_f(local_e);
          if (!finitef(emax) || static_cast<double>(emax) <= ftol ||
              k == kmax) {
            break;
          }
          apply_stick_p32(r_f, z_f);
          double local_nrr = 0.;
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            local_nrr +=
                static_cast<double>(r_f[m]) * static_cast<double>(z_f[m]);
          }
          const double nrr = warp_sum(local_nrr);
          if (!finite(nrr) || nrr <= 1e-30) {
            break;
          }
          const float beta = static_cast<float>(nrr / rr);
          if (!finitef(beta)) {
            break;
          }
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            p_f[m] = z_f[m] + beta * p_f[m];
          }
          rr = nrr;
        }
#pragma unroll
        for (int m = 0; m < 5; ++m) {
          const int r = lane + 32 * m;
          if (r < n && active_r[m]) {
            x_r[m] += r_inf * static_cast<double>(dx_f[m]);
          }
          if (r < n) {
            buf_d[r] = active_r[m] ? scale[r] * x_r[m] : 0.;
          }
        }
        __syncwarp(c_full_warp);

        // Fast admissibility screen: abort immediately if any active contact
        // pulls tensile or violates its friction cone. On warm-started steps,
        // wait for round 1 so large post-impact drops are polished first.
        if (round >= 1 || !use_prev_mask) {
          double local_max_pn = 0.;
          for (int i = lane; i < nc; i += 32) {
            const int nr = nb + (cones ? 3 * i : i);
            const bool c_act = use_prev_mask
                                   ? (prev_imp[nr] > 0. || rhs_phys[nr] > 0.)
                                   : (rhs_phys[nr] > 0.);
            if (c_act) {
              local_max_pn = fmax(local_max_pn, fabs(buf_d[nr]));
            }
          }
          const double margin = 1e-3 * fmax(1., warp_max(local_max_pn));
          bool bad_adm = false;
          for (int i = lane; i < nc; i += 32) {
            const int nr = nb + (cones ? 3 * i : i);
            const bool c_act = use_prev_mask
                                   ? (prev_imp[nr] > 0. || rhs_phys[nr] > 0.)
                                   : (rhs_phys[nr] > 0.);
            if (!c_act) {
              continue;
            }
            const double pn = buf_d[nr];
            if (!cones) {
              if (!finite(pn) || pn < -margin) {
                bad_adm = true;
              }
            } else {
              const double pt = hypot(buf_d[nr + 1], buf_d[nr + 2]);
              if (!finite(pn) || !finite(pt) || pn < -margin ||
                  pt > c_mu[i] * fmax(0., pn) + margin) {
                bad_adm = true;
              }
            }
          }
          if (__any_sync(c_full_warp, bad_adm)) {
            break;
          }
        }
      }
      // Sticking guess did not certify; reset before ADMM warm-start/solve.
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        x_r[m] = 0.;
        z_r[m] = 0.;
        dual_r[m] = 0.;
      }
    }
  }

  // Optional warm-start screen (exact match with contact-only splitting).
  if (matched_prev) {
    const auto &last = ws.previous[world];
    const double trial_rho = fmin(rho, fmax(1e-4, last.penalty));
    double local_max_g = 0.;
    bool bad_g = false;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int r = lane + 32 * k;
      if (r < n) {
        const double gi = prev_imp[r] / scale[r];
        z_r[k] = gi;
        if (!finite(gi)) {
          bad_g = true;
        } else {
          local_max_g = fmax(local_max_g, fabs(gi));
        }
      }
    }
    const double max_g = warp_max(local_max_g);
    if (!__any_sync(c_full_warp, bad_g) && max_g > 0.) {
      double q_tmp[5];
      apply_coupled_W64_warp<RevoluteOnly, true>(
          lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
          j_jb, j_jl, c_a_s, c_b_s, c_ja, c_jb, c_jl, c_off_s, c_ep_s, scale,
          0., 0., z_r, q_tmp, buf_d, dv_ang_d, dv_lin_d);
      // Store g = H z - rhs in buf_d for triplet tangent lookups.
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          buf_d[r] = q_tmp[k] - rhs[r];
        }
      }
      __syncwarp(c_full_warp);
      double u_cand[5] = {};
      double local_err = 0.;
      bool bad_cand = false;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          if (r < nb) {
            u_cand[k] = 0.;
            const double err = fabs(buf_d[r]);
            if (!finite(err)) {
              bad_cand = true;
            } else {
              local_err = fmax(local_err, err);
            }
          } else {
            double grad = buf_d[r];
            if (cones && (r - nb) % 3 == 0 &&
                options.friction_model == ContactFrictionModel::Coulomb) {
              const double mu = c_mu[(r - nb) / 3];
              grad += mu * hypot(buf_d[r + 1], buf_d[r + 2]);
            }
            u_cand[k] = -grad / trial_rho;
            if (!finite(u_cand[k])) {
              bad_cand = true;
            }
          }
        }
      }
      __syncwarp(c_full_warp);
      // Project candidate z + u_cand using buf_d for triplet reads.
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          buf_d[r] = z_r[k] + u_cand[k];
        }
      }
      __syncwarp(c_full_warp);
      for (int i = nb + lane; i < n; i += 32) {
        if (!cones) {
          const double zi = prev_imp[i] / scale[i];
          local_err = fmax(local_err, fabs(fmax(0., buf_d[i]) - zi));
        } else if ((i - nb) % 3 == 0) {
          const double mu = c_mu[(i - nb) / 3];
          const double s = scale[i];
          const Vector zv{prev_imp[i] / s, prev_imp[i + 1] / s,
                          prev_imp[i + 2] / s};
          const Vector diff =
              mf_project_cone({buf_d[i], buf_d[i + 1], buf_d[i + 2]}, mu) - zv;
          local_err = fmax(
              local_err, fmax(fabs(diff.x), fmax(fabs(diff.y), fabs(diff.z))));
        }
      }
      const double max_err = warp_max(local_err);
      if (!__any_sync(c_full_warp, bad_cand) && finite(max_err) &&
          max_err <= .01 * max_g) {
        seeded = true;
        rho = trial_rho;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          x_r[k] = z_r[k];
          dual_r[k] = u_cand[k];
        }
      }
    }
    if (!seeded) {
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        x_r[k] = 0.;
        z_r[k] = 0.;
        dual_r[k] = 0.;
      }
    }
  }

  if (lane == 0) {
    report.status = 3;
    report.used_mixed_precision = MixedInner;
  }

  bool need_c_precond = true;
  bool force_tight_inner = false;
  bool use_fp64_fallback = !MixedInner;
  double last_outer_scale = 1.;
  int total_inner_iters = stick_iters;
  double last_inner_res = 0.;
  const int inner_limit = options.matrix_free_inner_max_iterations;
  const double base_inner_tol = options.matrix_free_inner_tolerance;
  const double tight_target =
      fmin(base_inner_tol,
           0.05 * fmin(options.tolerance, options.impulse_tolerance));

  auto update_c_blocks = [&](double sigma_c) {
    if (!use_blocks) {
      return;
    }
    for (int i = lane; i < nc; i += 32) {
      const double *wblk = c_blocks + 9 * i;
      double *inv_d = c_inv_blocks + 9 * i;
      if (!cones) {
        const double s = scale[nb + i];
        const double d = s * s * wblk[0] + sigma_c;
        inv_d[0] = (finite(d) && d > 0.) ? 1. / d : 0.;
        if constexpr (MixedInner) {
          c_inv_f[9 * i] = static_cast<float>(inv_d[0]);
        }
      } else {
        invert_shifted_contact_3x3(wblk, scale[nb + 3 * i], sigma_c, inv_d);
        if constexpr (MixedInner) {
          float *inv_f = c_inv_f + 9 * i;
          for (int t = 0; t < 9; ++t) {
            inv_f[t] = static_cast<float>(inv_d[t]);
          }
        }
      }
    }
    __syncwarp(c_full_warp);
  };

  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    const double sigma_b = proximal;
    const double sigma_c = rho + proximal;
    const bool reuse = seeded && iteration == 1;

    if (!reuse) {
      if (need_c_precond) {
        update_c_blocks(sigma_c);
        need_c_precond = false;
      }

      // Form v_rhs into register array (need dual[i+1], dual[i+2] for Coulomb).
      if (cones && options.friction_model == ContactFrictionModel::Coulomb) {
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          const int r = lane + 32 * k;
          if (r < n) {
            buf_d[r] = dual_r[k];
          }
        }
        __syncwarp(c_full_warp);
      }
      double vrhs_r[5] = {};
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          if (r < nb) {
            vrhs_r[k] = rhs[r] + proximal * x_r[k];
          } else {
            double corr = 0.;
            if (cones && (r - nb) % 3 == 0 &&
                options.friction_model == ContactFrictionModel::Coulomb) {
              const double mu = c_mu[(r - nb) / 3];
              corr = mu * rho * hypot(buf_d[r + 1], buf_d[r + 2]);
            }
            vrhs_r[k] =
                rhs[r] - corr + proximal * x_r[k] + rho * (z_r[k] - dual_r[k]);
          }
        }
      }
      __syncwarp(c_full_warp);

      // Exact FP64 initial residual r_0 = v_rhs - (H_64 + Sigma) x.
      double q0_r[5] = {}, r0_r[5] = {};
      apply_coupled_W64_warp<RevoluteOnly, true>(
          lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
          j_jb, j_jl, c_a_s, c_b_s, c_ja, c_jb, c_jl, c_off_s, c_ep_s, scale,
          sigma_b, sigma_c, x_r, q0_r, buf_d, dv_ang_d, dv_lin_d);
      double local_r_err = 0., local_r_inf = 0.;
      bool r_bad = false;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          const double ri = vrhs_r[k] - q0_r[k];
          r0_r[k] = ri;
          if (!finite(ri)) {
            r_bad = true;
          } else {
            const double si = scale[r];
            local_r_inf = fmax(local_r_inf, fabs(ri));
            local_r_err =
                fmax(local_r_err, fabs(ri) * fmax(1., si > 0. ? 1. / si : 1.));
          }
        }
      }
      if (__any_sync(c_full_warp, r_bad)) {
        if (lane == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      double inner_err = warp_max(local_r_err);
      const double r_scale = warp_max(local_r_inf);
      const double inner_tol =
          force_tight_inner
              ? tight_target
              : fmin(1e-3, fmax(tight_target, 0.1 * last_outer_scale));

      if (inner_err > inner_tol && r_scale > 0.) {
        if constexpr (MixedInner) {
          if (!use_fp64_fallback) {
            // FP32 defect-correction inner PCG inside warp shared memory!
            const double inv_rs = 1. / r_scale;
            float dx_f[5] = {}, r_f[5] = {}, z_f[5] = {}, p_f[5] = {},
                  q_f[5] = {};
#pragma unroll
            for (int k = 0; k < 5; ++k) {
              const int r = lane + 32 * k;
              r_f[k] = r < n ? static_cast<float>(r0_r[k] * inv_rs) : 0.f;
            }
            const float sb_f = static_cast<float>(sigma_b);
            const float sc_f = static_cast<float>(sigma_c);
            apply_P32_contact_warp<RevoluteOnly, UseSSOR>(
                lane, body_count, J, nb, nc, n, cones, use_blocks, sb_f, sc_f,
                bodies, jw, j_ja_f, j_jb_f, j_jl_f, c_a_s, c_b_s, c_ja_f,
                c_jb_f, c_jl_f, scale_f, diag_h, j_inv_f, c_inv_f, r_f, z_f,
                r_buf_f, z_buf_f, dv_ang_f, dv_lin_f);
            float local_rr = 0.f;
            bool z_bad = false;
#pragma unroll
            for (int k = 0; k < 5; ++k) {
              p_f[k] = z_f[k];
              if (!finitef(z_f[k])) {
                z_bad = true;
              }
              local_rr += r_f[k] * z_f[k];
            }
            float rr = c_warp_sum_f(local_rr);
            const float f_tol =
                fmaxf(1e-5f, static_cast<float>(inner_tol * inv_rs));
            if (!__any_sync(c_full_warp, z_bad) && finitef(rr) && rr > 0.f) {
              for (int k = 1; k <= inner_limit; ++k) {
                apply_coupled_W32_warp<RevoluteOnly>(
                    lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw,
                    j_ja_f, j_jb_f, j_jl_f, c_a_s, c_b_s, c_ja_f, c_jb_f,
                    c_jl_f, c_off_s, c_ep_s, scale_f, sb_f, sc_f, p_f, q_f,
                    p_buf_f, dv_ang_f, dv_lin_f);
                float local_g = 0.f;
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                  local_g += p_f[m] * q_f[m];
                }
                const float gamma = c_warp_sum_f(local_g);
                if (!finitef(gamma) || gamma <= 0.f) {
                  break;
                }
                const float alpha = rr / gamma;
                if (!finitef(alpha)) {
                  break;
                }
                float local_e = 0.f;
                bool s_bad = false;
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                  const int r = lane + 32 * m;
                  if (r < n) {
                    dx_f[m] += alpha * p_f[m];
                    r_f[m] -= alpha * q_f[m];
                    if (!finitef(dx_f[m]) || !finitef(r_f[m])) {
                      s_bad = true;
                    } else {
                      const float sf = scale_f[r];
                      const float met =
                          fabsf(r_f[m]) * fmaxf(1.f, sf > 0.f ? 1.f / sf : 1.f);
                      local_e = fmaxf(local_e, met);
                    }
                  }
                }
                if (__any_sync(c_full_warp, s_bad)) {
                  break;
                }
                const float fe_f = c_warp_max_f(local_e);
                inner_err = r_scale * static_cast<double>(fe_f);
                ++total_inner_iters;
                if (fe_f <= f_tol || k == inner_limit) {
                  break;
                }
                apply_P32_contact_warp<RevoluteOnly, UseSSOR>(
                    lane, body_count, J, nb, nc, n, cones, use_blocks, sb_f,
                    sc_f, bodies, jw, j_ja_f, j_jb_f, j_jl_f, c_a_s, c_b_s,
                    c_ja_f, c_jb_f, c_jl_f, scale_f, diag_h, j_inv_f, c_inv_f,
                    r_f, z_f, r_buf_f, z_buf_f, dv_ang_f, dv_lin_f);
                float local_nrr = 0.f;
                bool nz_bad = false;
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                  if (!finitef(z_f[m])) {
                    nz_bad = true;
                  }
                  local_nrr += r_f[m] * z_f[m];
                }
                const float nrr = c_warp_sum_f(local_nrr);
                if (__any_sync(c_full_warp, nz_bad) || !finitef(nrr) ||
                    nrr <= 0.f) {
                  break;
                }
                const float beta = nrr / rr;
                if (!finitef(beta)) {
                  break;
                }
#pragma unroll
                for (int m = 0; m < 5; ++m) {
                  p_f[m] = z_f[m] + beta * p_f[m];
                }
                rr = nrr;
              }
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                const int r = lane + 32 * m;
                if (r < n) {
                  x_r[m] += r_scale * static_cast<double>(dx_f[m]);
                }
              }
            }
          }
        }
        // Pure FP64 inner PCG (used when !MixedInner OR after fallback trigger).
        if (use_fp64_fallback) {
          double z_p[5] = {}, p_p[5] = {}, q_p[5] = {};
          double *z_scratch =
              MixedInner ? (ws.pcg_work + base * 4) : z_buf_d;
          auto apply_p64 = [&](const double rv[5], double zv[5]) {
            if (!use_blocks) {
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                const int r = lane + 32 * m;
                if (r < n) {
                  const double d = diag_h[r] + (r < nb ? sigma_b : sigma_c);
                  zv[m] = d > 0. ? rv[m] / d : 0.;
                } else {
                  zv[m] = 0.;
                }
              }
              return;
            }
#pragma unroll
            for (int m = 0; m < 5; ++m) {
              const int r = lane + 32 * m;
              if (r < n) {
                buf_d[r] = rv[m];
              }
            }
            __syncwarp(c_full_warp);
            for (int j = lane; j < J; j += 32) {
              const auto desc = jw.joints[j];
              const int kk = desc.row_count, first = desc.first_row;
              const double *inv = j_inv_blocks + desc.block_offset;
              for (int a = 0; a < kk; ++a) {
                double s = 0.;
                for (int b = 0; b < kk; ++b) {
                  s += inv[a * kk + b] * buf_d[first + b];
                }
                z_scratch[first + a] = s;
              }
            }
            for (int i = lane; i < nc; i += 32) {
              const double *inv = c_inv_blocks + 9 * i;
              if (!cones) {
                z_scratch[nb + i] = inv[0] * buf_d[nb + i];
              } else {
                const int r0 = nb + 3 * i;
                const double r0v = buf_d[r0], r1v = buf_d[r0 + 1],
                             r2v = buf_d[r0 + 2];
                z_scratch[r0] = inv[0] * r0v + inv[1] * r1v + inv[2] * r2v;
                z_scratch[r0 + 1] = inv[3] * r0v + inv[4] * r1v + inv[5] * r2v;
                z_scratch[r0 + 2] = inv[6] * r0v + inv[7] * r1v + inv[8] * r2v;
              }
            }
            __syncwarp(c_full_warp);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
              const int r = lane + 32 * m;
              zv[m] = r < n ? z_scratch[r] : 0.;
            }
            __syncwarp(c_full_warp);
          };

          apply_p64(r0_r, z_p);
          double local_rr = 0.;
          bool z_bad = false;
#pragma unroll
          for (int m = 0; m < 5; ++m) {
            p_p[m] = z_p[m];
            if (!finite(z_p[m])) {
              z_bad = true;
            }
            local_rr += r0_r[m] * z_p[m];
          }
          double rr = warp_sum(local_rr);
          if (!__any_sync(c_full_warp, z_bad) && finite(rr) && rr > 0.) {
            for (int k = 1; k <= inner_limit; ++k) {
              apply_coupled_W64_warp<RevoluteOnly, true>(
                  lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw,
                  j_ja, j_jb, j_jl, c_a_s, c_b_s, c_ja, c_jb, c_jl, c_off_s,
                  c_ep_s, scale, sigma_b, sigma_c, p_p, q_p, buf_d, dv_ang_d,
                  dv_lin_d);
              double local_g = 0.;
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                local_g += p_p[m] * q_p[m];
              }
              const double gamma = warp_sum(local_g);
              if (!finite(gamma) || gamma <= 0.) {
                break;
              }
              const double alpha = rr / gamma;
              double local_e = 0.;
              bool s_bad = !finite(alpha);
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                const int r = lane + 32 * m;
                if (r < n) {
                  x_r[m] += alpha * p_p[m];
                  r0_r[m] -= alpha * q_p[m];
                  if (!finite(x_r[m]) || !finite(r0_r[m])) {
                    s_bad = true;
                  } else {
                    const double si = scale[r];
                    local_e = fmax(local_e,
                                   fabs(r0_r[m]) * fmax(1., si > 0. ? 1. / si : 1.));
                  }
                }
              }
              if (__any_sync(c_full_warp, s_bad)) {
                if (lane == 0) {
                  atomicExch(failure, 1);
                }
                return;
              }
              inner_err = warp_max(local_e);
              ++total_inner_iters;
              if (inner_err <= inner_tol || k == inner_limit) {
                break;
              }
              apply_p64(r0_r, z_p);
              double local_nrr = 0.;
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                local_nrr += r0_r[m] * z_p[m];
              }
              const double nrr = warp_sum(local_nrr);
              if (!finite(nrr) || nrr <= 0.) {
                break;
              }
              const double beta = nrr / rr;
#pragma unroll
              for (int m = 0; m < 5; ++m) {
                p_p[m] = z_p[m] + beta * p_p[m];
              }
              rr = nrr;
            }
          }
        }
      }
      last_inner_res = inner_err;
    }

    // Save z_prev, compute z_cand = x + dual into buf_d, project contacts.
    double z_prev[5] = {};
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int r = lane + 32 * k;
      z_prev[k] = z_r[k];
      if (r < n) {
        buf_d[r] = r < nb ? x_r[k] : (x_r[k] + dual_r[k]);
      }
    }
    __syncwarp(c_full_warp);
    for (int i = nb + lane; i < n; i += 32) {
      if (!cones) {
        buf_d[i] = fmax(0., buf_d[i]);
      } else if ((i - nb) % 3 == 0) {
        const double mu = c_mu[(i - nb) / 3];
        const Vector proj =
            mf_project_cone({buf_d[i], buf_d[i + 1], buf_d[i + 2]}, mu);
        buf_d[i] = proj.x;
        buf_d[i + 1] = proj.y;
        buf_d[i + 2] = proj.z;
      }
    }
    __syncwarp(c_full_warp);

    double local_pe = 0., local_de = 0., local_rp = 0., local_rd = 0.;
    bool local_bad = false;
    bool local_ready = true;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const int r = lane + 32 * k;
      if (r < n) {
        z_r[k] = buf_d[r];
        const double diff = r < nb ? 0. : (x_r[k] - z_r[k]);
        dual_r[k] = r < nb ? 0. : (dual_r[k] + diff);
        const double delta = (r < nb ? proximal : rho) * (z_r[k] - z_prev[k]);
        const double s = scale[r];
        const double primal = fabs(s * diff);
        const double change = fabs(delta / s);
        if (!finite(dual_r[k]) || !finite(primal) || !finite(change)) {
          local_bad = true;
        } else {
          local_pe = fmax(local_pe, primal);
          local_de = fmax(local_de, change);
          if (r >= nb) {
            local_rp = fmax(local_rp, fabs(diff));
            local_rd = fmax(local_rd, fabs(delta));
          }
          if (primal > options.impulse_tolerance ||
              change > options.tolerance) {
            local_ready = false;
          }
        }
      }
    }
    const bool invalid = __any_sync(c_full_warp, local_bad);
    const bool ready = __all_sync(c_full_warp, local_ready) && !invalid;
    const double rp = warp_max(local_rp);
    const double rd = warp_max(local_rd);
    last_outer_scale = fmax(rp, rd);

    if (ready || iteration == options.max_iterations || invalid) {
      // Exact unshifted FP64 physical verification: r_phys = W_64(D z) - b_phys.
      double imp_r[5] = {}, q_phys[5] = {};
      double *imp_out = ws.impulses + base;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        imp_r[k] = r < n ? scale[r] * z_r[k] : 0.;
        if (r < n) {
          imp_out[r] = imp_r[k];
        }
      }
      apply_coupled_W64_warp<RevoluteOnly, false>(
          lane, body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
          j_jb, j_jl, c_a_s, c_b_s, c_ja, c_jb, c_jl, c_off_s, c_ep_s, scale,
          0., 0., imp_r, q_phys, buf_d, dv_ang_d, dv_lin_d);
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int r = lane + 32 * k;
        if (r < n) {
          buf_d[r] = q_phys[k] - rhs_phys[r];
        }
      }
      __syncwarp(c_full_warp);

      double local_fe = 0., local_ce = 0., local_fre = 0.;
      bool err_bad = false;
      for (int r = lane; r < n; r += 32) {
        const double res = buf_d[r];
        const double p_r = imp_out[r];
        if (!finite(res) || !finite(p_r)) {
          err_bad = true;
          continue;
        }
        if (r < nb) {
          local_fe = fmax(local_fe, fabs(res));
        } else if (!cones) {
          local_fe = fmax(local_fe, fmax(0., -res));
          local_ce = fmax(local_ce, fabs(p_r * res));
        } else if ((r - nb) % 3 == 0) {
          const int ci = (r - nb) / 3;
          const double mu = c_mu[ci];
          const Vector pv{p_r, imp_out[r + 1], imp_out[r + 2]};
          Vector vv{res, buf_d[r + 1], buf_d[r + 2]};
          if (!finite(pv) || !finite(vv)) {
            err_bad = true;
            continue;
          }
          if (options.friction_model == ContactFrictionModel::Coulomb) {
            vv.x += mu * hypot(vv.y, vv.z);
          }
          const double fi = fmax(0., mu * hypot(vv.y, vv.z) - vv.x);
          const double ci_e = fabs(dot(pv, vv));
          const Vector e = pv - mf_project_cone(pv - vv, mu);
          const double fri = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
          if (!finite(fi) || !finite(ci_e) || !finite(fri)) {
            err_bad = true;
          } else {
            local_fe = fmax(local_fe, fi);
            local_ce = fmax(local_ce, ci_e);
            local_fre = fmax(local_fre, fri);
          }
        }
      }
      const bool any_err_bad = __any_sync(c_full_warp, err_bad);
      const double fe = warp_max(local_fe);
      const double ce = warp_max(local_ce);
      const double fre = warp_max(local_fre);
      const double pe = warp_max(local_pe);
      const double de = warp_max(local_de);
      if (lane == 0) {
        report.iterations = iteration;
        report.inner_iterations = total_inner_iters;
        report.inner_residual = last_inner_res;
        report.penalty = rho;
        report.primal_error = pe;
        report.dual_error = de;
        report.feasibility_error = fe;
        report.complementarity_error = ce;
        report.friction_error = fre;
      }
      if (invalid || any_err_bad || !finite(pe) || !finite(de) || !finite(fe) ||
          !finite(ce) || !finite(fre)) {
        if (lane == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      if (pe <= options.impulse_tolerance && de <= options.tolerance &&
          fe <= options.tolerance && ce <= options.tolerance &&
          fre <= options.tolerance) {
        for (int r = lane; r < n && r < max_contact_solver_rows; r += 32) {
          report.impulses[r] = imp_out[r];
        }
        if (lane < body_count) {
          ws.dv_ang[body_base + lane] = dv_ang_d[lane];
          ws.dv_lin[body_base + lane] = dv_lin_d[lane];
        }
        if (lane == 0) {
          report.status = 0;
        }
        return;
      }
      if (ready) {
        force_tight_inner = true;
        if constexpr (MixedInner) {
          if (!use_fp64_fallback) {
            use_fp64_fallback = true;
            if (lane == 0) {
              report.used_fallback = true;
            }
          }
        }
      }
    }

    // Adaptive penalty balancing (contact-only splitting: j_inv_blocks stay
    // constant, ONLY 3x3 c_inv_blocks update when rho changes!).
    const bool early = cones && (iteration == 4 || iteration == 8);
    if (nc > 0 && (early || iteration % 25 == 0)) {
      const double old = rho;
      if (rp > 10. * rd) {
        rho = fmin(2. * rho, 1e8);
      } else if (rd > 10. * rp) {
        rho = fmax(rho / (early ? 4. : 2.), 1e-8);
      }
      if (rho != old) {
        const double ratio = old / rho;
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          const int r = lane + 32 * k;
          if (r >= nb && r < n) {
            dual_r[k] *= ratio;
          }
        }
        need_c_precond = true;
      }
    }
  }
  if (lane == 0) {
    atomicExch(failure, 1);
  }
}

// ============================================================================
// Unbounded strided block-per-world coupled contact ADMM (arbitrary n > 160,
// tested beyond 1,024 active coupled rows). Uses contact-only ADMM splitting
// and supports both pure FP64 and FP32 defect-correction inner PCG + BlockSSOR.
// ============================================================================

template <bool RevoluteOnly, bool Scaled>
__device__ __forceinline__ void apply_coupled_W_block(
    int B, int nb, int nc, int n, bool cones, const BodyProperties *bodies,
    const JointRow *joint_rows, const MatrixFreeWorkspace &jw,
    const Vector *j_ja, const Vector *j_jb, const Vector *j_jl,
    const int *c_a, const int *c_b, const Vector *c_ja, const Vector *c_jb,
    const Vector *c_jl, const int *c_offsets,
    const MatrixFreeEndpoint *c_endpoints, const double *scale, double sigma_b,
    double sigma_c, const double *p, double *q, Vector *dv_ang, Vector *dv_lin) {
  const int stride_c = cones ? 3 : 1;
  for (int b = threadIdx.x; b < B; b += blockDim.x) {
    const auto &body = bodies[b];
    if (body.inverse_mass == 0.) {
      dv_ang[b] = {};
      dv_lin[b] = {};
      continue;
    }
    Vector angular{}, linear{};
    if (nb > 0) {
      const int j_begin = jw.body_offsets[b];
      const int j_end = jw.body_offsets[b + 1];
      for (int k = j_begin; k < j_end; ++k) {
        const auto ep = jw.body_endpoints[k];
        const auto desc = jw.joints[ep.index];
        const int first = desc.first_row;
        const bool left = (ep.side == 0);
        const Vector *jac_ang = left ? j_ja : j_jb;
        if constexpr (RevoluteOnly) {
          double pv[5];
#pragma unroll
          for (int t = 0; t < 5; ++t) {
            const int r = first + t;
            pv[t] = Scaled ? scale[r] * p[r] : p[r];
            angular = angular + jac_ang[r] * pv[t];
          }
          const Vector f{pv[0], pv[1], pv[2]};
          linear = left ? (linear - f) : (linear + f);
        } else {
          for (int t = 0; t < desc.row_count; ++t) {
            const int r = first + t;
            const double pr = Scaled ? scale[r] * p[r] : p[r];
            angular = angular + jac_ang[r] * pr;
            const Vector f = j_jl[r] * pr;
            linear = left ? (linear - f) : (linear + f);
          }
        }
      }
    }
    const int c_begin = c_offsets[b];
    const int c_end = c_offsets[b + 1];
    for (int k = c_begin; k < c_end; ++k) {
      const auto ep = c_endpoints[k];
      const int ci = ep.index;
      const bool left = (ep.side == 0);
      const Vector *jac_ang = left ? c_ja : c_jb;
      const int c_off = stride_c * ci;
      const int r_off = nb + c_off;
      for (int t = 0; t < stride_c; ++t) {
        const int r = r_off + t;
        const double pr = Scaled ? scale[r] * p[r] : p[r];
        angular = angular + jac_ang[c_off + t] * pr;
        const Vector f = c_jl[c_off + t] * pr;
        linear = left ? (linear - f) : (linear + f);
      }
    }
    dv_ang[b] = body.inverse_inertia * angular;
    dv_lin[b] = linear * body.inverse_mass;
  }
  __syncthreads();

  for (int r = threadIdx.x; r < n; r += blockDim.x) {
    double v;
    if (r < nb) {
      v = mf_row_project<RevoluteOnly>(r, joint_rows[r], j_ja, j_jb, j_jl,
                                       dv_ang, dv_lin);
    } else {
      const int cr = r - nb;
      const int ci = cones ? cr / 3 : cr;
      const int a = c_a[ci];
      const int b = c_b[ci];
      v = dot(c_ja[cr], dv_ang[a]) + dot(c_jb[cr], dv_ang[b]) +
          dot(c_jl[cr], dv_lin[b] - dv_lin[a]);
    }
    if constexpr (Scaled) {
      const double sig = r < nb ? sigma_b : sigma_c;
      q[r] = scale[r] * v + sig * p[r];
    } else {
      q[r] = v;
    }
  }
  __syncthreads();
}

template <bool RevoluteOnly>
__device__ __forceinline__ void apply_coupled_W32_block(
    int B, int nb, int nc, int n, bool cones, const BodyProperties *bodies,
    const JointRow *joint_rows, const MatrixFreeWorkspace &jw,
    const Vector *j_ja, const Vector *j_jb, const Vector *j_jl,
    const int *c_a, const int *c_b, const Vector *c_ja, const Vector *c_jb,
    const Vector *c_jl, const int *c_offsets,
    const MatrixFreeEndpoint *c_endpoints, const double *scale, float sigma_b,
    float sigma_c, const float *p, float *q, VectorF *dv_ang, VectorF *dv_lin) {
  const int stride_c = cones ? 3 : 1;
  for (int b = threadIdx.x; b < B; b += blockDim.x) {
    const auto &body = bodies[b];
    const float im = static_cast<float>(body.inverse_mass);
    if (im == 0.f) {
      dv_ang[b] = {};
      dv_lin[b] = {};
      continue;
    }
    VectorF angular{}, linear{};
    if (nb > 0) {
      const int j_begin = jw.body_offsets[b];
      const int j_end = jw.body_offsets[b + 1];
      for (int k = j_begin; k < j_end; ++k) {
        const auto ep = jw.body_endpoints[k];
        const auto desc = jw.joints[ep.index];
        const int first = desc.first_row;
        const bool left = (ep.side == 0);
        const Vector *jac_ang = left ? j_ja : j_jb;
        if constexpr (RevoluteOnly) {
          float pv[5];
#pragma unroll
          for (int t = 0; t < 5; ++t) {
            const int r = first + t;
            pv[t] = static_cast<float>(scale[r]) * p[r];
            angular = angular + to_float(jac_ang[r]) * pv[t];
          }
          const VectorF f{pv[0], pv[1], pv[2]};
          linear = left ? (linear - f) : (linear + f);
        } else {
          for (int t = 0; t < desc.row_count; ++t) {
            const int r = first + t;
            const float pr = static_cast<float>(scale[r]) * p[r];
            angular = angular + to_float(jac_ang[r]) * pr;
            const VectorF f = to_float(j_jl[r]) * pr;
            linear = left ? (linear - f) : (linear + f);
          }
        }
      }
    }
    const int c_begin = c_offsets[b];
    const int c_end = c_offsets[b + 1];
    for (int k = c_begin; k < c_end; ++k) {
      const auto ep = c_endpoints[k];
      const int ci = ep.index;
      const bool left = (ep.side == 0);
      const Vector *jac_ang = left ? c_ja : c_jb;
      const int c_off = stride_c * ci;
      const int r_off = nb + c_off;
      for (int t = 0; t < stride_c; ++t) {
        const int r = r_off + t;
        const float pr = static_cast<float>(scale[r]) * p[r];
        angular = angular + to_float(jac_ang[c_off + t]) * pr;
        const VectorF f = to_float(c_jl[c_off + t]) * pr;
        linear = left ? (linear - f) : (linear + f);
      }
    }
    dv_ang[b] = mat3f_mul(body.inverse_inertia, angular);
    dv_lin[b] = linear * im;
  }
  __syncthreads();

  for (int r = threadIdx.x; r < n; r += blockDim.x) {
    float v;
    if (r < nb) {
      const auto desc = joint_rows[r];
      v = dotf(to_float(j_ja[r]), dv_ang[desc.a]) +
          dotf(to_float(j_jb[r]), dv_ang[desc.b]);
      if constexpr (RevoluteOnly) {
        const int axis = r % 5;
        if (axis < 3) {
          v += componentf(dv_lin[desc.b] - dv_lin[desc.a], axis);
        }
      } else {
        v += dotf(to_float(j_jl[r]), dv_lin[desc.b] - dv_lin[desc.a]);
      }
    } else {
      const int cr = r - nb;
      const int ci = cones ? cr / 3 : cr;
      const int a = c_a[ci];
      const int b = c_b[ci];
      v = dotf(to_float(c_ja[cr]), dv_ang[a]) +
          dotf(to_float(c_jb[cr]), dv_ang[b]) +
          dotf(to_float(c_jl[cr]), dv_lin[b] - dv_lin[a]);
    }
    const float sig = r < nb ? sigma_b : sigma_c;
    q[r] = static_cast<float>(scale[r]) * v + sig * p[r];
  }
  __syncthreads();
}

__device__ __forceinline__ void update_joint_precond_block(
    int J, bool use_blocks, bool write_f32, double sigma_b,
    const MatrixFreeWorkspace &jw, const double *scale, const double *j_blocks,
    double *j_inv_blocks, float *j_inv_blocks_f) {
  if (!use_blocks) {
    return;
  }
  for (int j = threadIdx.x; j < J; j += blockDim.x) {
    const auto desc = jw.joints[j];
    const int k = desc.row_count;
    const int first = desc.first_row;
    const double *wblk = j_blocks + desc.block_offset;
    double shifted[36];
    for (int a = 0; a < k; ++a) {
      const double sa = scale[first + a];
      for (int b = 0; b < k; ++b) {
        const double sb = scale[first + b];
        shifted[a * k + b] =
            sa * sb * wblk[a * k + b] + (a == b ? sigma_b : 0.);
      }
    }
    double *inv = j_inv_blocks + desc.block_offset;
    invert_symmetric_block<6>(shifted, inv, k);
    if (write_f32 && j_inv_blocks_f) {
      float *inv_f = j_inv_blocks_f + desc.block_offset;
      for (int t = 0; t < k * k; ++t) {
        inv_f[t] = static_cast<float>(inv[t]);
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void update_contact_precond_block(
    int nc, int nb, bool cones, bool use_blocks, bool write_f32, double sigma_c,
    const double *scale, const double *c_blocks, double *c_inv_blocks,
    float *c_inv_blocks_f) {
  if (!use_blocks) {
    return;
  }
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    const double *wblk = c_blocks + 9 * i;
    double *inv = c_inv_blocks + 9 * i;
    if (!cones) {
      const double s = scale[nb + i];
      const double d = s * s * wblk[0] + sigma_c;
      inv[0] = (finite(d) && d > 0.) ? 1. / d : 0.;
      if (write_f32 && c_inv_blocks_f) {
        c_inv_blocks_f[9 * i] = static_cast<float>(inv[0]);
      }
    } else {
      invert_shifted_contact_3x3(wblk, scale[nb + 3 * i], sigma_c, inv);
      if (write_f32 && c_inv_blocks_f) {
        float *inv_f = c_inv_blocks_f + 9 * i;
        for (int t = 0; t < 9; ++t) {
          inv_f[t] = static_cast<float>(inv[t]);
        }
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void apply_admm_precond_block(
    int J, int nb, int nc, int n, bool cones, bool use_blocks, double sigma_b,
    double sigma_c, const MatrixFreeWorkspace &jw, const double *diag_h,
    const double *j_inv_blocks, const double *c_inv_blocks, const double *r,
    double *z) {
  if (!use_blocks) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const double d = diag_h[i] + (i < nb ? sigma_b : sigma_c);
      z[i] = d > 0. ? r[i] / d : 0.;
    }
    __syncthreads();
    return;
  }
  for (int j = threadIdx.x; j < J; j += blockDim.x) {
    const auto desc = jw.joints[j];
    const int k = desc.row_count;
    const int first = desc.first_row;
    const double *inv = j_inv_blocks + desc.block_offset;
    for (int a = 0; a < k; ++a) {
      double sum = 0.;
      for (int b = 0; b < k; ++b) {
        sum += inv[a * k + b] * r[first + b];
      }
      z[first + a] = sum;
    }
  }
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    const double *inv = c_inv_blocks + 9 * i;
    if (!cones) {
      z[nb + i] = inv[0] * r[nb + i];
    } else {
      const int row0 = nb + 3 * i;
      const double r0 = r[row0], r1 = r[row0 + 1], r2 = r[row0 + 2];
      z[row0] = inv[0] * r0 + inv[1] * r1 + inv[2] * r2;
      z[row0 + 1] = inv[3] * r0 + inv[4] * r1 + inv[5] * r2;
      z[row0 + 2] = inv[6] * r0 + inv[7] * r1 + inv[8] * r2;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void apply_admm_precond_f32_block(
    int J, int nb, int nc, int n, bool cones, bool use_blocks, float sigma_b,
    float sigma_c, const MatrixFreeWorkspace &jw, const double *diag_h,
    const float *j_inv_blocks_f, const float *c_inv_blocks_f, const float *r,
    float *z) {
  if (!use_blocks) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const float d = static_cast<float>(diag_h[i]) + (i < nb ? sigma_b : sigma_c);
      z[i] = d > 0.f ? r[i] / d : 0.f;
    }
    __syncthreads();
    return;
  }
  for (int j = threadIdx.x; j < J; j += blockDim.x) {
    const auto desc = jw.joints[j];
    const int k = desc.row_count;
    const int first = desc.first_row;
    const float *inv = j_inv_blocks_f + desc.block_offset;
    for (int a = 0; a < k; ++a) {
      float sum = 0.f;
      for (int b = 0; b < k; ++b) {
        sum += inv[a * k + b] * r[first + b];
      }
      z[first + a] = sum;
    }
  }
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    const float *inv = c_inv_blocks_f + 9 * i;
    if (!cones) {
      z[nb + i] = inv[0] * r[nb + i];
    } else {
      const int row0 = nb + 3 * i;
      const float r0 = r[row0], r1 = r[row0 + 1], r2 = r[row0 + 2];
      z[row0] = inv[0] * r0 + inv[1] * r1 + inv[2] * r2;
      z[row0 + 1] = inv[3] * r0 + inv[4] * r1 + inv[5] * r2;
      z[row0 + 2] = inv[6] * r0 + inv[7] * r1 + inv[8] * r2;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void eval_physical_errors_block(
    int nb, int nc, int n, bool cones, ContactFrictionModel model,
    const double *c_mu, const double *res_phys, const double *z,
    const double *scale, double *warp_buf, double &fe, double &ce, double &fre,
    bool &any_bad) {
  double local_fe = 0., local_ce = 0., local_fre = 0.;
  bool bad = false;
  for (int r = threadIdx.x; r < n; r += blockDim.x) {
    const double res = res_phys[r];
    const double p_r = scale[r] * z[r];
    if (!finite(res) || !finite(p_r)) {
      bad = true;
      continue;
    }
    if (r < nb) {
      local_fe = fmax(local_fe, fabs(res));
    } else if (!cones) {
      local_fe = fmax(local_fe, fmax(0., -res));
      local_ce = fmax(local_ce, fabs(p_r * res));
    } else if ((r - nb) % 3 == 0) {
      const int ci = (r - nb) / 3;
      const double mu = c_mu[ci];
      const double s = scale[r];
      const Vector p{p_r, s * z[r + 1], s * z[r + 2]};
      Vector v{res, res_phys[r + 1], res_phys[r + 2]};
      if (!finite(p) || !finite(v)) {
        bad = true;
        continue;
      }
      if (model == ContactFrictionModel::Coulomb) {
        v.x += mu * hypot(v.y, v.z);
      }
      const double f_i = fmax(0., mu * hypot(v.y, v.z) - v.x);
      const double c_i = fabs(dot(p, v));
      const Vector e = p - mf_project_cone(p - v, mu);
      const double fr_i = fmax(fabs(e.x), fmax(fabs(e.y), fabs(e.z)));
      if (!finite(f_i) || !finite(c_i) || !finite(fr_i)) {
        bad = true;
      } else {
        local_fe = fmax(local_fe, f_i);
        local_ce = fmax(local_ce, c_i);
        local_fre = fmax(local_fre, fr_i);
      }
    }
  }
  any_bad = __syncthreads_or(bad);
  fe = c_block_max(local_fe, warp_buf);
  ce = c_block_max(local_ce, warp_buf);
  fre = c_block_max(local_fre, warp_buf);
}

template <bool RevoluteOnly, bool SharedDV, bool MixedInner>
__global__ void mf_solve_contacts_admm(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, ContactSolverOptions options, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure) {
  extern __shared__ double smem[];
  const std::size_t world = blockIdx.x;
  const int tid = threadIdx.x;
  auto &report = ws.reports[world];
  if (report.status != 0) {
    return;
  }

  const int n = report.rows;
  const int nc = report.contacts;
  const bool cones = report.cones;
  const int J = jw.joint_count;
  const std::size_t base = world * static_cast<std::size_t>(ws.stride);
  const std::size_t j_base = world * static_cast<std::size_t>(nb);
  const std::size_t cap = static_cast<std::size_t>(ws.capacity);
  const std::size_t c_base = world * cap;
  const std::size_t c_row_base = world * (3 * cap);
  const std::size_t body_base = world * static_cast<std::size_t>(body_count);

  double *warp_buf = smem;
  Vector *dv_ang = ws.dv_ang + body_base;
  Vector *dv_lin = ws.dv_lin + body_base;
  if constexpr (SharedDV) {
    dv_ang = reinterpret_cast<Vector *>(smem + contact_warp_buf_doubles);
    dv_lin = dv_ang + body_count;
  }
  VectorF *dv_ang_f = reinterpret_cast<VectorF *>(dv_ang);
  VectorF *dv_lin_f = reinterpret_cast<VectorF *>(dv_lin);
  if constexpr (SharedDV) {
    dv_lin_f = dv_ang_f + body_count;
  }

  if (n == 0) {
    for (int b = tid; b < body_count; b += blockDim.x) {
      ws.dv_ang[body_base + b] = {};
      ws.dv_lin[body_base + b] = {};
    }
    if (tid == 0) {
      report.status = 0;
      report.iterations = 1;
      report.inner_iterations = 0;
      report.penalty = options.penalty;
    }
    return;
  }

  const Vector *j_ja = nb ? jw.jac_ang_a + j_base : nullptr;
  const Vector *j_jb = nb ? jw.jac_ang_b + j_base : nullptr;
  const Vector *j_jl = (nb && !RevoluteOnly) ? jw.jac_lin_b + j_base : nullptr;
  const int *c_a = ws.c_a + c_base;
  const int *c_b = ws.c_b + c_base;
  const double *c_mu = ws.c_mu + c_base;
  const Vector *c_ja = ws.c_jac_ang_a + c_row_base;
  const Vector *c_jb = ws.c_jac_ang_b + c_row_base;
  const Vector *c_jl = ws.c_jac_lin_b + c_row_base;
  const int *c_offsets =
      ws.c_body_offsets + world * static_cast<std::size_t>(body_count + 1);
  const MatrixFreeEndpoint *c_endpoints =
      ws.c_body_endpoints + world * (2 * cap);
  const double *j_blocks =
      nb ? ws.j_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  double *j_inv_blocks =
      nb ? ws.j_inv_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  float *j_inv_blocks_f =
      (nb && MixedInner)
          ? ws.j_inv_blocks_f +
                world * static_cast<std::size_t>(jw.block_entries)
          : nullptr;
  const double *c_blocks = ws.c_blocks + world * (9 * cap);
  double *c_inv_blocks = ws.c_inv_blocks + world * (9 * cap);
  float *c_inv_blocks_f =
      MixedInner ? ws.c_inv_blocks_f + world * (9 * cap) : nullptr;

  const double *rhs_phys = ws.rhs_phys + base;
  const double *rhs = ws.rhs + base;
  const double *scale = ws.scale + base;
  const double *diag_h = ws.diag_h + base;
  double *x = ws.x + base;
  double *z = ws.z + base;
  double *dual = ws.dual + base;
  double *wptr = ws.pcg_work + base * 4;
  double *r_pcg = wptr;
  double *z_pcg = wptr + ws.stride;
  double *p_pcg = wptr + 2 * ws.stride;
  double *q_pcg = wptr + 3 * ws.stride;

  float *wf = MixedInner ? ws.pcg_work_f + base * 5 : nullptr;
  float *dx_f = wf;
  float *r_f = wf ? wf + ws.stride : nullptr;
  float *z_f = wf ? wf + 2 * ws.stride : nullptr;
  float *p_f = wf ? wf + 3 * ws.stride : nullptr;
  float *q_f = wf ? wf + 4 * ws.stride : nullptr;

  const double proximal = (cones || nb > 0) ? 1e-6 : 0.;
  double rho = options.penalty;
  bool seeded = false;

  for (int i = tid; i < n; i += blockDim.x) {
    x[i] = 0.;
    z[i] = 0.;
    dual[i] = 0.;
  }
  __syncthreads();

  const bool use_blocks = options.matrix_free_contact_blocks;
  // Invert constant bilateral joint blocks ONCE (sigma_b = proximal).
  if (nb > 0) {
    update_joint_precond_block(J, use_blocks, MixedInner, proximal, jw, scale,
                               j_blocks, j_inv_blocks, j_inv_blocks_f);
  }

  const bool matched_prev =
      options.warm_start && ws.previous && ws.previous_impulses &&
      ws.previous[world].rows == n && ws.previous[world].cones == cones &&
      ws.previous[world].status == 0;
  const double *prev_imp =
      matched_prev
          ? ws.previous_impulses +
                world * static_cast<std::size_t>(ws.previous_stride)
          : nullptr;

  int stick_iters = 0;

  // Unbounded matrix-free sticking predictor (handles arbitrary n > 160).
  if constexpr (MixedInner) {
    if ((options.warm_start || options.sticking_predictor) && nc > 0) {
      bool local_any_loaded = false;
      for (int i = tid; i < nc; i += blockDim.x) {
        const int nr = nb + (cones ? 3 * i : i);
        if (matched_prev && prev_imp[nr] > 0.) {
          local_any_loaded = true;
        }
      }
      const bool use_prev_mask = __syncthreads_or(local_any_loaded);
      auto is_active_row = [&](int r) {
        if (r < nb) {
          return true;
        }
        const int ci = cones ? (r - nb) / 3 : (r - nb);
        const int nr = nb + (cones ? 3 * ci : ci);
        return use_prev_mask ? (prev_imp[nr] > 0. || rhs_phys[nr] > 0.)
                             : (rhs_phys[nr] > 0.);
      };
      bool seed_bad = false;
      for (int i = tid; i < n; i += blockDim.x) {
        if (use_prev_mask && is_active_row(i)) {
          const double v = prev_imp[i] / scale[i];
          x[i] = v;
          if (!finite(v)) {
            seed_bad = true;
          }
        } else {
          x[i] = 0.;
        }
      }
      if (__syncthreads_or(seed_bad)) {
        for (int i = tid; i < n; i += blockDim.x) {
          x[i] = 0.;
        }
        __syncthreads();
      }
      auto apply_stick_p32_blk = [&](const float *rv, float *zv) {
        if (!use_blocks || nb == 0) {
          for (int i = tid; i < n; i += blockDim.x) {
            zv[i] = is_active_row(i) ? rv[i] : 0.f;
          }
          __syncthreads();
          return;
        }
        for (int j = tid; j < J; j += blockDim.x) {
          const auto desc = jw.joints[j];
          const int kk = desc.row_count, first = desc.first_row;
          const float *inv = j_inv_blocks_f + desc.block_offset;
          for (int a = 0; a < kk; ++a) {
            float s = 0.f;
            for (int b = 0; b < kk; ++b) {
              s += inv[a * kk + b] * rv[first + b];
            }
            zv[first + a] = s;
          }
        }
        for (int i = nb + tid; i < n; i += blockDim.x) {
          zv[i] = is_active_row(i) ? rv[i] : 0.f;
        }
        __syncthreads();
      };

      double prev_r_inf = 1e30;
      constexpr float stick_shift_c = 5e-7f;
      for (int round = 0; round < 6; ++round) {
        for (int i = tid; i < n; i += blockDim.x) {
          p_pcg[i] = is_active_row(i) ? scale[i] * x[i] : 0.;
        }
        __syncthreads();
        apply_coupled_W_block<RevoluteOnly, false>(
            body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
            j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale, 0.,
            0., p_pcg, q_pcg, dv_ang, dv_lin);
        for (int i = tid; i < n; i += blockDim.x) {
          r_pcg[i] = q_pcg[i] - rhs_phys[i];
          z[i] = is_active_row(i) ? x[i] : 0.;
        }
        __syncthreads();

        double fe = 0., ce = 0., fre = 0.;
        bool err_bad = false;
        eval_physical_errors_block(nb, nc, n, cones, options.friction_model,
                                   c_mu, r_pcg, z, scale, warp_buf, fe, ce, fre,
                                   err_bad);
        if (!err_bad && finite(fe) && finite(ce) && finite(fre) &&
            fe <= options.tolerance && ce <= options.tolerance &&
            fre <= options.tolerance) {
          for (int i = tid; i < n; i += blockDim.x) {
            const double imp = p_pcg[i];
            ws.impulses[base + i] = imp;
            if (i < max_contact_solver_rows) {
              report.impulses[i] = imp;
            }
          }
          if constexpr (SharedDV) {
            for (int b = tid; b < body_count; b += blockDim.x) {
              ws.dv_ang[body_base + b] = dv_ang[b];
              ws.dv_lin[body_base + b] = dv_lin[b];
            }
          }
          if (tid == 0) {
            report.status = 0;
            report.iterations = 1;
            report.inner_iterations = stick_iters;
            report.inner_residual = fe;
            report.penalty = rho;
            report.primal_error = 0.;
            report.dual_error = 0.;
            report.feasibility_error = fe;
            report.complementarity_error = ce;
            report.friction_error = fre;
            report.used_mixed_precision = true;
            report.used_fallback = false;
          }
          return;
        }
        if (round == 5) {
          break;
        }

        double local_r_inf = 0.;
        bool r_bad = false;
        for (int i = tid; i < n; i += blockDim.x) {
          if (is_active_row(i)) {
            const double ri = -scale[i] * r_pcg[i];
            r_pcg[i] = ri;
            if (!finite(ri)) {
              r_bad = true;
            } else {
              local_r_inf = fmax(local_r_inf, fabs(ri));
            }
          } else {
            r_pcg[i] = 0.;
          }
        }
        const bool any_r_bad = __syncthreads_or(r_bad);
        const double r_inf = c_block_max(local_r_inf, warp_buf);
        if (any_r_bad || !finite(r_inf) || r_inf <= 0. ||
            (round > 0 && r_inf > 0.5 * prev_r_inf)) {
          break;
        }
        prev_r_inf = r_inf;

        const double inv_rs = 1. / r_inf;
        for (int i = tid; i < n; i += blockDim.x) {
          dx_f[i] = 0.f;
          r_f[i] = static_cast<float>(r_pcg[i] * inv_rs);
        }
        __syncthreads();
        apply_stick_p32_blk(r_f, z_f);
        double local_rr = 0.;
        bool z_bad = false;
        for (int i = tid; i < n; i += blockDim.x) {
          p_f[i] = z_f[i];
          if (!finitef(z_f[i])) {
            z_bad = true;
          }
          local_rr += static_cast<double>(r_f[i]) * static_cast<double>(z_f[i]);
        }
        const bool any_z_bad = __syncthreads_or(z_bad);
        double rr = c_block_sum(local_rr, warp_buf);
        if (any_z_bad || !finite(rr) || rr <= 1e-30) {
          break;
        }
        const double ftol = (round == 0)
                                ? fmax(1e-4, 1e-10 * inv_rs)
                                : fmax(1e-5, 1e-11 * inv_rs);
        const int kmax = (round == 0) ? 96 : 160;
        for (int k = 1; k <= kmax; ++k) {
          apply_coupled_W32_block<RevoluteOnly>(
              body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
              j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale,
              0.f, stick_shift_c, p_f, q_f, dv_ang_f, dv_lin_f);
          double local_g = 0.;
          for (int i = tid; i < n; i += blockDim.x) {
            if (!is_active_row(i)) {
              q_f[i] = 0.f;
            }
            local_g += static_cast<double>(p_f[i]) * static_cast<double>(q_f[i]);
          }
          const double gamma = c_block_sum(local_g, warp_buf);
          if (!finite(gamma) || gamma <= 1e-30) {
            break;
          }
          const float alpha = static_cast<float>(rr / gamma);
          if (!finitef(alpha)) {
            break;
          }
          double local_e = 0.;
          for (int i = tid; i < n; i += blockDim.x) {
            if (is_active_row(i)) {
              dx_f[i] += alpha * p_f[i];
              r_f[i] -= alpha * q_f[i];
              local_e = fmax(local_e, fabs(static_cast<double>(r_f[i])));
            }
          }
          __syncthreads();
          ++stick_iters;
          const double emax = c_block_max(local_e, warp_buf);
          if (!finite(emax) || emax <= ftol || k == kmax) {
            break;
          }
          apply_stick_p32_blk(r_f, z_f);
          double local_nrr = 0.;
          for (int i = tid; i < n; i += blockDim.x) {
            local_nrr +=
                static_cast<double>(r_f[i]) * static_cast<double>(z_f[i]);
          }
          const double nrr = c_block_sum(local_nrr, warp_buf);
          if (!finite(nrr) || nrr <= 1e-30) {
            break;
          }
          const float beta = static_cast<float>(nrr / rr);
          if (!finitef(beta)) {
            break;
          }
          for (int i = tid; i < n; i += blockDim.x) {
            p_f[i] = z_f[i] + beta * p_f[i];
          }
          __syncthreads();
          rr = nrr;
        }
        double local_max_pn = 0.;
        for (int i = tid; i < n; i += blockDim.x) {
          if (is_active_row(i)) {
            x[i] += r_inf * static_cast<double>(dx_f[i]);
          }
          p_pcg[i] = is_active_row(i) ? scale[i] * x[i] : 0.;
        }
        __syncthreads();
        if (round >= 1 || !use_prev_mask) {
          for (int i = tid; i < nc; i += blockDim.x) {
            const int nr = nb + (cones ? 3 * i : i);
            if (is_active_row(nr)) {
              local_max_pn = fmax(local_max_pn, fabs(p_pcg[nr]));
            }
          }
          const double margin =
              1e-3 * fmax(1., c_block_max(local_max_pn, warp_buf));
          bool bad_adm = false;
          for (int i = tid; i < nc; i += blockDim.x) {
            const int nr = nb + (cones ? 3 * i : i);
            if (!is_active_row(nr)) {
              continue;
            }
            const double pn = p_pcg[nr];
            if (!cones) {
              if (!finite(pn) || pn < -margin) {
                bad_adm = true;
              }
            } else {
              const double pt = hypot(p_pcg[nr + 1], p_pcg[nr + 2]);
              if (!finite(pn) || !finite(pt) || pn < -margin ||
                  pt > c_mu[i] * fmax(0., pn) + margin) {
                bad_adm = true;
              }
            }
          }
          if (__syncthreads_or(bad_adm)) {
            break;
          }
        }
      }
      for (int i = tid; i < n; i += blockDim.x) {
        x[i] = 0.;
        z[i] = 0.;
        dual[i] = 0.;
      }
      __syncthreads();
    }
  }

  if (matched_prev) {
    const auto &last = ws.previous[world];
    const double trial_rho = fmin(rho, fmax(1e-4, last.penalty));
    double local_max_g = 0.;
    bool bad_g = false;
    for (int i = tid; i < n; i += blockDim.x) {
      const double gi = prev_imp[i] / scale[i];
      z[i] = gi;
      if (!finite(gi)) {
        bad_g = true;
      } else {
        local_max_g = fmax(local_max_g, fabs(gi));
      }
    }
    const bool any_bad_g = __syncthreads_or(bad_g);
    const double max_g = c_block_max(local_max_g, warp_buf);
    if (!any_bad_g && max_g > 0.) {
      apply_coupled_W_block<RevoluteOnly, true>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale, 0.,
          0., z, q_pcg, dv_ang, dv_lin);
      for (int i = tid; i < n; i += blockDim.x) {
        r_pcg[i] = q_pcg[i] - rhs[i];
      }
      __syncthreads();
      double local_err = 0.;
      bool bad_cand = false;
      for (int i = tid; i < n; i += blockDim.x) {
        if (i < nb) {
          p_pcg[i] = 0.;
          q_pcg[i] = z[i] - r_pcg[i];
        } else {
          double grad = r_pcg[i];
          if (cones && (i - nb) % 3 == 0 &&
              options.friction_model == ContactFrictionModel::Coulomb) {
            const double mu = c_mu[(i - nb) / 3];
            grad += mu * hypot(r_pcg[i + 1], r_pcg[i + 2]);
          }
          p_pcg[i] = -grad / trial_rho;
          q_pcg[i] = z[i] + p_pcg[i];
        }
        if (!finite(p_pcg[i]) || !finite(q_pcg[i])) {
          bad_cand = true;
        }
      }
      const bool any_bad_cand = __syncthreads_or(bad_cand);
      if (!any_bad_cand) {
        for (int i = tid; i < n; i += blockDim.x) {
          double err = 0.;
          if (i < nb) {
            err = fabs(q_pcg[i] - z[i]);
          } else if (!cones) {
            err = fabs(fmax(0., q_pcg[i]) - z[i]);
          } else if ((i - nb) % 3 == 0) {
            const double mu = c_mu[(i - nb) / 3];
            const Vector diff =
                mf_project_cone({q_pcg[i], q_pcg[i + 1], q_pcg[i + 2]}, mu) -
                Vector{z[i], z[i + 1], z[i + 2]};
            err = fmax(fabs(diff.x), fmax(fabs(diff.y), fabs(diff.z)));
          }
          local_err = fmax(local_err, err);
        }
        const double max_err = c_block_max(local_err, warp_buf);
        if (finite(max_err) && max_err <= .01 * max_g) {
          seeded = true;
          rho = trial_rho;
          for (int i = tid; i < n; i += blockDim.x) {
            x[i] = z[i];
            dual[i] = p_pcg[i];
          }
          __syncthreads();
        }
      }
    }
    if (!seeded) {
      for (int i = tid; i < n; i += blockDim.x) {
        x[i] = 0.;
        z[i] = 0.;
        dual[i] = 0.;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    report.status = 3;
    report.used_mixed_precision = MixedInner;
  }

  bool need_c_precond = true;
  bool force_tight_inner = false;
  bool use_fp64_fallback = !MixedInner;
  double last_outer_scale = 1.;
  int total_inner_iters = stick_iters;
  double last_inner_res = 0.;
  const int inner_limit = options.matrix_free_inner_max_iterations;
  const double base_inner_tol = options.matrix_free_inner_tolerance;
  const double tight_target =
      fmin(base_inner_tol,
           0.05 * fmin(options.tolerance, options.impulse_tolerance));

  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    const double sigma_b = proximal;
    const double sigma_c = rho + proximal;
    const bool reuse = seeded && iteration == 1;

    if (!reuse) {
      if (need_c_precond) {
        update_contact_precond_block(nc, nb, cones, use_blocks, MixedInner,
                                     sigma_c, scale, c_blocks, c_inv_blocks,
                                     c_inv_blocks_f);
        need_c_precond = false;
      }

      for (int i = tid; i < n; i += blockDim.x) {
        if (i < nb) {
          r_pcg[i] = rhs[i] + proximal * x[i];
        } else {
          double corr = 0.;
          if (cones && (i - nb) % 3 == 0 &&
              options.friction_model == ContactFrictionModel::Coulomb) {
            const double mu = c_mu[(i - nb) / 3];
            corr = mu * rho * hypot(dual[i + 1], dual[i + 2]);
          }
          r_pcg[i] = rhs[i] - corr + proximal * x[i] + rho * (z[i] - dual[i]);
        }
      }
      __syncthreads();

      apply_coupled_W_block<RevoluteOnly, true>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale,
          sigma_b, sigma_c, x, q_pcg, dv_ang, dv_lin);

      double local_r_err = 0., local_r_inf = 0.;
      bool r_bad = false;
      for (int i = tid; i < n; i += blockDim.x) {
        const double ri = r_pcg[i] - q_pcg[i];
        r_pcg[i] = ri;
        if (!finite(ri)) {
          r_bad = true;
        } else {
          const double si = scale[i];
          local_r_inf = fmax(local_r_inf, fabs(ri));
          local_r_err =
              fmax(local_r_err, fabs(ri) * fmax(1., si > 0. ? 1. / si : 1.));
        }
      }
      if (__syncthreads_or(r_bad)) {
        if (tid == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      double inner_err = c_block_max(local_r_err, warp_buf);
      const double r_scale = c_block_max(local_r_inf, warp_buf);
      const double inner_tol =
          force_tight_inner
              ? tight_target
              : fmin(1e-3, fmax(tight_target, 0.1 * last_outer_scale));

      if (inner_err > inner_tol && r_scale > 0.) {
        if constexpr (MixedInner) {
          if (!use_fp64_fallback) {
            const double inv_rs = 1. / r_scale;
            const float sb_f = static_cast<float>(sigma_b);
            const float sc_f = static_cast<float>(sigma_c);
            for (int i = tid; i < n; i += blockDim.x) {
              dx_f[i] = 0.f;
              r_f[i] = static_cast<float>(r_pcg[i] * inv_rs);
            }
            __syncthreads();
            apply_admm_precond_f32_block(J, nb, nc, n, cones, use_blocks, sb_f,
                                         sc_f, jw, diag_h, j_inv_blocks_f,
                                         c_inv_blocks_f, r_f, z_f);
            double local_rr = 0.;
            bool z_bad = false;
            for (int i = tid; i < n; i += blockDim.x) {
              p_f[i] = z_f[i];
              if (!finitef(z_f[i])) {
                z_bad = true;
              }
              local_rr += static_cast<double>(r_f[i]) *
                          static_cast<double>(z_f[i]);
            }
            const bool bad_z = __syncthreads_or(z_bad);
            double rr = c_block_sum(local_rr, warp_buf);
            const double f_tol = fmax(1e-5, inner_tol * inv_rs);
            if (!bad_z && finite(rr) && rr > 0.) {
              for (int k = 1; k <= inner_limit; ++k) {
                apply_coupled_W32_block<RevoluteOnly>(
                    body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
                    j_jb, j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets,
                    c_endpoints, scale, sb_f, sc_f, p_f, q_f, dv_ang_f,
                    dv_lin_f);
                double local_g = 0.;
                for (int i = tid; i < n; i += blockDim.x) {
                  local_g += static_cast<double>(p_f[i]) *
                             static_cast<double>(q_f[i]);
                }
                const double gamma = c_block_sum(local_g, warp_buf);
                if (!finite(gamma) || gamma <= 0.) {
                  break;
                }
                const float alpha = static_cast<float>(rr / gamma);
                double local_e = 0.;
                bool s_bad = !finitef(alpha);
                for (int i = tid; i < n; i += blockDim.x) {
                  const float xi = dx_f[i] + alpha * p_f[i];
                  const float ri = r_f[i] - alpha * q_f[i];
                  dx_f[i] = xi;
                  r_f[i] = ri;
                  if (!finitef(xi) || !finitef(ri)) {
                    s_bad = true;
                  } else {
                    const double si = scale[i];
                    local_e = fmax(local_e,
                                   fabs(static_cast<double>(ri)) *
                                       fmax(1., si > 0. ? 1. / si : 1.));
                  }
                }
                if (__syncthreads_or(s_bad)) {
                  break;
                }
                const double fe_f = c_block_max(local_e, warp_buf);
                inner_err = r_scale * fe_f;
                ++total_inner_iters;
                if (fe_f <= f_tol || k == inner_limit) {
                  break;
                }
                apply_admm_precond_f32_block(J, nb, nc, n, cones, use_blocks,
                                             sb_f, sc_f, jw, diag_h,
                                             j_inv_blocks_f, c_inv_blocks_f,
                                             r_f, z_f);
                double local_nrr = 0.;
                for (int i = tid; i < n; i += blockDim.x) {
                  local_nrr += static_cast<double>(r_f[i]) *
                               static_cast<double>(z_f[i]);
                }
                const double nrr = c_block_sum(local_nrr, warp_buf);
                if (!finite(nrr) || nrr <= 0.) {
                  break;
                }
                const float beta = static_cast<float>(nrr / rr);
                for (int i = tid; i < n; i += blockDim.x) {
                  p_f[i] = z_f[i] + beta * p_f[i];
                }
                __syncthreads();
                rr = nrr;
              }
              for (int i = tid; i < n; i += blockDim.x) {
                x[i] += r_scale * static_cast<double>(dx_f[i]);
              }
              __syncthreads();
            }
          }
        }
        if (use_fp64_fallback) {
          apply_admm_precond_block(J, nb, nc, n, cones, use_blocks, sigma_b,
                                   sigma_c, jw, diag_h, j_inv_blocks,
                                   c_inv_blocks, r_pcg, z_pcg);
          double local_rr = 0.;
          bool z_bad = false;
          for (int i = tid; i < n; i += blockDim.x) {
            p_pcg[i] = z_pcg[i];
            if (!finite(z_pcg[i])) {
              z_bad = true;
            }
            local_rr += r_pcg[i] * z_pcg[i];
          }
          const bool bad_z = __syncthreads_or(z_bad);
          double rr = c_block_sum(local_rr, warp_buf);
          if (!bad_z && finite(rr) && rr > 0.) {
            for (int k = 1; k <= inner_limit; ++k) {
              apply_coupled_W_block<RevoluteOnly, true>(
                  body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja,
                  j_jb, j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets,
                  c_endpoints, scale, sigma_b, sigma_c, p_pcg, q_pcg, dv_ang,
                  dv_lin);
              double local_gamma = 0.;
              for (int i = tid; i < n; i += blockDim.x) {
                local_gamma += p_pcg[i] * q_pcg[i];
              }
              const double gamma = c_block_sum(local_gamma, warp_buf);
              if (!finite(gamma) || gamma <= 0.) {
                break;
              }
              const double alpha = rr / gamma;
              double local_e = 0.;
              bool s_bad = !finite(alpha);
              for (int i = tid; i < n; i += blockDim.x) {
                const double xi = x[i] + alpha * p_pcg[i];
                const double ri = r_pcg[i] - alpha * q_pcg[i];
                x[i] = xi;
                r_pcg[i] = ri;
                if (!finite(xi) || !finite(ri)) {
                  s_bad = true;
                } else {
                  const double si = scale[i];
                  local_e =
                      fmax(local_e, fabs(ri) * fmax(1., si > 0. ? 1. / si : 1.));
                }
              }
              if (__syncthreads_or(s_bad)) {
                if (tid == 0) {
                  atomicExch(failure, 1);
                }
                return;
              }
              inner_err = c_block_max(local_e, warp_buf);
              ++total_inner_iters;
              if (inner_err <= inner_tol || k == inner_limit) {
                break;
              }
              apply_admm_precond_block(J, nb, nc, n, cones, use_blocks, sigma_b,
                                       sigma_c, jw, diag_h, j_inv_blocks,
                                       c_inv_blocks, r_pcg, z_pcg);
              double local_next_rr = 0.;
              for (int i = tid; i < n; i += blockDim.x) {
                local_next_rr += r_pcg[i] * z_pcg[i];
              }
              const double next_rr = c_block_sum(local_next_rr, warp_buf);
              if (!finite(next_rr) || next_rr <= 0.) {
                break;
              }
              const double beta = next_rr / rr;
              for (int i = tid; i < n; i += blockDim.x) {
                p_pcg[i] = z_pcg[i] + beta * p_pcg[i];
              }
              __syncthreads();
              rr = next_rr;
            }
          }
        }
      }
      last_inner_res = inner_err;
    }

    for (int i = tid; i < n; i += blockDim.x) {
      p_pcg[i] = z[i];
      z[i] = i < nb ? x[i] : (x[i] + dual[i]);
    }
    __syncthreads();
    for (int i = nb + tid; i < n; i += blockDim.x) {
      if (!cones) {
        z[i] = fmax(0., z[i]);
      } else if ((i - nb) % 3 == 0) {
        const double mu = c_mu[(i - nb) / 3];
        const Vector proj = mf_project_cone({z[i], z[i + 1], z[i + 2]}, mu);
        z[i] = proj.x;
        z[i + 1] = proj.y;
        z[i + 2] = proj.z;
      }
    }
    __syncthreads();

    double local_pe = 0., local_de = 0., local_rp = 0., local_rd = 0.;
    bool local_bad = false;
    bool local_ready = true;
    for (int i = tid; i < n; i += blockDim.x) {
      const double diff = i < nb ? 0. : (x[i] - z[i]);
      const double u_new = i < nb ? 0. : (dual[i] + diff);
      dual[i] = u_new;
      const double delta = (i < nb ? proximal : rho) * (z[i] - p_pcg[i]);
      const double s = scale[i];
      const double primal = fabs(s * diff);
      const double change = fabs(delta / s);
      if (!finite(u_new) || !finite(primal) || !finite(change)) {
        local_bad = true;
      } else {
        local_pe = fmax(local_pe, primal);
        local_de = fmax(local_de, change);
        if (i >= nb) {
          local_rp = fmax(local_rp, fabs(diff));
          local_rd = fmax(local_rd, fabs(delta));
        }
        if (primal > options.impulse_tolerance || change > options.tolerance) {
          local_ready = false;
        }
      }
    }
    const bool invalid = __syncthreads_or(local_bad);
    const bool ready = __syncthreads_and(local_ready) && !invalid;
    const double rp = c_block_max(local_rp, warp_buf);
    const double rd = c_block_max(local_rd, warp_buf);
    last_outer_scale = fmax(rp, rd);

    if (ready || iteration == options.max_iterations || invalid) {
      for (int i = tid; i < n; i += blockDim.x) {
        p_pcg[i] = scale[i] * z[i];
      }
      __syncthreads();
      apply_coupled_W_block<RevoluteOnly, false>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale, 0.,
          0., p_pcg, q_pcg, dv_ang, dv_lin);
      for (int i = tid; i < n; i += blockDim.x) {
        r_pcg[i] = q_pcg[i] - rhs_phys[i];
      }
      __syncthreads();

      double fe = 0., ce = 0., fre = 0.;
      bool err_bad = false;
      eval_physical_errors_block(nb, nc, n, cones, options.friction_model, c_mu,
                                 r_pcg, z, scale, warp_buf, fe, ce, fre,
                                 err_bad);
      const double pe = c_block_max(local_pe, warp_buf);
      const double de = c_block_max(local_de, warp_buf);
      if (tid == 0) {
        report.iterations = iteration;
        report.inner_iterations = total_inner_iters;
        report.inner_residual = last_inner_res;
        report.penalty = rho;
        report.primal_error = pe;
        report.dual_error = de;
        report.feasibility_error = fe;
        report.complementarity_error = ce;
        report.friction_error = fre;
      }
      if (invalid || err_bad || !finite(pe) || !finite(de) || !finite(fe) ||
          !finite(ce) || !finite(fre)) {
        if (tid == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      if (pe <= options.impulse_tolerance && de <= options.tolerance &&
          fe <= options.tolerance && ce <= options.tolerance &&
          fre <= options.tolerance) {
        for (int i = tid; i < n; i += blockDim.x) {
          const double imp = p_pcg[i];
          ws.impulses[base + i] = imp;
          if (i < max_contact_solver_rows) {
            report.impulses[i] = imp;
          }
        }
        if constexpr (SharedDV) {
          for (int b = tid; b < body_count; b += blockDim.x) {
            ws.dv_ang[body_base + b] = dv_ang[b];
            ws.dv_lin[body_base + b] = dv_lin[b];
          }
        }
        if (tid == 0) {
          report.status = 0;
        }
        return;
      }
      if (ready) {
        force_tight_inner = true;
        if constexpr (MixedInner) {
          if (!use_fp64_fallback) {
            use_fp64_fallback = true;
            if (tid == 0) {
              report.used_fallback = true;
            }
          }
        }
      }
    }

    const bool early = cones && (iteration == 4 || iteration == 8);
    if (nc > 0 && (early || iteration % 25 == 0)) {
      const double old = rho;
      if (rp > 10. * rd) {
        rho = fmin(2. * rho, 1e8);
      } else if (rd > 10. * rp) {
        rho = fmax(rho / (early ? 4. : 2.), 1e-8);
      }
      if (rho != old) {
        const double ratio = old / rho;
        for (int i = nb + tid; i < n; i += blockDim.x) {
          dual[i] *= ratio;
        }
        __syncthreads();
        need_c_precond = true;
      }
    }
  }
  if (tid == 0) {
    atomicExch(failure, 1);
  }
}

// Matrix-free Projected Twist Sweep (non-nested PGS directly on body twists).
template <bool RevoluteOnly, bool SharedDV>
__global__ void mf_solve_contacts_twist_sweep(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, ContactSolverOptions options, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure) {
  extern __shared__ double smem[];
  const std::size_t world = blockIdx.x;
  const int tid = threadIdx.x;
  auto &report = ws.reports[world];
  if (report.status != 0) {
    return;
  }

  const int n = report.rows;
  const int nc = report.contacts;
  const bool cones = report.cones;
  const int J = jw.joint_count;
  const std::size_t base = world * static_cast<std::size_t>(ws.stride);
  const std::size_t j_base = world * static_cast<std::size_t>(nb);
  const std::size_t cap = static_cast<std::size_t>(ws.capacity);
  const std::size_t c_base = world * cap;
  const std::size_t c_row_base = world * (3 * cap);
  const std::size_t body_base = world * static_cast<std::size_t>(body_count);

  double *warp_buf = smem;
  Vector *dv_ang = ws.dv_ang + body_base;
  Vector *dv_lin = ws.dv_lin + body_base;
  if constexpr (SharedDV) {
    dv_ang = reinterpret_cast<Vector *>(smem + contact_warp_buf_doubles);
    dv_lin = dv_ang + body_count;
  }

  if (n == 0) {
    for (int b = tid; b < body_count; b += blockDim.x) {
      ws.dv_ang[body_base + b] = {};
      ws.dv_lin[body_base + b] = {};
    }
    if (tid == 0) {
      report.status = 0;
      report.iterations = 1;
      report.penalty = 0.;
    }
    return;
  }

  const Vector *j_ja = nb ? jw.jac_ang_a + j_base : nullptr;
  const Vector *j_jb = nb ? jw.jac_ang_b + j_base : nullptr;
  const Vector *j_jl = (nb && !RevoluteOnly) ? jw.jac_lin_b + j_base : nullptr;
  const int *c_a = ws.c_a + c_base;
  const int *c_b = ws.c_b + c_base;
  const double *c_mu = ws.c_mu + c_base;
  const Vector *c_ja = ws.c_jac_ang_a + c_row_base;
  const Vector *c_jb = ws.c_jac_ang_b + c_row_base;
  const Vector *c_jl = ws.c_jac_lin_b + c_row_base;
  const int *c_offsets =
      ws.c_body_offsets + world * static_cast<std::size_t>(body_count + 1);
  const MatrixFreeEndpoint *c_endpoints =
      ws.c_body_endpoints + world * (2 * cap);
  const double *j_blocks =
      nb ? ws.j_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  double *j_inv_blocks =
      nb ? ws.j_inv_blocks + world * static_cast<std::size_t>(jw.block_entries)
         : nullptr;
  const double *c_blocks = ws.c_blocks + world * (9 * cap);
  const double *rhs_phys = ws.rhs_phys + base;
  double *p_phys = ws.x + base;
  double *z_unit = ws.z + base;
  double *wptr = ws.pcg_work + base * 4;
  double *res_buf = wptr;
  double *q_buf = wptr + ws.stride;
  double *unit_scale = wptr + 2 * ws.stride;

  for (int j = tid; j < J; j += blockDim.x) {
    const auto desc = jw.joints[j];
    invert_symmetric_block<6>(j_blocks + desc.block_offset,
                              j_inv_blocks + desc.block_offset, desc.row_count);
  }
  for (int i = tid; i < n; i += blockDim.x) {
    p_phys[i] = 0.;
    unit_scale[i] = 1.;
  }
  for (int b = tid; b < body_count; b += blockDim.x) {
    dv_ang[b] = {};
    dv_lin[b] = {};
  }
  __syncthreads();
  if (tid == 0) {
    report.status = 3;
  }

  for (int sweep = 1; sweep <= options.max_iterations; ++sweep) {
    if (nb > 0) {
      for (int c = 0; c < jw.color_count; ++c) {
        const int begin = jw.color_offsets[c];
        const int end = jw.color_offsets[c + 1];
        for (int idx = begin + tid; idx < end; idx += blockDim.x) {
          const auto desc = jw.joints[jw.color_joints[idx]];
          mf_ssor_update_joint<RevoluteOnly>(
              desc, bodies, j_ja, j_jb, j_jl, j_inv_blocks, rhs_phys, 1.0,
              p_phys, dv_ang, dv_lin);
        }
        __syncthreads();
      }
    }

    if (tid == 0) {
      for (int ci = 0; ci < nc; ++ci) {
        const int a = c_a[ci];
        const int b = c_b[ci];
        const auto &ba = bodies[a];
        const auto &bb = bodies[b];
        const double *wblk = c_blocks + 9 * ci;
        if (!cones) {
          const int r = nb + ci;
          const double w_nn = wblk[0];
          if (w_nn > 0.) {
            const double vn = dot(c_ja[ci], dv_ang[a]) +
                              dot(c_jb[ci], dv_ang[b]) +
                              dot(c_jl[ci], dv_lin[b] - dv_lin[a]) -
                              rhs_phys[r];
            const double p_old = p_phys[r];
            const double p_new = fmax(0., p_old - vn / w_nn);
            const double dp = p_new - p_old;
            if (dp != 0.) {
              p_phys[r] = p_new;
              if (ba.inverse_mass > 0.) {
                dv_ang[a] = dv_ang[a] + ba.inverse_inertia * (c_ja[ci] * dp);
                dv_lin[a] = dv_lin[a] - c_jl[ci] * (dp * ba.inverse_mass);
              }
              if (bb.inverse_mass > 0.) {
                dv_ang[b] = dv_ang[b] + bb.inverse_inertia * (c_jb[ci] * dp);
                dv_lin[b] = dv_lin[b] + c_jl[ci] * (dp * bb.inverse_mass);
              }
            }
          }
        } else {
          const int cr = 3 * ci;
          const int r0 = nb + cr;
          const double mu = c_mu[ci];
          const double w_nn = wblk[0];
          const double w_t = fmax(wblk[4], wblk[8]) + fabs(wblk[5]);
          const double v0 = dot(c_ja[cr], dv_ang[a]) +
                            dot(c_jb[cr], dv_ang[b]) +
                            dot(c_jl[cr], dv_lin[b] - dv_lin[a]) - rhs_phys[r0];
          const double v1_cur =
              dot(c_ja[cr + 1], dv_ang[a]) + dot(c_jb[cr + 1], dv_ang[b]) +
              dot(c_jl[cr + 1], dv_lin[b] - dv_lin[a]) - rhs_phys[r0 + 1];
          const double v2_cur =
              dot(c_ja[cr + 2], dv_ang[a]) + dot(c_jb[cr + 2], dv_ang[b]) +
              dot(c_jl[cr + 2], dv_lin[b] - dv_lin[a]) - rhs_phys[r0 + 2];
          if (options.friction_model == ContactFrictionModel::ConvexCone) {
            const double w_max = fmax(
                wblk[0] + fabs(wblk[1]) + fabs(wblk[2]),
                fmax(wblk[4] + fabs(wblk[1]) + fabs(wblk[5]),
                     wblk[8] + fabs(wblk[2]) + fabs(wblk[5])));
            if (w_max > 0.) {
              const Vector p_old{p_phys[r0], p_phys[r0 + 1], p_phys[r0 + 2]};
              const Vector cand{p_old.x - v0 / w_max, p_old.y - v1_cur / w_max,
                                p_old.z - v2_cur / w_max};
              const Vector p_new = mf_project_cone(cand, mu);
              const Vector dp = p_new - p_old;
              if (dp.squared_norm() > 0.) {
                p_phys[r0] = p_new.x;
                p_phys[r0 + 1] = p_new.y;
                p_phys[r0 + 2] = p_new.z;
                if (ba.inverse_mass > 0.) {
                  const Vector ang = c_ja[cr] * dp.x + c_ja[cr + 1] * dp.y +
                                     c_ja[cr + 2] * dp.z;
                  const Vector lin = c_jl[cr] * dp.x + c_jl[cr + 1] * dp.y +
                                     c_jl[cr + 2] * dp.z;
                  dv_ang[a] = dv_ang[a] + ba.inverse_inertia * ang;
                  dv_lin[a] = dv_lin[a] - lin * ba.inverse_mass;
                }
                if (bb.inverse_mass > 0.) {
                  const Vector ang = c_jb[cr] * dp.x + c_jb[cr + 1] * dp.y +
                                     c_jb[cr + 2] * dp.z;
                  const Vector lin = c_jl[cr] * dp.x + c_jl[cr + 1] * dp.y +
                                     c_jl[cr + 2] * dp.z;
                  dv_ang[b] = dv_ang[b] + bb.inverse_inertia * ang;
                  dv_lin[b] = dv_lin[b] + lin * bb.inverse_mass;
                }
              }
            }
            continue;
          }
          double pn_new = p_phys[r0];
          if (w_nn > 0.) {
            pn_new = fmax(0., p_phys[r0] - v0 / w_nn);
            const double dpn = pn_new - p_phys[r0];
            if (dpn != 0.) {
              p_phys[r0] = pn_new;
              if (ba.inverse_mass > 0.) {
                dv_ang[a] = dv_ang[a] + ba.inverse_inertia * (c_ja[cr] * dpn);
                dv_lin[a] = dv_lin[a] - c_jl[cr] * (dpn * ba.inverse_mass);
              }
              if (bb.inverse_mass > 0.) {
                dv_ang[b] = dv_ang[b] + bb.inverse_inertia * (c_jb[cr] * dpn);
                dv_lin[b] = dv_lin[b] + c_jl[cr] * (dpn * bb.inverse_mass);
              }
            }
          }
          if (w_t > 0.) {
            const double v1 =
                dot(c_ja[cr + 1], dv_ang[a]) + dot(c_jb[cr + 1], dv_ang[b]) +
                dot(c_jl[cr + 1], dv_lin[b] - dv_lin[a]) - rhs_phys[r0 + 1];
            const double v2 =
                dot(c_ja[cr + 2], dv_ang[a]) + dot(c_jb[cr + 2], dv_ang[b]) +
                dot(c_jl[cr + 2], dv_lin[b] - dv_lin[a]) - rhs_phys[r0 + 2];
            double pt1 = p_phys[r0 + 1] - v1 / w_t;
            double pt2 = p_phys[r0 + 2] - v2 / w_t;
            const double lim = mu * pn_new;
            const double mag = hypot(pt1, pt2);
            if (lim <= 0.) {
              pt1 = 0.;
              pt2 = 0.;
            } else if (mag > lim) {
              const double k = lim / mag;
              pt1 *= k;
              pt2 *= k;
            }
            const double dp1 = pt1 - p_phys[r0 + 1];
            const double dp2 = pt2 - p_phys[r0 + 2];
            if (dp1 != 0. || dp2 != 0.) {
              p_phys[r0 + 1] = pt1;
              p_phys[r0 + 2] = pt2;
              if (ba.inverse_mass > 0.) {
                const Vector ang = c_ja[cr + 1] * dp1 + c_ja[cr + 2] * dp2;
                const Vector lin = c_jl[cr + 1] * dp1 + c_jl[cr + 2] * dp2;
                dv_ang[a] = dv_ang[a] + ba.inverse_inertia * ang;
                dv_lin[a] = dv_lin[a] - lin * ba.inverse_mass;
              }
              if (bb.inverse_mass > 0.) {
                const Vector ang = c_jb[cr + 1] * dp1 + c_jb[cr + 2] * dp2;
                const Vector lin = c_jl[cr + 1] * dp1 + c_jl[cr + 2] * dp2;
                dv_ang[b] = dv_ang[b] + bb.inverse_inertia * ang;
                dv_lin[b] = dv_lin[b] + lin * bb.inverse_mass;
              }
            }
          }
        }
      }
    }
    __syncthreads();

    if (sweep % 8 == 0 || sweep == options.max_iterations || sweep <= 4) {
      apply_coupled_W_block<RevoluteOnly, false>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, unit_scale,
          0., 0., p_phys, q_buf, dv_ang, dv_lin);
      for (int i = tid; i < n; i += blockDim.x) {
        res_buf[i] = q_buf[i] - rhs_phys[i];
        z_unit[i] = p_phys[i];
      }
      __syncthreads();
      double fe = 0., ce = 0., fre = 0.;
      bool err_bad = false;
      eval_physical_errors_block(nb, nc, n, cones, options.friction_model, c_mu,
                                 res_buf, z_unit, unit_scale, warp_buf, fe, ce,
                                 fre, err_bad);
      if (tid == 0) {
        report.iterations = sweep;
        report.inner_iterations = 0;
        report.inner_residual = 0.;
        report.penalty = 0.;
        report.primal_error = 0.;
        report.dual_error = 0.;
        report.feasibility_error = fe;
        report.complementarity_error = ce;
        report.friction_error = fre;
      }
      if (err_bad || !finite(fe) || !finite(ce) || !finite(fre)) {
        if (tid == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      if (fe <= options.tolerance && ce <= options.tolerance &&
          fre <= options.tolerance) {
        for (int i = tid; i < n; i += blockDim.x) {
          const double imp = p_phys[i];
          ws.impulses[base + i] = imp;
          if (i < max_contact_solver_rows) {
            report.impulses[i] = imp;
          }
        }
        if constexpr (SharedDV) {
          for (int b = tid; b < body_count; b += blockDim.x) {
            ws.dv_ang[body_base + b] = dv_ang[b];
            ws.dv_lin[body_base + b] = dv_lin[b];
          }
        }
        if (tid == 0) {
          report.status = 0;
        }
        return;
      }
    }
  }
  if (tid == 0) {
    atomicExch(failure, 1);
  }
}

__global__ void mf_apply_contacts_kernel(
    const BodyProperties *bodies, int body_count, int nb, double *next,
    std::size_t worlds, double dt, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure) {
  if (*failure) {
    return;
  }
  const std::size_t count = worlds * static_cast<std::size_t>(body_count);
  const std::size_t stride = std::size_t(blockDim.x) * gridDim.x;
  for (std::size_t id = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       id < count; id += stride) {
    const std::size_t body = id / worlds;
    const std::size_t world = id % worlds;
    auto &report = ws.reports[world];
    auto result = load_state(next, count, id);
    if (bodies[body].inverse_mass > 0.) {
      const std::size_t bo =
          world * static_cast<std::size_t>(body_count) + body;
      result.omega = result.omega + ws.dv_ang[bo];
      result.velocity = result.velocity + ws.dv_lin[bo];
      result = retract(result, dt);
    }
    if (!finite(result)) {
      atomicExch(failure, 1);
      atomicExch(&report.status, 4);
    }
    store_state(next, count, id, result);
    if (body == 0 && nb > 0 && jw.reports) {
      JointSolveReport out{};
      out.rank = -1;
      out.iterations = report.iterations;
      out.used_fallback = report.used_fallback;
      out.stabilization_error = report.feasibility_error;
      const int copy_n = nb < max_joint_rows ? nb : max_joint_rows;
      for (int r = 0; r < copy_n; ++r) {
        out.impulses[r] = report.impulses[r];
      }
      jw.reports[world] = out;
      if (jw.impulses) {
        const std::size_t c_base = world * static_cast<std::size_t>(ws.stride);
        const std::size_t j_base = world * static_cast<std::size_t>(nb);
        for (int r = 0; r < nb; ++r) {
          jw.impulses[j_base + r] = ws.impulses[c_base + r];
        }
      }
    }
  }
}

unsigned c_grid_blocks(std::size_t work, unsigned threads = 256) {
  const std::size_t needed = (work + threads - 1) / threads;
  return static_cast<unsigned>(std::min<std::size_t>(needed, 65535));
}

template <bool RevoluteOnly>
void launch_solve_dispatch(const BodyProperties *bodies, int body_count,
                           const JointRow *joint_rows, int nb,
                           std::size_t worlds, ContactSolverOptions options,
                           MatrixFreeContactWorkspace ws,
                           MatrixFreeWorkspace jw, int *failure,
                           cudaStream_t stream) {
  if (options.matrix_free_method ==
      MatrixFreeContactMethod::ProjectedTwistSweep) {
    const int threads = ws.stride > 256 ? 256 : 128;
    const unsigned grid = static_cast<unsigned>(worlds);
    const std::size_t dv_bytes =
        contact_warp_buf_doubles * sizeof(double) +
        static_cast<std::size_t>(2) * body_count * sizeof(Vector);
    const bool shared_dv = dv_bytes <= contact_dv_shared_limit;
    const std::size_t smem =
        shared_dv ? dv_bytes : contact_warp_buf_doubles * sizeof(double);
    if (shared_dv) {
      mf_solve_contacts_twist_sweep<RevoluteOnly, true>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    } else {
      mf_solve_contacts_twist_sweep<RevoluteOnly, false>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    }
    return;
  }

  const bool mixed = options.matrix_free_mixed_precision;
  const bool ssor = options.matrix_free_block_ssor;
  // Warp-per-world fast path for B <= 32 and stride <= 160 (covers four_bar,
  // anymal_c, h1, and g1 feet with zero __syncthreads()!).
  if (body_count <= mf_contact_warp_max_bodies &&
      ws.stride <= mf_contact_warp_max_rows) {
    const std::size_t per_warp = mf_contact_warp_bytes_per_warp(
        body_count, nb, ws.capacity, ws.stride, jw.block_entries, RevoluteOnly,
        mixed);
    int wpb = 4;
    while (wpb > 1 &&
           static_cast<std::size_t>(wpb) * per_warp > contact_warp_smem_limit) {
      wpb /= 2;
    }
    if (static_cast<std::size_t>(wpb) * per_warp <= contact_warp_smem_limit) {
      const unsigned grid = static_cast<unsigned>((worlds + wpb - 1) / wpb);
      const std::size_t smem = static_cast<std::size_t>(wpb) * per_warp;
      if (mixed && ssor) {
        mf_solve_contacts_admm_warp<RevoluteOnly, true, true>
            <<<grid, 32 * wpb, smem, stream>>>(bodies, body_count, joint_rows,
                                               nb, worlds, options, ws, jw,
                                               failure, per_warp);
      } else if (mixed) {
        mf_solve_contacts_admm_warp<RevoluteOnly, true, false>
            <<<grid, 32 * wpb, smem, stream>>>(bodies, body_count, joint_rows,
                                               nb, worlds, options, ws, jw,
                                               failure, per_warp);
      } else {
        mf_solve_contacts_admm_warp<RevoluteOnly, false, false>
            <<<grid, 32 * wpb, smem, stream>>>(bodies, body_count, joint_rows,
                                               nb, worlds, options, ws, jw,
                                               failure, per_warp);
      }
      return;
    }
  }

  // Unbounded strided block-per-world ADMM (>160 rows, >224, >1024+ rows).
  const int threads = ws.stride > 256 ? 256 : 128;
  const unsigned grid = static_cast<unsigned>(worlds);
  const std::size_t dv_bytes =
      contact_warp_buf_doubles * sizeof(double) +
      static_cast<std::size_t>(2) * body_count * sizeof(Vector);
  const bool shared_dv = dv_bytes <= contact_dv_shared_limit;
  const std::size_t smem =
      shared_dv ? dv_bytes : contact_warp_buf_doubles * sizeof(double);
  if (mixed) {
    if (shared_dv) {
      mf_solve_contacts_admm<RevoluteOnly, true, true>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    } else {
      mf_solve_contacts_admm<RevoluteOnly, false, true>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    }
  } else {
    if (shared_dv) {
      mf_solve_contacts_admm<RevoluteOnly, true, false>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    } else {
      mf_solve_contacts_admm<RevoluteOnly, false, false>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    }
  }
}

} // namespace

cudaError_t launch_matrix_free_contact_step(
    const BodyProperties *bodies, int body_count, const JointRow *joint_rows,
    int nb, const double *state, const double *forces, double *next,
    std::size_t worlds, Vector gravity, double dt, DeviceContactBatch contacts,
    ContactSolverOptions options, MatrixFreeContactWorkspace ws,
    MatrixFreeWorkspace jw, int *failure, cudaStream_t stream,
    cudaEvent_t *events, int &event_count) {
  event_count = 0;
  const auto mark = [&]() {
    return events ? cudaEventRecord(events[event_count++], stream)
                  : cudaSuccess;
  };
  cudaError_t status;
  if ((status = mark()) != cudaSuccess) {
    return status;
  }

  const std::size_t count = worlds * static_cast<std::size_t>(body_count);
  mf_contact_predict<<<c_grid_blocks(count), 256, 0, stream>>>(
      bodies, state, forces, next, count, worlds, gravity, dt);

  const int asm_threads = ws.stride > 256 ? 256 : 128;
  const unsigned grid = static_cast<unsigned>(worlds);
  const bool rev = nb > 0 && jw.revolute_only;
  if (rev) {
    mf_assemble_contacts_kernel<true><<<grid, asm_threads, 0, stream>>>(
        bodies, body_count, joint_rows, nb, next, worlds, dt, contacts, options,
        ws, jw, failure);
  } else {
    mf_assemble_contacts_kernel<false><<<grid, asm_threads, 0, stream>>>(
        bodies, body_count, joint_rows, nb, next, worlds, dt, contacts, options,
        ws, jw, failure);
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }

  if (rev) {
    launch_solve_dispatch<true>(bodies, body_count, joint_rows, nb, worlds,
                                options, ws, jw, failure, stream);
  } else {
    launch_solve_dispatch<false>(bodies, body_count, joint_rows, nb, worlds,
                                 options, ws, jw, failure, stream);
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }

  mf_apply_contacts_kernel<<<c_grid_blocks(count), 256, 0, stream>>>(
      bodies, body_count, nb, next, worlds, dt, ws, jw, failure);
  return mark();
}

} // namespace rapide::gpu::detail
