#include "rapide/gpu/matrix_free_contact.hpp"
#include "rapide/gpu/warp_cg.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace rapide::gpu::detail {
namespace {

constexpr std::size_t contact_dv_shared_limit = 32 * 1024;

constexpr int contact_warp_buf_doubles = 36;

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

  // Validate active contacts and detect friction cones.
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
    // Store unscaled physical W_jj into ws.j_blocks.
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
      const std::size_t ci = c_row_base + static_cast<std::size_t>(k_rows) * i + k;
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

    // Compute unscaled local W_cc (1x1 or 3x3) and max diagonal for scaling.
    double *wblk = ws.c_blocks + world * (9 * cap) + 9 * i;
    double max_diag = 0.;
    for (int r = 0; r < k_rows; ++r) {
      const Vector ua = ba.inverse_inertia * ang_a[r];
      const Vector ub = bb.inverse_inertia * ang_b[r];
      for (int col = r; col < k_rows; ++col) {
        const double ldot = (r == col) ? 1. : 0.; // orthonormal frame!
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

// Coupled matrix-free operator:
// If Scaled: computes q = D * J * M^{-1} * J^T * (D * p) + sigma * p
// If !Scaled: computes q = J * M^{-1} * J^T * p (physical, unshifted)
// Also leaves dv_ang, dv_lin holding M^{-1} J^T (Scaled ? D*p : p).
template <bool RevoluteOnly, bool Scaled>
__device__ __forceinline__ void apply_coupled_W_block(
    int B, int nb, int nc, int n, bool cones, const BodyProperties *bodies,
    const JointRow *joint_rows, const MatrixFreeWorkspace &jw,
    const Vector *j_ja, const Vector *j_jb, const Vector *j_jl,
    const int *c_a, const int *c_b, const Vector *c_ja, const Vector *c_jb,
    const Vector *c_jl, const int *c_offsets,
    const MatrixFreeEndpoint *c_endpoints, const double *scale, double sigma,
    const double *p, double *q, Vector *dv_ang, Vector *dv_lin) {
  const int stride_c = cones ? 3 : 1;
  // Stage 1: Each dynamic body gathers incident joint + contact impulses.
  for (int b = threadIdx.x; b < B; b += blockDim.x) {
    const auto &body = bodies[b];
    if (body.inverse_mass == 0.) {
      dv_ang[b] = {};
      dv_lin[b] = {};
      continue;
    }
    Vector angular{}, linear{};
    // Bilateral joints (shared static incidence list)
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
    // Active contacts (per-world dynamic CSR incidence list)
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

  // Stage 2: Each active row projects both endpoint responses through J.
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
      q[r] = scale[r] * v + sigma * p[r];
    } else {
      q[r] = v;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void update_shifted_precond_block(
    int J, int nc, int nb, bool cones, bool use_blocks, double sigma,
    const MatrixFreeWorkspace &jw, const double *scale, const double *j_blocks,
    double *j_inv_blocks, const double *c_blocks, double *c_inv_blocks) {
  if (!use_blocks) {
    return;
  }
  // Invert shifted scaled joint diagonal blocks (H_jj + sigma I)^{-1}.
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
        shifted[a * k + b] = sa * sb * wblk[a * k + b] + (a == b ? sigma : 0.);
      }
    }
    invert_symmetric_block<6>(shifted, j_inv_blocks + desc.block_offset, k);
  }
  // Invert shifted scaled 3x3 (or 1x1) contact blocks (H_cc + sigma I)^{-1}.
  for (int i = threadIdx.x; i < nc; i += blockDim.x) {
    const double *wblk = c_blocks + 9 * i;
    double *inv = c_inv_blocks + 9 * i;
    if (!cones) {
      const double s = scale[nb + i];
      const double d = s * s * wblk[0] + sigma;
      inv[0] = (finite(d) && d > 0.) ? 1. / d : 0.;
    } else {
      const double s = scale[nb + 3 * i];
      const double s2 = s * s;
      // Exact closed-form symmetric 3x3 inverse for SPD shifted contact block.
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
  }
  __syncthreads();
}

__device__ __forceinline__ void apply_admm_precond_block(
    int J, int nb, int nc, int n, bool cones, bool use_blocks, double sigma,
    const MatrixFreeWorkspace &jw, const double *diag_h,
    const double *j_inv_blocks, const double *c_inv_blocks, const double *r,
    double *z) {
  if (!use_blocks) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const double d = diag_h[i] + sigma;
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

// Compute all 3 exact physical complementarity/feasibility/friction errors
// from unscaled physical residual res_phys = W (D z) - b_phys.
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

template <bool RevoluteOnly, bool SharedDV>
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
  const Vector *j_jl =
      (nb && !RevoluteOnly) ? jw.jac_lin_b + j_base : nullptr;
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
  double *c_inv_blocks = ws.c_inv_blocks + world * (9 * cap);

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

  const double proximal = cones ? 1e-6 : 0.;
  double rho = options.penalty;
  bool seeded = false;

  // Initialize x, z, dual (optional warm-start screen matching contact_kernels.cu)
  for (int i = tid; i < n; i += blockDim.x) {
    x[i] = 0.;
    z[i] = 0.;
    dual[i] = 0.;
  }
  __syncthreads();

  if (options.warm_start && ws.previous && ws.previous_impulses &&
      ws.previous[world].rows == n && ws.previous[world].cones == cones &&
      ws.previous[world].status == 0) {
    const auto &last = ws.previous[world];
    const double *prev_imp =
        ws.previous_impulses +
        world * static_cast<std::size_t>(ws.previous_stride);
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
      // Compute gradient g = H z - b_scaled (using unshifted physical W(Dz)).
      apply_coupled_W_block<RevoluteOnly, true>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale, 0.,
          z, q_pcg, dv_ang, dv_lin);
      for (int i = tid; i < n; i += blockDim.x) {
        r_pcg[i] = q_pcg[i] - rhs[i];
      }
      __syncthreads();
      double local_err = 0.;
      bool bad_cand = false;
      for (int i = tid; i < n; i += blockDim.x) {
        double grad = r_pcg[i];
        if (cones && i >= nb && (i - nb) % 3 == 0 &&
            options.friction_model == ContactFrictionModel::Coulomb) {
          const double mu = c_mu[(i - nb) / 3];
          grad += mu * hypot(r_pcg[i + 1], r_pcg[i + 2]);
        }
        p_pcg[i] = -grad / trial_rho; // candidate dual u
        q_pcg[i] = z[i] + p_pcg[i];   // candidate z - grad / rho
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
  }

  bool need_precond = true;
  bool force_tight_inner = false;
  double last_outer_scale = 1.;
  int total_inner_iters = 0;
  double last_inner_res = 0.;
  const bool use_blocks = options.matrix_free_contact_blocks;
  const int inner_limit = options.matrix_free_inner_max_iterations;
  const double base_inner_tol = options.matrix_free_inner_tolerance;

  for (int iteration = 1; iteration <= options.max_iterations; ++iteration) {
    const double sigma = rho + proximal;
    const bool reuse = seeded && iteration == 1;

    if (!reuse) {
      if (need_precond) {
        update_shifted_precond_block(J, nc, nb, cones, use_blocks, sigma, jw,
                                     scale, j_blocks, j_inv_blocks, c_blocks,
                                     c_inv_blocks);
        need_precond = false;
      }

      // Form shifted ADMM linear subproblem RHS into q_pcg temporarily,
      // wait: apply_coupled_W_block writes q_pcg! So store v_rhs in r_pcg,
      // compute H_shifted(x) into q_pcg, then r_pcg = v_rhs - q_pcg!
      for (int i = tid; i < n; i += blockDim.x) {
        double corr = 0.;
        if (cones && i >= nb && (i - nb) % 3 == 0 &&
            options.friction_model == ContactFrictionModel::Coulomb) {
          const double mu = c_mu[(i - nb) / 3];
          corr = mu * rho * hypot(dual[i + 1], dual[i + 2]);
        }
        r_pcg[i] = rhs[i] - corr + proximal * x[i] + rho * (z[i] - dual[i]);
      }
      __syncthreads();

      // Warm-started inner PCG for (H + sigma I) x = v_rhs.
      apply_coupled_W_block<RevoluteOnly, true>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale,
          sigma, x, q_pcg, dv_ang, dv_lin);

      double local_r_err = 0.;
      bool r_bad = false;
      for (int i = tid; i < n; i += blockDim.x) {
        const double ri = r_pcg[i] - q_pcg[i];
        r_pcg[i] = ri;
        if (!finite(ri)) {
          r_bad = true;
        } else {
          const double si = scale[i];
          const double metric = fabs(ri) * fmax(1., si > 0. ? 1. / si : 1.);
          local_r_err = fmax(local_r_err, metric);
        }
      }
      if (__syncthreads_or(r_bad)) {
        if (tid == 0) {
          atomicExch(failure, 1);
        }
        return;
      }
      double inner_err = c_block_max(local_r_err, warp_buf);
      const double tight_target =
          fmin(base_inner_tol,
               0.05 * fmin(options.tolerance, options.impulse_tolerance));
      const double inner_tol =
          force_tight_inner
              ? tight_target
              : fmin(1e-4, fmax(tight_target, 0.02 * last_outer_scale));

      if (inner_err > inner_tol) {
        apply_admm_precond_block(J, nb, nc, n, cones, use_blocks, sigma, jw,
                                 diag_h, j_inv_blocks, c_inv_blocks, r_pcg,
                                 z_pcg);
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
                j_jb, j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints,
                scale, sigma, p_pcg, q_pcg, dv_ang, dv_lin);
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
                const double metric =
                    fabs(ri) * fmax(1., si > 0. ? 1. / si : 1.);
                local_e = fmax(local_e, metric);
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
            apply_admm_precond_block(J, nb, nc, n, cones, use_blocks, sigma, jw,
                                     diag_h, j_inv_blocks, c_inv_blocks, r_pcg,
                                     z_pcg);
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
      last_inner_res = inner_err;
    }

    // Save previous z into p_pcg, compute z_cand = x + dual into z, then project.
    for (int i = tid; i < n; i += blockDim.x) {
      p_pcg[i] = z[i];
      z[i] = x[i] + dual[i];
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

    // Dual update + physical consensus / dual-change check.
    double local_pe = 0., local_de = 0., local_rp = 0., local_rd = 0.;
    bool local_bad = false;
    bool local_ready = true;
    for (int i = tid; i < n; i += blockDim.x) {
      const double diff = x[i] - z[i];
      const double u_new = dual[i] + diff;
      dual[i] = u_new;
      const double delta = rho * (z[i] - p_pcg[i]);
      const double s = scale[i];
      const double primal = fabs(s * diff);
      const double change = fabs(delta / s);
      if (!finite(u_new) || !finite(primal) || !finite(change)) {
        local_bad = true;
      } else {
        local_pe = fmax(local_pe, primal);
        local_de = fmax(local_de, change);
        local_rp = fmax(local_rp, fabs(diff));
        local_rd = fmax(local_rd, fabs(delta));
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
      // Exact unshifted FP64 physical residual check: r_phys = W (D z) - b_phys.
      // Store physical impulses D*z in q_pcg temporarily, wait: apply_coupled_W
      // writes q_pcg! Store physical impulses in p_pcg, then write W(p_pcg) to q_pcg!
      for (int i = tid; i < n; i += blockDim.x) {
        p_pcg[i] = scale[i] * z[i];
      }
      __syncthreads();
      apply_coupled_W_block<RevoluteOnly, false>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, scale, 0.,
          p_pcg, q_pcg, dv_ang, dv_lin);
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
        // Persist variable-length impulses, legacy prefix, and exact dv!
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
      // Consensus passed but exact physical checks did not -> tighten inner PCG!
      if (ready) {
        force_tight_inner = true;
      }
    }

    // Adaptive penalty balancing (matching rapide::maximal::solve_contact_admm).
    if (iteration % 25 == 0) {
      const double old = rho;
      if (rp > 10. * rd) {
        rho = fmin(2. * rho, 1e8);
      } else if (rd > 10. * rp) {
        rho = fmax(.5 * rho, 1e-8);
      }
      if (rho != old) {
        const double ratio = old / rho;
        for (int i = tid; i < n; i += blockDim.x) {
          dual[i] *= ratio;
        }
        __syncthreads();
        need_precond = true;
      }
    }
  }
  if (tid == 0) {
    atomicExch(failure, 1);
  }
}

// Matrix-free Projected Twist Sweep (non-nested PGS directly on body twists
// dv = M^{-1} J^T p) for direct head-to-head comparison against nested ADMM-PCG.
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
  const Vector *j_jl =
      (nb && !RevoluteOnly) ? jw.jac_lin_b + j_base : nullptr;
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
  double *p_phys = ws.x + base; // Physical impulses directly!
  double *z_unit = ws.z + base; // Unit-scale buffer for error helper
  double *wptr = ws.pcg_work + base * 4;
  double *res_buf = wptr;
  double *q_buf = wptr + ws.stride;
  double *unit_scale = wptr + 2 * ws.stride;

  // Invert unscaled physical joint blocks W_jj^{-1} once in parallel.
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
    // 1. Parallel colored block Gauss-Seidel over bilateral joints on twists.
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

    // 2. Projected Gauss-Seidel over contacts directly updating body twists.
    // Sequential within a world guarantees zero races on shared bodies (e.g.
    // multi-point foot patches) while thousands of worlds execute in parallel.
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
                              dot(c_jl[ci], dv_lin[b] - dv_lin[a]) - rhs_phys[r];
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
          // Evaluate current triplet velocity residual.
          const double v0 = dot(c_ja[cr], dv_ang[a]) + dot(c_jb[cr], dv_ang[b]) +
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
          // Coulomb normal PGS update (u_n >= 0, p_n >= 0, p_n * u_n = 0).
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
          // Tangent disk update using refreshed dv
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

    // Check exact physical residuals every 8 sweeps (and on the final sweep).
    if (sweep % 8 == 0 || sweep == options.max_iterations || sweep <= 4) {
      // Fresh FP64 physical W * p product (eliminates any accumulated twist drift).
      apply_coupled_W_block<RevoluteOnly, false>(
          body_count, nb, nc, n, cones, bodies, joint_rows, jw, j_ja, j_jb,
          j_jl, c_a, c_b, c_ja, c_jb, c_jl, c_offsets, c_endpoints, unit_scale,
          0., p_phys, q_buf, dv_ang, dv_lin);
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
      out.used_fallback = false;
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
  const int threads = ws.stride > 256 ? 256 : 128;
  const unsigned grid = static_cast<unsigned>(worlds);
  const std::size_t dv_bytes =
      contact_warp_buf_doubles * sizeof(double) +
      static_cast<std::size_t>(2) * body_count * sizeof(Vector);
  const bool shared_dv = dv_bytes <= contact_dv_shared_limit;
  const std::size_t smem =
      shared_dv ? dv_bytes : contact_warp_buf_doubles * sizeof(double);
  if (options.matrix_free_method ==
      MatrixFreeContactMethod::ProjectedTwistSweep) {
    if (shared_dv) {
      mf_solve_contacts_twist_sweep<RevoluteOnly, true>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    } else {
      mf_solve_contacts_twist_sweep<RevoluteOnly, false>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    }
  } else {
    if (shared_dv) {
      mf_solve_contacts_admm<RevoluteOnly, true>
          <<<grid, threads, smem, stream>>>(bodies, body_count, joint_rows, nb,
                                            options, ws, jw, failure);
    } else {
      mf_solve_contacts_admm<RevoluteOnly, false>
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
  // Event 1: end of assembly (rows_ms). Event 2: end of elimination (0).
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
  // Event 3: end of ADMM/solve (decomposition_ms). Event 4: end of recovery (0).
  if ((status = mark()) != cudaSuccess) {
    return status;
  }
  if ((status = mark()) != cudaSuccess) {
    return status;
  }

  mf_apply_contacts_kernel<<<c_grid_blocks(count), 256, 0, stream>>>(
      bodies, body_count, nb, next, worlds, dt, ws, jw, failure);
  // Event 5: end of integration (integration_ms).
  return mark();
}

} // namespace rapide::gpu::detail
