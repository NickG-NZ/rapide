#pragma once
#include "rapide/gpu/joints.hpp"
#include "rapide/gpu/math.hpp"
#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define RAPIDE_MF_HD __host__ __device__
#else
#define RAPIDE_MF_HD
#endif

namespace rapide::gpu::detail {

struct MatrixFreeJointDesc {
  int a = 0, b = 0;
  int first_row = 0;
  int row_count = 0;    // 3 (Ball), 5 (Revolute/Prismatic), 6 (Fixed)
  int block_offset = 0; // Offset into flat per-world inverse block buffer
  int color = 0;
  bool angular = false;
};

struct MatrixFreeEndpoint {
  int index = 0; // Joint index for bilateral list, or contact index for contacts
  int side = 0;  // 0 = endpoint a, 1 = endpoint b
};

// Compute a safe symmetric generalized inverse of a small symmetric PSD
// n x n block (n <= 6) using diagonal-scaled complete-pivoting LDLT.
// Singular or rank-deficient blocks drop zero/tiny pivots cleanly without NaN.
template <int MaxN = 6>
RAPIDE_MF_HD inline void invert_symmetric_block(const double *a, double *inv,
                                                int n, double tol = 1e-12) {
  double s[MaxN];
  double m[MaxN * MaxN];
  int perm[MaxN];
  for (int i = 0; i < n; ++i) {
    const double d = a[i * n + i];
    s[i] = (finite(d) && d > 0.) ? 1. / ::sqrt(d) : 0.;
    perm[i] = i;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double v = .5 * (a[i * n + j] + a[j * n + i]);
      m[i * n + j] = (finite(v) ? v : 0.) * s[i] * s[j];
    }
  }
  double l[MaxN * MaxN];
  double d_inv[MaxN];
  for (int i = 0; i < n * n; ++i) {
    l[i] = 0.;
  }
  for (int i = 0; i < n; ++i) {
    l[i * n + i] = 1.;
    d_inv[i] = 0.;
  }
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    double best = m[k * n + k];
    for (int i = k + 1; i < n; ++i) {
      if (m[i * n + i] > best) {
        best = m[i * n + i];
        pivot = i;
      }
    }
    if (pivot != k) {
      const int tmp_p = perm[k];
      perm[k] = perm[pivot];
      perm[pivot] = tmp_p;
      for (int j = 0; j < n; ++j) {
        const double tmp = m[k * n + j];
        m[k * n + j] = m[pivot * n + j];
        m[pivot * n + j] = tmp;
      }
      for (int i = 0; i < n; ++i) {
        const double tmp = m[i * n + k];
        m[i * n + k] = m[i * n + pivot];
        m[i * n + pivot] = tmp;
      }
      for (int j = 0; j < k; ++j) {
        const double tmp = l[k * n + j];
        l[k * n + j] = l[pivot * n + j];
        l[pivot * n + j] = tmp;
      }
    }
    const double diag = m[k * n + k];
    if (!finite(diag) || diag <= tol) {
      break;
    }
    const double rec = 1. / diag;
    d_inv[k] = rec;
    for (int i = k + 1; i < n; ++i) {
      l[i * n + k] = m[i * n + k] * rec;
    }
    for (int i = k + 1; i < n; ++i) {
      const double lik = l[i * n + k];
      for (int j = i; j < n; ++j) {
        const double val = m[i * n + j] - lik * m[j * n + k];
        m[i * n + j] = val;
        m[j * n + i] = val;
      }
    }
  }
  double perm_inv[MaxN * MaxN];
  for (int col = 0; col < n; ++col) {
    double y[MaxN];
    for (int i = 0; i < n; ++i) {
      double sum = (i == col) ? 1. : 0.;
      for (int j = 0; j < i; ++j) {
        sum -= l[i * n + j] * y[j];
      }
      y[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
      double sum = y[i] * d_inv[i];
      for (int j = i + 1; j < n; ++j) {
        sum -= l[j * n + i] * y[j];
      }
      y[i] = sum;
    }
    for (int i = 0; i < n; ++i) {
      perm_inv[i * n + col] = finite(y[i]) ? y[i] : 0.;
    }
  }
  for (int i = 0; i < n * n; ++i) {
    inv[i] = 0.;
  }
  for (int i = 0; i < n; ++i) {
    const int pi = perm[i];
    for (int j = 0; j < n; ++j) {
      const int pj = perm[j];
      inv[pi * n + pj] = perm_inv[i * n + j] * s[pi] * s[pj];
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double sym = .5 * (inv[i * n + j] + inv[j * n + i]);
      inv[i * n + j] = sym;
      inv[j * n + i] = sym;
    }
  }
}

// Compute the k x k local Delassus diagonal block W_{jj} = J_j M^{-1} J_j^T
// for one physical joint, then invert it into inv_out[0 .. k*k - 1].
template <bool RevoluteOnly>
RAPIDE_MF_HD inline void compute_joint_inv_block(
    const MatrixFreeJointDesc &desc, const BodyProperties *bodies,
    const Vector *jac_ang_a, const Vector *jac_ang_b, const Vector *jac_lin_b,
    double *inv_out, double shift = 0., const double *scale = nullptr) {
  const int n = desc.row_count;
  const int first = desc.first_row;
  const auto &ba = bodies[desc.a];
  const auto &bb = bodies[desc.b];
  double block[36];
  for (int i = 0; i < n; ++i) {
    const int ri = first + i;
    const Vector wa_i = jac_ang_a[ri];
    const Vector wb_i = jac_ang_b[ri];
    const Vector ua_i = ba.inverse_inertia * wa_i;
    const Vector ub_i = bb.inverse_inertia * wb_i;
    const Vector lb_i =
        RevoluteOnly ? (i < 3 ? basis(i) : Vector{}) : jac_lin_b[ri];
    const double si = scale ? scale[ri] : 1.;
    for (int j = i; j < n; ++j) {
      const int rj = first + j;
      const Vector wa_j = jac_ang_a[rj];
      const Vector wb_j = jac_ang_b[rj];
      const Vector lb_j =
          RevoluteOnly ? (j < 3 ? basis(j) : Vector{}) : jac_lin_b[rj];
      const double lin_dot =
          RevoluteOnly ? ((i < 3 && i == j) ? 1. : 0.) : dot(lb_i, lb_j);
      double w = 0.;
      if (ba.inverse_mass > 0.) {
        w += dot(wa_j, ua_i) + ba.inverse_mass * lin_dot;
      }
      if (bb.inverse_mass > 0.) {
        w += dot(wb_j, ub_i) + bb.inverse_mass * lin_dot;
      }
      const double sj = scale ? scale[rj] : 1.;
      w = si * sj * w + (i == j ? shift : 0.);
      block[i * n + j] = w;
      block[j * n + i] = w;
    }
  }
  invert_symmetric_block<6>(block, inv_out, n);
}

// Compute body velocity response dv = M^{-1} J^T p for a single body b.
template <bool RevoluteOnly>
RAPIDE_MF_HD inline void mf_body_gather(
    int body_id, const BodyProperties &body, const MatrixFreeJointDesc *joints,
    const int *body_offsets, const MatrixFreeEndpoint *body_endpoints,
    const Vector *jac_ang_a, const Vector *jac_ang_b, const Vector *jac_lin_b,
    const double *p, Vector &dv_ang, Vector &dv_lin) {
  if (body.inverse_mass == 0.) {
    dv_ang = {};
    dv_lin = {};
    return;
  }
  Vector angular{}, linear{};
  const int begin = body_offsets[body_id];
  const int end = body_offsets[body_id + 1];
  for (int k = begin; k < end; ++k) {
    const auto ep = body_endpoints[k];
    const auto &desc = joints[ep.index];
    const int first = desc.first_row;
    const bool left = (ep.side == 0);
    if constexpr (RevoluteOnly) {
      const Vector f{p[first], p[first + 1], p[first + 2]};
      linear = left ? (linear - f) : (linear + f);
      const Vector *jac_ang = left ? jac_ang_a : jac_ang_b;
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int t = 0; t < 5; ++t) {
        angular = angular + jac_ang[first + t] * p[first + t];
      }
    } else {
      const Vector *jac_ang = left ? jac_ang_a : jac_ang_b;
      for (int t = 0; t < desc.row_count; ++t) {
        const int r = first + t;
        const double pr = p[r];
        angular = angular + jac_ang[r] * pr;
        const Vector f = jac_lin_b[r] * pr;
        linear = left ? (linear - f) : (linear + f);
      }
    }
  }
  dv_ang = body.inverse_inertia * angular;
  dv_lin = linear * body.inverse_mass;
}

// Project body velocity responses onto a single joint row r: q[r] = (J dv)[r].
template <bool RevoluteOnly>
RAPIDE_MF_HD inline double mf_row_project(
    int r, const JointRow &row_desc, const Vector *jac_ang_a,
    const Vector *jac_ang_b, const Vector *jac_lin_b, const Vector *dv_ang,
    const Vector *dv_lin) {
  const int a = row_desc.a;
  const int b = row_desc.b;
  double v = dot(jac_ang_a[r], dv_ang[a]) + dot(jac_ang_b[r], dv_ang[b]);
  if constexpr (RevoluteOnly) {
    const int axis = r % 5;
    if (axis < 3) {
      v += component(dv_lin[b] - dv_lin[a], axis);
    }
  } else {
    v += dot(jac_lin_b[r], dv_lin[b] - dv_lin[a]);
  }
  return v;
}

// Apply one joint's local Block-SSOR update in-place to z and body responses v.
// All joints of the same color touch disjoint dynamic bodies, so this is
// race-free across all joints within a color pass.
template <bool RevoluteOnly>
RAPIDE_MF_HD inline void mf_ssor_update_joint(
    const MatrixFreeJointDesc &desc, const BodyProperties *bodies,
    const Vector *jac_ang_a, const Vector *jac_ang_b, const Vector *jac_lin_b,
    const double *inv_blocks, const double *rhs, double omega, double *z,
    Vector *dv_ang, Vector *dv_lin) {
  const int n = desc.row_count;
  const int first = desc.first_row;
  const int a = desc.a;
  const int b = desc.b;
  const Vector va_ang = dv_ang[a], va_lin = dv_lin[a];
  const Vector vb_ang = dv_ang[b], vb_lin = dv_lin[b];
  const Vector dlin = vb_lin - va_lin;
  double res[6];
  for (int i = 0; i < n; ++i) {
    const int r = first + i;
    double jv = dot(jac_ang_a[r], va_ang) + dot(jac_ang_b[r], vb_ang);
    if constexpr (RevoluteOnly) {
      if (i < 3) {
        jv += component(dlin, i);
      }
    } else {
      jv += dot(jac_lin_b[r], dlin);
    }
    res[i] = rhs[r] - jv;
  }
  const double *inv = inv_blocks + desc.block_offset;
  double delta[6];
  for (int i = 0; i < n; ++i) {
    double sum = 0.;
    for (int j = 0; j < n; ++j) {
      sum += inv[i * n + j] * res[j];
    }
    delta[i] = omega * sum;
    z[first + i] += delta[i];
  }
  const auto &ba = bodies[a];
  const auto &bb = bodies[b];
  if (ba.inverse_mass > 0.) {
    Vector ang{}, lin{};
    if constexpr (RevoluteOnly) {
      lin = {-delta[0], -delta[1], -delta[2]};
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int i = 0; i < 5; ++i) {
        ang = ang + jac_ang_a[first + i] * delta[i];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        ang = ang + jac_ang_a[first + i] * delta[i];
        lin = lin - jac_lin_b[first + i] * delta[i];
      }
    }
    dv_ang[a] = va_ang + ba.inverse_inertia * ang;
    dv_lin[a] = va_lin + lin * ba.inverse_mass;
  }
  if (bb.inverse_mass > 0.) {
    Vector ang{}, lin{};
    if constexpr (RevoluteOnly) {
      lin = {delta[0], delta[1], delta[2]};
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int i = 0; i < 5; ++i) {
        ang = ang + jac_ang_b[first + i] * delta[i];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        ang = ang + jac_ang_b[first + i] * delta[i];
        lin = lin + jac_lin_b[first + i] * delta[i];
      }
    }
    dv_ang[b] = vb_ang + bb.inverse_inertia * ang;
    dv_lin[b] = vb_lin + lin * bb.inverse_mass;
  }
}

// ============================================================================
// FP32 primitives for mixed-precision iterative refinement (exact FP64 outer
// residual certification and integration are always preserved).
// ============================================================================

struct VectorF {
  float x = 0.f, y = 0.f, z = 0.f;

  RAPIDE_MF_HD VectorF operator+(VectorF b) const {
    return {x + b.x, y + b.y, z + b.z};
  }
  RAPIDE_MF_HD VectorF operator-(VectorF b) const {
    return {x - b.x, y - b.y, z - b.z};
  }
  RAPIDE_MF_HD VectorF operator*(float s) const {
    return {x * s, y * s, z * s};
  }
};

RAPIDE_MF_HD inline VectorF to_float(Vector v) {
  return {static_cast<float>(v.x), static_cast<float>(v.y),
          static_cast<float>(v.z)};
}

RAPIDE_MF_HD inline float dotf(VectorF a, VectorF b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

RAPIDE_MF_HD inline float componentf(VectorF v, int axis) {
  return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

RAPIDE_MF_HD inline VectorF mat3f_mul(const Matrix &m, VectorF v) {
  const double *a = m.values;
  return {static_cast<float>(a[0]) * v.x + static_cast<float>(a[1]) * v.y +
              static_cast<float>(a[2]) * v.z,
          static_cast<float>(a[3]) * v.x + static_cast<float>(a[4]) * v.y +
              static_cast<float>(a[5]) * v.z,
          static_cast<float>(a[6]) * v.x + static_cast<float>(a[7]) * v.y +
              static_cast<float>(a[8]) * v.z};
}

RAPIDE_MF_HD inline bool finitef(float x) {
#ifdef __CUDA_ARCH__
  return ::isfinite(x);
#else
  return std::isfinite(x);
#endif
}

template <int MaxN = 6>
RAPIDE_MF_HD inline void invert_symmetric_block_f(const float *a, float *inv,
                                                  int n, float tol = 1e-6f) {
  float s[MaxN];
  float m[MaxN * MaxN];
  int perm[MaxN];
  for (int i = 0; i < n; ++i) {
    const float d = a[i * n + i];
    s[i] = (finitef(d) && d > 0.f) ? 1.f / ::sqrtf(d) : 0.f;
    perm[i] = i;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const float v = .5f * (a[i * n + j] + a[j * n + i]);
      m[i * n + j] = (finitef(v) ? v : 0.f) * s[i] * s[j];
    }
  }
  float l[MaxN * MaxN];
  float d_inv[MaxN];
  for (int i = 0; i < n * n; ++i) {
    l[i] = 0.f;
  }
  for (int i = 0; i < n; ++i) {
    l[i * n + i] = 1.f;
    d_inv[i] = 0.f;
  }
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    float best = m[k * n + k];
    for (int i = k + 1; i < n; ++i) {
      if (m[i * n + i] > best) {
        best = m[i * n + i];
        pivot = i;
      }
    }
    if (pivot != k) {
      const int tmp_p = perm[k];
      perm[k] = perm[pivot];
      perm[pivot] = tmp_p;
      for (int j = 0; j < n; ++j) {
        const float tmp = m[k * n + j];
        m[k * n + j] = m[pivot * n + j];
        m[pivot * n + j] = tmp;
      }
      for (int i = 0; i < n; ++i) {
        const float tmp = m[i * n + k];
        m[i * n + k] = m[i * n + pivot];
        m[i * n + pivot] = tmp;
      }
      for (int j = 0; j < k; ++j) {
        const float tmp = l[k * n + j];
        l[k * n + j] = l[pivot * n + j];
        l[pivot * n + j] = tmp;
      }
    }
    const float diag = m[k * n + k];
    if (!finitef(diag) || diag <= tol) {
      break;
    }
    const float rec = 1.f / diag;
    d_inv[k] = rec;
    for (int i = k + 1; i < n; ++i) {
      l[i * n + k] = m[i * n + k] * rec;
    }
    for (int i = k + 1; i < n; ++i) {
      const float lik = l[i * n + k];
      for (int j = i; j < n; ++j) {
        const float val = m[i * n + j] - lik * m[j * n + k];
        m[i * n + j] = val;
        m[j * n + i] = val;
      }
    }
  }
  float perm_inv[MaxN * MaxN];
  for (int col = 0; col < n; ++col) {
    float y[MaxN];
    for (int i = 0; i < n; ++i) {
      float sum = (i == col) ? 1.f : 0.f;
      for (int j = 0; j < i; ++j) {
        sum -= l[i * n + j] * y[j];
      }
      y[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
      float sum = y[i] * d_inv[i];
      for (int j = i + 1; j < n; ++j) {
        sum -= l[j * n + i] * y[j];
      }
      y[i] = sum;
    }
    for (int i = 0; i < n; ++i) {
      perm_inv[i * n + col] = finitef(y[i]) ? y[i] : 0.f;
    }
  }
  for (int i = 0; i < n * n; ++i) {
    inv[i] = 0.f;
  }
  for (int i = 0; i < n; ++i) {
    const int pi = perm[i];
    for (int j = 0; j < n; ++j) {
      const int pj = perm[j];
      inv[pi * n + pj] = perm_inv[i * n + j] * s[pi] * s[pj];
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const float sym = .5f * (inv[i * n + j] + inv[j * n + i]);
      inv[i * n + j] = sym;
      inv[j * n + i] = sym;
    }
  }
}

// Fast register-resident 5x5 SPD inverse for RevoluteOnly joints (falls back
// to complete-pivoting LDLT if any scaled Cholesky pivot is <= 1e-5f).
RAPIDE_MF_HD inline bool try_invert_spd_5x5_f(const float *a, float *inv) {
  float s[5];
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int i = 0; i < 5; ++i) {
    const float d = a[i * 5 + i];
    if (!finitef(d) || d <= 0.f) {
      return false;
    }
    s[i] = 1.f / ::sqrtf(d);
  }
  float L[5][5];
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int i = 0; i < 5; ++i) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = 0; j < 5; ++j) {
      L[i][j] = 0.f;
    }
  }
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int i = 0; i < 5; ++i) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = 0; j <= i; ++j) {
      float sum = a[i * 5 + j] * s[i] * s[j];
      for (int k = 0; k < j; ++k) {
        sum -= L[i][k] * L[j][k];
      }
      if (i == j) {
        if (!finitef(sum) || sum <= 1e-5f) {
          return false;
        }
        L[i][i] = ::sqrtf(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  // Invert lower triangular L into U (lower triangular, U * L = I).
  float U[5][5];
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int i = 0; i < 5; ++i) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = 0; j < 5; ++j) {
      U[i][j] = 0.f;
    }
    U[i][i] = 1.f / L[i][i];
    for (int j = 0; j < i; ++j) {
      float sum = 0.f;
      for (int k = j; k < i; ++k) {
        sum -= L[i][k] * U[k][j];
      }
      U[i][j] = sum * U[i][i];
    }
  }
  // inv = S * (U^T * U) * S.
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int i = 0; i < 5; ++i) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int j = i; j < 5; ++j) {
      float sum = 0.f;
      for (int k = j; k < 5; ++k) {
        sum += U[k][i] * U[k][j];
      }
      const float val = sum * s[i] * s[j];
      inv[i * 5 + j] = val;
      inv[j * 5 + i] = val;
    }
  }
  return true;
}

template <bool RevoluteOnly>
RAPIDE_MF_HD inline void compute_joint_inv_block_f(
    const MatrixFreeJointDesc &desc, const BodyProperties *bodies,
    const Vector *jac_ang_a, const Vector *jac_ang_b, const Vector *jac_lin_b,
    float *inv_out) {
  const int n = RevoluteOnly ? 5 : desc.row_count;
  const int first = desc.first_row;
  const auto &ba = bodies[desc.a];
  const auto &bb = bodies[desc.b];
  const float ima = static_cast<float>(ba.inverse_mass);
  const float imb = static_cast<float>(bb.inverse_mass);
  VectorF wa[6], wb[6], lb[6];
  for (int i = 0; i < n; ++i) {
    const int ri = first + i;
    wa[i] = to_float(jac_ang_a[ri]);
    wb[i] = to_float(jac_ang_b[ri]);
    if constexpr (!RevoluteOnly) {
      lb[i] = to_float(jac_lin_b[ri]);
    }
  }
  float block[36];
  for (int i = 0; i < n; ++i) {
    const VectorF ua = mat3f_mul(ba.inverse_inertia, wa[i]);
    const VectorF ub = mat3f_mul(bb.inverse_inertia, wb[i]);
    for (int j = i; j < n; ++j) {
      const float lin_dot =
          RevoluteOnly ? ((i < 3 && i == j) ? 1.f : 0.f) : dotf(lb[i], lb[j]);
      float w = 0.f;
      if (ima > 0.f) {
        w += dotf(wa[j], ua) + ima * lin_dot;
      }
      if (imb > 0.f) {
        w += dotf(wb[j], ub) + imb * lin_dot;
      }
      block[i * n + j] = w;
      block[j * n + i] = w;
    }
  }
  if constexpr (RevoluteOnly) {
    if (try_invert_spd_5x5_f(block, inv_out)) {
      return;
    }
  }
  invert_symmetric_block_f<6>(block, inv_out, n);
}

template <bool RevoluteOnly>
RAPIDE_MF_HD inline void mf_body_gather_f(
    int body_id, const BodyProperties &body, const MatrixFreeJointDesc *joints,
    const int *body_offsets, const MatrixFreeEndpoint *body_endpoints,
    const VectorF *jac_ang_a, const VectorF *jac_ang_b,
    const VectorF *jac_lin_b, const float *p, VectorF &dv_ang,
    VectorF &dv_lin) {
  const float inv_m = static_cast<float>(body.inverse_mass);
  if (inv_m == 0.f) {
    dv_ang = {};
    dv_lin = {};
    return;
  }
  VectorF angular{}, linear{};
  const int begin = body_offsets[body_id];
  const int end = body_offsets[body_id + 1];
  for (int k = begin; k < end; ++k) {
    const auto ep = body_endpoints[k];
    const auto &desc = joints[ep.index];
    const int first = desc.first_row;
    const bool left = (ep.side == 0);
    const VectorF *jac_ang = left ? jac_ang_a : jac_ang_b;
    if constexpr (RevoluteOnly) {
      const VectorF f{p[first], p[first + 1], p[first + 2]};
      linear = left ? (linear - f) : (linear + f);
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int t = 0; t < 5; ++t) {
        angular = angular + jac_ang[first + t] * p[first + t];
      }
    } else {
      for (int t = 0; t < desc.row_count; ++t) {
        const int r = first + t;
        const float pr = p[r];
        angular = angular + jac_ang[r] * pr;
        const VectorF f = jac_lin_b[r] * pr;
        linear = left ? (linear - f) : (linear + f);
      }
    }
  }
  dv_ang = mat3f_mul(body.inverse_inertia, angular);
  dv_lin = linear * inv_m;
}

template <bool RevoluteOnly>
RAPIDE_MF_HD inline void mf_ssor_update_joint_f(
    const MatrixFreeJointDesc &desc, const BodyProperties *bodies,
    const VectorF *jac_ang_a, const VectorF *jac_ang_b,
    const VectorF *jac_lin_b, const float *inv_blocks, const float *rhs,
    float omega, float *z, VectorF *dv_ang, VectorF *dv_lin) {
  const int n = desc.row_count;
  const int first = desc.first_row;
  const int a = desc.a;
  const int b = desc.b;
  const VectorF va_ang = dv_ang[a], va_lin = dv_lin[a];
  const VectorF vb_ang = dv_ang[b], vb_lin = dv_lin[b];
  const VectorF dlin = vb_lin - va_lin;
  float res[6];
  for (int i = 0; i < n; ++i) {
    const int r = first + i;
    float jv = dotf(jac_ang_a[r], va_ang) + dotf(jac_ang_b[r], vb_ang);
    if constexpr (RevoluteOnly) {
      if (i < 3) {
        jv += componentf(dlin, i);
      }
    } else {
      jv += dotf(jac_lin_b[r], dlin);
    }
    res[i] = rhs[r] - jv;
  }
  const float *inv = inv_blocks + desc.block_offset;
  float delta[6];
  for (int i = 0; i < n; ++i) {
    float sum = 0.f;
    for (int j = 0; j < n; ++j) {
      sum += inv[i * n + j] * res[j];
    }
    delta[i] = omega * sum;
    z[first + i] += delta[i];
  }
  const auto &ba = bodies[a];
  const auto &bb = bodies[b];
  const float ima = static_cast<float>(ba.inverse_mass);
  const float imb = static_cast<float>(bb.inverse_mass);
  if (ima > 0.f) {
    VectorF ang{}, lin{};
    if constexpr (RevoluteOnly) {
      lin = {-delta[0], -delta[1], -delta[2]};
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int i = 0; i < 5; ++i) {
        ang = ang + jac_ang_a[first + i] * delta[i];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        ang = ang + jac_ang_a[first + i] * delta[i];
        lin = lin - jac_lin_b[first + i] * delta[i];
      }
    }
    dv_ang[a] = va_ang + mat3f_mul(ba.inverse_inertia, ang);
    dv_lin[a] = va_lin + lin * ima;
  }
  if (imb > 0.f) {
    VectorF ang{}, lin{};
    if constexpr (RevoluteOnly) {
      lin = {delta[0], delta[1], delta[2]};
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int i = 0; i < 5; ++i) {
        ang = ang + jac_ang_b[first + i] * delta[i];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        ang = ang + jac_ang_b[first + i] * delta[i];
        lin = lin + jac_lin_b[first + i] * delta[i];
      }
    }
    dv_ang[b] = vb_ang + mat3f_mul(bb.inverse_inertia, ang);
    dv_lin[b] = vb_lin + lin * imb;
  }
}

} // namespace rapide::gpu::detail

#undef RAPIDE_MF_HD
