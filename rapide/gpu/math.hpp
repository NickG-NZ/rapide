#pragma once
#include <cmath>
#include <cstddef>

#ifdef __CUDACC__
#define RAPIDE_GPU_HD __host__ __device__
#else
#define RAPIDE_GPU_HD
#endif

namespace rapide::gpu::detail {

// Plain device-compatible values; no Eigen objects or host allocations in
// kernels.
template <class Real> struct BasicVector {
  Real x = 0, y = 0, z = 0;

  template <class U> RAPIDE_GPU_HD BasicVector<U> cast() const {
    return {U(x), U(y), U(z)};
  }

  RAPIDE_GPU_HD BasicVector operator+(BasicVector b) const {
    return {x + b.x, y + b.y, z + b.z};
  }

  RAPIDE_GPU_HD BasicVector operator-(BasicVector b) const {
    return {x - b.x, y - b.y, z - b.z};
  }

  RAPIDE_GPU_HD BasicVector operator*(Real s) const {
    return {x * s, y * s, z * s};
  }

  RAPIDE_GPU_HD BasicVector cross(BasicVector b) const {
    return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
  }

  RAPIDE_GPU_HD Real squared_norm() const { return x * x + y * y + z * z; }
};

using Vector = BasicVector<double>;

template <class Real>
RAPIDE_GPU_HD inline BasicVector<Real> cone(BasicVector<Real> value, Real mu) {
  const Real tangent = ::hypot(value.y, value.z);
  if (mu == 0) {
    return {::fmax(Real(0), value.x), 0, 0};
  }
  if (value.x >= 0 && tangent <= mu * value.x) {
    return value;
  }
  const Real normal = (value.x + mu * tangent) / (1 + mu * mu);
  if (normal <= 0) {
    return {};
  }
  const Real k = mu * normal / tangent;
  return {normal, k * value.y, k * value.z};
}

struct Quaternion {
  double w = 1, x = 0, y = 0, z = 0;

  RAPIDE_GPU_HD Quaternion conjugate() const { return {w, -x, -y, -z}; }

  RAPIDE_GPU_HD Quaternion operator*(Quaternion b) const {
    return {w * b.w - x * b.x - y * b.y - z * b.z,
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w};
  }

  RAPIDE_GPU_HD Quaternion normalized() const {
    const double n = ::sqrt(w * w + x * x + y * y + z * z);
    return {w / n, x / n, y / n, z / n};
  }

  RAPIDE_GPU_HD Vector rotate(Vector v) const {
    const Vector q{x, y, z};
    const Vector t = q.cross(v) * 2;
    return v + t * w + q.cross(t);
  }
};

struct Matrix {
  double values[9] = {}; // row-major, body-frame COM inertia

  RAPIDE_GPU_HD Vector operator*(Vector v) const {
    return {values[0] * v.x + values[1] * v.y + values[2] * v.z,
            values[3] * v.x + values[4] * v.y + values[5] * v.z,
            values[6] * v.x + values[7] * v.y + values[8] * v.z};
  }
};

struct BodyProperties {
  double inverse_mass = 0; // zero denotes a static body
  Matrix inertia, inverse_inertia;
};

struct PackedBodyState {
  Vector position;
  Quaternion orientation;
  Vector omega, velocity;
};

struct Wrench {
  Vector force, torque; // world force and world torque about the COM
};

RAPIDE_GPU_HD inline bool finite(double x) {
#ifdef __CUDA_ARCH__
  return ::isfinite(x);
#else
  return std::isfinite(x);
#endif
}

RAPIDE_GPU_HD inline bool finite(float x) {
#ifdef __CUDA_ARCH__
  return ::isfinite(x);
#else
  return std::isfinite(x);
#endif
}

template <class Real>
RAPIDE_GPU_HD inline bool finite(BasicVector<Real> v) {
  return finite(v.x) && finite(v.y) && finite(v.z);
}

RAPIDE_GPU_HD inline bool finite(const PackedBodyState &s) {
  return finite(s.position) && finite(s.omega) && finite(s.velocity) &&
         finite(s.orientation.w) && finite(s.orientation.x) &&
         finite(s.orientation.y) && finite(s.orientation.z);
}

RAPIDE_GPU_HD inline Quaternion rotation_increment(Vector angle) {
  const double squared = angle.squared_norm();
  if (squared < 1e-20) {
    return Quaternion{1, angle.x / 2, angle.y / 2, angle.z / 2}.normalized();
  }
  const double n = ::sqrt(squared);
  const double scale = ::sin(n / 2) / n;
  return {::cos(n / 2), scale * angle.x, scale * angle.y, scale * angle.z};
}

/** Predict velocities from applied loads and gyroscopic bias; keep poses fixed.
 */
RAPIDE_GPU_HD inline PackedBodyState predict(const BodyProperties &body,
                                             PackedBodyState state,
                                             Wrench wrench, Vector gravity,
                                             double dt) {
  if (body.inverse_mass == 0) {
    return state;
  }
  const Vector angular_acceleration =
      body.inverse_inertia *
      (state.orientation.conjugate().rotate(wrench.torque) -
       state.omega.cross(body.inertia * state.omega));
  state.omega = state.omega + angular_acceleration * dt;
  state.velocity =
      state.velocity + (gravity + wrench.force * body.inverse_mass) * dt;
  return state;
}

RAPIDE_GPU_HD inline PackedBodyState retract(PackedBodyState state, double dt) {
  const auto delta = rotation_increment(state.omega * dt);
  state.orientation = (state.orientation * delta).normalized();
  state.position = state.position + state.velocity * dt;
  state.omega = delta.conjugate().rotate(state.omega);
  return state;
}

RAPIDE_GPU_HD inline PackedBodyState integrate(const BodyProperties &body,
                                               PackedBodyState state,
                                               Wrench wrench, Vector gravity,
                                               double dt) {
  if (body.inverse_mass == 0) {
    return state;
  }
  return retract(predict(body, state, wrench, gravity, dt), dt);
}

// Field-major arrays, with body-major/world-minor entries inside each field.
// Neighboring threads advance the same body across independent worlds.
inline constexpr std::size_t state_fields = 13;
inline constexpr std::size_t force_fields = 6;

RAPIDE_GPU_HD inline PackedBodyState
load_state(const double *data, std::size_t count, std::size_t i) {
  return {{data[i], data[count + i], data[2 * count + i]},
          {data[3 * count + i], data[4 * count + i], data[5 * count + i],
           data[6 * count + i]},
          {data[7 * count + i], data[8 * count + i], data[9 * count + i]},
          {data[10 * count + i], data[11 * count + i], data[12 * count + i]}};
}

RAPIDE_GPU_HD inline void store_state(double *data, std::size_t count,
                                      std::size_t i, const PackedBodyState &s) {
  const double fields[state_fields] = {
      s.position.x,    s.position.y,    s.position.z,    s.orientation.w,
      s.orientation.x, s.orientation.y, s.orientation.z, s.omega.x,
      s.omega.y,       s.omega.z,       s.velocity.x,    s.velocity.y,
      s.velocity.z};
  for (std::size_t field = 0; field < state_fields; ++field) {
    data[field * count + i] = fields[field];
  }
}

RAPIDE_GPU_HD inline Wrench load_force(const double *data, std::size_t count,
                                       std::size_t i) {
  return {{data[i], data[count + i], data[2 * count + i]},
          {data[3 * count + i], data[4 * count + i], data[5 * count + i]}};
}
} // namespace rapide::gpu::detail

#undef RAPIDE_GPU_HD
