#pragma once
#include "rapide/deformable/shell.hpp"

namespace rapide::deformable {

/** Local normal response of a thin sheet to uniform air. The two optional
 *  mass-normalized coefficients are specified at reference_density. */
struct AirDrag {
  static constexpr double reference_density = 1.2; // kg/m^3
  double coefficient = 0;                         // dimensionless quadratic Cd
  double density = reference_density;              // kg/m^3
  Vec3 velocity = Vec3::Zero();                    // world-space wind, m/s
  double added_mass_ratio = 0;                     // extra normal mass / dry mass
  double normal_damping_rate = 0;                  // linear drag / dry mass, 1/s

  bool enabled() const {
    return density > 0 &&
           (coefficient > 0 || added_mass_ratio > 0 || normal_damping_rate > 0);
  }

  void validate() const {
    if (!std::isfinite(coefficient) || coefficient < 0 ||
        !std::isfinite(density) || density < 0 || !velocity.allFinite() ||
        !std::isfinite(added_mass_ratio) || added_mass_ratio < 0 ||
        !std::isfinite(normal_damping_rate) || normal_damping_rate < 0) {
      throw std::invalid_argument("Invalid shell air drag");
    }
  }
};

/** Freeze the face normals for one step. Pressure uses current area, while
 *  damping and extra inertia use the dry mass of each triangle corner.
 *  Damping opposes motion relative to the air. Inertia opposes changes in
 *  velocity and carries no weight. All three Hessians are vertex-local PSD. */
class DragPotential {
public:
  void prepare(const Shell &shell, const Eigen::Matrix3Xd &x, double dt,
               const AirDrag &air) {
    prepare(shell, x, dt, air, x); // initially stationary
  }

  void prepare(const Shell &shell, const Eigen::Matrix3Xd &x, double dt,
               const AirDrag &air, const Eigen::Matrix3Xd &prediction) {
    origin_ = x.colwise() + dt * air.velocity;
    has_inertia_ = air.added_mass_ratio > 0;
    if (has_inertia_) {
      prediction_ = prediction;
    }
    faces_.resize(shell.triangles().size());
    const double scale = air.density * air.coefficient / (12 * dt * dt);
    const double fraction = air.density / AirDrag::reference_density;
    for (size_t i = 0; i < faces_.size(); ++i) {
      const auto &[a, b, c] = shell.triangles()[i];
      const Vec3 cross = (x.col(b) - x.col(a)).cross(x.col(c) - x.col(a));
      const double twice_area = cross.norm();
      auto &face = faces_[i];
      face.normal = cross;
      if (twice_area > 0) {
        face.normal /= twice_area;
      }
      face.weight = scale * twice_area;
      const double mass = fraction * shell.material().area_density *
                          shell.triangle_rests()[i].area / 3;
      face.damping = air.normal_damping_rate * mass / dt;
      face.inertia = air.added_mass_ratio * mass / (dt * dt);
    }
  }

  double energy(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    double cubic = 0, quadratic = 0;
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      cubic += f.weight * std::abs(s) * s * s;
      quadratic += f.damping * s * s;
      if (has_inertia_) {
        const double a = f.normal.dot(y - prediction_.col(i));
        quadratic += f.inertia * a * a;
      }
    }
    return cubic / 3 + quadratic / 2;
  }

  Vec3 gradient(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    Vec3 g = Vec3::Zero();
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      g += (f.weight * std::abs(s) * s) * f.normal;
      g += (f.damping * s) * f.normal;
      if (has_inertia_) {
        g += (f.inertia * f.normal.dot(y - prediction_.col(i))) * f.normal;
      }
    }
    return g;
  }

  Mat3 hessian(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    Mat3 h = Mat3::Zero();
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      const double k = 2 * f.weight * std::abs(s) + f.inertia + f.damping;
      h.noalias() += k * f.normal * f.normal.transpose();
    }
    return h;
  }

private:
  struct Face {
    Vec3 normal;
    double weight;
    double damping;
    double inertia;
  };
  std::vector<Face> faces_;
  Eigen::Matrix3Xd origin_, prediction_;
  bool has_inertia_ = false;
};

} // namespace rapide::deformable
