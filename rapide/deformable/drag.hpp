#pragma once
#include "rapide/deformable/shell.hpp"

namespace rapide::deformable {

/** Quadratic pressure on both sides of a thin sheet. */
struct AirDrag {
  double coefficient = 0;       // dimensionless, zero disables drag
  double density = 1.2;         // kg/m^3
  Vec3 velocity = Vec3::Zero(); // uniform world-space wind, m/s

  void validate() const {
    if (!std::isfinite(coefficient) || coefficient < 0 ||
        !std::isfinite(density) || density < 0 || !velocity.allFinite()) {
      throw std::invalid_argument("Invalid shell air drag");
    }
  }
};

/** Freeze triangle geometry for a timestep, but evaluate pressure at the
 *  unknown end velocity. Vertex quadrature gives each corner one third of
 *  the current area. Its incremental potential is w |n.(y-x-h wind)|^3 / 3,
 *  with w = rho Cd A / (6 h^2). The Hessian is block diagonal and PSD. */
class DragPotential {
public:
  void prepare(const Shell &shell, const Eigen::Matrix3Xd &x, double dt,
               const AirDrag &air) {
    origin_ = x.colwise() + dt * air.velocity;
    faces_.resize(shell.triangles().size());
    const double scale = air.density * air.coefficient / (12 * dt * dt);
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
    }
  }

  double energy(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    double sum = 0;
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      sum += f.weight * std::abs(s) * s * s;
    }
    return sum / 3;
  }

  Vec3 gradient(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    Vec3 g = Vec3::Zero();
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      g += (f.weight * std::abs(s) * s) * f.normal;
    }
    return g;
  }

  Mat3 hessian(const Shell &shell, int i, const Vec3 &y) const {
    const Vec3 d = y - origin_.col(i);
    Mat3 h = Mat3::Zero();
    for (const auto &entry : shell.triangle_incidence(i)) {
      const auto &f = faces_[entry.element];
      const double s = f.normal.dot(d);
      h.noalias() +=
          (2 * f.weight * std::abs(s)) * f.normal * f.normal.transpose();
    }
    return h;
  }

private:
  struct Face {
    Vec3 normal;
    double weight;
  };
  std::vector<Face> faces_;
  Eigen::Matrix3Xd origin_;
};

} // namespace rapide::deformable
