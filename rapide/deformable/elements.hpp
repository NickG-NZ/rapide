#pragma once
#include "rapide/math/linalg.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

/** Per-element shell energies with gradients and PSD Hessians. Every function
 *  uses fixed-size types and no allocation so it can be ported to device code.
 */
namespace rapide::deformable {

using Mat32 = Eigen::Matrix<double, 3, 2>;
using Vec9 = Eigen::Matrix<double, 9, 1>;
using Mat9 = Eigen::Matrix<double, 9, 9>;
using Vec12 = Eigen::Matrix<double, 12, 1>;
using Mat12 = Eigen::Matrix<double, 12, 12>;

/** Clamp negative eigenvalues of a symmetric matrix to zero. */
template <int N>
inline Eigen::Matrix<double, N, N>
project_psd(const Eigen::Matrix<double, N, N> &matrix) {
  const Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, N, N>> solver(
      .5 * (matrix + matrix.transpose()));
  if (solver.eigenvalues().minCoeff() >= 0) {
    return .5 * (matrix + matrix.transpose());
  }
  return solver.eigenvectors() *
         solver.eigenvalues().cwiseMax(0.).asDiagonal() *
         solver.eigenvectors().transpose();
}

/** Plane-stress stiffness in orthogonal warp (1) and weft (2) axes.
 *  All four entries are in N/m. The shear modulus multiplies 2 E12. */
struct OrthotropicStiffness {
  double c11 = 0, c22 = 0, c12 = 0, shear = 0;

  void validate() const {
    // Positive definite normal block. Divide by the larger diagonal to
    // avoid overflowing the determinant for large finite stiffnesses.
    if (!(c11 > 0 && c22 > 0 && shear > 0) || !std::isfinite(c11) ||
        !std::isfinite(c22) || !std::isfinite(c12) || !std::isfinite(shear) ||
        !(std::min(c11, c22) > c12 * (c12 / std::max(c11, c22)))) {
      throw std::invalid_argument("Invalid orthotropic membrane stiffness");
    }
  }

  /** Uniaxial stiffnesses in N/m. nu12 is the negative transverse strain
   *  divided by axial strain under uniaxial warp loading. */
  static OrthotropicStiffness from_moduli(double warp, double weft, double nu12,
                                          double shear) {
    if (!(warp > 0 && weft > 0)) {
      throw std::invalid_argument("Invalid axial stiffness");
    }
    const double nu21 = nu12 * weft / warp;
    const double d = 1 - nu12 * nu21;
    if (!(d > 0)) {
      throw std::invalid_argument("Invalid orthotropic Poisson ratio");
    }
    OrthotropicStiffness c{warp / d, weft / d, nu12 * weft / d, shear};
    c.validate();
    return c;
  }
};

/** Thickness-integrated St. Venant-Kirchhoff membrane with Green strain
 *  E = (F^T F - I)/2. The default is isotropic with energy per rest area
 *  mu |E|^2 + lambda/2 tr(E)^2. */
struct StVKMembrane {
  double mu = 0, lambda = 0;

  // For an implicit Kelvin-Voigt step, add (tau / dt) W(E - E_old).
  // A plain elastic material has zero weight and needs no history.
  double damping_weight = 0;
  Eigen::Matrix2d previous_strain = Eigen::Matrix2d::Zero();

  std::optional<OrthotropicStiffness> orthotropic = std::nullopt;

  static Eigen::Matrix2d strain(const Mat32 &f) {
    return .5 * (f.transpose() * f - Eigen::Matrix2d::Identity());
  }

  double strain_energy(const Eigen::Matrix2d &e) const {
    if (orthotropic) {
      const auto &c = *orthotropic;
      return .5 * (c.c11 * e(0, 0) * e(0, 0) + c.c22 * e(1, 1) * e(1, 1)) +
             c.c12 * e(0, 0) * e(1, 1) + 2 * c.shear * e(0, 1) * e(0, 1);
    }
    return mu * e.squaredNorm() + .5 * lambda * e.trace() * e.trace();
  }

  double energy_density(const Mat32 &f) const {
    const auto e = strain(f);
    const double stored = strain_energy(e);
    if (damping_weight == 0) {
      return stored;
    }
    return stored + damping_weight * strain_energy(e - previous_strain);
  }

  Eigen::Matrix2d elasticity(const Eigen::Matrix2d &e) const {
    if (orthotropic) {
      const auto &c = *orthotropic;
      Eigen::Matrix2d s;
      s(0, 0) = c.c11 * e(0, 0) + c.c12 * e(1, 1);
      s(1, 1) = c.c12 * e(0, 0) + c.c22 * e(1, 1);
      s(0, 1) = s(1, 0) = 2 * c.shear * e(0, 1);
      return s;
    }
    return 2 * mu * e + lambda * e.trace() * Eigen::Matrix2d::Identity();
  }

  Eigen::Matrix2d second_piola(const Mat32 &f) const {
    Eigen::Matrix2d e = strain(f);
    if (damping_weight != 0) {
      e += damping_weight * (e - previous_strain);
    }
    return elasticity(e);
  }

  /** First Piola-Kirchhoff stress dpsi/dF. */
  Mat32 stress(const Mat32 &f) const { return f * second_piola(f); }

  Eigen::Matrix2d second_piola_differential(const Mat32 &f,
                                            const Mat32 &df) const {
    const Eigen::Matrix2d de = .5 * (df.transpose() * f + f.transpose() * df);
    return (1 + damping_weight) * elasticity(de);
  }

  /** Directional derivative of the stress along dF. */
  Mat32 stress_differential(const Mat32 &f, const Mat32 &df) const {
    return df * second_piola(f) + f * second_piola_differential(f, df);
  }
};

/** Rest geometry of a constant-strain triangle: inverse of the 2x2 edge
 *  matrix in an orthonormal frame of the rest triangle, and its area. */
struct TriangleRest {
  Eigen::Matrix2d dm_inverse = Eigen::Matrix2d::Identity();
  double area = 0;
};

inline TriangleRest triangle_rest(const Vec3 &x0, const Vec3 &x1,
                                  const Vec3 &x2, const Vec3 *warp = nullptr) {
  const Vec3 e1 = x1 - x0, e2 = x2 - x0;
  const Vec3 normal = e1.cross(e2);
  const double doubled_area = normal.norm();
  if (!(doubled_area > 1e-14 * std::max(1., e1.squaredNorm() + e2.squaredNorm()))) {
    throw std::invalid_argument("Degenerate rest triangle");
  }
  if (warp) {
    // Resolve the fabric axes once, independent of the first edge or
    // diagonal. The two columns of F then follow warp and weft.
    const Vec3 n = normal / doubled_area;
    const double scale = warp->cwiseAbs().maxCoeff();
    if (!warp->allFinite() || !(scale > 0)) {
      throw std::invalid_argument("Invalid warp direction");
    }
    const Vec3 direction = *warp / scale;
    const Vec3 weft = n.cross(direction);
    if (!(weft.norm() > 1e-12 * direction.norm())) {
      throw std::invalid_argument("Warp needs a finite tangential direction");
    }
    const Vec3 t2 = weft.normalized(), t1 = t2.cross(n);
    Eigen::Matrix2d dm;
    dm << e1.dot(t1), e2.dot(t1), e1.dot(t2), e2.dot(t2);
    return {dm.inverse(), .5 * doubled_area};
  }
  const Vec3 t1 = e1.normalized();
  const Vec3 t2 = normal.normalized().cross(t1);
  Eigen::Matrix2d dm;
  dm << e1.dot(t1), e2.dot(t1), 0, e2.dot(t2);
  return {dm.inverse(), .5 * doubled_area};
}

inline Mat32 deformation_gradient(const TriangleRest &rest, const Vec3 &x0,
                                  const Vec3 &x1, const Vec3 &x2) {
  Mat32 ds;
  ds << x1 - x0, x2 - x0;
  return ds * rest.dm_inverse;
}

inline double membrane_energy(const StVKMembrane &material,
                              const TriangleRest &rest, const Vec3 &x0,
                              const Vec3 &x1, const Vec3 &x2) {
  return rest.area *
         material.energy_density(deformation_gradient(rest, x0, x1, x2));
}

/** Gradient ordered (x0, x1, x2). */
inline Vec9 membrane_gradient(const StVKMembrane &material,
                              const TriangleRest &rest, const Vec3 &x0,
                              const Vec3 &x1, const Vec3 &x2) {
  const Mat32 f = deformation_gradient(rest, x0, x1, x2);
  const Mat32 g =
      rest.area * material.stress(f) * rest.dm_inverse.transpose();
  Vec9 result;
  result << -g.col(0) - g.col(1), g.col(0), g.col(1);
  return result;
}

/** Edge-matrix variation from moving local vertex `vertex` along `axis`. */
inline Mat32 edge_variation(int vertex, int axis) {
  Mat32 ds = Mat32::Zero();
  if (vertex == 0) {
    ds.row(axis).setConstant(-1);
  } else {
    ds(axis, vertex - 1) = 1;
  }
  return ds;
}

/** Exact (possibly indefinite) Hessian, ordered (x0, x1, x2).
 *
 *  With `clamp_compression`, a positive semidefinite approximation instead:
 *  the stress differential is dP = dF S + F dS(dE), and dF : F dS =
 *  dE : C : dE >= 0 for either material, so only dF : dF S = tr(S dF^T dF)
 *  can be negative, exactly when the 2x2 second Piola-Kirchhoff stress S has
 *  a negative eigenvalue (compression). Clamping those eigenvalues to zero
 *  makes the Hessian PSD at the cost of a closed-form 2x2 eigensolve, and
 *  leaves it exact in tension. */
inline Mat9 membrane_hessian(const StVKMembrane &material,
                             const TriangleRest &rest, const Vec3 &x0,
                             const Vec3 &x1, const Vec3 &x2,
                             bool clamp_compression = false) {
  const Mat32 f = deformation_gradient(rest, x0, x1, x2);
  Eigen::Matrix2d s = material.second_piola(f);
  if (clamp_compression) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> eigen;
    eigen.computeDirect(s);
    s = eigen.eigenvectors() *
        eigen.eigenvalues().cwiseMax(0.).asDiagonal() *
        eigen.eigenvectors().transpose();
  }
  Mat9 result;
  for (int column = 0; column < 9; ++column) {
    const Mat32 df = edge_variation(column / 3, column % 3) * rest.dm_inverse;
    const Eigen::Matrix2d ds = material.second_piola_differential(f, df);
    const Mat32 dg =
        rest.area * (df * s + f * ds) * rest.dm_inverse.transpose();
    result.col(column) << -dg.col(0) - dg.col(1), dg.col(0), dg.col(1);
  }
  return .5 * (result + result.transpose());
}

/** Gradient and exact Hessian block of one local vertex, for block descent.
 */
inline void membrane_vertex_block(const StVKMembrane &material,
                                  const TriangleRest &rest, const Vec3 &x0,
                                  const Vec3 &x1, const Vec3 &x2, int vertex,
                                  Vec3 &gradient, Mat3 &hessian) {
  const Mat32 f = deformation_gradient(rest, x0, x1, x2);
  const auto select = [&](const Mat32 &g) -> Vec3 {
    return vertex == 0 ? Vec3(-g.col(0) - g.col(1)) : Vec3(g.col(vertex - 1));
  };
  gradient =
      select(rest.area * material.stress(f) * rest.dm_inverse.transpose());
  for (int axis = 0; axis < 3; ++axis) {
    const Mat32 df = edge_variation(vertex, axis) * rest.dm_inverse;
    hessian.col(axis) = select(rest.area *
                               material.stress_differential(f, df) *
                               rest.dm_inverse.transpose());
  }
  hessian = .5 * (hessian + hessian.transpose()).eval();
}

/** Signed dihedral angle of the hinge {x0, x1, x2, x3} (see HingeStencil);
 *  zero when flat, positive when x2 and x3 fold toward the -nA side. */
inline double dihedral_angle(const Vec3 &x0, const Vec3 &x1, const Vec3 &x2,
                             const Vec3 &x3) {
  const Vec3 e = x1 - x0;
  const Vec3 na = e.cross(x2 - x0);
  const Vec3 nb = (x3 - x0).cross(e);
  return std::atan2(e.normalized().dot(na.cross(nb)), na.dot(nb));
}

/** Gradient of the dihedral angle, ordered (x0, x1, x2, x3) (Bridson et al.
 *  2003). Undefined for degenerate (zero-area) triangles. */
inline Vec12 dihedral_angle_gradient(const Vec3 &x0, const Vec3 &x1,
                                     const Vec3 &x2, const Vec3 &x3) {
  const Vec3 e = x1 - x0;
  const double length = e.norm();
  const Vec3 na = e.cross(x2 - x0);
  const Vec3 nb = (x3 - x0).cross(e);
  const Vec3 ua = na / na.squaredNorm();
  const Vec3 ub = nb / nb.squaredNorm();
  Vec12 result;
  result.segment<3>(6) = length * ua;
  result.segment<3>(9) = length * ub;
  result.segment<3>(0) =
      (x2 - x1).dot(e) / length * ua + (x3 - x1).dot(e) / length * ub;
  result.segment<3>(3) =
      -(x2 - x0).dot(e) / length * ua - (x3 - x0).dot(e) / length * ub;
  return -result;
}

/** Discrete-shell hinge energy stiffness (theta - rest_angle)^2, where
 *  stiffness = D |e|^2 / (2 (A1 + A2)) from the rest mesh. On equilateral
 *  meshes this reproduces Kirchhoff cylindrical bending D/2 k^2 per area.
 *  See section 3 of docs/deformable-shells.md for the normalization. */
struct HingeRest {
  double rest_angle = 0;
  double stiffness = 0;
};

inline HingeRest hinge_rest(double bending_stiffness, const Vec3 &x0,
                            const Vec3 &x1, const Vec3 &x2, const Vec3 &x3) {
  const Vec3 e = x1 - x0;
  const double areas =
      .5 * (e.cross(x2 - x0).norm() + (x3 - x0).cross(e).norm());
  if (!(areas > 0)) {
    throw std::invalid_argument("Degenerate rest hinge");
  }
  return {dihedral_angle(x0, x1, x2, x3),
          .5 * bending_stiffness * e.squaredNorm() / areas};
}

/** Wrap an angle difference into (-pi, pi]. */
inline double wrap_angle(double angle) {
  return std::remainder(angle, 2 * M_PI);
}

inline double hinge_energy(const HingeRest &rest, const Vec3 &x0,
                           const Vec3 &x1, const Vec3 &x2, const Vec3 &x3) {
  const double delta =
      wrap_angle(dihedral_angle(x0, x1, x2, x3) - rest.rest_angle);
  return rest.stiffness * delta * delta;
}

inline Vec12 hinge_gradient(const HingeRest &rest, const Vec3 &x0,
                            const Vec3 &x1, const Vec3 &x2, const Vec3 &x3) {
  const double delta =
      wrap_angle(dihedral_angle(x0, x1, x2, x3) - rest.rest_angle);
  return 2 * rest.stiffness * delta *
         dihedral_angle_gradient(x0, x1, x2, x3);
}

/** Gauss-Newton Hessian 2 k grad(theta) grad(theta)^T; PSD by construction.
 *  It omits the curvature term 2 k (theta - rest) hess(theta). */
inline Mat12 hinge_hessian(const HingeRest &rest, const Vec3 &x0,
                           const Vec3 &x1, const Vec3 &x2, const Vec3 &x3) {
  const Vec12 g = dihedral_angle_gradient(x0, x1, x2, x3);
  return 2 * rest.stiffness * g * g.transpose();
}

} // namespace rapide::deformable
