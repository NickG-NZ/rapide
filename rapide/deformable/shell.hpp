#pragma once
#include "rapide/deformable/elements.hpp"
#include "rapide/deformable/mesh.hpp"
#include <Eigen/SparseCore>
#include <algorithm>
#include <vector>

namespace rapide::deformable {

/** Thickness-integrated shell material. Membrane Lame parameters are in N/m,
 *  bending stiffness D in N m, and area density in kg/m^2. */
struct ShellMaterial {
  double area_density = 0;
  double stretch_mu = 0, stretch_lambda = 0;
  double bending_stiffness = 0;

  /** Isotropic Kirchhoff plate of thickness t: plane-stress Lame parameters
   *  times t and D = E t^3 / (12 (1 - nu^2)). */
  static ShellMaterial plate(double young, double poisson, double thickness,
                             double density) {
    if (!(young > 0) || !(poisson >= 0 && poisson < .5) || !(thickness > 0) ||
        !(density > 0)) {
      throw std::invalid_argument("Invalid plate material");
    }
    return {density * thickness, young * thickness / (2 * (1 + poisson)),
            young * thickness * poisson / (1 - poisson * poisson),
            young * thickness * thickness * thickness /
                (12 * (1 - poisson * poisson))};
  }

  void validate() const {
    if (!std::isfinite(area_density) || area_density <= 0 ||
        !std::isfinite(stretch_mu) || stretch_mu < 0 ||
        !std::isfinite(stretch_lambda) || stretch_lambda < 0 ||
        !std::isfinite(bending_stiffness) || bending_stiffness < 0) {
      throw std::invalid_argument("Invalid shell material");
    }
  }
};

/** Compiled shell: rest geometry, lumped masses, element stencils, vertex
 *  incidence, and a vertex coloring for parallel block updates. */
class Shell {
public:
  struct Incidence {
    int element;
    int local;
  };

  Shell(const TriangleMesh &rest, const ShellMaterial &material)
      : material_(material), triangles_(rest.triangles),
        hinges_(hinge_stencils(rest)) {
    rest.validate();
    material.validate();
    membrane_ = {material.stretch_mu, material.stretch_lambda};
    const int n = rest.vertex_count();
    masses_ = Eigen::VectorXd::Zero(n);
    triangle_incidence_.resize(n);
    hinge_incidence_.resize(n);
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &tri = triangles_[t];
      triangle_rest_.push_back(triangle_rest(rest.vertices.col(tri[0]),
                                             rest.vertices.col(tri[1]),
                                             rest.vertices.col(tri[2])));
      for (int k = 0; k < 3; ++k) {
        masses_(tri[k]) +=
            material.area_density * triangle_rest_.back().area / 3;
        triangle_incidence_[tri[k]].push_back({static_cast<int>(t), k});
      }
    }
    for (size_t h = 0; h < hinges_.size(); ++h) {
      const auto &s = hinges_[h];
      hinge_rest_.push_back(hinge_rest(
          material.bending_stiffness, rest.vertices.col(s[0]),
          rest.vertices.col(s[1]), rest.vertices.col(s[2]),
          rest.vertices.col(s[3])));
      for (int k = 0; k < 4; ++k) {
        hinge_incidence_[s[k]].push_back({static_cast<int>(h), k});
      }
    }
    for (int i = 0; i < n; ++i) {
      if (!(masses_(i) > 0)) {
        throw std::invalid_argument("Shell vertex is not part of a triangle");
      }
    }
    color_vertices();
  }

  int vertex_count() const { return static_cast<int>(masses_.size()); }
  const Eigen::VectorXd &masses() const { return masses_; }
  const ShellMaterial &material() const { return material_; }
  const std::vector<std::array<int, 3>> &triangles() const {
    return triangles_;
  }
  const std::vector<HingeStencil> &hinges() const { return hinges_; }
  const std::vector<TriangleRest> &triangle_rests() const {
    return triangle_rest_;
  }
  const std::vector<HingeRest> &hinge_rests() const { return hinge_rest_; }
  const StVKMembrane &membrane() const { return membrane_; }

  /** Vertex groups whose members share no element; each group can be
   *  updated in parallel by block descent. */
  const std::vector<std::vector<int>> &colors() const { return colors_; }

  double membrane_energy(const Eigen::Matrix3Xd &x) const {
    double sum = 0;
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      sum += deformable::membrane_energy(membrane_, triangle_rest_[t],
                                         x.col(v[0]), x.col(v[1]),
                                         x.col(v[2]));
    }
    return sum;
  }

  double bending_energy(const Eigen::Matrix3Xd &x) const {
    double sum = 0;
    for (size_t h = 0; h < hinges_.size(); ++h) {
      const auto &v = hinges_[h];
      sum += hinge_energy(hinge_rest_[h], x.col(v[0]), x.col(v[1]),
                          x.col(v[2]), x.col(v[3]));
    }
    return sum;
  }

  /** Elastic energy (membrane plus bending). */
  double energy(const Eigen::Matrix3Xd &x) const {
    check(x);
    return membrane_energy(x) + bending_energy(x);
  }

  /** Elastic energy gradient, one column per vertex. */
  Eigen::Matrix3Xd gradient(const Eigen::Matrix3Xd &x) const {
    check(x);
    Eigen::Matrix3Xd g = Eigen::Matrix3Xd::Zero(3, vertex_count());
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      const Vec9 ge = membrane_gradient(membrane_, triangle_rest_[t],
                                        x.col(v[0]), x.col(v[1]), x.col(v[2]));
      for (int k = 0; k < 3; ++k) {
        g.col(v[k]) += ge.segment<3>(3 * k);
      }
    }
    for (size_t h = 0; h < hinges_.size(); ++h) {
      const auto &v = hinges_[h];
      const Vec12 ge = hinge_gradient(hinge_rest_[h], x.col(v[0]), x.col(v[1]),
                                      x.col(v[2]), x.col(v[3]));
      for (int k = 0; k < 4; ++k) {
        g.col(v[k]) += ge.segment<3>(3 * k);
      }
    }
    return g;
  }

  /** Append the elastic Hessian as triplets over 3n DOFs. With `project`,
   *  each membrane element Hessian is clamped to PSD; otherwise it is exact.
   *  Bending always uses the PSD Gauss-Newton hinge Hessian. */
  void hessian_triplets(const Eigen::Matrix3Xd &x,
                        std::vector<Eigen::Triplet<double>> &out,
                        bool project = true) const {
    check(x);
    const auto scatter = [&](const auto &h, const auto &v, int count) {
      for (int a = 0; a < count; ++a) {
        for (int b = 0; b < count; ++b) {
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              out.emplace_back(3 * v[a] + i, 3 * v[b] + j,
                               h(3 * a + i, 3 * b + j));
            }
          }
        }
      }
    };
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      const Mat9 h = membrane_hessian(membrane_, triangle_rest_[t],
                                      x.col(v[0]), x.col(v[1]), x.col(v[2]));
      scatter(project ? project_psd<9>(h) : h, v, 3);
    }
    for (size_t h = 0; h < hinges_.size(); ++h) {
      const auto &v = hinges_[h];
      scatter(hinge_hessian(hinge_rest_[h], x.col(v[0]), x.col(v[1]),
                            x.col(v[2]), x.col(v[3])),
              v, 4);
    }
  }

  /** Elastic gradient and Hessian block of one vertex, holding all other
   *  vertices fixed: `hessian` is exact for the membrane, `projected` clamps
   *  each membrane contribution to PSD. Bending uses Gauss-Newton in both. */
  void vertex_block(const Eigen::Matrix3Xd &x, int vertex, Vec3 &gradient,
                    Mat3 &hessian, Mat3 &projected) const {
    gradient.setZero();
    hessian.setZero();
    projected.setZero();
    for (const auto &[t, local] : triangle_incidence_[vertex]) {
      const auto &v = triangles_[t];
      Vec3 g;
      Mat3 h;
      membrane_vertex_block(membrane_, triangle_rest_[t], x.col(v[0]),
                            x.col(v[1]), x.col(v[2]), local, g, h);
      gradient += g;
      hessian += h;
      projected += project_psd<3>(h);
    }
    for (const auto &[e, local] : hinge_incidence_[vertex]) {
      const auto &v = hinges_[e];
      const auto &rest = hinge_rest_[e];
      const Vec12 angle = dihedral_angle_gradient(x.col(v[0]), x.col(v[1]),
                                                  x.col(v[2]), x.col(v[3]));
      const Vec3 a = angle.segment<3>(3 * local);
      const double delta = wrap_angle(
          dihedral_angle(x.col(v[0]), x.col(v[1]), x.col(v[2]), x.col(v[3])) -
          rest.rest_angle);
      gradient += 2 * rest.stiffness * delta * a;
      const Mat3 h = 2 * rest.stiffness * a * a.transpose();
      hessian += h;
      projected += h;
    }
  }

  /** Elastic energy of the elements incident to one vertex. */
  double vertex_energy(const Eigen::Matrix3Xd &x, int vertex) const {
    double sum = 0;
    for (const auto &[t, local] : triangle_incidence_[vertex]) {
      const auto &v = triangles_[t];
      sum += deformable::membrane_energy(membrane_, triangle_rest_[t],
                                         x.col(v[0]), x.col(v[1]),
                                         x.col(v[2]));
    }
    for (const auto &[e, local] : hinge_incidence_[vertex]) {
      const auto &v = hinges_[e];
      sum += hinge_energy(hinge_rest_[e], x.col(v[0]), x.col(v[1]),
                          x.col(v[2]), x.col(v[3]));
    }
    return sum;
  }

private:
  void check(const Eigen::Matrix3Xd &x) const {
    if (x.cols() != vertex_count()) {
      throw std::invalid_argument("Position count does not match shell");
    }
  }

  void color_vertices() {
    const int n = vertex_count();
    std::vector<std::vector<int>> neighbors(n);
    const auto connect = [&](const auto &v, int count) {
      for (int a = 0; a < count; ++a) {
        for (int b = 0; b < count; ++b) {
          if (a != b) {
            neighbors[v[a]].push_back(v[b]);
          }
        }
      }
    };
    for (const auto &t : triangles_) {
      connect(t, 3);
    }
    for (const auto &h : hinges_) {
      connect(h, 4);
    }
    std::vector<int> color(n, -1);
    std::vector<char> used;
    for (int i = 0; i < n; ++i) {
      used.assign(used.size(), 0);
      for (int j : neighbors[i]) {
        if (color[j] >= 0) {
          if (color[j] >= static_cast<int>(used.size())) {
            used.resize(color[j] + 1, 0);
          }
          used[color[j]] = 1;
        }
      }
      int c = 0;
      while (c < static_cast<int>(used.size()) && used[c]) {
        ++c;
      }
      color[i] = c;
      if (c >= static_cast<int>(colors_.size())) {
        colors_.resize(c + 1);
      }
      colors_[c].push_back(i);
    }
  }

  ShellMaterial material_;
  StVKMembrane membrane_;
  std::vector<std::array<int, 3>> triangles_;
  std::vector<HingeStencil> hinges_;
  std::vector<TriangleRest> triangle_rest_;
  std::vector<HingeRest> hinge_rest_;
  Eigen::VectorXd masses_;
  std::vector<std::vector<Incidence>> triangle_incidence_, hinge_incidence_;
  std::vector<std::vector<int>> colors_;
};

} // namespace rapide::deformable
