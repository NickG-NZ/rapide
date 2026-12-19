#pragma once
#include "rapide/deformable/elements.hpp"
#include "rapide/deformable/mesh.hpp"
#include <Eigen/SparseCore>
#include <algorithm>
#include <optional>
#include <span>
#include <vector>

namespace rapide::deformable {

/** Thickness-integrated shell material. Membrane Lame parameters are in N/m,
 *  bending stiffness D in N m, and area density in kg/m^2. */
struct ShellMaterial {
  double area_density = 0;
  double stretch_mu = 0, stretch_lambda = 0;
  double bending_stiffness = 0;
  /** Kelvin-Voigt membrane viscosity divided by stiffness (seconds).
   *  Zero gives a purely elastic membrane. */
  double membrane_damping_time = 0;

  /** Alternative to the two isotropic stretch parameters. Requires
   *  rest-space warp directions when constructing the shell. */
  std::optional<OrthotropicStiffness> orthotropic = std::nullopt;

  /** Keep axial response and coupling while replacing the shear modulus. */
  ShellMaterial with_shear_modulus(double shear) const {
    validate();
    ShellMaterial result = *this;
    if (result.orthotropic) {
      result.orthotropic->shear = shear;
    } else {
      const double axial = 2 * stretch_mu + stretch_lambda;
      result.orthotropic =
          OrthotropicStiffness{axial, axial, stretch_lambda, shear};
      result.stretch_mu = result.stretch_lambda = 0;
    }
    result.validate();
    return result;
  }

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
    if (orthotropic) {
      if (stretch_mu != 0 || stretch_lambda != 0) {
        throw std::invalid_argument("Specify only one membrane stiffness law");
      }
      orthotropic->validate();
    }
    if (!std::isfinite(area_density) || area_density <= 0 ||
        !std::isfinite(stretch_mu) || stretch_mu < 0 ||
        !std::isfinite(stretch_lambda) || stretch_lambda < 0 ||
        !std::isfinite(bending_stiffness) || bending_stiffness < 0 ||
        !std::isfinite(membrane_damping_time) || membrane_damping_time < 0) {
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

  /** A single rest-space warp direction projected into every face. */
  Shell(const TriangleMesh &rest, const ShellMaterial &material,
        const Vec3 &warp)
      : Shell(rest, material, std::span<const Vec3>(&warp, 1)) {}

  /** Supply one rest-space warp direction or one per triangle, in mesh
   *  order. Directions are consumed during construction only. */
  Shell(const TriangleMesh &rest, const ShellMaterial &material,
        std::span<const Vec3> warp = {})
      : material_(material), triangles_(rest.triangles),
        hinges_(hinge_stencils(rest)) {
    rest.validate();
    material.validate();
    if (warp.empty() && material.orthotropic) {
      throw std::invalid_argument("Orthotropic shells require warp directions");
    }
    if (!warp.empty() && warp.size() != 1 && warp.size() != triangles_.size()) {
      throw std::invalid_argument("Warp direction count does not match mesh");
    }
    membrane_ = {material.stretch_mu, material.stretch_lambda};
    membrane_.orthotropic = material.orthotropic;
    const int n = rest.vertex_count();
    masses_ = Eigen::VectorXd::Zero(n);
    triangle_incidence_.resize(n);
    hinge_incidence_.resize(n);
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &tri = triangles_[t];
      const Vec3 *axis =
          warp.empty() ? nullptr : &warp[warp.size() == 1 ? 0 : t];
      triangle_rest_.push_back(triangle_rest(rest.vertices.col(tri[0]),
                                             rest.vertices.col(tri[1]),
                                             rest.vertices.col(tri[2]), axis));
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
  /** Triangles and hinges containing a vertex, with its local index. */
  const std::vector<Incidence> &triangle_incidence(int vertex) const {
    return triangle_incidence_[vertex];
  }
  const std::vector<Incidence> &hinge_incidence(int vertex) const {
    return hinge_incidence_[vertex];
  }

  /** Per-triangle incremental laws, frozen for the entire dynamic solve.
   *  An empty span uses the ordinary elastic law, including for statics and
   *  stored energy reports. The simulator owns the reusable history buffer. */
  using Membranes = std::span<const StVKMembrane>;

  void prepare_membranes(const Eigen::Matrix3Xd &x, double dt,
                         std::vector<StVKMembrane> &laws) const {
    const double tau = material_.membrane_damping_time;
    if (!tau) {
      laws.clear();
      return;
    }
    check(x);
    if (!(dt > 0) || !std::isfinite(dt) || !std::isfinite(tau / dt)) {
      throw std::invalid_argument("Invalid membrane damping timestep");
    }
    laws.resize(triangles_.size());
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      auto &law = laws[t];
      law = membrane_;
      law.damping_weight = tau / dt;
      law.previous_strain = StVKMembrane::strain(deformation_gradient(
          triangle_rest_[t], x.col(v[0]), x.col(v[1]), x.col(v[2])));
    }
  }

  /** Energy of a subset of elements, including any supplied damping. */
  double element_energy(const Eigen::Matrix3Xd &x,
                        const std::vector<int> &triangles,
                        const std::vector<int> &hinges,
                        Membranes laws = {}) const {
    double sum = 0;
    for (int t : triangles) {
      const auto &v = triangles_[t];
      sum +=
          deformable::membrane_energy(membrane_law(laws, t), triangle_rest_[t],
                                      x.col(v[0]), x.col(v[1]), x.col(v[2]));
    }
    for (int h : hinges) {
      const auto &v = hinges_[h];
      sum += hinge_energy(hinge_rest_[h], x.col(v[0]), x.col(v[1]),
                          x.col(v[2]), x.col(v[3]));
    }
    return sum;
  }

  /** Gradient and dense Hessian of a subset of elements with respect to the
   *  vertices that `local` maps to an index (local[v] >= 0; others held
   *  fixed). Adds into `gradient` (3k), `hessian` (exact membrane) and
   *  `projected` (membrane clamped to PSD per element); bending uses the
   *  Gauss-Newton Hessian in both. */
  void element_system(const Eigen::Matrix3Xd &x,
                      const std::vector<int> &triangles,
                      const std::vector<int> &hinges,
                      const std::vector<int> &local, Eigen::VectorXd &gradient,
                      Eigen::MatrixXd &hessian, Eigen::MatrixXd &projected,
                      Membranes laws = {}) const {
    const auto scatter = [&](const auto &g, const auto &h, const auto &p,
                             const auto &v, int count) {
      for (int a = 0; a < count; ++a) {
        const int la = local[v[a]];
        if (la < 0) {
          continue;
        }
        gradient.segment<3>(3 * la) += g.template segment<3>(3 * a);
        for (int b = 0; b < count; ++b) {
          const int lb = local[v[b]];
          if (lb < 0) {
            continue;
          }
          hessian.block<3, 3>(3 * la, 3 * lb) +=
              h.template block<3, 3>(3 * a, 3 * b);
          projected.block<3, 3>(3 * la, 3 * lb) +=
              p.template block<3, 3>(3 * a, 3 * b);
        }
      }
    };
    for (int t : triangles) {
      const auto &v = triangles_[t];
      const auto &r = triangle_rest_[t];
      const auto &law = membrane_law(laws, t);
      const Mat9 h =
          membrane_hessian(law, r, x.col(v[0]), x.col(v[1]), x.col(v[2]));
      scatter(membrane_gradient(law, r, x.col(v[0]), x.col(v[1]), x.col(v[2])),
              h, project_psd<9>(h), v, 3);
    }
    for (int e : hinges) {
      const auto &v = hinges_[e];
      const auto &r = hinge_rest_[e];
      const Mat12 h = hinge_hessian(r, x.col(v[0]), x.col(v[1]), x.col(v[2]),
                                    x.col(v[3]));
      scatter(hinge_gradient(r, x.col(v[0]), x.col(v[1]), x.col(v[2]),
                             x.col(v[3])),
              h, h, v, 4);
    }
  }

  double membrane_energy(const Eigen::Matrix3Xd &x, Membranes laws = {}) const {
    double sum = 0;
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      sum +=
          deformable::membrane_energy(membrane_law(laws, t), triangle_rest_[t],
                                      x.col(v[0]), x.col(v[1]), x.col(v[2]));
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

  /** Stored energy by default. Passing step laws adds membrane damping. */
  double energy(const Eigen::Matrix3Xd &x, Membranes laws = {}) const {
    check(x);
    return membrane_energy(x, laws) + bending_energy(x);
  }

  /** Energy gradient, one column per vertex. */
  Eigen::Matrix3Xd gradient(const Eigen::Matrix3Xd &x,
                            Membranes laws = {}) const {
    check(x);
    Eigen::Matrix3Xd g = Eigen::Matrix3Xd::Zero(3, vertex_count());
    for (size_t t = 0; t < triangles_.size(); ++t) {
      const auto &v = triangles_[t];
      const Vec9 ge =
          membrane_gradient(membrane_law(laws, t), triangle_rest_[t],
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

  /** Append the energy Hessian as triplets over 3n DOFs. With `project`,
   *  each membrane element Hessian is clamped to PSD; otherwise it is exact.
   *  Bending always uses the PSD Gauss-Newton hinge Hessian. */
  void hessian_triplets(const Eigen::Matrix3Xd &x,
                        std::vector<Eigen::Triplet<double>> &out,
                        bool project = true, Membranes laws = {}) const {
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
      const Mat9 h = membrane_hessian(membrane_law(laws, t), triangle_rest_[t],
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

  /** Element Hessians into per-element slots, independent per element (one
   *  GPU thread each): triangle t's 9x9 membrane block (column-major) at
   *  `triangle_exact`/`triangle_projected` + 81 t, a PSD version in the
   *  latter (nearest PSD matrix, or with `clamp_compression` the cheaper
   *  compression-clamped Hessian, see membrane_hessian); hinge e's 12x12
   *  Gauss-Newton block at `hinge` + 144 e. Null outputs are skipped. */
  void element_hessians(const Eigen::Matrix3Xd &x, double *triangle_exact,
                        double *triangle_projected, double *hinge,
                        bool clamp_compression = false,
                        Membranes laws = {}) const {
    check(x);
    if (triangle_exact || triangle_projected) {
      for (size_t t = 0; t < triangles_.size(); ++t) {
        const auto &v = triangles_[t];
        const auto &law = membrane_law(laws, t);
        const Mat9 h =
            triangle_exact || !clamp_compression
                ? membrane_hessian(law, triangle_rest_[t], x.col(v[0]),
                                   x.col(v[1]), x.col(v[2]))
                : Mat9::Zero();
        if (triangle_exact) {
          Eigen::Map<Mat9>(triangle_exact + 81 * t) = h;
        }
        if (triangle_projected) {
          Eigen::Map<Mat9>(triangle_projected + 81 * t) =
              clamp_compression
                  ? membrane_hessian(law, triangle_rest_[t], x.col(v[0]),
                                     x.col(v[1]), x.col(v[2]), true)
                  : project_psd<9>(h);
        }
      }
    }
    if (hinge) {
      for (size_t e = 0; e < hinges_.size(); ++e) {
        const auto &v = hinges_[e];
        Eigen::Map<Mat12>(hinge + 144 * e) =
            hinge_hessian(hinge_rest_[e], x.col(v[0]), x.col(v[1]),
                          x.col(v[2]), x.col(v[3]));
      }
    }
  }

  /** Gradient and Hessian block of one vertex, holding all other
   *  vertices fixed: `hessian` is exact for the membrane, `projected` clamps
   *  each membrane contribution to PSD. Bending uses Gauss-Newton in both. */
  void vertex_block(const Eigen::Matrix3Xd &x, int vertex, Vec3 &gradient,
                    Mat3 &hessian, Mat3 &projected, Membranes laws = {}) const {
    gradient.setZero();
    hessian.setZero();
    projected.setZero();
    for (const auto &[t, local] : triangle_incidence_[vertex]) {
      const auto &v = triangles_[t];
      Vec3 g;
      Mat3 h;
      membrane_vertex_block(membrane_law(laws, t), triangle_rest_[t],
                            x.col(v[0]), x.col(v[1]), x.col(v[2]), local, g, h);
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

  /** Energy of the elements incident to one vertex. */
  double vertex_energy(const Eigen::Matrix3Xd &x, int vertex,
                       Membranes laws = {}) const {
    double sum = 0;
    for (const auto &[t, local] : triangle_incidence_[vertex]) {
      const auto &v = triangles_[t];
      sum +=
          deformable::membrane_energy(membrane_law(laws, t), triangle_rest_[t],
                                      x.col(v[0]), x.col(v[1]), x.col(v[2]));
    }
    for (const auto &[e, local] : hinge_incidence_[vertex]) {
      const auto &v = hinges_[e];
      sum += hinge_energy(hinge_rest_[e], x.col(v[0]), x.col(v[1]),
                          x.col(v[2]), x.col(v[3]));
    }
    return sum;
  }

private:
  const StVKMembrane &membrane_law(Membranes laws, size_t t) const {
    if (laws.empty()) {
      return membrane_;
    }
    if (laws.size() != triangles_.size()) {
      throw std::invalid_argument("Membrane count does not match shell");
    }
    return laws[t];
  }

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
