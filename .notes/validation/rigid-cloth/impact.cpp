// CPU research executable, one free sphere against a fixed-rim sheet.
// All free translations share a single nonlinear incremental potential.
// A normal impulse through the center cannot spin a frictionless sphere.
#include "rapide/deformable/contact.hpp"
#include "rapide/deformable/shell.hpp"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::deformable;
using Positions = Eigen::Matrix3Xd;
using Sparse = Eigen::SparseMatrix<double>;
using Triplets = std::vector<Eigen::Triplet<double>>;
using Face = std::array<int, 3>;
using Stencil = std::array<Vec3, 4>;
constexpr double radius = .071; // 70 mm sphere plus 1 mm cloth contact offset
constexpr double stiffness = 20000., activation = .0005;
constexpr auto kind = PairKind::PointTriangle;

struct Problem {
  Shell sheet;
  Positions x, v, pred;
  Eigen::VectorXd mass;
  int ball, count = 0;
  double dt;
  bool surface, springs, guarded;

  struct Edge {
    int a, b;
    double rest;
  };

  std::vector<Edge> edges;
  std::vector<int> dof;
  int solves = 0, projections = 0;
  double worst = 0, balance = 0;

  static TriangleMesh mesh(int n) {
    auto m = rectangle_sheet(.4, .4, n, n);
    m.vertices.colwise() -= Vec3{.2, .2, 0};
    return m;
  }

  static Shell make_shell(int n, bool textile) {
    const auto m = mesh(n);
    if (!textile) {
      return Shell(m, {.9, 0, 0, 0});
    }
    constexpr double E = 2904.55425, nu = .3;
    ShellMaterial oxford{1.76818, E / (2 * (1 + nu)), E * nu / (1 - nu * nu),
                         4.77659e-5};
    return Shell(m, oxford.with_shear_modulus(E), Vec3::UnitX());
  }

  Problem(int n, int hz, std::string mode)
      : sheet(make_shell(n, mode == "shell")), ball(sheet.vertex_count()),
        dt(1. / hz), surface(mode != "node"), springs(mode != "shell"),
        guarded(mode == "surface" || mode == "shell") {
    x.resize(3, ball + 1);
    x.leftCols(ball) = mesh(n).vertices;
    x.col(ball) = Vec3{0, 0, .091};
    v = Positions::Zero(3, ball + 1);
    v(2, ball) = -1;
    mass.resize(ball + 1);
    mass.head(ball) = sheet.masses();
    mass(ball) = .1;
    for (int i = 0; i <= ball; ++i) {
      dof.push_back(i == ball || x.col(i).cwiseAbs().maxCoeff() < .1999
                        ? 3 * count++
                        : -1);
    }
    std::set<std::pair<int, int>> seen;
    for (const auto &t : sheet.triangles()) {
      for (int k = 0; k < 3; k++) {
        auto [a, b] = std::minmax(t[k], t[(k + 1) % 3]);
        if (seen.emplace(a, b).second) {
          edges.push_back({a, b, (x.col(a) - x.col(b)).norm()});
        }
      }
    }
  }

  Stencil stencil(const Positions &y, const Face &f) const {
    return {y.col(ball), y.col(f[0]), y.col(f[1]), y.col(f[2])};
  }

  // Each triangle point is a convex combination of its vertices. Over a
  // linear segment the largest relative vertex speed bounds gap closure.
  // Certify both search paths and the straight accepted timestep.
  bool clear(const Positions &y, const Positions &z) const {
    for (const auto &f : sheet.triangles()) {
      auto p = stencil(y, f);
      const auto end = stencil(z, f);
      Stencil dx;
      double speed = 0;
      for (int k = 0; k < 4; ++k) {
        dx[k] = end[k] - p[k];
        speed = std::max(speed, (dx[0] - dx[k]).norm());
      }
      double remaining = 1;
      for (int k = 0;; ++k) {
        const double gap = std::sqrt(squared_distance(kind, p)) - radius;
        if (!(gap > 1e-12) || k >= 256) {
          return false;
        }
        if (gap > speed * remaining + 1e-12) {
          break;
        }
        const double a = .9 * gap / speed;
        for (int j = 0; j < 4; ++j) {
          p[j] += a * dx[j];
        }
        remaining -= a;
      }
    }
    return true;
  }

  // Potential, full force residual (including reactions) and free Hessian.
  double evaluate(const Positions &y, Positions *grad = nullptr,
                  Triplets *h = nullptr, bool project = false) const {
    double value = 0;
    if (grad) {
      grad->setZero(3, ball + 1);
    }
    auto add = [&](int i, int j, const Mat3 &m) {
      if (dof[i] < 0 || dof[j] < 0) {
        return;
      }
      for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
          h->emplace_back(dof[i] + a, dof[j] + b, m(a, b));
        }
      }
    };
    for (int i = 0; i <= ball; i++) {
      const double w = mass(i) / (dt * dt);
      const Vec3 d = y.col(i) - pred.col(i);
      value += .5 * w * d.squaredNorm();
      if (grad) {
        grad->col(i) = w * d;
      }
      if (h) {
        add(i, i, w * Mat3::Identity());
      }
    }
    if (!springs) {
      const Positions cloth = y.leftCols(ball);
      value += sheet.energy(cloth);
      if (grad) {
        grad->leftCols(ball) += sheet.gradient(cloth);
      }
      if (h) {
        Triplets all;
        sheet.hessian_triplets(cloth, all, project);
        for (const auto &e : all) {
          int i = dof[e.row() / 3], j = dof[e.col() / 3];
          if (i >= 0 && j >= 0) {
            h->emplace_back(i + e.row() % 3, j + e.col() % 3, e.value());
          }
        }
      }
    }
    auto radial = [&](int i, int j, double rest, double k, bool unilateral) {
      const Vec3 d = y.col(i) - y.col(j);
      const double r = d.norm(), gap = r - rest;
      if (unilateral && gap >= 0) {
        return;
      }
      value += .5 * k * gap * gap;
      if (!grad) {
        return;
      }
      const Vec3 n = d / r;
      grad->col(i) += k * gap * n;
      grad->col(j) -= k * gap * n;
      if (h) {
        const Mat3 nn = n * n.transpose();
        const Mat3 block = k * (nn + (project ? std::max(0., gap) : gap) / r *
                                         (Mat3::Identity() - nn));
        add(i, i, block);
        add(j, j, block);
        add(i, j, -block);
        add(j, i, -block);
      }
    };
    if (springs) {
      for (auto e : edges) {
        radial(e.a, e.b, e.rest, 300., false);
      }
    }
    if (!surface) {
      for (int i = 0; i < ball; ++i) {
        radial(ball, i, radius, stiffness, true);
      }
      return value;
    }
    for (const auto &f : sheet.triangles()) {
      const Stencil p = stencil(y, f);
      const double r = std::sqrt(squared_distance(kind, p));
      if (r >= radius + (guarded ? activation : 0.)) {
        continue;
      }
      if (!(r > (guarded ? radius : 0.))) {
        return INFINITY;
      }
      // Apply the log barrier to radial gap in meters.
      const double gap = r - radius;
      const auto b =
          guarded ? barrier(gap, activation) : Barrier{.5 * gap * gap, gap, 1};
      value += stiffness * b.value;
      if (!grad) {
        continue;
      }
      const auto s = squared_distance_jet(kind, p);
      const Vec12 normal = s.g / (2 * r);
      const std::array<int, 4> ids{ball, f[0], f[1], f[2]};
      for (int i = 0; i < 4; ++i) {
        grad->col(ids[i]) += stiffness * b.first * normal.segment<3>(3 * i);
      }
      if (h) {
        const Mat12 nn = normal * normal.transpose();
        Mat12 block = stiffness * b.second * nn;
        if (!project) {
          block += stiffness * b.first / (2 * r) * (s.h - 2 * nn);
        }
        for (int i = 0; i < 4; ++i) {
          for (int j = 0; j < 4; ++j) {
            add(ids[i], ids[j], block.block<3, 3>(3 * i, 3 * j));
          }
        }
      }
    }
    return value;
  }

  void step() {
    pred = x + dt * v;
    Positions y = (!guarded || clear(x, pred)) ? pred : x;
    for (int it = 0; it < 80; ++it) {
      Positions g;
      Eigen::VectorXd rhs(3 * count);
      Eigen::SimplicialLDLT<Sparse> factor;
      double energy = 0;
      for (bool psd : {false, true}) {
        Triplets h;
        energy = evaluate(y, &g, &h, psd);
        for (int i = 0; i <= ball; ++i) {
          if (dof[i] >= 0) {
            rhs.segment<3>(dof[i]) = -g.col(i);
          }
        }
        const double residual = rhs.lpNorm<Eigen::Infinity>();
        if (!g.allFinite() || !std::isfinite(energy)) {
          throw std::runtime_error("nonfinite solve");
        }
        if (residual < 1e-7) {
          if (guarded && !clear(x, y)) {
            throw std::runtime_error("uncertified step");
          }
          worst = std::max(worst, residual);
          Vec3 sum = g.rowwise().sum();
          for (int i = 0; i <= ball; ++i) {
            sum -= mass(i) / (dt * dt) * (y.col(i) - pred.col(i));
          }
          balance = std::max(balance, sum.norm());
          v = (y - x) / dt;
          x = y;
          return;
        }
        Sparse a(3 * count, 3 * count);
        a.setFromTriplets(h.begin(), h.end());
        factor.compute(a);
        if (factor.info() == Eigen::Success &&
            factor.vectorD().minCoeff() > 0) {
          break;
        }
        if (psd) {
          throw std::runtime_error("factorization");
        }
        ++projections;
      }
      ++solves;
      const Eigen::VectorXd delta = factor.solve(rhs);
      Positions dx = Positions::Zero(3, ball + 1);
      for (int i = 0; i <= ball; ++i) {
        if (dof[i] >= 0) {
          dx.col(i) = delta.segment<3>(dof[i]);
        }
      }
      double a = 1;
      const double descent = delta.dot(rhs);
      for (;; a *= .5) {
        if (a < 1e-12) {
          throw std::runtime_error("line search");
        }
        const Positions z = y + a * dx;
        if (guarded && !clear(y, z)) {
          continue;
        }
        if (evaluate(z) <= energy - 1e-4 * a * descent + 1e-15) {
          y = z;
          break;
        }
      }
    }
    throw std::runtime_error("iteration limit");
  }

  void write(std::ofstream &stream) const {
    // Same layout as newton_runs.py. Angular velocity is identically zero.
    const Vec3 zero = Vec3::Zero();
    auto emit = [&](const double *ptr, int size) {
      stream.write(reinterpret_cast<const char *>(ptr), size * sizeof(double));
    };
    emit(x.col(ball).data(), 3);
    emit(v.col(ball).data(), 3);
    emit(zero.data(), 3);
    emit(x.data(), 3 * ball);
    emit(v.data(), 3 * ball);
  }
};

void check() {
  // Non-symmetric witness in a face interior. The barrier, including its
  // rigid-soft cross blocks, must differentiate the exact same potential.
  for (auto mode : {"surface", "triangle", "node"}) {
    Problem p(9, 960, mode);
    const auto initial = p.x;
    auto y = initial;
    y.col(p.ball) = Vec3{.004, -.008, radius + (p.guarded ? .00025 : -.00025)};
    if (!p.surface) {
      y.col(p.ball) = Vec3{.2 / 9, .2 / 9, radius - .00025};
    }
    p.pred = y;
    Positions g;
    Triplets h;
    p.evaluate(y, &g, &h);
    Sparse a(3 * p.count, 3 * p.count);
    a.setFromTriplets(h.begin(), h.end());
    auto free = [&](const Positions &m) {
      Eigen::VectorXd v(3 * p.count);
      for (int i = 0; i <= p.ball; ++i) {
        if (p.dof[i] >= 0) {
          v.segment<3>(p.dof[i]) = m.col(i);
        }
      }
      return v;
    };
    if (g.col(p.ball).norm() < .01 || g.rowwise().sum().norm() > 1e-10) {
      throw std::runtime_error("opposite reaction");
    }
    Vec3 torque = Vec3::Zero();
    for (int i = 0; i <= p.ball; i++) {
      torque += y.col(i).cross(Vec3(g.col(i)));
    }
    if (torque.norm() > 1e-10) {
      throw std::runtime_error("torque");
    }
    for (int trial = 0; trial < 10; trial++) {
      Positions d = Positions::Random(3, p.ball + 1);
      for (int i = 0; i <= p.ball; i++) {
        if (p.dof[i] < 0) {
          d.col(i).setZero();
        }
      }
      Positions gp, gm;
      constexpr double eps = 1e-8;
      double ep = p.evaluate(y + eps * d, &gp),
             em = p.evaluate(y - eps * d, &gm);
      const Eigen::VectorXd hv = a * free(d);
      if (std::abs((ep - em) / (2 * eps) - free(d).dot(free(g))) > 2e-6 ||
          ((free(gp) - free(gm)) / (2 * eps) - hv).norm() > 1e-6 * hv.norm()) {
        throw std::runtime_error("directional derivatives");
      }
    }
    auto end = initial;
    end(2, p.ball) = -.091;
    if (p.clear(initial, end) || !p.clear(initial, initial)) {
      throw std::runtime_error("swept gap");
    }
  }
  std::cout << "contact checks passed\n";
}

int main(int argc, char **argv) {
  int t = 0;
  try {
    if (argc == 2 && std::string(argv[1]) == "--test") {
      check();
      return 0;
    }
    if (argc != 6) {
      throw std::invalid_argument(
          "impact node|triangle|surface|shell cells Hz steps output");
    }
    const std::string mode = argv[1];
    const int n = std::stoi(argv[2]), hz = std::stoi(argv[3]),
              steps = std::stoi(argv[4]);
    if ((mode != "node" && mode != "surface" && mode != "shell" &&
         mode != "triangle") ||
        n < 2 || hz <= 0 || steps <= 0) {
      throw std::invalid_argument("invalid scene");
    }
    Problem p(n, hz, mode);
    std::ofstream stream(argv[5], std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    p.write(stream);
    double elapsed = 0;
    for (; t < steps; ++t) {
      const auto start = std::chrono::steady_clock::now();
      p.step();
      elapsed += std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count();
      p.write(stream);
    }
    std::cout << std::setprecision(12) << elapsed << ' ' << p.solves << ' '
              << p.projections << ' ' << p.worst << ' ' << p.balance << '\n';
  } catch (const std::exception &e) {
    std::cerr << "step " << t << ": " << e.what() << '\n';
    return 1;
  }
}
