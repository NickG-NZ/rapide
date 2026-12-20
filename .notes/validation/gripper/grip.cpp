// Two force-controlled prismatic jaws on a mirror-symmetric pull test.
// The flat sheet is the symmetry plane. Eliminate the normal unknowns first,
// solve in-plane friction implicitly, then check the full jaw wrenches using
// the production maximal-coordinate integrator.
#include "rapide/deformable/contact.hpp"
#include "rapide/deformable/shell.hpp"
#include "rapide/maximal/backend.hpp"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::deformable;
using V = Eigen::Vector2d;
using M = Eigen::Matrix2d;
using Q = Eigen::Matrix3Xd;
using Triplets = std::vector<Eigen::Triplet<double>>;
using Sparse = Eigen::SparseMatrix<double>;
constexpr double center = .08, half = .005, skin = .001, initial = .0001,
                 mass = .05;

static Model sliders() {
  ModelBuilder b;
  Vec3 l{.03, .05, .01};
  Mat3 inertia = (mass / 12) * (l.squaredNorm() * Mat3::Identity() -
                                l.cwiseProduct(l).asDiagonal().toDenseMatrix());
  for (int s : {1, -1}) {
    Pose mount{{center, 0, s * (half + skin + initial)}};
    auto j = b.add_body(s == 1 ? "top" : "bottom", mass, inertia, mount);
    b.add_joint(JointType::Prismatic, 0, j, mount);
  }
  return b.build();
}

struct Site {
  std::array<int, 3> ids;
  Vec3 w;

  V point(const Q &q) const {
    V p = V::Zero();
    for (int i = 0; i < 3; i++) {
      p += w[i] * q.col(ids[i]).head<2>();
    }
    return p;
  }
};

// C2 regularized Coulomb dissipation. Below eps the magnitude is
// mu*N*(2*r/eps-(r/eps)^2). Above eps the magnitude is exactly mu*N.
struct Friction {
  double e;
  V g;
  M h;

  Friction(V d, double limit, double eps) {
    double r = d.norm();
    if (r < eps) {
      e = limit * r * r / eps * (1 - r / (3 * eps));
      double a = limit * (2 - r / eps) / eps;
      g = a * d;
      h = a * M::Identity();
      if (r > 0) {
        h -= limit / (eps * eps * r) * (d * d.transpose());
      }
    } else {
      e = limit * (r - eps / 3);
      g = limit * d / r;
      h = limit / r * (M::Identity() - d * d.transpose() / (r * r));
    }
  }
};

struct Strip {
  struct Edge {
    int a, b;
    double rest;
  };

  bool textile, nodes, hard;
  int refine, count = 0;
  double dt, mu, smooth, normal = 0;
  TriangleMesh rest;
  Shell shell;
  Model model = sliders();
  maximal::MaximalBackend jaws;
  Q x, v, pred;
  std::vector<Site> sites;
  std::vector<Edge> edges;
  std::vector<int> dof;
  double residual = 0, imbalance = 0, slider_error = 0, angular_error = 0,
         reaction_error = 0;
  int iterations = 0;

  static TriangleMesh grid(int r) {
    auto m = rectangle_sheet(.12, .04, 12 * r, 4 * r);
    m.vertices.row(1).array() -= .02;
    return m;
  }

  static ShellMaterial material(bool oxford) {
    if (!oxford) {
      return {.9, 0, 0, 0};
    }
    constexpr double E = 2904.55425, nu = .3;
    return ShellMaterial{1.76818, E / (2 * (1 + nu)), E * nu / (1 - nu * nu),
                         4.77659e-5}
        .with_shear_modulus(E);
  }

  Strip(const std::string &mode, int hz, double friction, int r)
      : textile(mode.starts_with("oxford")), nodes(mode == "node"),
        hard(mode.ends_with("hard")), refine(r), dt(1. / hz), mu(friction),
        smooth(mode.ends_with("sharp") ? .001 : .01), rest(grid(r)),
        shell(rest, material(textile), Vec3::UnitX()), x(rest.vertices),
        v(Q::Zero(3, x.cols())) {
    jaws.setup(model, {});
    for (int i = 0; i < x.cols(); ++i) {
      dof.push_back(x(0, i) == 0 ? -1 : 2 * count++);
    }
    std::set<std::pair<int, int>> seen;
    for (auto f : rest.triangles) {
      for (int i = 0; i < 3; i++) {
        auto [a, b] = std::minmax(f[i], f[(i + 1) % 3]);
        if (seen.emplace(a, b).second) {
          edges.push_back({a, b, (x.col(a) - x.col(b)).norm()});
        }
      }
    }
  }

  void locate() {
    sites.clear();
    if (nodes) {
      for (int i = 0; i < x.cols(); i++) {
        if (std::abs(x(0, i) - center) <= .015 && std::abs(x(1, i)) <= .025) {
          sites.push_back({{i, i, i}, Vec3::UnitX()});
        }
      }
    } else {
      // Equal-area samples on both jaw faces, mapped to material points
      // once per timestep. No duplicated samples on shared edges.
      for (int i = 0; i < 6 * refine; ++i) {
        for (int j = 0; j < 8 * refine; ++j) {
          V p{center - .015 + .005 * (i + .5) / refine,
              -.02 + .005 * (j + .5) / refine};
          for (auto f : rest.triangles) {
            V a = x.col(f[0]).head<2>();
            M basis;
            basis.col(0) = x.col(f[1]).head<2>() - a;
            basis.col(1) = x.col(f[2]).head<2>() - a;
            if (!(basis.determinant() > 1.e-14)) {
              throw std::runtime_error("inverted face");
            }
            V uv = basis.inverse() * (p - a);
            Vec3 w{1 - uv.sum(), uv.x(), uv.y()};
            if (w.minCoeff() >= -1.e-10) {
              sites.push_back({f, w});
              break;
            }
          }
        }
      }
    }
    if (sites.empty()) {
      throw std::runtime_error("strip left both pads");
    }
  }

  // Scalar Schur elimination for the symmetric, z-only sliders. The
  // compressive contact force returned here also sets the friction budget.
  double close(double drive) {
    const auto &top = jaws.state().bodies[1];
    double a = mass / (dt * dt);
    double free_gap =
        top.pose.position.z() - half - skin + dt * top.velocity.z() + drive / a;
    double gap = free_gap;
    if (nodes && gap < 0) {
      gap = free_gap * a / (a + 2000 * sites.size());
    }
    if (hard) {
      gap = std::max(0., free_gap);
    }
    if (!nodes && !hard && gap < initial) {
      double lo = 0, hi = initial;
      double k = 30000. * sites.size() / (48 * refine * refine);
      for (int i = 0; i < 60; i++) {
        double g = (lo + hi) / 2;
        if (a * (g - free_gap) + k * barrier(g, initial).first < 0) {
          lo = g;
        } else {
          hi = g;
        }
      }
      gap = (lo + hi) / 2;
    }
    normal = a * (gap - free_gap);
    return gap;
  }

  Friction friction(const Site &site, const Q &y) const {
    return Friction(site.point(y) - site.point(x),
                    2 * mu * normal / sites.size(), smooth * dt);
  }

  double evaluate(const Q &y, Q *g = nullptr, Triplets *trip = nullptr) const {
    if (g) {
      g->setZero(3, x.cols());
    }
    auto add = [&](int a, int b, M k) {
      if (dof[a] < 0 || dof[b] < 0) {
        return;
      }
      for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
          trip->emplace_back(dof[a] + i, dof[b] + j, k(i, j));
        }
      }
    };
    double e = 0;
    for (int i = 0; i < x.cols(); i++) {
      if (dof[i] >= 0) {
        double a = shell.masses()[i] / (dt * dt);
        Vec3 d = y.col(i) - pred.col(i);
        e += .5 * a * d.squaredNorm();
        if (g) {
          g->col(i) = a * d;
        }
        if (trip) {
          add(i, i, a * M::Identity());
        }
      }
    }
    if (textile) {
      e += shell.energy(y);
      if (g) {
        *g += shell.gradient(y);
      }
      if (trip) {
        Triplets all;
        shell.hessian_triplets(y, all, true);
        for (auto t : all) {
          int i = dof[t.row() / 3], j = dof[t.col() / 3];
          if (i >= 0 && j >= 0 && t.row() % 3 < 2 && t.col() % 3 < 2) {
            trip->emplace_back(i + t.row() % 3, j + t.col() % 3, t.value());
          }
        }
      }
    } else {
      for (auto [a, b, l] : edges) {
        V d = (y.col(a) - y.col(b)).head<2>();
        double r = d.norm(), ext = r - l;
        e += 150 * ext * ext;
        if (!g) {
          continue;
        }
        V n = d / r;
        g->col(a).head<2>() += 300 * ext * n;
        g->col(b).head<2>() -= 300 * ext * n;
        if (trip) {
          M nn = n * n.transpose();
          M k = 300 * (nn + std::max(0., ext) / r * (M::Identity() - nn));
          add(a, a, k);
          add(b, b, k);
          add(a, b, -k);
          add(b, a, -k);
        }
      }
    }
    for (const auto &s : sites) {
      auto f = friction(s, y);
      e += f.e;
      if (!g) {
        continue;
      }
      for (int i = 0; i < 3; i++) {
        if (s.w[i] != 0) {
          g->col(s.ids[i]).head<2>() += s.w[i] * f.g;
          if (trip) {
            for (int j = 0; j < 3; j++) {
              if (s.w[j] != 0) {
                add(s.ids[i], s.ids[j], s.w[i] * s.w[j] * f.h);
              }
            }
          }
        }
      }
    }
    return e;
  }

  std::array<double, 5> step(double distance, double command) {
    locate();
    double drive = -command - 8 * jaws.state().bodies[1].velocity.z();
    double gap = close(drive);
    pred = x + dt * v;
    Q y = x;
    for (int i = 0; i < x.cols(); i++) {
      if (dof[i] < 0) {
        y(0, i) = -distance;
      }
    }
    Q g;
    for (int it = 0;; it++) {
      Triplets h;
      double e = evaluate(y, &g, &h);
      Eigen::VectorXd rhs(2 * count);
      for (int i = 0; i < x.cols(); i++) {
        if (dof[i] >= 0) {
          rhs.segment<2>(dof[i]) = -g.col(i).head<2>();
        }
      }
      double err = rhs.lpNorm<Eigen::Infinity>();
      if (!g.allFinite() || !std::isfinite(e) || it >= 100) {
        throw std::runtime_error("nonlinear solve");
      }
      if (err < 1e-8) {
        residual = std::max(residual, err);
        break;
      }
      Sparse a(2 * count, 2 * count);
      a.setFromTriplets(h.begin(), h.end());
      Eigen::SimplicialLDLT<Sparse> llt(a);
      if (llt.info() != Eigen::Success || llt.vectorD().minCoeff() <= 0) {
        throw std::runtime_error("factor");
      }
      Eigen::VectorXd d = llt.solve(rhs);
      Q dx = Q::Zero(3, x.cols());
      for (int i = 0; i < x.cols(); i++) {
        if (dof[i] >= 0) {
          dx.col(i).head<2>() = d.segment<2>(dof[i]);
        }
      }
      double step = 1;
      while (evaluate(y + step * dx) > e - 1e-4 * step * rhs.dot(d) + 1e-15) {
        step *= .5;
        if (step < 1e-12) {
          throw std::runtime_error("backtrack");
        }
      }
      y += step * dx;
      ++iterations;
    }
    auto forces = zero_forces(model);
    for (int b : {1, 2}) {
      int sign = b == 1 ? 1 : -1;
      forces[b].force.z() = sign * drive;
      for (auto &site : sites) {
        V t = .5 * friction(site, y).g;
        V p = site.point(y);
        Vec3 arm{p.x() - center, p.y(), -sign * half};
        Vec3 f{t.x(), t.y(), sign * normal / sites.size()};
        forces[b].force += f;
        forces[b].torque += arm.cross(f);
      }
    }
    auto report = jaws.advance(dt, forces, Vec3::Zero());
    if (report.rank != 10 || report.velocity_error > 1e-9) {
      throw std::runtime_error("slider constraints");
    }
    double support = 0, momentum = 0;
    for (int i = 0; i < x.cols(); i++) {
      if (dof[i] < 0) {
        support -= g(0, i);
      } else {
        momentum += shell.masses()[i] * (y(0, i) - pred(0, i)) / (dt * dt);
      }
    }
    double grip =
        (report.constraint_impulses[0] + report.constraint_impulses[5]) / dt;
    imbalance = std::max(imbalance, std::abs(momentum + support - grip));
    for (int b : {1, 2}) {
      auto &body = jaws.state().bodies[b];
      slider_error = std::max(
          {slider_error, report.position_error,
           std::abs(std::abs(body.pose.position.z()) - half - skin - gap)});
      angular_error = std::max(angular_error, report.orientation_error);
      int j = 5 * (b - 1);
      reaction_error = std::max(reaction_error,
                                (report.constraint_impulses.segment<2>(j) / dt +
                                 forces[b].force.head<2>())
                                    .norm());
      if ((report.constraint_impulses.segment<3>(j + 2) / dt + forces[b].torque)
              .norm() > 1e-9) {
        throw std::runtime_error("guide moment");
      }
    }
    v = (y - x) / dt;
    x = y;
    if (slider_error > 1e-9 || angular_error > 1e-9 || reaction_error > 1e-8 ||
        imbalance > 1e-5 || (!nodes && gap < 0) ||
        std::abs(grip) > 2 * mu * normal + 1e-7) {
      throw std::runtime_error("reaction, gap or balance");
    }
    return {normal, support, grip, gap, report.constraint_impulses[3] / dt};
  }
};

void check() {
  for (double r : {0.2, 0.99, 1.01, 3.0}) {
    V d{.8 * r, -.6 * r};
    Friction f(d, 2, 1);
    for (int j = 0; j < 2; j++) {
      V delta = 1e-6 * V::Unit(j);
      Friction hi(d + delta, 2, 1), lo(d - delta, 2, 1);
      if (std::abs((hi.e - lo.e) / 2e-6 - f.g[j]) > 1e-8 ||
          ((hi.g - lo.g) / 2e-6 - f.h.col(j)).norm() > 1e-8) {
        throw std::runtime_error("friction derivatives");
      }
    }
  }
  Strip s("surface", 1000, .5, 1);
  s.locate();
  if (s.sites.size() != 48) {
    throw std::runtime_error("quadrature");
  }
  auto a = s.step(0, 0);
  if (std::abs(a[0]) + std::abs(a[1]) + std::abs(a[2]) > 1e-10) {
    throw std::runtime_error("unloaded");
  }
}

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--test") {
      check();
      return 0;
    }
    if (argc != 6) {
      throw std::invalid_argument("grip mode Hz mu refinement trajectory.bin");
    }
    Strip s(argv[1], std::stoi(argv[2]), std::stod(argv[3]),
            std::stoi(argv[4]));
    std::ofstream out(argv[5], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto write = [&](const double *data, int count) {
      out.write(reinterpret_cast<const char *>(data), count * sizeof(double));
    };
    double time, distance, command;
    while (std::cin >> time >> distance >> command) {
      auto start = std::chrono::steady_clock::now();
      auto result = s.step(distance, command);
      double elapsed = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
      write(&time, 1);
      write(&distance, 1);
      write(&command, 1);
      for (int i : {1, 2}) {
        const auto &p = s.jaws.state().bodies[i].pose;
        write(p.position.data(), 3);
        write(p.orientation.coeffs().data(), 4);
      }
      for (int i : {1, 2}) {
        const auto &b = s.jaws.state().bodies[i];
        write(b.velocity.data(), 3);
        write(b.omega.data(), 3);
      }
      write(s.x.data(), s.x.size());
      write(s.v.data(), s.v.size());
      write(&elapsed, 1);
      write(result.data(), 5);
    }
    std::cout << s.iterations << " " << s.residual << " " << s.imbalance << " "
              << s.slider_error << " " << s.angular_error << " "
              << s.reaction_error << "\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
