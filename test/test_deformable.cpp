#include "rapide/deformable/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>

using namespace rapide;
using namespace rapide::deformable;
using Catch::Approx;

namespace {

Eigen::Matrix3Xd perturbed(const Eigen::Matrix3Xd &x, double amount,
                           unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-amount, amount);
  Eigen::Matrix3Xd y = x;
  for (int i = 0; i < y.size(); ++i) {
    y.data()[i] += u(rng);
  }
  return y;
}

ShellMaterial cloth() {
  // Light woven fabric: membrane much stiffer than bending.
  return {.15, 2000, 500, 2e-5};
}

} // namespace

TEST_CASE("Hinge stencils cover interior edges with consistent orientation") {
  const auto mesh = rectangle_sheet(1, 1, 3, 2);
  const auto hinges = hinge_stencils(mesh);
  // 3x2 grid: 12 triangles, 3*3 + 4*2 + 6 = 23 edges, 10 on the boundary.
  REQUIRE(hinges.size() == 13);
  for (const auto &h : hinges) {
    REQUIRE(dihedral_angle(mesh.vertices.col(h[0]), mesh.vertices.col(h[1]),
                           mesh.vertices.col(h[2]),
                           mesh.vertices.col(h[3])) == Approx(0).margin(1e-12));
  }
  auto bad = mesh;
  std::swap(bad.triangles[0][0], bad.triangles[0][1]);
  REQUIRE_THROWS(hinge_stencils(bad));
}

TEST_CASE("Equilateral sheets have unit-ratio edges and consistent normals") {
  const auto mesh = equilateral_sheet(1, 1, .1);
  for (const auto &t : mesh.triangles) {
    const Vec3 a = mesh.vertices.col(t[0]), b = mesh.vertices.col(t[1]),
               c = mesh.vertices.col(t[2]);
    REQUIRE((b - a).norm() == Approx(.1));
    REQUIRE((c - b).norm() == Approx(.1));
    REQUIRE((a - c).norm() == Approx(.1));
    REQUIRE((b - a).cross(c - a).z() > 0);
  }
  REQUIRE_NOTHROW(hinge_stencils(mesh));
}

TEST_CASE("Element gradients and Hessians match finite differences") {
  const StVKMembrane membrane{1.3, .7};
  const Vec3 r0{0, 0, 0}, r1{1, .1, 0}, r2{.3, .9, 0};
  const auto rest = triangle_rest(r0, r1, r2);
  Vec9 x;
  x << .1, -.05, .2, 1.3, .2, -.1, .2, 1.1, .3;
  const auto energy = [&](const Vec9 &y) {
    return membrane_energy(membrane, rest, y.segment<3>(0), y.segment<3>(3),
                           y.segment<3>(6));
  };
  const auto gradient = [&](const Vec9 &y) {
    return membrane_gradient(membrane, rest, y.segment<3>(0), y.segment<3>(3),
                             y.segment<3>(6));
  };
  const double h = 1e-6;
  const Vec9 g = gradient(x);
  const Mat9 hess = membrane_hessian(membrane, rest, x.segment<3>(0),
                                     x.segment<3>(3), x.segment<3>(6));
  for (int i = 0; i < 9; ++i) {
    Vec9 p = x, q = x;
    p(i) += h;
    q(i) -= h;
    REQUIRE(g(i) == Approx((energy(p) - energy(q)) / (2 * h)).epsilon(1e-6));
    const Vec9 column = (gradient(p) - gradient(q)) / (2 * h);
    REQUIRE((hess.col(i) - column).norm() < 1e-6 * (1 + column.norm()));
  }
  for (int vertex = 0; vertex < 3; ++vertex) {
    Vec3 gv;
    Mat3 hv;
    membrane_vertex_block(membrane, rest, x.segment<3>(0), x.segment<3>(3),
                          x.segment<3>(6), vertex, gv, hv);
    REQUIRE(gv.isApprox(g.segment<3>(3 * vertex)));
    REQUIRE(hv.isApprox(hess.block<3, 3>(3 * vertex, 3 * vertex)));
  }

  Vec12 y;
  y << 0, 0, 0, 1, .1, .05, .4, .9, .3, .5, -.8, .4;
  const auto angle = [&](const Vec12 &z) {
    return dihedral_angle(z.segment<3>(0), z.segment<3>(3), z.segment<3>(6),
                          z.segment<3>(9));
  };
  const Vec12 ga = dihedral_angle_gradient(y.segment<3>(0), y.segment<3>(3),
                                           y.segment<3>(6), y.segment<3>(9));
  for (int i = 0; i < 12; ++i) {
    Vec12 p = y, q = y;
    p(i) += h;
    q(i) -= h;
    REQUIRE(ga(i) ==
            Approx((angle(p) - angle(q)) / (2 * h)).epsilon(1e-6).margin(1e-9));
  }
}

TEST_CASE("Dihedral angle sign and wrapping") {
  const Vec3 x0{0, 0, 0}, x1{1, 0, 0}, x2{.5, 1, 0};
  for (double fold : {.3, -.3, 2.5, -2.5}) {
    const Vec3 x3{.5, -std::cos(fold), std::sin(fold)};
    REQUIRE(std::abs(dihedral_angle(x0, x1, x2, x3)) == Approx(std::abs(fold)));
  }
  REQUIRE(wrap_angle(3 * M_PI / 2) == Approx(-M_PI / 2));
}

TEST_CASE("Uniform stretch matches the analytic StVK energy") {
  const auto mesh = rectangle_sheet(2, 1, 4, 3);
  const auto material = cloth();
  const Shell shell(mesh, material);
  const double s = 1.1;
  Eigen::Matrix3Xd x = mesh.vertices;
  x.row(0) *= s;
  const double e11 = .5 * (s * s - 1);
  const double density =
      material.stretch_mu * e11 * e11 + .5 * material.stretch_lambda * e11 * e11;
  REQUIRE(shell.energy(x) == Approx(2 * density));
  REQUIRE(shell.bending_energy(x) == Approx(0).margin(1e-14));
  REQUIRE(shell.masses().sum() == Approx(2 * material.area_density));
}

TEST_CASE("Shell energy is invariant under rigid motion") {
  const auto mesh = rectangle_sheet(1, .8, 5, 4);
  const Shell shell(mesh, cloth());
  const Eigen::Matrix3Xd x = perturbed(mesh.vertices, .05, 3);
  const Mat3 rotation =
      Eigen::AngleAxisd(.7, Vec3{1, 2, -.5}.normalized()).toRotationMatrix();
  const Eigen::Matrix3Xd y = (rotation * x).colwise() + Vec3{.3, -1, 2};
  REQUIRE(shell.energy(y) == Approx(shell.energy(x)).epsilon(1e-10));
  REQUIRE(shell.energy(mesh.vertices) == Approx(0).margin(1e-14));
  // Internal forces carry no net force or torque.
  const Eigen::Matrix3Xd g = shell.gradient(x);
  REQUIRE(g.rowwise().sum().norm() < 1e-9 * g.norm());
  Vec3 torque = Vec3::Zero();
  for (int i = 0; i < x.cols(); ++i) {
    torque += x.col(i).cross(Vec3(g.col(i)));
  }
  REQUIRE(torque.norm() < 1e-9 * g.norm());
}

TEST_CASE("Assembled shell gradient matches finite differences") {
  const auto mesh = equilateral_sheet(.5, .5, .1);
  const Shell shell(mesh, cloth());
  const Eigen::Matrix3Xd x = perturbed(mesh.vertices, .02, 7);
  const Eigen::Matrix3Xd g = shell.gradient(x);
  const double h = 1e-7;
  for (int i = 0; i < x.size(); i += 5) {
    Eigen::Matrix3Xd p = x, q = x;
    p.data()[i] += h;
    q.data()[i] -= h;
    REQUIRE(g.data()[i] == Approx((shell.energy(p) - shell.energy(q)) / (2 * h))
                               .epsilon(1e-5)
                               .margin(1e-8));
  }
}

TEST_CASE("Cylindrical bending matches Kirchhoff plate energy") {
  // On equilateral meshes the hinge energy approaches D/2 k^2 per area.
  const double radius = .5, bending = 1e-3;
  double previous_error = 1;
  for (double spacing : {.04, .02}) {
    const auto mesh = equilateral_sheet(1, 1, spacing);
    const Shell shell(mesh, {1, 1, 1, bending});
    Eigen::Matrix3Xd x(3, mesh.vertex_count());
    for (int i = 0; i < x.cols(); ++i) {
      const double u = mesh.vertices(0, i), w = mesh.vertices(1, i);
      x.col(i) = Vec3{radius * std::sin(u / radius), w,
                      radius * (1 - std::cos(u / radius))};
    }
    double area = 0;
    for (const auto &rest : shell.triangle_rests()) {
      area += rest.area;
    }
    const double expected = .5 * bending / (radius * radius) * area;
    const double error =
        std::abs(shell.bending_energy(x) - expected) / expected;
    // Boundary edges lack hinges, so the error shrinks with the spacing.
    REQUIRE(error < 2.5 * spacing);
    REQUIRE(error < previous_error);
    previous_error = error;
  }
}

TEST_CASE("Free fall preserves linear momentum under internal forces") {
  const auto mesh = rectangle_sheet(.4, .3, 6, 5);
  for (auto solver : {ShellSolver::Newton, ShellSolver::BlockDescent}) {
    ShellOptions options;
    options.solver = solver;
    // Block descent converges slowly on this stiff, randomly strained sheet;
    // the residual-based bound below still checks it exactly.
    options.velocity_tolerance = solver == ShellSolver::Newton ? 1e-7 : 1e-5;
    ShellSimulator sim(Shell(mesh, cloth()), perturbed(mesh.vertices, .01, 11),
                       options);
    Eigen::Matrix3Xd velocity(3, mesh.vertex_count());
    velocity.colwise() = Vec3{.2, -.1, .5};
    sim.set_velocities(velocity);
    const auto &m = sim.shell().masses();
    const double mass = m.sum();
    const auto momentum = [&] { return Vec3(sim.velocities() * m); };
    const Vec3 initial = momentum();
    const double dt = 1e-2;
    double bound = 0;
    for (int k = 1; k <= 10; ++k) {
      const auto report = sim.step(dt);
      REQUIRE(report.converged);
      // Unconverged residual forces are the only source of momentum error.
      bound += m.size() * report.force_residual * dt;
      const Vec3 expected = initial + mass * sim.gravity * dt * k;
      REQUIRE((momentum() - expected).norm() <= bound + 1e-12);
      if (solver == ShellSolver::Newton) {
        REQUIRE((momentum() - expected).norm() < 1e-9 * mass);
      }
    }
  }
}

TEST_CASE("Block descent and Newton-CG reach the Newton solution") {
  // A sheet hanging from its top edge with a sideways gust stays in tension,
  // so the step has a unique nearby minimizer for both solvers to find.
  const auto mesh = equilateral_sheet(.3, .3, .05);
  const double top = mesh.vertices.row(1).maxCoeff();
  Eigen::Matrix3Xd x0(3, mesh.vertex_count());
  for (int i = 0; i < x0.cols(); ++i) {
    x0.col(i) = Vec3{mesh.vertices(0, i), 0, mesh.vertices(1, i) - top};
  }
  Eigen::Matrix3Xd gust = Eigen::Matrix3Xd::Zero(3, x0.cols());
  gust.row(1).setConstant(.5);
  Eigen::Matrix3Xd result[4];
  int sweeps[4] = {};
  for (int index = 0; index < 4; ++index) {
    ShellOptions options;
    options.solver = index == 3   ? ShellSolver::NewtonCG
                     : index != 0 ? ShellSolver::BlockDescent
                                  : ShellSolver::Newton;
    options.cg_relative_tolerance = 1e-6;
    options.chebyshev_rho = index == 2 ? .999 : 0;
    options.velocity_tolerance = 1e-10;
    ShellSimulator sim(Shell(mesh, cloth()), x0, options);
    for (int i = 0; i < x0.cols(); ++i) {
      if (x0(2, i) > -1e-9) {
        sim.pin(i);
      }
    }
    sim.set_velocities(gust);
    const auto report = sim.step(1. / 60);
    REQUIRE(report.converged);
    REQUIRE(report.force_residual < 1e-7);
    result[index] = sim.positions();
    sweeps[index] = report.iterations;
  }
  REQUIRE((result[0] - result[1]).cwiseAbs().maxCoeff() < 1e-8);
  REQUIRE((result[0] - result[2]).cwiseAbs().maxCoeff() < 1e-8);
  REQUIRE((result[0] - result[3]).cwiseAbs().maxCoeff() < 1e-8);
  // Chebyshev acceleration (with restarts) needs far fewer sweeps.
  REQUIRE(sweeps[2] * 5 < sweeps[1]);
}

TEST_CASE("Vertex coloring separates every element stencil") {
  const auto mesh = equilateral_sheet(.5, .4, .05);
  const Shell shell(mesh, cloth());
  std::vector<int> color(shell.vertex_count(), -1);
  int count = 0;
  for (size_t c = 0; c < shell.colors().size(); ++c) {
    for (int v : shell.colors()[c]) {
      color[v] = static_cast<int>(c);
      ++count;
    }
  }
  REQUIRE(count == shell.vertex_count());
  for (const auto &h : shell.hinges()) {
    for (int a = 0; a < 4; ++a) {
      for (int b = a + 1; b < 4; ++b) {
        REQUIRE(color[h[a]] != color[h[b]]);
      }
    }
  }
}

TEST_CASE("Hanging cloth is stable at large timesteps and comes to rest") {
  const auto mesh = rectangle_sheet(.5, .5, 10, 10);
  ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices);
  sim.pin(10 * 11);      // (0, 0.5)
  sim.pin(10 * 11 + 10); // (0.5, 0.5)
  for (int k = 0; k < 300; ++k) {
    const auto report = sim.step(1. / 30);
    REQUIRE(report.converged);
    REQUIRE(report.iterations < 25);
  }
  REQUIRE(sim.velocities().cwiseAbs().maxCoeff() < 5e-2);
  REQUIRE(sim.positions().row(2).minCoeff() < -.3);
  // The final state is near the static equilibrium.
  ShellSimulator equilibrium = sim;
  const auto report = equilibrium.solve_static();
  REQUIRE(report.converged);
  REQUIRE((equilibrium.positions() - sim.positions()).cwiseAbs().maxCoeff() <
          2e-2);
}

TEST_CASE("Clamped plate under gravity matches cylindrical bending theory") {
  // Wide plate clamped along y = 0: small-deflection tip displacement
  // q L^4 / (8 D) with q = rho t g. Pinning the first two rows clamps the
  // slope; the discrete clamp line sits between half a row and one row in,
  // so the error against a one-row clamp is first order in the spacing.
  const auto material = ShellMaterial::plate(2e8, 1. / 3, 1e-3, 1000);
  double previous_error = 0;
  for (double spacing : {.01, .005}) {
    const auto mesh = equilateral_sheet(.4, .1, spacing);
    ShellSimulator sim(Shell(mesh, material), mesh.vertices);
    const double row = spacing * std::sqrt(3.) / 2;
    double tip = 0;
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      if (mesh.vertices(1, i) < 1.5 * row) {
        sim.pin(i);
      }
      tip = std::max(tip, mesh.vertices(1, i));
    }
    const auto report = sim.solve_static();
    REQUIRE(report.converged);
    REQUIRE(report.iterations < 20);
    const auto theory = [&](double length) {
      return material.area_density * 9.81 * std::pow(length, 4) /
             (8 * material.bending_stiffness);
    };
    double deflection = 0;
    int samples = 0;
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      // Sample the middle, away from anticlastic free-edge effects.
      if (mesh.vertices(1, i) == tip &&
          std::abs(mesh.vertices(0, i) - .2) < .02) {
        deflection += -sim.positions()(2, i);
        ++samples;
      }
    }
    REQUIRE(samples > 0);
    deflection /= samples;
    INFO("spacing " << spacing << " deflection " << deflection);
    REQUIRE(deflection == Approx(theory(tip - row / 2)).epsilon(.01));
    const double error = deflection / theory(tip - row) - 1;
    REQUIRE(error > 0);
    if (previous_error > 0) {
      REQUIRE(previous_error / error == Approx(2).epsilon(.15));
    }
    previous_error = error;
  }
}
