#include "rapide/deformable/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>

using namespace rapide;
using namespace rapide::deformable;
using Catch::Approx;

namespace {

std::array<Vec3, 4> random_stencil(std::mt19937 &rng) {
  std::uniform_real_distribution<double> u(-1, 1);
  std::array<Vec3, 4> x;
  for (auto &p : x) {
    p = Vec3{u(rng), u(rng), u(rng)};
  }
  return x;
}

/** Brute-force squared distance by dense sampling of both primitives. */
double sampled_squared(PairKind kind, const std::array<Vec3, 4> &x) {
  const int n = 200;
  double best = std::numeric_limits<double>::infinity();
  for (int i = 0; i <= n; ++i) {
    for (int j = 0; j <= n; ++j) {
      const double s = double(i) / n, t = double(j) / n;
      if (kind == PairKind::PointTriangle) {
        if (s + t > 1) {
          continue;
        }
        const Vec3 q = x[1] + s * (x[2] - x[1]) + t * (x[3] - x[1]);
        best = std::min(best, (x[0] - q).squaredNorm());
      } else {
        const Vec3 p = x[0] + s * (x[1] - x[0]);
        const Vec3 q = x[2] + t * (x[3] - x[2]);
        best = std::min(best, (p - q).squaredNorm());
      }
    }
  }
  return best;
}

ShellMaterial cloth() { return {.15, 2000, 500, 2e-5}; }

} // namespace

TEST_CASE("Classified squared distances match brute-force sampling") {
  std::mt19937 rng(1);
  for (auto kind : {PairKind::PointTriangle, PairKind::EdgeEdge}) {
    for (int trial = 0; trial < 200; ++trial) {
      const auto x = random_stencil(rng);
      const double exact = squared_distance(kind, x);
      const double sampled = sampled_squared(kind, x);
      // Sampling only overestimates, by at most O(spacing) in distance.
      REQUIRE(exact <= sampled + 1e-12);
      REQUIRE(std::sqrt(sampled) - std::sqrt(exact) < 2e-2);
    }
  }
}

TEST_CASE("Squared-distance jets match finite differences in every region") {
  std::mt19937 rng(2);
  const double h = 1e-6;
  int checked = 0;
  for (auto kind : {PairKind::PointTriangle, PairKind::EdgeEdge}) {
    for (int trial = 0; trial < 300; ++trial) {
      const auto x = random_stencil(rng);
      const Jet jet = squared_distance_jet(kind, x);
      REQUIRE(jet.v == Approx(squared_distance(kind, x)));
      const auto type = classify(kind, x);
      bool stable = true;
      Vec12 fd_gradient;
      Mat12 fd_hessian;
      for (int i = 0; i < 12; ++i) {
        auto p = x, q = x;
        p[i / 3](i % 3) += h;
        q[i / 3](i % 3) -= h;
        // Skip samples straddling a region boundary (C1, not C2, there).
        const auto tp = classify(kind, p), tq = classify(kind, q);
        if (tp.kind != type.kind || tq.kind != type.kind ||
            tp.points != type.points || tq.points != type.points) {
          stable = false;
          break;
        }
        fd_gradient(i) =
            (squared_distance(kind, p) - squared_distance(kind, q)) / (2 * h);
        fd_hessian.col(i) =
            (squared_distance_jet(kind, p).g - squared_distance_jet(kind, q).g) /
            (2 * h);
      }
      if (!stable) {
        continue;
      }
      ++checked;
      REQUIRE((jet.g - fd_gradient).norm() < 1e-6 * (1 + jet.g.norm()));
      REQUIRE((jet.h - fd_hessian).norm() < 1e-5 * (1 + jet.h.norm()));
    }
  }
  REQUIRE(checked > 400);
}

TEST_CASE("Barrier derivatives and support") {
  const double s_hat = 4e-6;
  REQUIRE(barrier(s_hat, s_hat).value == 0);
  REQUIRE(barrier(2 * s_hat, s_hat).first == 0);
  REQUIRE(std::isinf(barrier(0, s_hat).value));
  for (double s : {1e-8, 1e-7, 1e-6, 3e-6}) {
    const double h = 1e-6 * s;
    const auto b = barrier(s, s_hat);
    REQUIRE(b.value > 0);
    REQUIRE(b.first < 0);
    REQUIRE(b.second > 0);
    REQUIRE(b.first == Approx((barrier(s + h, s_hat).value -
                               barrier(s - h, s_hat).value) /
                              (2 * h))
                           .epsilon(1e-5));
    REQUIRE(b.second == Approx((barrier(s + h, s_hat).first -
                                barrier(s - h, s_hat).first) /
                               (2 * h))
                            .epsilon(1e-5));
  }
}

TEST_CASE("Additive CCD stops before contact and allows separating motion") {
  const std::array<Vec3, 4> triangle{Vec3{.2, .2, 1}, Vec3{0, 0, 0},
                                     Vec3{1, 0, 0}, Vec3{0, 1, 0}};
  // The point would pass through the triangle halfway along the motion.
  const std::array<Vec3, 4> through{Vec3{0, 0, -2}, Vec3::Zero(), Vec3::Zero(),
                                    Vec3::Zero()};
  const double t = additive_ccd(PairKind::PointTriangle, triangle, through);
  REQUIRE(t > .4);
  REQUIRE(t < .5);
  auto moved = triangle;
  moved[0] += t * through[0];
  REQUIRE(std::sqrt(squared_distance(PairKind::PointTriangle, moved)) > .05);
  // Moving away is unrestricted.
  const std::array<Vec3, 4> away{Vec3{0, 0, 2}, Vec3::Zero(), Vec3::Zero(),
                                 Vec3::Zero()};
  REQUIRE(additive_ccd(PairKind::PointTriangle, triangle, away) == 1);
  // Crossing edges: one edge sweeps through the other.
  const std::array<Vec3, 4> edges{Vec3{-1, 0, 1}, Vec3{1, 0, 1},
                                  Vec3{0, -1, 0}, Vec3{0, 1, 0}};
  const std::array<Vec3, 4> drop{Vec3{0, 0, -2}, Vec3{0, 0, -2}, Vec3::Zero(),
                                 Vec3::Zero()};
  const double te = additive_ccd(PairKind::EdgeEdge, edges, drop);
  REQUIRE(te > .4);
  REQUIRE(te < .5);
}

TEST_CASE("Broad phase finds every pair within the margin") {
  const auto mesh = equilateral_sheet(.3, .3, .05);
  // Fold the sheet so its halves are close.
  Eigen::Matrix3Xd x = mesh.vertices;
  for (int i = 0; i < x.cols(); ++i) {
    const double u = x(0, i);
    if (u > .15) {
      x(0, i) = .3 - u;
      x(2, i) = .01;
    }
  }
  const SelfContact contact(mesh.triangles);
  const double margin = .02;
  const auto pairs = contact.candidates(x, x, margin);
  // Brute force: every point-triangle pair within the margin is listed.
  int expected = 0;
  for (int v = 0; v < x.cols(); ++v) {
    for (const auto &t : mesh.triangles) {
      if (t[0] == v || t[1] == v || t[2] == v) {
        continue;
      }
      const std::array<Vec3, 4> s{x.col(v), x.col(t[0]), x.col(t[1]),
                                  x.col(t[2])};
      if (squared_distance(PairKind::PointTriangle, s) < margin * margin) {
        ++expected;
        const bool found =
            std::any_of(pairs.begin(), pairs.end(), [&](const auto &p) {
              return p.kind == PairKind::PointTriangle &&
                     p.vertices == std::array<int, 4>{v, t[0], t[1], t[2]};
            });
        REQUIRE(found);
      }
    }
  }
  REQUIRE(expected > 0);
}

TEST_CASE("Self-intersection counter detects a crossing fold") {
  TriangleMesh mesh;
  mesh.vertices.resize(3, 6);
  mesh.vertices << 0, 1, 0, .2, .2, .3, //
      0, 0, 1, .2, .3, .2,              //
      0, 0, 0, -1, 1, 1;
  mesh.triangles = {{0, 1, 2}, {3, 4, 5}};
  REQUIRE(count_self_intersections(mesh.vertices, mesh.triangles) > 0);
  mesh.vertices.row(2).tail<3>().array() += 2;
  REQUIRE(count_self_intersections(mesh.vertices, mesh.triangles) == 0);
}

TEST_CASE("Cloth with self-contact stays intersection-free") {
  // Release a sheet from two corners and bring the corners together so it
  // folds onto itself; the same scene tangles without self-contact.
  const auto mesh = equilateral_sheet(.4, .4, .05);
  for (bool contact : {false, true}) {
    ShellOptions options;
    options.velocity_tolerance = 1e-4;
    options.contact_distance = contact ? 3e-3 : 0;
    ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices, options);
    const double top = mesh.vertices.row(1).maxCoeff();
    int a = -1, b = -1;
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      if (mesh.vertices(1, i) == top) {
        if (a < 0 || mesh.vertices(0, i) < mesh.vertices(0, a)) {
          a = i;
        }
        if (b < 0 || mesh.vertices(0, i) > mesh.vertices(0, b)) {
          b = i;
        }
      }
    }
    const Vec3 left = mesh.vertices.col(a), right = mesh.vertices.col(b);
    const Vec3 middle = .5 * (left + right);
    sim.pin(a);
    sim.pin(b);
    const double dt = 1. / 60;
    int worst = 0, min_contact_steps = 0;
    for (int k = 1; k <= 150; ++k) {
      const double t = std::min(1., k * dt), blend = t * t * (3 - 2 * t);
      sim.pin(a, left + .7 * blend * (middle - left));
      sim.pin(b, right + .7 * blend * (middle - right));
      const auto report = sim.step(dt);
      REQUIRE(report.converged);
      worst = std::max(worst, count_self_intersections(sim.positions(),
                                                       sim.shell().triangles()));
      if (contact) {
        REQUIRE(report.min_distance > 0);
        min_contact_steps += report.contact_pairs > 0;
      }
    }
    if (contact) {
      REQUIRE(worst == 0);
      REQUIRE(min_contact_steps > 0);
    } else {
      REQUIRE(worst > 0);
    }
  }
}

TEST_CASE("Self-contact requires an intersection-free start and Newton") {
  const auto mesh = equilateral_sheet(.2, .2, .05);
  ShellOptions options;
  options.contact_distance = 1e-3;
  options.solver = ShellSolver::BlockDescent;
  REQUIRE_THROWS(ShellSimulator(Shell(mesh, cloth()), mesh.vertices, options));
}
