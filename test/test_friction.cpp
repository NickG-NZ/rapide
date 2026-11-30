#include "rapide/maximal/admm.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace rapide;
using Catch::Approx;

TEST_CASE("Circular friction cone projection covers interior boundary and "
          "polar regions") {
  using maximal::project_friction_cone;
  REQUIRE(project_friction_cone(Vec3{2, .2, .3}, .5).isApprox(Vec3{2, .2, .3}));
  REQUIRE(project_friction_cone(Vec3{-3, 1, 1}, .5).isZero());
  REQUIRE(
      project_friction_cone(Vec3{1, 3, 4}, .5).isApprox(Vec3{2.8, .84, 1.12}));
  REQUIRE(project_friction_cone(Vec3{1, 3, 4}, 0).isApprox(Vec3{1, 0, 0}));
  REQUIRE(project_friction_cone(Vec3{-1, 0, 0}, 0).isZero());
}

TEST_CASE(
    "Coulomb and convex cone models satisfy their distinct sliding laws") {
  SolverOptions options;
  options.friction_tolerance = 1e-11;
  options.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  const Eigen::MatrixXd w = Mat3::Identity();
  const Eigen::VectorXd rhs = Vec3{.01, -1, 0};
  Eigen::VectorXd friction(1);
  friction << .5;
  const auto solution =
      maximal::solve_contact_admm(w, rhs, 0, options, friction);
  const Vec3 p = solution.impulses;
  const Vec3 velocity = p - rhs;
  if (options.friction_model == FrictionModel::Coulomb) {
    REQUIRE(p.x() == Approx(.01).margin(1e-9));
    REQUIRE(velocity.x() == Approx(0).margin(1e-9));
  } else {
    REQUIRE(p.x() == Approx(.408).margin(1e-9));
    REQUIRE(velocity.x() ==
            Approx(.5 * velocity.tail<2>().norm()).margin(1e-9));
  }
  REQUIRE(p.y() == Approx(-.5 * p.x()).margin(1e-9));
  REQUIRE(std::abs(p.z()) < 1e-9);
  REQUIRE(solution.friction_error < 1e-10);
}

static ContactCallback box_plane(BodyId body, const Vec3 &normal, double mu) {
  return [=](const Model &model, const State &state, double margin) {
    std::vector<HardContact> contacts;
    for (double x : {-.2, .2}) {
      for (double y : {-.2, .2}) {
        const Vec3 point = world_point(model, state, body, Vec3{x, y, -.1});
        const double gap = point.dot(normal);
        if (gap <= margin) {
          contacts.push_back(
              {0, body, point - .5 * gap * normal, normal, gap, mu});
        }
      }
    }
    return contacts;
  };
}

TEST_CASE(
    "Coulomb box sticks under small loads and slows sliding without lift") {
  const bool sliding = GENERATE(false, true);
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 2, .04 * Mat3::Identity(), {{0, 0, .1}});
  auto model = builder.build();
  if (sliding) {
    model.initial_state.bodies[body].velocity = {.3, .4, 0};
  }
  Simulator sim(model);
  sim.gravity = {0, 0, -10};
  sim.set_contact_callback(box_plane(body, Vec3::UnitZ(), .4));
  auto forces = zero_forces(model);
  if (!sliding) {
    forces[body].force = {3, 4, 0};
  }
  for (int i = 1; i <= 200; ++i) {
    sim.step(.001, forces);
    const auto &s = sim.state().bodies[body];
    REQUIRE(s.pose.position.z() == Approx(.1).margin(1e-8));
    REQUIRE(s.velocity.z() == Approx(0).margin(1e-8));
    REQUIRE(s.omega.norm() < 1e-7);
    const double speed = sliding ? std::max(0., .5 - 4 * .001 * i) : 0;
    REQUIRE(s.velocity.head<2>().norm() == Approx(speed).margin(1e-7));
    for (const auto *phase :
         {&sim.report().contact, &sim.report().contact_impact,
          &sim.report().contact_projection}) {
      for (int k = 0; k < phase->impulses.size(); ++k) {
        REQUIRE(phase->tangent_impulses.col(k).norm() <=
                .4 * phase->impulses(k) + 1e-9);
      }
    }
  }
  if (sliding) {
    REQUIRE(sim.state().bodies[body].pose.position.head<2>().norm() ==
            Approx(.031).margin(1e-7));
  }
}

TEST_CASE(
    "Coulomb box sticks or slides according to the incline friction limit") {
  const double angle = GENERATE(.2, .6);
  const auto q = rotation_increment(Vec3{0, angle, 0});
  const Vec3 normal = q * Vec3::UnitZ();
  const Vec3 downhill = q * Vec3::UnitX();
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 2, .04 * Mat3::Identity(), {normal * .1, q});
  Simulator sim(builder.build());
  sim.gravity = {0, 0, -10};
  sim.set_contact_callback(box_plane(body, normal, .4));
  for (int i = 1; i <= 100; ++i) {
    sim.step(.001);
    const auto &s = sim.state().bodies[body];
    const double acceleration =
        std::max(0., 10 * (std::sin(angle) - .4 * std::cos(angle)));
    REQUIRE(s.velocity.dot(downhill) ==
            Approx(acceleration * i * .001).margin(1e-7));
    REQUIRE(s.velocity.dot(normal) == Approx(0).margin(1e-8));
    REQUIRE(s.omega.norm() < 1e-7);
  }
}

TEST_CASE(
    "Invalid friction and failed cone solve leave simulator state unchanged") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 2, .04 * Mat3::Identity(), {{0, 0, .1}});
  SolverOptions options;
  options.max_contact_iterations = 1;
  Simulator sim(builder.build(), Backend::Maximal, options);
  REQUIRE_THROWS_AS(
      sim.set_contact_callback(box_plane(body, Vec3::UnitZ(), -.1)),
      std::invalid_argument);
  sim.set_contact_callback(box_plane(body, Vec3::UnitZ(), .4));
  auto forces = zero_forces(sim.model());
  forces[body].force.x() = 20;
  REQUIRE_THROWS(sim.step(.001, forces));
  REQUIRE(sim.time() == 0);
  REQUIRE(sim.state().bodies[body].velocity.isZero());
}

TEST_CASE("Separated frictional contact does not exert an impulse") {
  SolverOptions options;
  options.friction_tolerance = 1e-11;
  options.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  Eigen::VectorXd mu(1);
  mu << .4;
  const auto result = maximal::solve_contact_admm(
      Mat3::Identity(), Vec3{-2, -.2, .1}, 0, options, mu);
  REQUIRE(result.impulses.norm() < 1e-9);
}

TEST_CASE(
    "Frictional point manifolds slow spin without adding torsional rows") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 2, .04 * Mat3::Identity(), {{0, 0, .1}});
  auto model = builder.build();
  model.initial_state.bodies[body].omega.z() = 2;
  Simulator sim(model);
  sim.gravity = {0, 0, -10};
  sim.set_contact_callback(box_plane(body, Vec3::UnitZ(), .3));
  double energy = .08;
  for (int i = 0; i < 150; ++i) {
    sim.step(.001);
    const auto &state = sim.state().bodies[body];
    const double next =
        state.velocity.squaredNorm() + .02 * state.omega.squaredNorm();
    REQUIRE(next <= energy + 1e-9);
    REQUIRE(state.pose.position.z() == Approx(.1).margin(1e-8));
    REQUIRE(state.velocity.norm() < 1e-7);
    energy = next;
  }
  REQUIRE(sim.state().bodies[body].omega.norm() < 1e-7);
}

TEST_CASE("Coupled bilateral and mixed-friction blocks obey the selected law") {
  SolverOptions options;
  options.friction_tolerance = 1e-11;
  options.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  Eigen::VectorXd mu(2);
  mu << 0, .6;
  Eigen::VectorXd diagonal(7), coupling(7), expected(7), velocity(7);
  diagonal << .3, 2, 4, .8, 3, .4, 5;
  coupling << .2, -.3, .1, .4, -.1, .5, .2;
  Eigen::MatrixXd w = diagonal.asDiagonal();
  w += coupling * coupling.transpose();
  expected << -.2, .4, 0, 0, .8, -.48, 0;
  velocity << 0, 0, .2, -.3, 0, .3, 0;
  if (options.friction_model == FrictionModel::ConvexCone) {
    velocity(4) = .18;
  }
  const auto solution =
      maximal::solve_contact_admm(w, w * expected - velocity, 1, options, mu);
  REQUIRE((solution.impulses - expected).norm() < 1e-8);
}

TEST_CASE(
    "Coulomb separating contact stays inactive despite fast tangential slip") {
  Eigen::VectorXd mu(1);
  mu << .5;
  const auto result = maximal::solve_contact_admm(
      Mat3::Identity(), Vec3{-.1, -3, 1}, 0, SolverOptions{}, mu);
  REQUIRE(result.impulses.norm() < 1e-9);
}

TEST_CASE("Frictional impact between dynamic bodies conserves total momentum") {
  ModelBuilder builder;
  const auto a =
      builder.add_body("a", 1, .02 * Mat3::Identity(), {{0, 0, -.1}});
  const auto b = builder.add_body("b", 1, .02 * Mat3::Identity(), {{0, 0, .1}});
  auto model = builder.build();
  model.initial_state.bodies[a].velocity = {.5, 0, .5};
  model.initial_state.bodies[b].velocity = {-.5, 0, -.5};
  const auto angular = [&](const State &state) -> Vec3 {
    Vec3 total = Vec3::Zero();
    for (auto body : {a, b}) {
      const auto &s = state.bodies[body];
      total += s.pose.orientation * (model.bodies[body].inertia * s.omega) +
               s.pose.position.cross(s.velocity);
    }
    return total;
  };
  const Vec3 initial = angular(model.initial_state);
  Simulator sim(model);
  sim.set_contact_callback([=](const Model &, const State &, double) {
    return std::vector<HardContact>{{a, b, Vec3::Zero(), Vec3::UnitZ(), 0, .5}};
  });
  REQUIRE(
      (sim.state().bodies[a].velocity + sim.state().bodies[b].velocity).norm() <
      1e-9);
  REQUIRE((angular(sim.state()) - initial).norm() < 1e-9);
  REQUIRE(sim.report().contact_projection.tangent_impulses.col(0).x() > 0);
  REQUIRE(sim.report().contact_projection.impulses(0) ==
          Approx(.5).margin(1e-8));
}
