#include "examples/models/four_bar.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>

using namespace rapide;
using Catch::Approx;

static SolverOptions baumgarte_options() {
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  return options;
}

TEST_CASE("Baumgarte configuration validates factors and mode") {
  for (double factor : {-1., 1.01, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN()}) {
    auto options = baumgarte_options();
    options.baumgarte_joint_factor = factor;
    REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
    options = baumgarte_options();
    options.baumgarte_contact_factor = factor;
    REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
  }
  auto options = baumgarte_options();
  options.baumgarte_joint_factor = 0;
  options.baumgarte_contact_factor = 1;
  REQUIRE_NOTHROW(options.validate());
  options.stabilization = static_cast<ConstraintStabilization>(-1);
  REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
  REQUIRE(SolverOptions{}.stabilization == ConstraintStabilization::Projection);
}

TEST_CASE(
    "Baumgarte corrects joint drift through velocity without pose projection") {
  for (double dt : {.001, .005}) {
    ModelBuilder builder;
    const auto body =
        builder.add_body("pendulum", 1, Mat3::Identity(), {{1, 0, 0}});
    builder.add_joint(JointType::Ball, 0, body, {}, {{-1, 0, 0}});
    auto model = builder.build();
    model.initial_state.bodies[body].velocity = {0, 1, 0};
    model.initial_state.bodies[body].omega = {0, 0, 1};
    auto options = baumgarte_options();
    options.baumgarte_joint_factor = .2;
    Simulator sim(model, options);
    sim.gravity.setZero();
    for (int i = 0; i < 200; ++i) {
      const State before = sim.state();
      const auto constraints = maximal::assemble_constraints(model, before);
      const auto report = sim.step(dt);
      // Recover the solve's angular velocity in the old body frame: retract
      // transports it to the new frame but leaves world angular velocity fixed.
      State solved = sim.state();
      solved.bodies[body].omega =
          before.bodies[body].pose.orientation.conjugate() *
          (solved.bodies[body].pose.orientation * solved.bodies[body].omega);
      const auto velocity = maximal::velocities(model, solved);
      REQUIRE(
          (constraints.jacobian * velocity + (.2 / dt) * constraints.residual)
              .norm() < 1e-10);
      REQUIRE((sim.state().bodies[body].pose.position -
               before.bodies[body].pose.position -
               dt * solved.bodies[body].velocity)
                  .norm() < 1e-12);
      REQUIRE(report.projection_iterations == 0);
      REQUIRE(report.projection_impulses.size() == 0);
      REQUIRE(report.impact_impulses.size() == 0);
      REQUIRE(report.stabilization_error < 1e-10);
      REQUIRE(report.position_error < 1e-4);
    }
    REQUIRE(sim.report().position_error > options.position_tolerance);
    // Explicit state assignment retains exact assembly even in this mode.
    sim.set_state(sim.state());
    REQUIRE(sim.report().position_error <= options.position_tolerance);
    REQUIRE(sim.report().velocity_error <= options.velocity_tolerance);
  }
}

TEST_CASE("Baumgarte supports closed loops with redundant joint rows") {
  const auto mechanism = examples::build_four_bar(.7);
  for (double factor : {0., .01, .2, 1.}) {
    auto options = baumgarte_options();
    options.baumgarte_joint_factor = factor;
    Simulator sim(mechanism.model, options);
    sim.set_joint_effort(mechanism.drive, .5);
    for (int i = 0; i < 300; ++i) {
      const auto report = sim.step(.001);
      REQUIRE(report.rank == 17);
      REQUIRE(report.projection_iterations == 0);
      REQUIRE(report.position_error < .001);
      REQUIRE(report.orientation_error < .001);
      REQUIRE(report.stabilization_error <= options.velocity_tolerance);
    }
  }
}

TEST_CASE("Baumgarte contact recovery is one-sided and timestep scaled") {
  for (double mu : {0., .4}) {
    for (double dt : {.002, .01}) {
      for (double gap : {-.02, -.5e-9, .5e-9, .02}) {
        ModelBuilder builder;
        const auto body = builder.add_body("body", 2, Mat3::Identity());
        auto options = baumgarte_options();
        options.baumgarte_contact_factor = .2;
        options.contact_margin = .03;
        auto model = builder.build();
        model.initial_state.bodies[body].velocity.x() = mu > 0 ? 1 : 0;
        Simulator sim(model, options);
        sim.gravity.setZero();
        double plane = 0;
        sim.set_contact_callback([&](const Model &, const State &s, double) {
          const auto point = s.bodies[body].pose.position;
          return std::vector<HardContact>{
              {0, body, point, Vec3::UnitZ(), point.z() - plane, mu}};
        });
        // Move the queried surface after initialization to create a known gap.
        plane = -gap;
        auto forces = zero_forces(sim.model());
        forces[body].force.z() = -4 * std::max(.02 / dt, 1.) / dt;
        const auto report = sim.step(dt, forces);
        const double bias =
            (std::max(gap - options.position_tolerance, 0.) +
             .2 * std::min(gap + options.position_tolerance, 0.)) /
            dt;
        REQUIRE(sim.state().bodies[body].velocity.z() ==
                Approx(-bias).margin(1e-8));
        REQUIRE(sim.state().bodies[body].pose.position.z() ==
                Approx(-dt * bias).margin(1e-10));
        REQUIRE(report.contact.impulses(0) >= 0);
        REQUIRE(report.contact.tangent_impulses.col(0).norm() <=
                mu * report.contact.impulses(0) + 1e-8);
        const double expected_slide = std::max(
            0., (mu > 0 ? 1. : 0.) - mu * report.contact.impulses(0) / 2);
        REQUIRE(sim.state().bodies[body].velocity.x() ==
                Approx(expected_slide).margin(1e-8));
        REQUIRE(report.contact_projection.impulses.size() == 0);
        REQUIRE(report.stabilization_error <= options.velocity_tolerance);
      }
    }
  }
}

TEST_CASE("Baumgarte does not pull separating contacts back to the surface") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  auto model = builder.build();
  model.initial_state.bodies[body].velocity.z() = 2;
  Simulator sim(model, baumgarte_options());
  sim.gravity.setZero();
  sim.set_contact_callback([=](const Model &, const State &s, double) {
    const auto p = s.bodies[body].pose.position;
    return std::vector<HardContact>{{0, body, p, Vec3::UnitZ(), p.z(), .4}};
  });
  sim.step(.01);
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(2));
  REQUIRE(sim.report().contact.impulses.norm() < 1e-9);
}

TEST_CASE("Baumgarte failed contact solves preserve state time and report") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, body);
  auto options = baumgarte_options();
  options.max_contact_iterations = 10;
  Simulator sim(builder.build(), options);
  double plane = -1;
  sim.set_contact_callback([&](const Model &, const State &s, double margin) {
    const auto p = s.bodies[body].pose.position;
    if (p.z() - plane > margin) {
      return std::vector<HardContact>{};
    }
    return std::vector<HardContact>{{0, body, p, Vec3::UnitZ(), p.z() - plane}};
  });
  const auto before = sim.state();
  const auto report = sim.report();
  plane = .1; // Incompatible with the fixed joint: no feasible biased velocity.
  REQUIRE_THROWS_AS(sim.step(.01), std::runtime_error);
  REQUIRE(sim.time() == 0);
  REQUIRE((sim.state().bodies[body].pose.position -
           before.bodies[body].pose.position)
              .norm() == 0);
  REQUIRE(sim.state().bodies[body].velocity.norm() == 0);
  REQUIRE(sim.report().position_error == report.position_error);
}

TEST_CASE("Baumgarte contact recovery couples to bilateral joint impulses") {
  ModelBuilder builder;
  const auto lower = builder.add_body("lower", 1, Mat3::Identity());
  const auto upper =
      builder.add_body("upper", 3, Mat3::Identity(), {{0, 0, 1}});
  builder.add_joint(JointType::Fixed, lower, upper, {{0, 0, 1}}, {});
  for (double factor : {0., .2, 1.}) {
    auto options = baumgarte_options();
    options.baumgarte_contact_factor = factor;
    Simulator sim(builder.build(), options);
    sim.gravity.setZero();
    double plane = 0;
    sim.set_contact_callback([&](const Model &, const State &s, double) {
      const auto p = s.bodies[lower].pose.position;
      return std::vector<HardContact>{
          {0, lower, p, Vec3::UnitZ(), p.z() - plane, .4}};
    });
    plane = .05;
    const auto report = sim.step(.01);
    const double recovery = factor * (.05 - options.position_tolerance) / .01;
    REQUIRE(sim.state().bodies[lower].velocity.z() ==
            Approx(recovery).margin(1e-8));
    REQUIRE(sim.state().bodies[upper].velocity.z() ==
            Approx(recovery).margin(1e-8));
    REQUIRE(report.contact.impulses(0) == Approx(4 * recovery).margin(1e-8));
    REQUIRE(report.position_error < 1e-9);
    REQUIRE(report.penetration_error ==
            Approx(.05 - .01 * recovery).margin(1e-9));
    REQUIRE(report.projection_iterations == 0);
  }
}

TEST_CASE("Baumgarte stabilizes angular drift between moving hinge bodies") {
  ModelBuilder builder;
  const auto a = builder.add_body("a", 1, Mat3::Identity());
  const auto b = builder.add_body("b", 1, Mat3::Identity());
  builder.add_joint(JointType::Revolute, a, b);
  auto model = builder.build();
  model.initial_state.bodies[a].omega = {1, 0, 0};
  model.initial_state.bodies[b].omega = {1, 0, 2};
  auto options = baumgarte_options();
  options.baumgarte_joint_factor = .2;
  Simulator sim(model, options);
  sim.gravity.setZero();
  const double dt = .001;
  for (int i = 0; i < 100; ++i) {
    const auto before = sim.state();
    const auto constraints = maximal::assemble_constraints(model, before);
    const auto report = sim.step(dt);
    auto solved = sim.state();
    for (auto body : {a, b}) {
      solved.bodies[body].omega =
          before.bodies[body].pose.orientation.conjugate() *
          (solved.bodies[body].pose.orientation * solved.bodies[body].omega);
    }
    const auto velocity = maximal::velocities(model, solved);
    REQUIRE((constraints.jacobian * velocity + (.2 / dt) * constraints.residual)
                .norm() < 1e-10);
    REQUIRE(report.orientation_error < 1e-4);
    REQUIRE(report.projection_iterations == 0);
  }
  REQUIRE(sim.report().orientation_error > options.orientation_tolerance);
}
