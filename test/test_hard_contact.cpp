#include "examples/models/four_bar.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

using namespace rapide;
using Catch::Approx;

static ContactCallback sphere_plane(BodyId body, double radius = .1,
                                    int copies = 1) {
  return [=](const Model &, const State &state, double margin) {
    const Vec3 center = state.bodies[body].pose.position;
    const double gap = center.z() - radius;
    std::vector<HardContact> contacts;
    if (gap <= margin) {
      for (int i = 0; i < copies; ++i) {
        contacts.push_back(
            {0, body, center - radius * Vec3::UnitZ(), Vec3::UnitZ(), gap});
      }
    }
    return contacts;
  };
}

TEST_CASE(
    "Frictionless hard contact arrests a fall and preserves tangent motion") {
  ModelBuilder builder;
  const auto body = builder.add_body("ball", 2, Mat3::Identity(), {{0, 0, .4}});
  auto model = builder.build();
  model.initial_state.bodies[body].velocity = {1, -.5, -2};
  Simulator sim(model);
  sim.set_contact_callback(sphere_plane(body));
  for (int i = 0; i < 300; ++i) {
    sim.step(.005);
    REQUIRE(sim.state().bodies[body].pose.position.z() >= .1 - 1e-9);
  }
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(0).margin(1e-8));
  REQUIRE(sim.state().bodies[body].velocity.x() == Approx(1));
  REQUIRE(sim.state().bodies[body].velocity.y() == Approx(-.5));
  REQUIRE(sim.state().bodies[body].pose.position.x() == Approx(1.5));
  REQUIRE(sim.report().contact.impulses.sum() ==
          Approx(2 * 9.81 * .005).margin(1e-8));
  REQUIRE(sim.report().contact.complementarity_error < 1e-10);
  auto state = sim.state();
  state.bodies[body].velocity.z() = 2;
  sim.set_state(state);
  sim.step(.01);
  REQUIRE(sim.state().bodies[body].pose.position.z() > .11);
  REQUIRE(sim.report().contact.impulses.norm() < 1e-9);
}

TEST_CASE(
    "Hard-contact initialization repairs penetration without adding bounce") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("ball", 1, Mat3::Identity(), {{0, 0, .08}});
  auto model = builder.build();
  model.initial_state.bodies[body].velocity.z() = -3;
  Simulator sim(model);
  sim.set_contact_callback(sphere_plane(body));
  REQUIRE(sim.time() == 0);
  REQUIRE(sim.state().bodies[body].pose.position.z() ==
          Approx(.1).margin(1e-9));
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(0).margin(1e-8));
  REQUIRE(sim.report().contact_impact.impulses.sum() +
              sim.report().contact_projection.impulses.sum() ==
          Approx(3).margin(1e-8));
}

TEST_CASE("Hard contact transmits momentum through a fixed joint") {
  ModelBuilder builder;
  const auto a = builder.add_body("lower", 1, Mat3::Identity(), {{0, 0, .1}});
  const auto b = builder.add_body("upper", 3, Mat3::Identity(), {{0, 0, .5}});
  builder.add_joint(JointType::Fixed, a, b, {{0, 0, .4}}, {});
  auto model = builder.build();
  model.initial_state.bodies[a].velocity.z() = -2;
  model.initial_state.bodies[b].velocity.z() = -2;
  Simulator sim(model);
  sim.gravity.setZero();
  sim.set_contact_callback(sphere_plane(a));
  REQUIRE(sim.state().bodies[a].velocity.norm() < 1e-8);
  REQUIRE(sim.state().bodies[b].velocity.norm() < 1e-8);
  REQUIRE(sim.report().contact_projection.impulses.sum() ==
          Approx(8).margin(1e-8));
  REQUIRE(sim.report().velocity_error < 1e-8);
}

TEST_CASE("Duplicate contacts and closed-loop rows do not soften constraints") {
  auto mechanism = examples::build_four_bar();
  Simulator sim(mechanism.model);
  const auto body = mechanism.crank;
  sim.set_contact_callback(sphere_plane(body, 0., 2));
  for (int i = 0; i < 20; ++i) {
    sim.step(.001);
  }
  REQUIRE(sim.report().rank == 17);
  REQUIRE(sim.report().position_error <= 1e-9);
  REQUIRE(sim.report().velocity_error <= 1e-8);
  REQUIRE(sim.report().contact.impulses.minCoeff() >= 0);
  REQUIRE(sim.report().contact_velocity_error <= 1e-8);
}

TEST_CASE("Two dynamic bodies collide with equal opposite impulses") {
  ModelBuilder builder;
  const auto a = builder.add_body("a", 1, Mat3::Identity(), {{-.1, 0, 0}});
  const auto b = builder.add_body("b", 3, Mat3::Identity(), {{.1, 0, 0}});
  auto model = builder.build();
  model.initial_state.bodies[a].velocity.x() = 4;
  Simulator sim(model);
  sim.gravity.setZero();
  sim.set_contact_callback(
      [=](const Model &, const State &state, double margin) {
        const Vec3 pa = state.bodies[a].pose.position;
        const Vec3 pb = state.bodies[b].pose.position;
        const double gap = (pb - pa).norm() - .2;
        if (gap > margin) {
          return std::vector<HardContact>{};
        }
        return std::vector<HardContact>{
            {a, b, .5 * (pa + pb), (pb - pa).normalized(), gap}};
      });
  REQUIRE(sim.state().bodies[a].velocity.x() == Approx(1).margin(1e-8));
  REQUIRE(sim.state().bodies[b].velocity.x() == Approx(1).margin(1e-8));
  REQUIRE(sim.report().contact_impact.impulses.sum() +
              sim.report().contact_projection.impulses.sum() ==
          Approx(3).margin(1e-8));
}

TEST_CASE(
    "Near separated contact does not stop motion before reaching its gap") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("ball", 1, Mat3::Identity(), {{0, 0, .11}});
  auto model = builder.build();
  SolverOptions options;
  options.contact_margin = .02;
  Simulator sim(model, options);
  sim.gravity.setZero();
  sim.set_contact_callback(sphere_plane(body));
  auto forces = zero_forces(model);
  forces[body].force.z() = -1;
  sim.step(.01, forces);
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(-.01));
  REQUIRE(sim.state().bodies[body].pose.position.z() == Approx(.1099));
  REQUIRE(sim.report().contact.impulses.norm() < 1e-10);
}

TEST_CASE(
    "Failed hard contact assignment and iteration exhaustion are atomic") {
  ModelBuilder builder;
  const auto body = builder.add_body("ball", 1, Mat3::Identity(), {{0, 0, .1}});
  Simulator sim(builder.build());
  const auto initial = sim.state();
  REQUIRE_THROWS_AS(sim.set_contact_callback([=](const Model &, const State &,
                                                 double) {
    return std::vector<HardContact>{{0, body, Vec3::Zero(), Vec3::Zero(), 0}};
  }),
                    std::invalid_argument);
  REQUIRE(sim.state().bodies[body].pose.position ==
          initial.bodies[body].pose.position);
  SolverOptions options;
  options.max_contact_iterations = 1;
  Simulator limited(builder.build(), options);
  limited.set_contact_callback(sphere_plane(body));
  REQUIRE_THROWS_AS(limited.step(.01), std::runtime_error);
  REQUIRE(limited.time() == 0);
  REQUIRE(limited.state().bodies[body].velocity.isZero());
  Simulator aba(builder.build(), Backend::ABA);
  aba.set_contact_callback(sphere_plane(body));
  REQUIRE(aba.step(.01).contact.impulses(0) == Approx(.0981));
}

TEST_CASE("An inconsistent pinned contact throws without committing") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("pinned", 1, Mat3::Identity(), {{0, 0, .08}});
  builder.add_joint(JointType::Fixed, 0, body, {{0, 0, .08}}, {});
  Simulator sim(builder.build());
  REQUIRE_THROWS_AS(sim.set_contact_callback(sphere_plane(body)),
                    std::runtime_error);
  REQUIRE(sim.state().bodies[body].pose.position.z() == Approx(.08));
  REQUIRE(sim.time() == 0);
}

TEST_CASE(
    "Off-center impact uses body inertia and preserves angular momentum") {
  ModelBuilder builder;
  const auto q = rotation_increment(Vec3{.3, -.4, .2});
  const Mat3 inertia = Vec3{.4, .7, 1.2}.asDiagonal();
  const auto body = builder.add_body("body", 2, inertia, {{0, 0, 1}, q});
  auto model = builder.build();
  const Vec3 normal = Vec3{1, 2, 3}.normalized();
  const Vec3 arm{.2, -.1, -.3};
  model.initial_state.bodies[body].velocity = -2 * normal;
  const Vec3 lever = q.conjugate() * arm.cross(normal);
  const double impulse = 2 / (.5 + lever.dot(inertia.inverse() * lever));
  Simulator sim(model);
  sim.set_contact_callback([=](const Model &, const State &state, double) {
    return std::vector<HardContact>{
        {0, body, state.bodies[body].pose.position + arm, normal, 0}};
  });
  const auto &state = sim.state().bodies[body];
  REQUIRE((state.velocity - (-2 + impulse / 2) * normal).norm() < 1e-8);
  REQUIRE((state.omega - inertia.inverse() * lever * impulse).norm() < 1e-8);
  REQUIRE(std::abs(normal.dot(state.velocity + (q * state.omega).cross(arm))) <
          1e-8);
}

TEST_CASE("Multiple active contacts distribute load through a stack") {
  ModelBuilder builder;
  const auto lower =
      builder.add_body("lower", 1, Mat3::Identity(), {{0, 0, .1}});
  const auto upper =
      builder.add_body("upper", 2, Mat3::Identity(), {{0, 0, .3}});
  Simulator sim(builder.build());
  sim.set_contact_callback(
      [=](const Model &, const State &state, double margin) {
        std::vector<HardContact> contacts;
        const Vec3 a = state.bodies[lower].pose.position;
        const Vec3 b = state.bodies[upper].pose.position;
        if (a.z() - .1 <= margin) {
          contacts.push_back(
              {0, lower, a - .1 * Vec3::UnitZ(), Vec3::UnitZ(), a.z() - .1});
        }
        if (b.z() - a.z() - .2 <= margin) {
          contacts.push_back(
              {lower, upper, .5 * (a + b), Vec3::UnitZ(), b.z() - a.z() - .2});
        }
        return contacts;
      });
  for (int i = 0; i < 100; ++i) {
    sim.step(.005);
  }
  REQUIRE(sim.report().contact.impulses(0) ==
          Approx(3 * 9.81 * .005).margin(1e-8));
  REQUIRE(sim.report().contact.impulses(1) ==
          Approx(2 * 9.81 * .005).margin(1e-8));
  REQUIRE(sim.state().bodies[lower].pose.position.z() ==
          Approx(.1).margin(1e-9));
  REQUIRE(sim.state().bodies[upper].pose.position.z() ==
          Approx(.3).margin(1e-9));
}

TEST_CASE("Installing contacts leaves separated approaching bodies unchanged") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("ball", 1, Mat3::Identity(), {{0, 0, .1000005}});
  auto model = builder.build();
  model.initial_state.bodies[body].velocity.z() = -1;
  Simulator sim(model);
  sim.set_contact_callback(sphere_plane(body));
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(-1));
  REQUIRE(sim.report().contact_projection.contacts.empty());
}
