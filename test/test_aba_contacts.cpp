#include "examples/models/feet.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace rapide;
using Catch::Approx;

namespace {
ContactCallback ground(BodyId id, double friction = 0) {
  return [=](const Model &, const State &s, double) {
    const auto &p = s.bodies[id].pose.position;
    return std::vector<HardContact>{{0, id, p, Vec3::UnitZ(), p.z(), friction}};
  };
}
} // namespace

TEST_CASE("ABA frictionless contact reserves the available gap and releases") {
  ModelBuilder b;
  auto body = b.add_body("particle", 2, Mat3::Identity(), {{0, 0, .005}});
  auto model = b.build();
  model.initial_state.bodies[body].velocity = {.75, 0, -1};
  SolverOptions o;
  o.contact_margin = .01;
  Simulator sim(model, Backend::ABA, o);
  sim.gravity.setZero();
  sim.set_contact_callback(ground(body));
  REQUIRE(sim.step(.002).contact.impulses(0) == 0);
  auto c = sim.step(.004).contact;
  REQUIRE(c.solver.pgs_sweeps == 1);
  REQUIRE(c.impulses(0) == Approx(.5).margin(1e-6));
  REQUIRE(sim.state().bodies[body].pose.position.z() ==
          Approx(o.position_tolerance).margin(1e-12));
  REQUIRE(sim.state().bodies[body].velocity.x() == .75);
  auto state = sim.state();
  state.bodies[body].velocity.z() = 1;
  sim.set_state(state);
  auto release = sim.step(.001).contact;
  REQUIRE_FALSE(release.solver.warm_started);
  REQUIRE(release.impulses(0) == 0);
}

TEST_CASE(
    "ABA uses the sliding disk and preserves the separate associated law") {
  ModelBuilder b;
  auto body = b.add_body("block", 2, Mat3::Identity());
  auto m = b.build();
  m.initial_state.bodies[body].velocity = {3, 4, 0};
  SolverOptions o;
  o.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  Simulator sim(m, Backend::ABA, o);
  sim.gravity = {0, 0, -10};
  sim.set_contact_callback(ground(body, .5));
  const auto c = sim.step(.01).contact;
  if (o.friction_model == FrictionModel::Coulomb) {
    REQUIRE(c.solver.pgs_sweeps == 1);
    REQUIRE(c.impulses(0) == Approx(.2));
    REQUIRE((c.tangent_impulses.col(0) - Vec3{-.06, -.08, 0}).norm() < 1e-10);
    REQUIRE(std::abs(sim.state().bodies[body].velocity.z()) < 1e-10);
  } else {
    REQUIRE(c.solver.pgs_sweeps == 0);
    REQUIRE(c.solver.coupled_iterations > 0);
    REQUIRE(c.impulses(0) == Approx((.2 + .5 * 10) / 1.25).margin(1e-7));
  }
  REQUIRE(c.friction_error <= o.friction_tolerance);
}

TEST_CASE("ABA internal impacts cancel on shared ancestors") {
  ModelBuilder b;
  auto a = b.add_body("lower", 1, Mat3::Identity());
  auto d = b.add_body("upper", 3, Mat3::Identity());
  b.add_joint(JointType::Prismatic, a, d, {}, {});
  auto m = b.build();
  m.initial_state.bodies[d].velocity.z() = -2;
  Simulator sim(m, Backend::ABA);
  sim.gravity.setZero();
  sim.set_contact_callback([=](const Model &, const State &, double) {
    return std::vector<HardContact>{{a, d, Vec3{.4, .5, 0}, Vec3::UnitZ(), 0}};
  });
  const auto c = sim.step(.001).contact;
  REQUIRE(c.impulses(0) == Approx(1.5));
  for (int body : {a, d}) {
    REQUIRE(sim.state().bodies[body].velocity.z() == Approx(-1.5));
    REQUIRE(sim.state().bodies[body].omega.norm() < 1e-12);
  }
}

TEST_CASE("ABA propagates a welded tip load through a hinge") {
  ModelBuilder b;
  auto arm = b.add_body("arm", 1, Mat3::Identity());
  auto tip = b.add_body("tip", 2, Mat3::Identity(), {{1, 0, 0}});
  const auto joint = b.add_joint(JointType::Revolute, 0, arm, {}, {});
  b.add_joint(JointType::Fixed, arm, tip, {{1, 0, 0}}, {});
  Simulator sim(b.build(), Backend::ABA);
  sim.gravity.setZero();
  sim.set_joint_effort(joint, -10);
  sim.set_contact_callback([=](const Model &, const State &s, double) {
    const auto &p = s.bodies[tip].pose.position;
    return std::vector<HardContact>{{0, tip, p, Vec3::UnitY(), p.y()}};
  });
  REQUIRE(sim.step(.01).contact.impulses(0) == Approx(.1));
  REQUIRE(sim.state().bodies[tip].velocity.norm() < 1e-12);
}

TEST_CASE(
    "ABA implicit drives include rotor inertia and release effort limits") {
  const bool reversed = GENERATE(false, true);
  const double sign = reversed ? -1 : 1;
  ModelBuilder b;
  auto body = b.add_body("slider", 2, Mat3::Identity());
  const auto id = b.add_joint(JointType::Prismatic, reversed ? body : 0,
                              reversed ? 0 : body, {}, {});
  Simulator sim(b.build(), Backend::ABA);
  sim.gravity.setZero();
  sim.set_joint_drive(id, 100, 5, -sign, 0, 1, 3);
  sim.set_contact_callback(ground(body));
  auto r = sim.step(.01);
  REQUIRE(r.contact.impulses(0) == Approx(.03));
  REQUIRE(r.drive_impulses(0) == Approx(-.03 * sign));
  REQUIRE(r.contact.solver.saturated_drives == 1);
  REQUIRE(r.contact.solver.drive_solves == 2);
  sim.set_joint_drive(id, 100, 5, .02 * sign, 0, 1, 3);
  r = sim.step(.01);
  REQUIRE(r.contact.solver.saturated_drives == 0);
  REQUIRE(r.contact.impulses(0) == Approx(0.).margin(1e-12));
  const double speed = .02 / (2 + 1 + .01 * (5 + .01 * 100));
  REQUIRE(sim.state().bodies[body].velocity.z() == Approx(speed));
  REQUIRE(r.drive_impulses(0) == Approx(2 * speed * sign));
  sim.set_joint_drive(id, 0, 0, 0);
  REQUIRE(sim.step(.01).drive_impulses.size() == 0);
}

TEST_CASE("ABA rejects incompatible contacts without committing a step") {
  ModelBuilder b;
  auto id = b.add_body("pin", 1, Mat3::Identity(), {{0, 0, -.01}});
  b.add_joint(JointType::Fixed, 0, id, {{0, 0, -.01}}, {});
  SolverOptions o;
  o.max_contact_iterations = 1;
  Simulator sim(b.build(), Backend::ABA, o);
  sim.set_contact_callback(ground(id));
  REQUIRE(sim.report().penetration_error == Approx(.01));
  REQUIRE_THROWS_AS(
      sim.set_contact_callback([](const Model &, const State &, double) {
        return std::vector<HardContact>{{0, 1, Vec3::Zero(), Vec3::Zero(), 0}};
      }),
      std::invalid_argument);
  REQUIRE_THROWS_AS(sim.step(.001), std::runtime_error);
  REQUIRE(sim.time() == 0);
  REQUIRE(sim.report().penetration_error == Approx(.01));
  sim.set_contact_callback({});
  REQUIRE_NOTHROW(sim.step(.001));
}

TEST_CASE("ABA budgets for a rotating witness closing beyond its tangent") {
  // The upper tip of a rotor initially has zero vertical speed. Its arc
  // drops by 1 - cos(.1) over the step. The rail must rise by that amount.
  ModelBuilder b;
  auto rail = b.add_body("rail", 1, Mat3::Identity());
  auto rotor = b.add_body("rotor", 1, Mat3::Identity());
  b.add_joint(JointType::Prismatic, 0, rail, {}, {});
  Pose axis{Vec3::Zero(), rotation_increment(Vec3{0, std::numbers::pi / 2, 0})};
  b.add_joint(JointType::Revolute, rail, rotor, axis, axis);
  auto m = b.build();
  m.initial_state.bodies[rotor].omega = {10, 0, 0};
  Simulator sim(m, Backend::ABA);
  sim.gravity.setZero();
  sim.set_contact_callback([=](const Model &model, const State &s, double) {
    const Vec3 p = world_point(model, s, rotor, Vec3::UnitZ());
    return std::vector<HardContact>{{0, rotor, p, Vec3::UnitZ(), p.z() - 1}};
  });
  const auto r = sim.step(.01);
  REQUIRE(r.contact.impulses(0) == Approx(2 * (1 - std::cos(.1)) / .01));
  REQUIRE(r.penetration_error < 1e-12);
}

TEST_CASE(
    "CPU ABA handles redundant humanoid supports through loss of balance") {
  auto model = examples::robot_model("g1");
  const auto feet = examples::robot_feet("g1");
  model.initial_state = examples::foot_start(model, feet, false, 0);
  SolverOptions o;
  o.baumgarte_contact_factor = .2;
  o.position_tolerance = 1e-8;
  o.contact_margin = .01;
  o.max_contact_iterations = 2000;
  Simulator sim(model, Backend::ABA, o);
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> contacts;
    for (const auto &f : feet.spheres) {
      Vec3 p = world_point(m, s, f.body, f.center);
      p.z() -= f.radius;
      if (p.z() <= margin) {
        contacts.push_back({0, f.body, p, Vec3::UnitZ(), p.z(), .6});
      }
    }
    return contacts;
  });
  bool warm = false, coupled = false;
  double deepest = 0;
  for (int k = 0; k < 1000; ++k) {
    const auto r = sim.step(.001);
    const auto &stats = r.contact.solver;
    warm |= stats.warm_started;
    coupled |= stats.coupled_iterations > 0;
    REQUIRE(r.contact.iterations ==
            stats.pgs_sweeps + stats.coupled_iterations);
    REQUIRE(r.contact.iterations <= o.max_contact_iterations);
    REQUIRE(r.contact.friction_error <= o.friction_tolerance);
    deepest = std::max(deepest, r.penetration_error);
  }
  REQUIRE(warm);
  REQUIRE(coupled);
  REQUIRE(deepest < .0002);
  REQUIRE(maximal::assemble_constraints(model, sim.state()).position_error() <
          1e-12);
}
