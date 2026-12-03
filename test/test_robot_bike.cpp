#include "examples/models/robot_bike.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_test_macros.hpp>

using namespace rapide;
using namespace rapide::examples;

TEST_CASE(
    "Robot bicycle geometry, inertia and joints match the authored design") {
  const auto b = build_robot_bike();
  const auto &s = b.model.initial_state;
  REQUIRE(b.model.bodies.size() == 8);
  REQUIRE(b.model.joints.size() == 6);
  REQUIRE(std::abs(b.tire.radius - .254) < 1e-12);
  REQUIRE(std::abs(
              (s.bodies[b.front].pose.position - s.bodies[b.rear].pose.position)
                  .norm() -
              1.05) < 1e-12);
  REQUIRE(std::abs(b.lower_tip.x() - b.lower_tip.z()) < 1e-12);
  REQUIRE(std::abs(b.upper_tip.x() + b.upper_tip.z()) < 1e-12);
  REQUIRE(std::abs(b.lower_tip.dot(b.upper_tip)) < 1e-12);
  const auto tip = world_point(b.model, s, b.upper, b.upper_tip);
  const auto mount = world_point(b.model, s, b.frame, b.mount);
  REQUIRE(std::abs(tip.x() - mount.x()) < 1e-12);
  REQUIRE(std::abs(tip.z() - mount.z() - .4 * std::sqrt(2.)) < 1e-12);
  const auto c = maximal::assemble_constraints(b.model, s);
  REQUIRE(c.residual.norm() < 1e-12);
  REQUIRE((c.jacobian * maximal::velocities(b.model, s)).norm() < 1e-12);
  REQUIRE(c.residual.size() == 30);
  REQUIRE(gpu::detail::pack_joints(b.model).size() == 30);
  REQUIRE(std::abs(b.model.bodies[b.upper].mass - 47) < 1e-12);
  const Vec3 com = (2 * b.upper_tip / 2 + 45 * b.upper_tip) / 47;
  REQUIRE((b.model.bodies[b.upper].com - com).norm() < 1e-12);
  double mass = 0;
  for (const auto &body : b.model.bodies) {
    mass += body.mass;
  }
  REQUIRE(std::abs(mass - 68) < 1e-12);
  double support = 0;
  for (auto w : {b.rear, b.front}) {
    const auto t = b.tire.compute(s.bodies[w]);
    REQUIRE(std::abs(t.longitudinal_slip) < 1e-12);
    support += t.wrench.force.z();
  }
  REQUIRE(std::abs(support - 68 * 9.81) < 1e-9);
}

TEST_CASE("Robot actuator torques saturate and are internal equal-opposite "
          "wrenches") {
  const auto b = build_robot_bike();
  auto s = b.model.initial_state;
  for (std::size_t i = 1; i < s.bodies.size(); ++i) {
    s.bodies[i].pose.position.z() += 2;
  }
  const auto f = robot_bike_forces(b, s, {1000, 1000, 1000, 1000, 1000});
  Vec3 force = Vec3::Zero(), moment = Vec3::Zero();
  for (std::size_t i = 1; i < f.size(); ++i) {
    force += f[i].force;
    moment += f[i].torque + s.bodies[i].pose.position.cross(f[i].force);
  }
  REQUIRE(force.norm() < 1e-10);
  REQUIRE(moment.norm() < 1e-10);
  const auto g = robot_bike_forces(b, s, {35, 25, 180, 220, 180});
  for (std::size_t i = 0; i < f.size(); ++i) {
    REQUIRE((f[i].torque - g[i].torque).norm() < 1e-12);
  }
  const auto efforts = robot_bike_control(b, s, {.2, .2, .2, .2});
  for (int i = 0; i < 5; ++i) {
    REQUIRE(std::abs(efforts[i]) <= b.actuators[i].torque_limit);
  }
}

TEST_CASE("Robot bicycle neutral and weight transfer run through articulated "
          "dynamics") {
  for (double target : {0., .12}) {
    const auto b = build_robot_bike();
    Simulator sim(b.model, Backend::ABA);
    sim.set_force_callback([&](const Model &, const State &s) {
      return robot_bike_forces(
          b, s, robot_bike_control(b, s, {0, 0, target, -target}));
    });
    for (int i = 0; i < 2000; ++i) {
      sim.step(.0005);
    }
    const auto &s = sim.state();
    b.model.validate_state(s);
    const auto constraints = maximal::assemble_constraints(b.model, s);
    REQUIRE(constraints.position_error() < 1e-8);
    REQUIRE(constraints.orientation_error() < 1e-8);
    REQUIRE(std::abs(s.bodies[b.frame].pose.position.y()) < 1e-6);
    REQUIRE(std::abs(joint_position(b.model, s, b.actuators[3].joint) -
                     target) < .025);
    REQUIRE(std::abs(joint_position(b.model, s, b.actuators[4].joint) +
                     target) < .025);
    const Vec3 offset = s.bodies[b.frame].pose.orientation.conjugate() *
                        (world_point(b.model, s, b.upper, b.upper_tip) -
                         world_point(b.model, s, b.frame, b.mount));
    if (target > 0) {
      REQUIRE(offset.x() > .02);
    }
    REQUIRE(b.tire.compute(s.bodies[b.front]).wrench.force.z() > 0);
    REQUIRE(b.tire.compute(s.bodies[b.rear]).wrench.force.z() > 0);
  }
}

TEST_CASE("Robot bicycle rejects invalid parameters") {
  RobotBikeParameters p;
  p.lower_length = 0;
  REQUIRE_THROWS_AS(build_robot_bike(p), std::invalid_argument);
  p = {};
  p.torso_mass = -1;
  REQUIRE_THROWS_AS(build_robot_bike(p), std::invalid_argument);
}

TEST_CASE("Robot arm roll transfers angular momentum to the free bicycle") {
  auto b = build_robot_bike();
  for (std::size_t i = 1; i < b.model.initial_state.bodies.size(); ++i) {
    b.model.initial_state.bodies[i].pose.position.z() += 2;
    b.model.initial_state.bodies[i].velocity.setZero();
    b.model.initial_state.bodies[i].omega.setZero();
  }
  Simulator sim(b.model, Backend::ABA);
  sim.gravity.setZero();
  for (int i = 0; i < 1000; ++i) {
    sim.step(.00002, robot_bike_forces(b, sim.state(), {0, 0, 10, 0, 0}));
  }
  REQUIRE(joint_position(b.model, sim.state(), b.actuators[2].joint) > 1e-4);
  REQUIRE(sim.state().bodies[b.frame].omega.x() < 0);
  Vec3 angular = Vec3::Zero(), linear = Vec3::Zero();
  for (std::size_t i = 1; i < b.model.bodies.size(); ++i) {
    const auto &s = sim.state().bodies[i];
    const auto &body = b.model.bodies[i];
    const Vec3 p = body.mass * s.velocity;
    linear += p;
    angular += s.pose.position.cross(p) +
               s.pose.orientation * (body.inertia * s.omega);
  }
  REQUIRE(linear.norm() < 2e-4);
  REQUIRE(angular.norm() < 2e-4);
}
