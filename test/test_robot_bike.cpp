#include "examples/models/robot_bike.hpp"
#include "rapide/simulator.hpp"
#include <Eigen/SVD>
#include <catch2/catch_test_macros.hpp>

using namespace rapide;
using namespace rapide::examples;

TEST_CASE(
    "Robot bicycle geometry, inertia and joints match the authored design") {
  const auto b = build_robot_bike();
  const auto &s = b.model.initial_state;
  REQUIRE(b.model.bodies.size() == 9);
  REQUIRE(b.model.joints.size() == 8);
  REQUIRE(std::abs(b.tire.radius - .254) < 1e-12);
  REQUIRE(std::abs(
              (s.bodies[b.front].pose.position - s.bodies[b.rear].pose.position)
                  .norm() -
              1.05) < 1e-12);
  REQUIRE(b.lower_tip.x() < 0);
  const auto tip = world_point(b.model, s, b.upper, b.upper_tip);
  const auto mount = world_point(b.model, s, b.frame, b.mount);
  REQUIRE(tip.x() < mount.x());
  const auto axis = s.bodies[b.upper].pose.orientation * Vec3::UnitX();
  REQUIRE(std::abs(std::atan2(axis.z(), axis.x()) -
                   20 * std::numbers::pi / 180) < 1e-12);
  const auto c = maximal::assemble_constraints(b.model, s);
  REQUIRE(c.residual.norm() < 1e-12);
  REQUIRE((c.jacobian * maximal::velocities(b.model, s)).norm() < 1e-12);
  REQUIRE(c.residual.size() == 40);
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(c.jacobian);
  svd.setThreshold(1e-9);
  REQUIRE(svd.rank() ==
          37); // 48 velocities - 37 = floating 6 + 5 internal DOFs.
  REQUIRE(std::abs(b.model.bodies[b.upper].mass - 27) < 1e-12);
  const Vec3 com =
      (Vec3{-b.parameters.coupler_length, 0, 0} + 25 * b.upper_tip) / 27;
  REQUIRE((b.model.bodies[b.upper].com - com).norm() < 1e-12);
  double mass = 0;
  for (const auto &body : b.model.bodies) {
    mass += body.mass;
  }
  REQUIRE(std::abs(mass - 40.5) < 1e-12);
  double support = 0;
  for (auto w : {b.rear, b.front}) {
    const auto t = b.tire.compute(s.bodies[w]);
    REQUIRE(std::abs(t.longitudinal_slip) < 1e-12);
    support += t.wrench.force.z();
  }
  REQUIRE(std::abs(support - 40.5 * 9.81) < 1e-9);
}

TEST_CASE("Robot actuator torques saturate and are internal equal-opposite "
          "wrenches") {
  const auto b = build_robot_bike();
  auto s = b.model.initial_state;
  for (std::size_t i = 1; i < s.bodies.size(); ++i) {
    s.bodies[i].pose.position.z() += 2;
  }
  const auto f = robot_bike_forces(b, s, {1000, 1000, 1000, 1000});
  Vec3 force = Vec3::Zero(), moment = Vec3::Zero();
  for (std::size_t i = 1; i < f.size(); ++i) {
    force += f[i].force;
    moment += f[i].torque + s.bodies[i].pose.position.cross(f[i].force);
  }
  REQUIRE(force.norm() < 1e-10);
  REQUIRE(moment.norm() < 1e-10);
  const auto g = robot_bike_forces(b, s, {35, 25, 180, 400});
  for (std::size_t i = 0; i < f.size(); ++i) {
    REQUIRE((f[i].torque - g[i].torque).norm() < 1e-12);
  }
  const auto efforts = robot_bike_control(b, s, {.2, .2, .2});
  for (int i = 0; i < 4; ++i) {
    REQUIRE(std::abs(efforts[i]) <= b.actuators[i].torque_limit);
  }
}

TEST_CASE("Robot bicycle neutral and weight transfer run through closed-loop "
          "dynamics") {
  for (double target : {0., .12}) {
    const auto b = build_robot_bike();
    Simulator sim(b.model, Backend::Maximal);
    sim.set_force_callback([&](const Model &, const State &s) {
      return robot_bike_forces(b, s, robot_bike_control(b, s, {0, 0, target}));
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
    const Vec3 offset = s.bodies[b.frame].pose.orientation.conjugate() *
                        (world_point(b.model, s, b.upper, b.upper_tip) -
                         world_point(b.model, s, b.frame, b.mount));
    const auto expected = robot_linkage_pose(b, target);
    const Vec3 expected_tip =
        expected.input_tip + expected.torso_orientation * b.upper_tip;
    REQUIRE((offset - expected_tip).norm() < .025);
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
  Simulator sim(b.model, Backend::Maximal);
  sim.gravity.setZero();
  for (int i = 0; i < 1000; ++i) {
    sim.step(.00002, robot_bike_forces(b, sim.state(), {0, 0, 10, 0}));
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

TEST_CASE(
    "Rearward four-bar raises and rotates the torso with one planar DOF") {
  const auto b = build_robot_bike();
  double previous_height = -1, previous_tilt = -1;
  for (int i = 0; i <= 100; ++i) {
    const double q = b.actuators[3].upper * i / 100;
    const auto k = robot_linkage_pose(b, q);
    auto s = b.model.initial_state;
    const Vec3 base = world_point(b.model, s, b.carrier, Vec3::Zero());
    const auto input_q = rotation_increment(Vec3{0, q, 0});
    const auto follower_q = Eigen::Quaterniond::FromTwoVectors(
        b.follower_tip, k.follower_tip - b.follower_base);
    s.bodies[b.lower].pose = {base + input_q * b.model.bodies[b.lower].com,
                              input_q};
    s.bodies[b.follower].pose = {
        base + b.follower_base + follower_q * b.model.bodies[b.follower].com,
        follower_q};
    s.bodies[b.upper].pose = {
        base + k.input_tip + k.torso_orientation * b.model.bodies[b.upper].com,
        k.torso_orientation};
    const auto rows = maximal::assemble_constraints(b.model, s);
    REQUIRE(rows.residual.norm() < 1e-10);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(rows.jacobian);
    svd.setThreshold(1e-9);
    REQUIRE(svd.rank() == 37);
    const Vec3 axis = k.torso_orientation * Vec3::UnitX();
    const double tilt = std::atan2(axis.z(), axis.x());
    const Vec3 torso = k.input_tip + k.torso_orientation * b.upper_tip;
    REQUIRE(k.input_tip.x() < 0);
    REQUIRE(tilt > previous_tilt);
    REQUIRE(torso.z() > previous_height);
    previous_tilt = tilt;
    previous_height = torso.z();
  }
  REQUIRE(std::abs(previous_tilt - 75 * std::numbers::pi / 180) < 1e-10);
  REQUIRE(previous_height > .51);
}

TEST_CASE("Rear suspension closes, keeps the total mass and settles at its "
          "design sag") {
  RobotBikeParameters p;
  p.rear_suspension = true;
  const auto rigid = build_robot_bike();
  auto b = build_robot_bike(p);
  REQUIRE(b.model.bodies.size() == 12);
  double rigid_mass = 0, mass = 0;
  for (const auto &body : rigid.model.bodies) {
    rigid_mass += body.mass;
  }
  for (const auto &body : b.model.bodies) {
    mass += body.mass;
  }
  REQUIRE(std::abs(mass - rigid_mass) < 1e-12);
  const auto &s = b.model.initial_state;
  // Wheelbase, wheel radius and the four-bar torso are unchanged.
  REQUIRE(std::abs(
              (s.bodies[b.front].pose.position - s.bodies[b.rear].pose.position)
                  .norm() -
              1.05) < 1e-12);
  const auto c = maximal::assemble_constraints(b.model, s);
  REQUIRE(c.residual.norm() < 1e-12);
  REQUIRE(std::abs(robot_swing_angle(b, s)) < 1e-12);
  Simulator sim(b.model, Backend::Maximal);
  sim.set_force_callback([&](const Model &, const State &state) {
    return robot_bike_forces(b, state, robot_bike_control(b, state));
  });
  for (int i = 0; i < 2000; ++i) {
    sim.step(.0005);
  }
  // The preload targets 2 cm of wheel travel at the static load.
  const double arm = (b.rear_axle - b.swing_pivot).norm();
  const double sag = robot_swing_angle(b, sim.state()) * arm;
  REQUIRE(sag > .015);
  REQUIRE(sag < .025);
}

TEST_CASE("Front fork slides along the steering axis and settles at its "
          "preload") {
  RobotBikeParameters p;
  p.rear_suspension = true;
  p.front_suspension = true;
  const auto rigid = build_robot_bike();
  auto b = build_robot_bike(p);
  REQUIRE(b.model.bodies.size() == 13);
  double rigid_mass = 0, mass = 0;
  for (const auto &body : rigid.model.bodies) {
    rigid_mass += body.mass;
  }
  for (const auto &body : b.model.bodies) {
    mass += body.mass;
  }
  REQUIRE(std::abs(mass - rigid_mass) < 1e-12);
  REQUIRE(b.fork_preload > 0);
  const auto &s = b.model.initial_state;
  REQUIRE(maximal::assemble_constraints(b.model, s).residual.norm() < 1e-12);
  REQUIRE(std::abs(joint_position(b.model, s, b.fork_slide)) < 1e-12);
  Simulator sim(b.model, Backend::Maximal);
  sim.set_force_callback([&](const Model &, const State &state) {
    return robot_bike_forces(b, state, robot_bike_control(b, state));
  });
  for (int i = 0; i < 2000; ++i) {
    sim.step(.0005);
  }
  // The preload carries the static front load at zero travel.
  REQUIRE(std::abs(joint_position(b.model, sim.state(), b.fork_slide)) < .01);
  // The lowers stay on the steering axis of the upper fork.
  REQUIRE(maximal::assemble_constraints(b.model, sim.state())
              .residual.norm() < 1e-6);
}

TEST_CASE("Rolling the torso left with balance steering turns the bike "
          "left") {
  RobotBikeParameters p;
  p.rear_suspension = p.front_suspension = true;
  p.forward_speed = 3.5;
  auto b = build_robot_bike(p);
  Simulator sim(b.model, Backend::Maximal);
  sim.set_force_callback([&](const Model &, const State &state) {
    const double s = std::clamp(sim.time() / .8, 0., 1.);
    const std::array<double, 3> targets{
        robot_balance_steering(b, state),
        -.45 * .5 * (1 - std::cos(std::numbers::pi * s)), 0};
    return robot_bike_forces(b, state,
                             robot_bike_control(b, state, targets, 3.5));
  });
  for (int i = 0; i < 6000; ++i) {
    sim.step(.0005);
  }
  const auto &frame = sim.state().bodies[b.frame];
  const Vec3 forward = frame.pose.orientation * Vec3::UnitX();
  const double heading = std::atan2(forward.y(), forward.x());
  const auto [lean, rate] = robot_lean(b, sim.state());
  REQUIRE(heading > .3);
  REQUIRE(frame.pose.position.y() > 0);
  // A steady turn: leaning left, gently, not falling.
  REQUIRE(lean < 0);
  REQUIRE(lean > -.15);
  REQUIRE(std::abs(rate) < .05);
}

TEST_CASE("Step terrain contact uses the nearest step feature") {
  auto b = build_robot_bike();
  b.terrain = {1, .3};
  BodyState wheel = b.model.initial_state.bodies[b.front];
  // On top of the step.
  wheel.pose.position = {1.5, 0, .3 + .25};
  auto tire = robot_tire_contact(b, wheel);
  REQUIRE(tire.ground_height == .3);
  REQUIRE(tire.compute(wheel).wrench.force.z() > 0);
  // Below the step top, pressing into its face: pushed backward.
  wheel.pose.position = {1 - .25, 0, .254};
  tire = robot_tire_contact(b, wheel);
  REQUIRE(tire.ground_normal.isApprox(-Vec3::UnitX()));
  REQUIRE(tire.compute(wheel).wrench.force.x() < 0);
  // Above and behind the corner: the normal points from the corner to the
  // wheel center.
  wheel.pose.position = {.9, 0, .5};
  tire = robot_tire_contact(b, wheel);
  REQUIRE(tire.ground_normal.isApprox(Vec3(-.1, 0, .2).normalized()));
  // Far behind the step: flat ground.
  wheel.pose.position = {0, 0, .25};
  tire = robot_tire_contact(b, wheel);
  REQUIRE(tire.ground_normal.isApprox(Vec3::UnitZ()));
  REQUIRE(tire.ground_height == 0);
}
