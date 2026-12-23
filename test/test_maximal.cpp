#include "examples/models/four_bar.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <numbers>

using namespace rapide;
using namespace rapide::maximal;
using Catch::Approx;

TEST_CASE("Vertical four-bar settles under gravity with a fixed chassis") {
  const Pose mount{{0, 0, .8},
                   rotation_increment(Vec3{std::numbers::pi / 2, 0, 0})};
  const auto mechanism = rapide::examples::build_four_bar(.9, mount);
  const auto spring = rapide::examples::four_bar_spring(mechanism);
  Simulator sim(mechanism.model);
  sim.set_force_callback([spring](const Model &m, const State &s) {
    auto forces = zero_forces(m);
    add_spring(m, s, forces, spring);
    return forces;
  });
  for (int i = 0; i < 5000; ++i) {
    const auto report = sim.step(.002);
    REQUIRE(report.position_error < 1e-9);
    REQUIRE(report.orientation_error < 1e-9);
    REQUIRE(report.rank == 17);
    for (auto body : {mechanism.crank, mechanism.coupler, mechanism.follower}) {
      const auto &s = sim.state().bodies[body];
      REQUIRE(std::abs(s.pose.position.y()) < 1e-8);
      REQUIRE(std::abs(s.velocity.y()) < 1e-8);
      const Vec3 omega = s.pose.orientation * s.omega;
      REQUIRE(std::abs(omega.x()) + std::abs(omega.z()) < 1e-8);
    }
  }
  const double angle =
      joint_position(sim.model(), sim.state(), mechanism.drive);
  REQUIRE(angle < .75);
  const double length = std::sqrt(1.25 - std::cos(angle));
  const double spring_torque = spring.stiffness *
                               (spring.rest_length - length) * .5 *
                               std::sin(angle) / length;
  REQUIRE(std::abs(spring_torque - 3 * 9.81 * std::cos(angle)) < 1e-4);
  REQUIRE(std::abs(joint_velocity(sim.model(), sim.state(), mechanism.drive)) <
          1e-5);
  const auto &chassis = sim.state().bodies[mechanism.chassis];
  REQUIRE((chassis.pose.position - mount.position).norm() == 0);
  REQUIRE(chassis.pose.orientation.angularDistance(mount.orientation) < 1e-15);
  REQUIRE(chassis.velocity.norm() == 0);
  REQUIRE(chassis.omega.norm() == 0);
}

TEST_CASE("Maximal free body follows gravity and body-axis torque") {
  ModelBuilder b;
  const auto orientation = rotation_increment(Vec3{.3, .7, -.2});
  const auto id = b.add_body("body", 2, Vec3{1, 2, 3}.asDiagonal(),
                             {{1, 2, 3}, orientation}, Vec3{.1, .2, 0});
  Simulator sim(b.build());
  const Vec3 initial = sim.state().bodies[id].pose.position;
  auto f = zero_forces(sim.model());
  f[id].torque = orientation * Vec3{0, 2, 0};
  sim.step(.01, f);
  REQUIRE((sim.state().bodies[id].omega - Vec3{0, .01, 0}).norm() < 1e-12);
  REQUIRE((sim.state().bodies[id].velocity - Vec3{0, 0, -.0981}).norm() <
          1e-12);
  REQUIRE(
      (sim.state().bodies[id].pose.position - initial - Vec3{0, 0, -.000981})
          .norm() < 1e-12);
  REQUIRE(sim.state().bodies[id].pose.orientation.norm() == Approx(1));
  REQUIRE(sim.report().constraint_rows == 0);
}

TEST_CASE("Maximal joint Jacobians match tangent finite differences") {
  for (auto type : {JointType::Ball, JointType::Fixed, JointType::Revolute,
                    JointType::Prismatic}) {
    INFO("Joint type " << static_cast<int>(type));
    ModelBuilder b;
    auto a = b.add_body("a", 2, Mat3::Identity(),
                        {{.1, -.2, .3}, rotation_increment(Vec3{.2, .3, -.1})},
                        Vec3{.1, 0, -.1});
    auto c = b.add_body("b", 3, Mat3::Identity(),
                        {{.4, .3, -.2}, rotation_increment(Vec3{-.3, .1, .4})},
                        Vec3{0, .2, 0});
    b.add_joint(type, a, c,
                {{.2, -.1, .3}, rotation_increment(Vec3{.1, -.2, .1})},
                {{-.1, .2, .1}, rotation_increment(Vec3{.2, .1, -.1})});
    const auto m = b.build();
    const auto constraints = assemble_constraints(m, m.initial_state);
    Eigen::MatrixXd numeric(constraints.residual.size(), m.nv);
    const double h = 1e-6;
    for (int k = 0; k < m.nv; ++k) {
      Eigen::VectorXd increment = Eigen::VectorXd::Zero(m.nv);
      increment(k) = h;
      auto plus = m.initial_state, minus = m.initial_state;
      retract(m, plus, increment);
      retract(m, minus, -increment);
      numeric.col(k) = (assemble_constraints(m, plus).residual -
                        assemble_constraints(m, minus).residual) /
                       (2 * h);
    }
    REQUIRE((numeric - constraints.jacobian).cwiseAbs().maxCoeff() < 2e-9);
  }
}

TEST_CASE("Maximal free rotation includes the gyroscopic torque") {
  ModelBuilder b;
  auto id = b.add_body("rotor", 1, Vec3{1, 2, 3}.asDiagonal());
  Simulator sim(b.build());
  sim.gravity.setZero();
  auto state = sim.state();
  state.bodies[id].omega = Vec3{1, 2, 3};
  sim.set_state(state);
  sim.step(.001);
  REQUIRE(
      (sim.state().bodies[id].omega - Vec3{.994, 2.003, 3 - .002 / 3}).norm() <
      1e-12);
}

TEST_CASE("Maximal fixed joint assembles and supports an offset COM") {
  ModelBuilder b;
  const Vec3 com{.3, 0, 0};
  auto id = b.add_body(
      "fixed", 2, Mat3::Identity(),
      {{.01, -.02, .01}, rotation_increment(Vec3{.01, .02, -.03})}, com);
  b.add_joint(JointType::Fixed, 0, id);
  Simulator sim(b.build());
  for (int i = 0; i < 100; ++i) {
    sim.step(.01);
  }
  REQUIRE((sim.state().bodies[id].pose.position - com).norm() < 1e-9);
  REQUIRE(sim.state().bodies[id].velocity.norm() < 1e-10);
  REQUIRE(sim.report().rank == 6);
  REQUIRE(sim.report().constraint_impulses(2) == Approx(.1962).margin(1e-9));
}

TEST_CASE("Maximal slider supports spring equilibrium and actuation") {
  ModelBuilder b;
  auto id = b.add_body("slider", 2, Mat3::Identity(), {{0, 0, .4}});
  auto j = b.add_joint(JointType::Prismatic, 0, id);
  Simulator sim(b.build());
  sim.set_force_callback([j](const Model &m, const State &s) {
    auto f = zero_forces(m);
    add_joint_spring(m, s, f, j, 100, 5, .5962);
    return f;
  });
  for (int i = 0; i < 100; ++i) {
    sim.step(.002);
  }
  REQUIRE(joint_position(sim.model(), sim.state(), j) ==
          Approx(.4).margin(1e-10));
  REQUIRE(sim.report().rank == 5);
  auto f = zero_forces(sim.model());
  add_joint_effort(sim.model(), sim.state(), f, j, 21.62);
  sim.step(.01, f);
  REQUIRE(joint_velocity(sim.model(), sim.state(), j) ==
          Approx(.01).margin(1e-10));
}

TEST_CASE("Maximal ball joint permits rotation while holding its anchor") {
  ModelBuilder b;
  auto id = b.add_body("pendulum", 1, Mat3::Identity(), {{1, 0, 0}});
  b.add_joint(JointType::Ball, 0, id, {}, {{-1, 0, 0}});
  Simulator sim(b.build());
  for (int i = 0; i < 1000; ++i) {
    sim.step(.001);
  }
  REQUIRE(world_point(sim.model(), sim.state(), id, Vec3{-1, 0, 0}).norm() <
          2e-9);
  REQUIRE(sim.state().bodies[id].pose.position.z() < -.1);
  REQUIRE(sim.report().rank == 3);
}

TEST_CASE("Maximal four-bar handles redundant rows and retains one degree of "
          "freedom") {
  const auto mechanism = rapide::examples::build_four_bar();
  Simulator sim(mechanism.model);
  sim.gravity.setZero();
  REQUIRE(sim.report().constraint_rows == 20);
  REQUIRE(sim.report().rank == 17);
  auto state = sim.state();
  state.bodies[mechanism.coupler].pose.position += Vec3{.005, -.003, .002};
  sim.set_state(state);
  const double initial =
      joint_position(sim.model(), sim.state(), mechanism.drive);
  for (int i = 0; i < 2000; ++i) {
    auto f = zero_forces(sim.model());
    add_joint_effort(sim.model(), sim.state(), f, mechanism.drive, .3);
    const auto report = sim.step(.001, f);
    REQUIRE(report.position_error < 1e-9);
    REQUIRE(report.orientation_error < 1e-9);
    REQUIRE(report.velocity_error < 1e-8);
  }
  REQUIRE(joint_position(sim.model(), sim.state(), mechanism.drive) >
          initial + .05);
  REQUIRE(sim.report().rank == 17);
}

TEST_CASE("Maximal spring forces conserve resultant force and moment") {
  ModelBuilder b;
  auto a = b.add_body("a", 1, Mat3::Identity(), {{0, 0, 0}});
  auto c = b.add_body("b", 1, Mat3::Identity(), {{1, 1, 0}});
  const auto m = b.build();
  auto f = zero_forces(m);
  add_spring(m, m.initial_state, f, a, Vec3{0, .2, 0}, c, Vec3{.1, 0, 0}, 100,
             2, .5);
  REQUIRE((f[a].force + f[c].force).norm() < 1e-12);
  const Vec3 moment = f[a].torque + f[c].torque +
                      m.initial_state.bodies[c].pose.position.cross(f[c].force);
  REQUIRE(moment.norm() < 1e-12);
}

TEST_CASE("Maximal four-bar converges to its analytic driven motion") {
  const auto mechanism = rapide::examples::build_four_bar();
  const auto rollout = [&](double dt) {
    Simulator sim(mechanism.model);
    sim.gravity.setZero();
    for (int i = 0; i < static_cast<int>(std::round(.5 / dt)); ++i) {
      auto f = zero_forces(sim.model());
      add_joint_effort(sim.model(), sim.state(), f, mechanism.drive, .3);
      sim.step(dt, f);
    }
    return joint_position(sim.model(), sim.state(), mechanism.drive);
  };
  const double effective_inertia = 2 * (1. / 12 + .25) + 2;
  const double expected = .6 + .5 * (.3 / effective_inertia) * .5 * .5;
  const double coarse = std::abs(rollout(.002) - expected);
  const double fine = std::abs(rollout(.0005) - expected);
  REQUIRE(fine < coarse * .4);
  REQUIRE(fine < 2e-5);
}

TEST_CASE("Maximal hinge rotates through full turns without locking") {
  ModelBuilder b;
  const auto id = b.add_body("rotor", 1, Mat3::Identity());
  b.add_joint(JointType::Revolute, 0, id);
  Simulator sim(b.build());
  sim.gravity.setZero();
  auto state = sim.state();
  state.bodies[id].omega.z() = 4;
  sim.set_state(state);
  for (int i = 0; i < 2000; ++i) {
    sim.step(.002);
  }
  REQUIRE(sim.state().bodies[id].omega.z() == Approx(4).margin(1e-9));
  REQUIRE(sim.state().bodies[id].pose.orientation.angularDistance(
              rotation_increment(Vec3{0, 0, 16})) < 1e-9);
  REQUIRE(sim.report().rank == 5);
}

TEST_CASE("Maximal failure leaves state and time unchanged") {
  const auto mechanism = rapide::examples::build_four_bar();
  Simulator sim(mechanism.model);
  const auto before = sim.state();
  REQUIRE_THROWS_AS(sim.step(-.01), std::invalid_argument);
  auto forces = zero_forces(sim.model());
  forces[mechanism.crank].force.x() = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(sim.step(.01, forces), std::invalid_argument);
  REQUIRE(sim.time() == 0);
  REQUIRE((sim.state().bodies[mechanism.crank].pose.position -
           before.bodies[mechanism.crank].pose.position)
              .norm() == 0);
  auto invalid = before;
  invalid.bodies[0].pose.position.x() = 1;
  REQUIRE_THROWS_AS(sim.set_state(invalid), std::invalid_argument);
}

TEST_CASE("Maximal inconsistent constraints report assembly failure") {
  ModelBuilder b;
  auto id = b.add_body("body", 1, Mat3::Identity());
  b.add_joint(JointType::Ball, 0, id);
  b.add_joint(JointType::Ball, 0, id, {{1, 0, 0}});
  REQUIRE_THROWS_AS(Simulator(b.build()), std::runtime_error);
  REQUIRE_THROWS_AS(b.add_body("invalid", 1, Mat3::Zero()),
                    std::invalid_argument);
}

TEST_CASE("Maximal builder accepts shared joint types and rejects unsupported "
          "types") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  const auto joint = builder.add_joint(rapide::JointType::Ball, 0, body);
  REQUIRE(JointConstraints(builder.build().joints[joint].type).rows() == 3);
  REQUIRE_THROWS_AS(builder.add_joint(rapide::JointType::Free, 0, body),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      builder.add_joint(static_cast<rapide::JointType>(999), 0, body),
      std::invalid_argument);
  REQUIRE(builder.build().joints.size() == 1);
}

TEST_CASE("Pose correction preserves linear and total angular momentum") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("asymmetric", 2, Vec3{.2, .3, .4}.asDiagonal(),
                       {{.3, -.4, .8}, rotation_increment(Vec3{.3, -.2, .1})});
  const auto model = builder.build();
  auto state = model.initial_state;
  auto &s = state.bodies[body];
  s.velocity = {1, -.2, .4};
  s.omega = {.7, -.4, .3};
  const Vec3 momentum = model.bodies[body].mass * s.velocity;
  const auto angular = [&]() -> Vec3 {
    return s.pose.orientation * (model.bodies[body].inertia * s.omega) +
           s.pose.position.cross(model.bodies[body].mass * s.velocity);
  };
  const Vec3 initial = angular();
  Eigen::VectorXd delta = Eigen::VectorXd::Zero(model.nv);
  SECTION("Orientation correction") { delta.head<3>() = Vec3{.1, -.2, .07}; }
  SECTION("Translation correction") { delta.tail<3>() = Vec3{.03, -.02, .04}; }
  SECTION("Combined correction") { delta << .1, -.2, .07, .03, -.02, .04; }
  correct_poses(model, state, delta);
  REQUIRE((angular() - initial).norm() < 1e-12);
  REQUIRE((model.bodies[body].mass * s.velocity - momentum).norm() < 1e-12);
  REQUIRE((s.pose.position - model.initial_state.bodies[body].pose.position -
           delta.tail<3>())
              .norm() < 1e-12);
  REQUIRE(s.pose.orientation.norm() == Approx(1));
}

namespace {
// A bar hinged to the world about z at one end, with its COM offset along x.
struct DrivenBar {
  Model model;
  JointId hinge;
  double inertia;
};

DrivenBar driven_bar(double mass, double moment, double offset) {
  ModelBuilder b;
  const auto bar = b.add_body("bar", mass, Vec3{moment, moment, moment}.asDiagonal(),
                              {}, Vec3{offset, 0, 0});
  const auto hinge = b.add_joint(JointType::Revolute, 0, bar);
  return {b.build(), hinge, moment + mass * offset * offset};
}
} // namespace

TEST_CASE("Joint drive matches the implicit servo update of one hinge") {
  for (auto mode : {ConstraintStabilization::Projection,
                    ConstraintStabilization::Baumgarte}) {
    const auto bar = driven_bar(2, .03, .4);
    SolverOptions options;
    options.stabilization = mode;
    Simulator sim(bar.model, options);
    sim.gravity.setZero();
    const double ke = 70, kd = 3, target = .5, rate = -.2, dt = .004;
    sim.set_joint_drive(bar.hinge, ke, kd, target, rate);
    for (int i = 0; i < 200; ++i) {
      // Start each check from the committed state: integrating the offset
      // COM changes the angle at second order in dt.
      const double q = joint_position(sim.model(), sim.state(), bar.hinge);
      const double w = joint_velocity(sim.model(), sim.state(), bar.hinge);
      const auto report = sim.step(dt);
      const double next = (bar.inertia * w + dt * (ke * (target - q) + kd * rate)) /
                          (bar.inertia + dt * dt * ke + dt * kd);
      REQUIRE(report.drive_impulses.size() == 1);
      // Baumgarte tolerates a small anchor gap, which shifts the lever arm.
      REQUIRE(report.drive_impulses(0) ==
              Approx(bar.inertia * (next - w))
                  .margin(mode == ConstraintStabilization::Projection ? 1e-10 : 1e-5));
      REQUIRE(report.rank == 5);
      // The impulse above is the exact check. The committed rate also
      // reflects the pose update of the offset COM.
      REQUIRE(joint_velocity(sim.model(), sim.state(), bar.hinge) ==
              Approx(next).margin(1e-3));
      REQUIRE(joint_position(sim.model(), sim.state(), bar.hinge) ==
              Approx(q + dt * next).margin(1e-6));
    }
  }
}

TEST_CASE("Joint drive armature adds rotor inertia to one hinge") {
  const auto bar = driven_bar(2, .03, .4);
  Simulator sim(bar.model);
  sim.gravity.setZero();
  const double ke = 70, kd = 3, target = .5, armature = .06, dt = .004;
  sim.set_joint_drive(bar.hinge, ke, kd, target, 0, armature);
  for (int i = 0; i < 200; ++i) {
    const double q = joint_position(sim.model(), sim.state(), bar.hinge);
    const double w = joint_velocity(sim.model(), sim.state(), bar.hinge);
    const auto report = sim.step(dt);
    const double inertia = bar.inertia + armature;
    const double next = (inertia * w + dt * ke * (target - q)) /
                        (inertia + dt * dt * ke + dt * kd);
    // The row impulse is everything the rotor and servo apply to the link.
    REQUIRE(report.drive_impulses(0) ==
            Approx(bar.inertia * (next - w)).margin(1e-10));
  }
  // Armature alone leaves a spinning hinge at constant speed.
  Simulator free(bar.model);
  free.gravity.setZero();
  free.set_joint_drive(bar.hinge, 0, 0, 0, 0, armature);
  REQUIRE(free.step(dt).drive_impulses(0) == Approx(0).margin(1e-12));
  REQUIRE_THROWS_AS(free.set_joint_drive(bar.hinge, 1, 0, 0, 0, -1.),
                    std::invalid_argument);
}

TEST_CASE("Joint drive effort limit saturates the servo torque") {
  for (double armature : {0., .06}) {
    const auto bar = driven_bar(2, .03, .4);
    Simulator sim(bar.model);
    sim.gravity.setZero();
    const double ke = 400, kd = 60, target = 1.2, limit = 3, dt = .002;
    sim.set_joint_drive(bar.hinge, ke, kd, target, 0, armature, limit);
    const double inertia = bar.inertia + armature;
    int saturated = 0, free = 0;
    for (int i = 0; i < 1500; ++i) {
      const double q = joint_position(sim.model(), sim.state(), bar.hinge);
      const double w = joint_velocity(sim.model(), sim.state(), bar.hinge);
      const auto report = sim.step(dt);
      // The implicit servo update, clamped to the limit, gives the new rate.
      const double wanted =
          (inertia * w + dt * ke * (target - q)) /
          (inertia + dt * dt * ke + dt * kd);
      const double torque = inertia * (wanted - w) / dt;
      const double next =
          w + dt * std::clamp(torque, -limit, limit) / inertia;
      saturated += std::abs(torque) > limit;
      free += std::abs(torque) < limit;
      REQUIRE(report.drive_impulses(0) ==
              Approx(bar.inertia * (next - w)).margin(1e-8));
    }
    // The far target saturates first, then the servo settles freely.
    REQUIRE(saturated > 50);
    REQUIRE(free > 50);
    REQUIRE(joint_position(sim.model(), sim.state(), bar.hinge) ==
            Approx(target).margin(1e-3));
  }
  const auto bar = driven_bar(2, .03, .4);
  Simulator sim(bar.model);
  REQUIRE_THROWS_AS(sim.set_joint_drive(bar.hinge, 1, 0, 0, 0, 0, 0.),
                    std::invalid_argument);
  // A limit needs a servo to bound.
  REQUIRE_THROWS_AS(sim.set_joint_drive(bar.hinge, 0, 0, 0, 0, .1, 5.),
                    std::invalid_argument);
}

TEST_CASE("Stiff joint drives hold a light chain against gravity") {
  // Explicit servo torques diverge here: dt * damping / inertia exceeds 1000.
  ModelBuilder b;
  int parent = 0;
  std::vector<JointId> hinges;
  const auto side = rotation_increment(Vec3{std::numbers::pi / 2, 0, 0});
  for (int i = 0; i < 4; ++i) {
    const Pose pose{{.1 * i, 0, 0}};
    const auto link = b.add_body("link" + std::to_string(i), .05,
                                 Vec3{2e-6, 2e-5, 2e-5}.asDiagonal(), pose,
                                 Vec3{.05, 0, 0});
    hinges.push_back(b.add_joint(JointType::Revolute, parent, link,
                                 {{i ? .1 : 0, 0, 0}, side}, {Vec3::Zero(), side}));
    parent = link;
  }
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = .2;
  Simulator sim(b.build(), options);
  for (std::size_t i = 0; i < hinges.size(); ++i) {
    sim.set_joint_drive(hinges[i], 400, 20, i == 1 ? .3 : 0);
  }
  for (int i = 0; i < 3000; ++i) {
    const auto report = sim.step(.001);
    REQUIRE(report.position_error < 1e-4);
  }
  double effort = 0;
  for (std::size_t i = 0; i < hinges.size(); ++i) {
    const double q = joint_position(sim.model(), sim.state(), hinges[i]);
    REQUIRE(std::abs(q - (i == 1 ? .3 : 0)) < 5e-3);
    REQUIRE(std::abs(joint_velocity(sim.model(), sim.state(), hinges[i])) < 1e-6);
    // At rest the proportional term alone carries the gravity moment.
    if (i == 0) {
      effort = 400 * -q;
    }
  }
  REQUIRE(std::abs(sim.report().drive_impulses(0) / .001 - effort) < 1e-6);
  REQUIRE(std::abs(effort) > .05);
}

TEST_CASE("Prismatic drives damp sliding and conserve momentum") {
  const auto tilt = rotation_increment(Vec3{.4, -.3, .2});
  const double kd = 50, dt = .002;
  {
    // On a world-fixed rail the update is scalar.
    ModelBuilder b;
    const auto slider = b.add_body("slider", 1.5, Vec3{.01, .02, .03}.asDiagonal(),
                                   {}, Vec3{.02, .03, -.01});
    const auto rail = b.add_joint(JointType::Prismatic, 0, slider,
                                  {Vec3::Zero(), tilt}, {Vec3::Zero(), tilt});
    Simulator sim(b.build());
    sim.gravity.setZero();
    sim.set_joint_drive(rail, 30, kd, .1);
    auto f = zero_forces(sim.model());
    f[slider].force = tilt * Vec3{0, 0, 4};
    for (int i = 0; i < 100; ++i) {
      const double q = joint_position(sim.model(), sim.state(), rail);
      const double v = joint_velocity(sim.model(), sim.state(), rail);
      const auto report = sim.step(dt, f);
      const double next = (1.5 * v + dt * (4 + 30 * (.1 - q))) /
                          (1.5 + dt * dt * 30 + dt * kd);
      REQUIRE(joint_velocity(sim.model(), sim.state(), rail) ==
              Approx(next).margin(1e-10));
      REQUIRE(report.drive_impulses(0) ==
              Approx(1.5 * (next - v) - dt * 4).margin(1e-10));
    }
  }
  ModelBuilder b;
  const auto start = rotation_increment(Vec3{.1, .2, .3});
  const Mat3 base_inertia = Vec3{.2, .3, .4}.asDiagonal();
  const Mat3 slider_inertia = Vec3{.01, .02, .03}.asDiagonal();
  const auto base = b.add_body("base", 3, base_inertia, {{0, 0, 1}, start},
                               Vec3{.05, -.02, .01});
  const auto slider = b.add_body("slider", 1, slider_inertia,
                                 {start * Vec3{.3, .1, .2} + Vec3{0, 0, 1}, start},
                                 Vec3{.02, .03, -.01});
  const auto rail = b.add_joint(JointType::Prismatic, base, slider,
                                {{.3, .1, .2}, tilt}, {Vec3::Zero(), tilt});
  const auto ball = b.add_joint(JointType::Ball, 0, base, {{0, 0, 1}}, {});
  {
    Simulator sim(b.build());
    REQUIRE_THROWS(sim.set_joint_drive(ball, 10, 1, 0));
    REQUIRE_THROWS(sim.set_joint_drive(rail, -1, 1, 0));
    REQUIRE_THROWS(sim.set_joint_drive(
        rail, 1, 1, std::numeric_limits<double>::quiet_NaN()));
    REQUIRE_THROWS(Simulator(b.build(), Backend::ABA).set_joint_drive(rail, 1, 1, 0));
  }
  // Without the ball the pair floats, so the damper is an internal wrench.
  ModelBuilder pair;
  pair.add_body("base", 3, base_inertia, {{0, 0, 1}, start}, Vec3{.05, -.02, .01});
  pair.add_body("slider", 1, slider_inertia,
                {start * Vec3{.3, .1, .2} + Vec3{0, 0, 1}, start},
                Vec3{.02, .03, -.01});
  pair.add_joint(JointType::Prismatic, base, slider, {{.3, .1, .2}, tilt},
                 {Vec3::Zero(), tilt});
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  Simulator sim(pair.build(), options);
  sim.gravity.setZero();
  auto state = sim.state();
  const Vec3 axis = state.bodies[base].pose.orientation * tilt * Vec3::UnitZ();
  state.bodies[slider].velocity = .8 * axis;
  sim.set_state(state);
  // Evaluate new velocities at the poses of the impulse solve. Advancing
  // the orientation at constant body rate turns the spin by itself.
  const auto momentum = [&](const State &poses) {
    Eigen::Matrix<double, 6, 1> total = Eigen::Matrix<double, 6, 1>::Zero();
    const double mass[] = {3, 1};
    const Mat3 inertia[] = {base_inertia, slider_inertia};
    for (int i = 0; i < 2; ++i) {
      const auto &body = sim.state().bodies[i + 1];
      const auto &pose = poses.bodies[i + 1].pose;
      total.head<3>() += mass[i] * body.velocity;
      total.tail<3>() += pose.orientation * (inertia[i] * body.omega) +
                         mass[i] * pose.position.cross(body.velocity);
    }
    return total;
  };
  const auto before = momentum(state);
  const double initial = joint_velocity(sim.model(), sim.state(), rail);
  REQUIRE(std::abs(initial) > .3);
  sim.set_joint_drive(rail, 0, kd, 0);
  // The rail is offset from both COMs, so the damper also turns the pair.
  REQUIRE(sim.step(dt).drive_impulses.size() == 1);
  REQUIRE((momentum(state) - before).norm() < 1e-12);
  REQUIRE(sim.state().bodies[base].omega.norm() > 1e-3);
  for (int i = 0; i < 100; ++i) {
    sim.step(dt);
  }
  REQUIRE((momentum(sim.state()) - before).head<3>().norm() < 1e-10);
  REQUIRE(std::abs(joint_velocity(sim.model(), sim.state(), rail)) <
          .05 * std::abs(initial));
  sim.set_joint_drive(rail, 0, 0, 0);
  REQUIRE(sim.step(dt).drive_impulses.size() == 0);
}
