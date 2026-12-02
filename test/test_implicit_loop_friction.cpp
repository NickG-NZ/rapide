#include "rapide/contact/implicit_loop_friction.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using namespace rapide;
using Catch::Approx;

namespace {
Body wheel_body() {
  Body body;
  body.mass = 12;
  body.inertia = Vec3{.3675, .735, .3675}.asDiagonal();
  body.inverse_inertia = body.inertia.inverse();
  return body;
}

LoopTireResponse patch(int count, Vec3 point, double load) {
  LoopTireResponse result;
  result.points.assign(count, point);
  result.normal_forces.assign(count, load);
  result.deformation_velocities.assign(count, Vec3::Zero());
  return result;
}
}

TEST_CASE("Implicit friction matches the backward Euler scalar solution") {
  LoopTire tire;
  BodyState wheel;
  wheel.velocity.x() = 2;
  const auto body = wheel_body();
  const auto normal = patch(1, Vec3::Zero(), 10000);
  const auto result = implicit_loop_friction(tire, body, wheel, normal,
                                             {LoopTireContact{}}, .01);
  REQUIRE(result.velocity.x() == Approx(2 / (1 + .01 * 300 / 12)).margin(1e-8));
  REQUIRE(result.impulses[0].x() == Approx(-.01 * 300 * result.velocity.x()).margin(1e-7));
  REQUIRE(result.residual <= 1e-8);
  REQUIRE(result.omega.norm() < 1e-10);
  REQUIRE(result.velocity.x() > 0);
}

TEST_CASE("Many friction contacts are solved together including wheel torque") {
  LoopTire tire;
  const auto body = wheel_body();
  BodyState wheel;
  wheel.velocity.x() = 2;
  const int count = 32;
  const Vec3 arm{0, 0, -.35};
  const auto normal = patch(count, arm, 10000);
  std::vector<LoopTireContact> contacts(count);
  BodyForce external;
  external.force.z() = -count * 10000.;
  const auto result = implicit_loop_friction(tire, body, wheel, normal, contacts,
                                             .01, external, Vec3::Zero());
  const double slip = (result.velocity + result.omega.cross(arm)).x();
  const double expected = 2 / (1 + .01 * 300 * count * (1./12 + .35*.35/.735));
  REQUIRE(slip == Approx(expected).margin(1e-7));
  const double energy = .5 * body.mass * result.velocity.squaredNorm() +
                         .5 * result.omega.dot(body.inertia * result.omega);
  REQUIRE(energy < .5 * body.mass * wheel.velocity.squaredNorm());
  REQUIRE(result.omega.y() > 0);
  for (const auto &p : result.impulses) {
    REQUIRE(p.x() == Approx(-.01 * 300 * slip).margin(1e-7));
  }
}

TEST_CASE("Implicit friction respects circular caps and relative surface motion") {
  LoopTire tire;
  const auto body = wheel_body();
  BodyState wheel;
  auto normal = patch(1, Vec3::Zero(), 1);
  normal.deformation_velocities[0] = Vec3{1, 2, 0};
  LoopTireContact contact;
  contact.surface_velocity = Vec3{3, 5, 0};
  const auto result = implicit_loop_friction(tire, body, wheel, normal, {contact}, .01);
  const Vec3 slip = result.velocity + normal.deformation_velocities[0] - contact.surface_velocity;
  const Vec3 tangent{slip.x(), slip.y(), 0};
  REQUIRE(result.impulses[0].norm() == Approx(.01 * .8).margin(1e-10));
  REQUIRE(result.impulses[0].dot(tangent) < 0);
  REQUIRE(result.impulses[0].cross(tangent).norm() < 1e-8);
  REQUIRE(result.impulses[0].z() == 0);
  tire.friction = 0;
  REQUIRE(implicit_loop_friction(tire, body, wheel, normal, {contact}, .01)
              .impulses[0].norm() == 0);
  REQUIRE_THROWS_AS(implicit_loop_friction(tire, body, wheel, normal, {}, .01),
                    std::invalid_argument);
}

TEST_CASE("Implicit tire wrench predicts the actual free body velocity step") {
  ModelBuilder builder;
  const auto id = builder.add_body("wheel", 12,
      Vec3{.3675, .735, .3675}.asDiagonal());
  Simulator sim(builder.build());
  auto state = sim.state();
  state.bodies[id].velocity.x() = 2;
  sim.set_state(state);
  const auto normal = patch(4, Vec3{0, 0, -.35}, 30);
  LoopTire tire;
  const auto result = implicit_loop_friction(tire, sim.model().bodies[id],
      sim.state().bodies[id], normal, std::vector<LoopTireContact>(4), .01);
  auto forces = zero_forces(sim.model());
  forces[id] = result.wrench;
  sim.step(.01, forces);
  REQUIRE((sim.state().bodies[id].velocity - result.velocity).norm() < 1e-10);
  REQUIRE((sim.state().bodies[id].omega - result.omega).norm() < 1e-10);
}

TEST_CASE("Implicit friction is invariant under a world-frame rotation") {
  LoopTire tire;
  const auto body = wheel_body();
  BodyState wheel;
  wheel.velocity = Vec3{.2, -.1, .3};
  wheel.omega = Vec3{.1, .3, -.2};
  const auto normal = patch(2, Vec3{.1, .02, -.3}, 30);
  std::vector<LoopTireContact> contacts(2);
  const Vec3 gravity{0, 0, -9.81};
  const auto a = implicit_loop_friction(tire, body, wheel, normal, contacts, .01);
  const auto rotation = rotation_increment(Vec3{.2, -.4, .6});
  wheel.pose.orientation = rotation;
  wheel.velocity = rotation * wheel.velocity;
  auto rotated = normal;
  for (auto &p : rotated.points) p = rotation * p;
  for (auto &c : contacts) c.normal = rotation * c.normal;
  const auto b = implicit_loop_friction(tire, body, wheel, rotated, contacts,
                                        .01, {}, rotation * gravity);
  REQUIRE((b.velocity - rotation * a.velocity).norm() < 1e-7);
  REQUIRE((b.omega - a.omega).norm() < 1e-7);
  REQUIRE((b.wrench.force - rotation * a.wrench.force).norm() < 1e-5);
  REQUIRE((b.wrench.torque - rotation * a.wrench.torque).norm() < 1e-5);
}
