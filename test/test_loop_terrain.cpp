#include "rapide/collision/loop_terrain.hpp"
#include "rapide/simulator.hpp"
#include "rapide/contact/implicit_loop_friction.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/catch_test_macros.hpp>
using namespace rapide;
using Catch::Approx;

TEST_CASE("Loop surface forms a widthwise ground patch") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  wheel.pose.position.z() = .344;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  const auto result = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(result.tire.wrench.force.z() > 0);
  REQUIRE(result.penetration <= terrain.shape_tolerance);
  REQUIRE(std::abs(result.tire.wrench.force.y()) < 1e-5);
  const int bottom = 3 * tire.circumference_nodes / 4 * tire.section_nodes;
  REQUIRE(result.tire.state.compression[bottom] > 0);
  REQUIRE(result.tire.state.compression[bottom + 3] < 0);
  double left = 1, right = -1;
  for (size_t i = 0; i < result.tire.points.size(); ++i) {
    if (result.tire.normal_forces[i] > .01) {
      left = std::min(left, result.tire.points[i].y());
      right = std::max(right, result.tire.points[i].y());
    }
  }
  // At deeper indentation shoulder samples should join the patch.
  wheel.pose.position.z() = .337;
  const auto deeper = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(deeper.tire.wrench.force.z() > result.tire.wrench.force.z());
  for (size_t i = 0; i < deeper.tire.points.size(); ++i) {
    if (deeper.tire.normal_forces[i] > .01) {
      left = std::min(left, deeper.tire.points[i].y());
      right = std::max(right, deeper.tire.points[i].y());
    }
  }
  REQUIRE(right - left > .02);
}

TEST_CASE("An off-center ridge deforms the two sides differently") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  wheel.pose.position.z() = .337;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(2, .025, .1), {{0, .04, -.05}});
  const auto result = terrain.compute(tire, wheel, {}, .001);
  const int bottom = 3 * tire.circumference_nodes / 4 * tire.section_nodes;
  REQUIRE(result.tire.wrench.force.z() > 0);
  REQUIRE(std::abs(result.tire.wrench.torque.x()) > .01);
  REQUIRE(std::abs(result.tire.state.compression[bottom + 1] -
                   result.tire.state.compression[bottom + 11]) > .001);
  REQUIRE(result.penetration <= terrain.shape_tolerance);
}

TEST_CASE("Triangle-interior collision cannot pass between the loops") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  wheel.pose.position.z() = .4;
  const auto nodes = tire.vertices(wheel);
  const auto face = tire.triangles()[3 * tire.circumference_nodes / 4 *
                                     tire.section_nodes * 2];
  const Vec3 center = (nodes[face[0]] + nodes[face[1]] + nodes[face[2]]) / 3;
  const Vec3 normal = (nodes[face[1]] - nodes[face[0]])
                          .cross(nodes[face[2]] - nodes[face[0]])
                          .normalized();
  const Vec3 obstacle = center + normal * .0022;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Sphere>(.003), {{obstacle}});
  for (const auto &node : nodes) {
    REQUIRE((node - obstacle).norm() > .003 + terrain.skin);
  }
  const auto query = terrain.query(tire, wheel, {});
  REQUIRE(query.minimum_clearance < -.001);
  bool interior = false;
  for (const auto &c : query.contacts) {
    interior |= c.nodes == face && c.weights.minCoeff() > .05 && c.gap < 0;
  }
  REQUIRE(interior);
  const auto result = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(result.tire.wrench.force.norm() > 0);
  REQUIRE(result.penetration <= terrain.shape_tolerance);
}

TEST_CASE("Loop tire and terrain rotate together in three dimensions") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  wheel.pose.position.z() = .344;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(2, 2, .1), {{0, 0, -.05}});
  const auto original = terrain.compute(tire, wheel, {}, .001);
  const auto q = rotation_increment(Vec3{.3, -.2, .4});
  const Vec3 translation{.3, -.1, .7};
  collision::LoopTerrain rotated;
  rotated.add(std::make_shared<coal::Box>(2, 2, .1),
              {q * Vec3{0, 0, -.05} + translation, q});
  wheel.pose = {q * wheel.pose.position + translation, q};
  const auto result = rotated.compute(tire, wheel, {}, .001);
  REQUIRE((result.tire.wrench.force - q * original.tire.wrench.force).norm() <
          .05);
  REQUIRE(
      (result.tire.state.compression - original.tire.state.compression).norm() <
      1e-5);
}

TEST_CASE("Free wheel drop at 1 kHz and frictionless drop at 100 Hz") {
  const bool normal_only = GENERATE(false, true);
  const double dt = normal_only ? .01 : .001;
  CAPTURE(normal_only);
  ModelBuilder builder;
  const double mass = 12, radius = .35;
  const double inertia = .5 * mass * radius * radius;
  const auto id = builder.add_body(
      "loop_wheel", mass, Vec3{inertia / 2, inertia, inertia / 2}.asDiagonal(),
      {{0, 0, .355}});
  Simulator sim(builder.build());
  LoopTire tire;
  if (normal_only) {
    tire.friction = 0;
  }
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  LoopTireState state;
  double peak = 0, penetration = 0, last_force = 0;
  for (int i = 0; i < int((normal_only ? 2. : .4) / dt); ++i) {
    const auto result =
        terrain.compute(tire, sim.state().bodies[id], state, dt);
    auto forces = zero_forces(sim.model());
    forces[id] = result.tire.wrench;
    sim.step(dt, forces);
    state = result.tire.state;
    peak = std::max(peak, state.compression.maxCoeff());
    penetration = std::max(penetration, result.penetration);
    last_force = result.tire.wrench.force.z();
  }
  REQUIRE(peak > .002);
  REQUIRE(peak < tire.max_deformation);
  REQUIRE(penetration <= terrain.shape_tolerance);
  REQUIRE(sim.state().bodies[id].pose.position.z() > .33);
  REQUIRE(sim.state().bodies[id].pose.position.z() < .35);
  REQUIRE(last_force == Approx(mass * 9.81).epsilon(.1));
}

TEST_CASE("Controlled edge and ridge indentation works at 100 Hz") {
  const bool ridge = GENERATE(false, true);
  LoopTire tire;
  tire.friction = 0;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(1, ridge ? .025 : .5, .1),
              {{ridge ? 0. : -.5, ridge ? .04 : 0., -.05}});
  BodyState wheel;
  wheel.pose.position = {ridge ? 0. : .025, 0, .365};
  LoopTireState state;
  double peak = 0, penetration = 0, last_height = .365;
  for (int i = 0; i < 400; ++i) {
    const double time = .01 * i;
    double amount = 0;
    if (time >= .4 && time < 1.4) {
      amount = .5 - .5 * std::cos(std::numbers::pi * (time - .4));
    } else if (time >= 1.4 && time <= 2.2) {
      amount = 1;
    } else if (time > 2.2 && time < 3.2) {
      amount = .5 + .5 * std::cos(std::numbers::pi * (time - 2.2));
    }
    wheel.pose.position.z() = .365 - .028 * amount;
    wheel.velocity.z() = (wheel.pose.position.z() - last_height) / .01;
    last_height = wheel.pose.position.z();
    const auto result = terrain.compute(tire, wheel, state, .01);
    state = result.tire.state;
    peak = std::max(peak, state.compression.maxCoeff());
    penetration = std::max(penetration, result.penetration);
    REQUIRE(result.tire.wrench.force.allFinite());
  }
  REQUIRE(peak > .005);
  REQUIRE(peak < tire.max_deformation);
  REQUIRE(penetration <= terrain.shape_tolerance);
  REQUIRE(state.compression.norm() < 1e-5);
}

TEST_CASE("Implicit friction stabilizes the free loop wheel drop at 100 Hz") {
  const double speed = GENERATE(0., .1);
  CAPTURE(speed);
  ModelBuilder builder;
  const auto id = builder.add_body("wheel", 12,
      Vec3{.3675, .735, .3675}.asDiagonal(), {{0, 0, .355}});
  Simulator sim(builder.build());
  auto initial = sim.state();
  initial.bodies[id].velocity.x() = speed;
  sim.set_state(initial);
  LoopTire tire;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  LoopTireState history;
  double peak = 0, penetration = 0, last_force = 0;
  for (int i = 0; i < 200; ++i) {
    const auto result = terrain.compute(tire, sim.state().bodies[id], history, .01);
    const auto friction = implicit_loop_friction(tire, sim.model().bodies[id],
        sim.state().bodies[id], result.tire, result.contacts, .01);
    auto forces = zero_forces(sim.model());
    forces[id] = friction.wrench;
    sim.step(.01, forces);
    REQUIRE(sim.state().bodies[id].velocity.norm() < .6);
    REQUIRE(sim.state().bodies[id].omega.norm() < 2);
    history = result.tire.state;
    peak = std::max(peak, history.compression.maxCoeff());
    penetration = std::max(penetration, result.penetration);
    last_force = friction.wrench.force.z();
  }
  REQUIRE(peak > .002);
  REQUIRE(peak < tire.max_deformation);
  REQUIRE(penetration <= terrain.shape_tolerance);
  REQUIRE(sim.state().bodies[id].pose.position.z() > .33);
  REQUIRE(sim.state().bodies[id].pose.position.z() < .35);
  if (speed == 0) {
    REQUIRE(sim.state().bodies[id].pose.position.z() == Approx(.339826).margin(.0001));
    REQUIRE(sim.state().bodies[id].velocity.norm() < .001);
    REQUIRE(sim.state().bodies[id].omega.norm() < .001);
  }
  REQUIRE(last_force == Approx(12 * 9.81).epsilon(.01));
}
