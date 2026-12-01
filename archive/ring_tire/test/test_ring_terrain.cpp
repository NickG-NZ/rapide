#include "examples/models/bike.hpp"
#include "examples/models/planar_wheel.hpp"
#include "rapide/collision/ring_terrain.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using namespace rapide;
using Catch::Approx;

TEST_CASE("Coal ring contacts use face normals and clear finite terrain") {
  RingTire tire;
  tire.radial_damping = 0;
  collision::RingTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(2, 2, 1), {{0, 0, -.5}});
  BodyState wheel;
  wheel.pose.position.z() = .33;
  const auto result = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(result.tire.wrench.force.z() > 0);
  REQUIRE(result.penetration <= terrain.shape_tolerance);
  for (const auto &c : result.contacts) {
    REQUIRE(c.normal.z() == Approx(1).margin(1e-6));
  }
  wheel.pose.position.x() = 2;
  const auto outside = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(outside.tire.wrench.force.norm() == 0);
}

TEST_CASE(
    "Coal resolves a box edge between tire nodes without radial normal rules") {
  RingTire tire;
  tire.radial_damping = 0;
  tire.friction = 0;
  collision::RingTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(2, 2, 1), {{-1, 0, -.5}});
  BodyState wheel;
  wheel.pose.position = {.21, 0, .25};
  wheel.pose.orientation = rotation_increment(Vec3{0, .037, 0});
  const auto result = terrain.compute(tire, wheel, {}, .001);
  REQUIRE(result.tire.wrench.force.x() > 0);
  REQUIRE(result.tire.wrench.force.z() > 0);
  REQUIRE(result.penetration <= terrain.shape_tolerance);
  bool between = false, diagonal = false;
  for (const auto &c : result.contacts) {
    const double sample = c.angle * tire.nodes / (2 * std::numbers::pi);
    between |= std::abs(sample - std::round(sample)) > .01;
    diagonal |= c.normal.x() > .1 && c.normal.z() > .1;
  }
  REQUIRE(between);
  REQUIRE(diagonal);
}

TEST_CASE("Coal ring geometry is covariant under a rigid rotation") {
  RingTire tire;
  tire.radial_damping = 0;
  tire.friction = 0;
  BodyState wheel;
  wheel.pose.position = {.21, 0, .25};
  collision::RingTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(2, 2, 1), {{-1, 0, -.5}});
  const auto first = terrain.compute(tire, wheel, {}, .001);
  const auto q = rotation_increment(Vec3{.2, .4, -.3});
  const Vec3 t{2, -1, 3};
  wheel.pose = {q * wheel.pose.position + t, q};
  collision::RingTerrain rotated;
  rotated.add(std::make_shared<coal::Box>(2, 2, 1),
              {q * Vec3{-1, 0, -.5} + t, q});
  const auto second = rotated.compute(tire, wheel, {}, .001);
  REQUIRE((q * first.tire.wrench.force - second.tire.wrench.force).norm() < .1);
  REQUIRE(
      (first.tire.state.compression - second.tire.state.compression).norm() <
      1e-5);
}

TEST_CASE("Dropped ring wheel settles and supports its weight") {
  auto model = examples::build_planar_wheel(.40, 0);
  Simulator sim(model.model);
  RingTire tire;
  collision::RingTerrain terrain;
  terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  RingTireState history;
  double max_compression = 0;
  double last_force = 0;
  for (int step = 0; step < 4000; ++step) {
    auto response =
        terrain.compute(tire, sim.state().bodies[model.wheel], history, .0005);
    auto forces = zero_forces(sim.model());
    forces[model.wheel] = response.tire.wrench;
    sim.step(.0005, forces);
    history = response.tire.state;
    last_force = response.tire.wrench.force.z();
    max_compression = std::max(max_compression, history.compression.maxCoeff());
  }
  REQUIRE(max_compression > .005);
  REQUIRE(sim.state().bodies[model.wheel].pose.position.z() > .30);
  REQUIRE(std::abs(sim.state().bodies[model.wheel].velocity.z()) < .01);
  REQUIRE(last_force == Approx(12 * 9.81).epsilon(.02));
}

TEST_CASE("Ring bike descends six sharp steps and reaches the landing") {
  const auto bike = examples::build_bike(1.5, 0, .02);
  Simulator sim(bike.model);
  RingTire tire;
  collision::RingTerrain terrain;
  terrain.add(std::make_shared<coal::Box>(6, 2, 1), {{-2, 0, -.5}});
  for (int stair = 0; stair < 6; ++stair) {
    terrain.add(std::make_shared<coal::Box>(.45, 2, 1),
                {{1.225 + .45 * stair, 0, -.5 - .08 * (stair + 1)}});
  }
  terrain.add(std::make_shared<coal::Box>(12, 2, 1), {{9.7, 0, -.98}});
  RingTireState rear, front;
  double peak = 0, penetration = 0, joint_error = 0;
  bool edge_loaded = false;
  for (int step = 0; step < 6000; ++step) {
    const auto r =
        terrain.compute(tire, sim.state().bodies[bike.rear], rear, .0005);
    const auto f =
        terrain.compute(tire, sim.state().bodies[bike.front], front, .0005);
    peak = std::max({peak, r.tire.state.compression.maxCoeff(),
                     f.tire.state.compression.maxCoeff()});
    penetration = std::max({penetration, r.penetration, f.penetration});
    for (size_t i = 0; i < f.contacts.size(); ++i) {
      edge_loaded |= f.tire.normal_forces[i] > 10 &&
                     f.contacts[i].normal.x() > .1 &&
                     f.contacts[i].normal.z() > .1;
    }
    auto forces = zero_forces(sim.model());
    forces[bike.rear] = r.tire.wrench;
    forces[bike.front] = f.tire.wrench;
    add_spring(sim.model(), sim.state(), forces, bike.spring);
    const auto report = sim.step(.0005, forces);
    joint_error = std::max(joint_error, report.position_error);
    rear = r.tire.state;
    front = f.tire.state;
  }
  REQUIRE(edge_loaded);
  REQUIRE(peak > .025);
  REQUIRE(peak < tire.max_compression);
  REQUIRE(penetration <= terrain.shape_tolerance);
  REQUIRE(joint_error < 1e-6);
  REQUIRE(sim.state().bodies[bike.rear].pose.position.x() > 3.7 + tire.radius);
  REQUIRE(sim.state().bodies[bike.front].pose.position.z() ==
          Approx(-.15).margin(.015));
}
