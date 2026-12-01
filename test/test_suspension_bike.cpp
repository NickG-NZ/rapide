#include "examples/models/suspension_bike.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_test_macros.hpp>
using namespace rapide;

TEST_CASE("Full suspension bicycle assembles its closed rear linkage in 3D") {
  const auto bike = examples::build_suspension_bike();
  Simulator sim(bike.model);
  REQUIRE(sim.report().position_error < 1e-8);
  REQUIRE(sim.report().orientation_error < 1e-8);
  REQUIRE(sim.report().rank == 32);
  REQUIRE(sim.model().nv - sim.report().rank == 10);
  auto state = sim.state();
  for (auto &body : state.bodies) {
    body.velocity.setZero();
    body.omega.setZero();
  }
  sim.set_state(state);
  sim.gravity.setZero();
  for (int i = 0; i < 100; ++i) {
    const auto report = sim.step(.001);
    REQUIRE(report.position_error < 1e-8);
    REQUIRE(report.orientation_error < 1e-8);
  }
}

TEST_CASE(
    "Lateral bicycle controller supplies bounded restoring force and torque") {
  const auto bike = examples::build_suspension_bike();
  auto forces = zero_forces(bike.model);
  const auto &state = bike.model.initial_state;
  const double force =
      examples::stabilize_bicycle(bike.model, state, forces, bike.chassis);
  REQUIRE(force > 0);
  REQUIRE(force <= 120);
  REQUIRE(forces[bike.chassis].force.x() == 0);
  REQUIRE(forces[bike.chassis].force.z() == 0);
  REQUIRE(forces[bike.chassis].torque.x() < 0);
  auto tilted = state;
  tilted.bodies[bike.chassis].omega.x() = 100;
  forces = zero_forces(bike.model);
  REQUIRE(examples::stabilize_bicycle(bike.model, tilted, forces,
                                      bike.chassis) == 120);
}
