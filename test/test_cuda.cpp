#include "rapide/gpu/backend.hpp"
#include "rapide/simulator.hpp"
#include "test/gpu_fixture.hpp"
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <iostream>
#include <limits>

using namespace rapide;

int main(int argc, char **argv) {
  if (!gpu::cuda_available()) {
    std::cerr
        << "CUDA runtime tests skipped: no usable NVIDIA device/driver.\n";
    return 77;
  }
  return Catch::Session().run(argc, argv);
}

TEST_CASE("CUDA batch matches independent CPU worlds across block boundaries") {
  const auto model = test_gpu::model();
  constexpr std::size_t worlds = 257;
  gpu::BatchSimulator batch(model, worlds);
  const auto initial = test_gpu::states(model, worlds);
  auto forces = test_gpu::forces(model, worlds);
  batch.set_states(initial);
  batch.set_forces(forces);
  std::vector<maximal::MaximalBackend> cpu(worlds);
  for (std::size_t w = 0; w < worlds; ++w) {
    cpu[w].setup(model, {});
    cpu[w].set_state(initial[w]);
  }
  for (int step = 0; step < 20; ++step) {
    if (step == 10) {
      forces[19][1].torque = {1, 2, 3};
      batch.set_forces(forces);
    }
    batch.step(.001);
    for (std::size_t w = 0; w < worlds; ++w) {
      cpu[w].advance(.001, forces[w], {0, 0, -9.81});
    }
  }
  const auto actual = batch.states();
  REQUIRE(std::abs(batch.time() - .02) < 1e-14);
  for (std::size_t w = 0; w < worlds; ++w) {
    for (std::size_t b = 0; b < model.bodies.size(); ++b) {
      const auto &a = actual[w].bodies[b];
      const auto &r = cpu[w].state().bodies[b];
      REQUIRE((a.pose.position - r.pose.position).norm() < 1e-9);
      REQUIRE(a.pose.orientation.angularDistance(r.pose.orientation) < 1e-9);
      REQUIRE((a.omega - r.omega).norm() < 1e-9);
      REQUIRE((a.velocity - r.velocity).norm() < 1e-9);
    }
  }
}

TEST_CASE("CUDA batch validates uploads and rolls back a failing world") {
  const auto model = test_gpu::model();
  gpu::BatchSimulator batch(model, 3);
  auto initial = test_gpu::states(model, 3);
  initial[2].bodies[1].velocity.x() = std::numeric_limits<double>::max();
  batch.set_states(initial);
  REQUIRE_THROWS_AS(batch.step(2), std::runtime_error);
  REQUIRE(batch.time() == 0);
  const auto after = batch.states();
  for (std::size_t w = 0; w < 3; ++w) {
    for (std::size_t b = 0; b < model.bodies.size(); ++b) {
      REQUIRE((after[w].bodies[b].pose.position -
               initial[w].bodies[b].pose.position)
                  .norm() == 0);
      REQUIRE((after[w].bodies[b].velocity - initial[w].bodies[b].velocity)
                  .norm() == 0);
    }
  }
  auto invalid = initial;
  invalid[0].bodies[0].velocity.x() = 1;
  REQUIRE_THROWS_AS(batch.set_states(invalid), std::invalid_argument);
  REQUIRE_THROWS_AS(batch.step(-.01), std::invalid_argument);
  REQUIRE_THROWS_AS(batch.set_states(std::span<const State>(initial.data(), 1)),
                    std::invalid_argument);
  initial = test_gpu::states(model, 3);
  batch.set_states(initial);
  REQUIRE_NOTHROW(batch.step(.001));
}

TEST_CASE("CUDA adapter integrates with the existing Simulator interface") {
  const auto model = test_gpu::model();
  Simulator sim(model, std::make_unique<gpu::CudaBackend>());
  Simulator cpu(model);
  auto forces = zero_forces(model);
  forces[1].force = {2, 1, -3};
  forces[1].torque = {.3, .2, .1};
  sim.step(.01, forces);
  cpu.step(.01, forces);
  REQUIRE(
      (sim.state().bodies[1].velocity - cpu.state().bodies[1].velocity).norm() <
      1e-10);
  REQUIRE(sim.state().bodies[1].pose.orientation.angularDistance(
              cpu.state().bodies[1].pose.orientation) < 1e-10);
  REQUIRE(sim.report().constraint_rows == 0);
  REQUIRE_THROWS_AS(
      sim.set_contact_callback([](const Model &, const State &, double) {
        return std::vector<HardContact>{};
      }),
      std::invalid_argument);
  sim.set_state(model.initial_state);
  REQUIRE(sim.time() == .01);
}
