#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/simulator.hpp"
#include "test/gpu_fixture.hpp"
#include <algorithm>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>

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

TEST_CASE("CUDA batched four-bars match CPU Baumgarte with redundant rows") {
  const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
  const auto mechanism = examples::build_four_bar(.7, mount);
  const auto &model = mechanism.model;
  constexpr int worlds = 129;
  gpu::JointSolverOptions config;
  config.baumgarte_factor = .2;
  config.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                   gpu::ImpulseReconstruction::WarpPerWorld);
  config.solver = GENERATE(gpu::JointSolver::Eigen, gpu::JointSolver::Direct,
                           gpu::JointSolver::MixedDirect,
                           gpu::JointSolver::SparseDirect);
  config.direct_fallback = false;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  std::vector<maximal::MaximalBackend> cpu(worlds);
  std::vector<State> initial;
  std::vector<Forces> forces(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    cpu[w].setup(model, options);
    // Different configurations and loads verify independence within the batch.
    const auto variant = examples::build_four_bar(.5 + .003 * w, mount);
    cpu[w].set_state(variant.model.initial_state);
    initial.push_back(cpu[w].state());
    forces[w][mechanism.crank].torque =
        mount.orientation * Vec3{0, 0, .2 + .01 * w};
  }
  batch.set_states(initial);
  batch.set_forces(forces);
  for (int step = 0; step < 300; ++step) {
    batch.step(.001);
    for (int w = 0; w < worlds; ++w) {
      cpu[w].advance(.001, forces[w], {0, 0, -9.81});
    }
  }
  const auto actual = batch.states();
  const auto reports = batch.joint_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].rank == 17);
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    const auto constraints = maximal::assemble_constraints(model, actual[w]);
    REQUIRE(constraints.position_error() < 1e-3);
    REQUIRE(constraints.orientation_error() < 1e-3);
    for (std::size_t b = 0; b < model.bodies.size(); ++b) {
      const auto &a = actual[w].bodies[b], &r = cpu[w].state().bodies[b];
      REQUIRE((a.pose.position - r.pose.position).norm() < 1e-8);
      REQUIRE(a.pose.orientation.angularDistance(r.pose.orientation) < 1e-8);
      REQUIRE((a.omega - r.omega).norm() < 1e-8);
      REQUIRE((a.velocity - r.velocity).norm() < 1e-8);
    }
  }
}

TEST_CASE("CUDA joint failure rolls back every world and its diagnostics") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, body);
  builder.add_joint(JointType::Fixed, 0, body); // Six redundant rows.
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Eigen, gpu::JointSolver::Auto);
  config.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                   gpu::ImpulseReconstruction::WarpPerWorld);
  gpu::BatchSimulator batch(model, 3, 0, config);
  batch.step(.001);
  REQUIRE(batch.joint_reports()[0].rank == 6);
  auto initial = batch.states();
  initial[2].bodies[body].velocity.x() = std::numeric_limits<double>::max();
  batch.set_states(initial);
  const auto before_reports = batch.joint_reports();
  // Direct can cancel DBL_MAX exactly against a single retained pivot.
  // Force an actual overflow in that world's prediction for the Auto case.
  const double ax = config.solver == gpu::JointSolver::Auto
                        ? .5 * std::numeric_limits<double>::max()
                        : 0.;
  REQUIRE_THROWS_AS(batch.step(2, Vec3{ax, 0, -9.81}), std::runtime_error);
  REQUIRE(batch.time() == .001);
  const auto after = batch.states();
  for (int w = 0; w < 3; ++w) {
    REQUIRE((after[w].bodies[body].pose.position -
             initial[w].bodies[body].pose.position)
                .norm() == 0);
    REQUIRE((after[w].bodies[body].velocity - initial[w].bodies[body].velocity)
                .norm() == 0);
    REQUIRE(batch.joint_reports()[w].rank == before_reports[w].rank);
  }
  batch.set_states(std::vector<State>(3, model.initial_state));
  REQUIRE_NOTHROW(batch.step(.001));
}

TEST_CASE(
    "CUDA joint integration overflow rolls back after a successful solve") {
  ModelBuilder builder;
  const auto pinned = builder.add_body("pinned", 1, Mat3::Identity());
  const auto free_body = builder.add_body("free", 1, Mat3::Identity());
  builder.add_joint(JointType::Ball, 0, pinned);
  const auto model = builder.build();
  gpu::JointSolverOptions options;
  options.solver =
      GENERATE(gpu::JointSolver::Eigen, gpu::JointSolver::PCG,
               gpu::JointSolver::Direct, gpu::JointSolver::MixedDirect);
  options.profile = true;
  gpu::BatchSimulator batch(model, 3, 0, options);
  std::vector<State> initial(3, model.initial_state);
  initial[0].bodies[free_body].velocity.x() = 1;
  initial[2].bodies[free_body].velocity.x() =
      std::numeric_limits<double>::max();
  batch.set_states(initial);
  batch.step(.001);
  const auto before = batch.states();
  const auto reports = batch.joint_reports();
  const auto timings = batch.timings();

  // The extra body never enters the joint system. Its position alone
  // overflows during integration, after solving the pinned body.
  REQUIRE_THROWS_AS(batch.step(2), std::runtime_error);
  REQUIRE(batch.time() == .001);
  REQUIRE(batch.timings().integration_ms == timings.integration_ms);
  const auto after = batch.states();
  const auto current = batch.joint_reports();
  for (int w = 0; w < 3; ++w) {
    REQUIRE(after[w].bodies[free_body].pose.position ==
            before[w].bodies[free_body].pose.position);
    REQUIRE(after[w].bodies[free_body].velocity ==
            before[w].bodies[free_body].velocity);
    REQUIRE(current[w].impulses[2] == reports[w].impulses[2]);
    REQUIRE_FALSE(current[w].used_fallback);
  }
  batch.step(.001);
  REQUIRE(batch.time() == .002);
  REQUIRE(batch.states()[0].bodies[free_body].pose.position.x() == .002);
}

TEST_CASE(
    "CUDA joint configuration rejects invalid options and oversized models") {
  const auto mechanism = examples::build_four_bar();
  gpu::JointSolverOptions options;
  options.baumgarte_factor = -1;
  REQUIRE_THROWS_AS(gpu::BatchSimulator(mechanism.model, 1, 0, options),
                    std::invalid_argument);
  auto model = mechanism.model;
  model.joints.insert(model.joints.end(), mechanism.model.joints.begin(),
                      mechanism.model.joints.end());
  options = {};
  options.solver = gpu::JointSolver::Direct;
  REQUIRE_THROWS_AS(gpu::BatchSimulator(model, 1, 0, options),
                    std::invalid_argument);
  model.joints.assign(gpu::max_joint_rows / 5 + 1, mechanism.model.joints.front());
  REQUIRE_THROWS_AS(gpu::BatchSimulator(model, 1), std::invalid_argument);
  options.solver = gpu::JointSolver::MixedDirect;
  REQUIRE_THROWS_AS(gpu::BatchSimulator(model, 1, 0, options),
                    std::invalid_argument);
}

TEST_CASE("CUDA joint types match CPU with rotated offset attachment frames") {
  for (auto type : {JointType::Ball, JointType::Fixed, JointType::Revolute,
                    JointType::Prismatic}) {
    ModelBuilder builder;
    const Pose pose{{.4, -.2, .8}, rotation_increment(Vec3{.2, -.4, .7})};
    Mat3 inertia;
    inertia << 2, .1, .2, .1, 3, -.1, .2, -.1, 4;
    const auto body = builder.add_body("body", 2, inertia, pose, {.1, -.2, .3});
    builder.add_joint(type, 0, body, pose, {});
    const auto model = builder.build();
    SolverOptions options;
    options.stabilization = ConstraintStabilization::Baumgarte;
    Simulator gpu_sim(model, std::make_unique<gpu::CudaBackend>(), options);
    Simulator cpu(model, options);
    auto loads = zero_forces(model);
    loads[body].force = {2, -1, 3};
    loads[body].torque = {.2, .4, -.3};
    for (int step = 0; step < 50; ++step) {
      const auto report = gpu_sim.step(.002, loads);
      cpu.step(.002, loads);
      REQUIRE(report.stabilization_error <= options.velocity_tolerance);
      REQUIRE(report.constraint_impulses.size() == report.constraint_rows);
      REQUIRE(report.constraint_impulses.allFinite());
      REQUIRE(report.projection_iterations == 0);
      REQUIRE(report.rank == cpu.report().rank);
      REQUIRE((gpu_sim.state().bodies[body].pose.position -
               cpu.state().bodies[body].pose.position)
                  .norm() < 1e-9);
      REQUIRE(gpu_sim.state().bodies[body].pose.orientation.angularDistance(
                  cpu.state().bodies[body].pose.orientation) < 1e-9);
      REQUIRE(
          (gpu_sim.state().bodies[body].omega - cpu.state().bodies[body].omega)
              .norm() < 1e-9);
      REQUIRE((gpu_sim.state().bodies[body].velocity -
               cpu.state().bodies[body].velocity)
                  .norm() < 1e-9);
    }
    auto displaced = gpu_sim.state();
    displaced.bodies[body].pose.position.x() += .001;
    gpu_sim.set_state(displaced);
    REQUIRE(gpu_sim.report().position_error <= options.position_tolerance);
    REQUIRE_THROWS_AS(Simulator(model, std::make_unique<gpu::CudaBackend>()),
                      std::invalid_argument);
  }
}

TEST_CASE(
    "CUDA rank solve supports 32 rows and rejects incompatible equalities") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  for (int i = 0; i < 4; ++i) {
    builder.add_joint(JointType::Fixed, 0, body);
  }
  builder.add_joint(JointType::Revolute, 0, body);
  builder.add_joint(JointType::Ball, 0, body);
  auto model = builder.build();
  gpu::JointSolverOptions config;
  config.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                   gpu::ImpulseReconstruction::WarpPerWorld);
  config.solver = GENERATE(gpu::JointSolver::Eigen, gpu::JointSolver::PCG,
                           gpu::JointSolver::Direct, gpu::JointSolver::MixedDirect);
  config.direct_fallback = false;
  config.pcg_fallback = false;
  gpu::BatchSimulator batch(model, 2, 0, config);
  REQUIRE_NOTHROW(batch.step(.001));
  REQUIRE(batch.joint_reports()[0].rank ==
          (config.solver == gpu::JointSolver::PCG ? -1 : 6));
  model.joints.back().frame_a.position.x() = .1;
  gpu::BatchSimulator incompatible(model, 2, 0, config);
  REQUIRE_THROWS_AS(incompatible.step(.001), std::runtime_error);
  REQUIRE(incompatible.time() == 0);
  REQUIRE(incompatible.joint_reports()[0].rank == 0);
  REQUIRE(incompatible.states()[0].bodies[body].pose.position.norm() == 0);
}

TEST_CASE("CUDA warp reconstruction matches thread reconstruction for partial "
          "warps") {
  for (auto type : {JointType::Ball, JointType::Fixed, JointType::Revolute,
                    JointType::Prismatic}) {
    ModelBuilder builder;
    const Pose pose{{.4, -.2, .8}, rotation_increment(Vec3{.2, -.4, .7})};
    const auto body =
        builder.add_body("body", 2, Mat3::Identity(), pose, {.1, -.2, .3});
    builder.add_joint(type, 0, body, pose, {});
    const auto model = builder.build();
    gpu::JointSolverOptions options;
    options.solver = gpu::JointSolver::Eigen;
    options.reconstruction = gpu::ImpulseReconstruction::ThreadPerWorld;
    gpu::BatchSimulator baseline(model, 33, 0, options);
    options.reconstruction = gpu::ImpulseReconstruction::WarpPerWorld;
    options.profile = true;
    gpu::BatchSimulator warp(model, 33, 0, options);
    std::vector<Forces> forces(33, zero_forces(model));
    for (int w = 0; w < 33; ++w) {
      forces[w][body].torque = {.01 * w, .2, -.1};
    }
    baseline.set_forces(forces);
    warp.set_forces(forces);
    for (int step = 0; step < 20; ++step) {
      baseline.step(.001);
      warp.step(.001);
    }
    const auto actual = warp.states(), expected = baseline.states();
    const auto reports = warp.joint_reports(),
               reference = baseline.joint_reports();
    for (int w = 0; w < 33; ++w) {
      REQUIRE((actual[w].bodies[body].pose.position -
               expected[w].bodies[body].pose.position)
                  .norm() < 1e-10);
      REQUIRE((actual[w].bodies[body].omega - expected[w].bodies[body].omega)
                  .norm() < 1e-10);
      REQUIRE(
          (actual[w].bodies[body].velocity - expected[w].bodies[body].velocity)
              .norm() < 1e-10);
      REQUIRE(actual[w].bodies[body].pose.orientation.angularDistance(
                  expected[w].bodies[body].pose.orientation) < 1e-10);
      REQUIRE(reports[w].rank == reference[w].rank);
      for (int i = 0; i < 32; ++i) {
        REQUIRE(std::abs(reports[w].impulses[i] - reference[w].impulses[i]) <
                1e-10);
      }
    }
    const auto timing = warp.timings();
    REQUIRE(timing.rows_ms >= 0);
    REQUIRE(timing.matrix_ms >= 0);
    REQUIRE(timing.decomposition_ms > 0);
    REQUIRE(timing.reconstruction_ms > 0);
    REQUIRE(timing.integration_ms > 0);
    REQUIRE(baseline.timings().decomposition_ms == 0);
  }
}

TEST_CASE("CUDA warp solvers agree with eigen solves across redundant and "
          "near-singular four-bars") {
  for (double angle : {.7, .01, 1e-4}) {
    const auto mechanism = examples::build_four_bar(angle);
    const auto &model = mechanism.model;
    gpu::JointSolverOptions config;
    config.baumgarte_factor = .2;
    config.solver = gpu::JointSolver::Eigen;
    gpu::BatchSimulator reference(model, 33, 0, config);
    config.solver = GENERATE(gpu::JointSolver::PCG, gpu::JointSolver::Direct,
                             gpu::JointSolver::MixedDirect);
    config.direct_fallback = config.solver == gpu::JointSolver::MixedDirect;
    config.pcg_fallback = false;
    gpu::BatchSimulator warp(model, 33, 0, config);
    std::vector<Forces> forces(33, zero_forces(model));
    for (int w = 0; w < 33; ++w) {
      forces[w][mechanism.crank].torque = {0, 0, .1 + .01 * w};
    }
    reference.set_forces(forces);
    warp.set_forces(forces);
    for (int step = 0; step < 50; ++step) {
      reference.step(.001);
      warp.step(.001);
    }
    const auto a = warp.states(), b = reference.states();
    const auto reports = warp.joint_reports();
    for (int w = 0; w < 33; ++w) {
      for (std::size_t i = 0; i < model.bodies.size(); ++i) {
        REQUIRE((a[w].bodies[i].pose.position - b[w].bodies[i].pose.position)
                    .norm() < 1e-8);
        REQUIRE((a[w].bodies[i].velocity - b[w].bodies[i].velocity).norm() <
                1e-8);
        REQUIRE((a[w].bodies[i].omega - b[w].bodies[i].omega).norm() < 1e-8);
        REQUIRE(a[w].bodies[i].pose.orientation.angularDistance(
                    b[w].bodies[i].pose.orientation) < 1e-8);
      }
      const auto &report = reports[w];
      REQUIRE(report.rank == (config.solver == gpu::JointSolver::PCG ? -1 : 17));
      if (!config.direct_fallback || angle == .7) {
        REQUIRE_FALSE(report.used_fallback);
      }
      REQUIRE(report.stabilization_error <= config.velocity_tolerance);
    }
  }
}

namespace {
void check_joint_report(const gpu::JointSolveReport &actual,
                        const gpu::JointSolveReport &expected) {
  REQUIRE(actual.used_fallback == expected.used_fallback);
  REQUIRE(actual.rank == expected.rank);
  REQUIRE(actual.iterations == expected.iterations);
  REQUIRE(actual.stabilization_error == expected.stabilization_error);
  REQUIRE(std::equal(std::begin(actual.impulses), std::end(actual.impulses),
                     std::begin(expected.impulses)));
}

void check_joint_state(const State &actual, const State &expected) {
  for (std::size_t i = 0; i < actual.bodies.size(); ++i) {
    const auto &a = actual.bodies[i], &b = expected.bodies[i];
    REQUIRE((a.pose.position - b.pose.position).norm() < 1e-8);
    REQUIRE(a.pose.orientation.angularDistance(b.pose.orientation) < 1e-8);
    REQUIRE((a.omega - b.omega).norm() < 1e-8);
    REQUIRE((a.velocity - b.velocity).norm() < 1e-8);
  }
}
} // namespace

TEST_CASE("CUDA PCG iteration exhaustion falls back or rolls back explicitly") {
  const auto mechanism = examples::build_four_bar(.7);
  const auto &model = mechanism.model;
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::PCG;
  config.pcg_max_iterations = 1;
  config.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                   gpu::ImpulseReconstruction::WarpPerWorld);
  // The packed Eigen slots have different matrices, scales and RHSs.
  constexpr int worlds = 33;
  const auto hard = [](int w) { return w == 3 || w == 25 || w == 32; };
  std::vector<Forces> loads(worlds, zero_forces(model));
  std::vector<State> initial;
  std::vector<maximal::MaximalBackend> cpu(worlds);
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::build_four_bar(.4 + .02 * w).model.initial_state);
    cpu[w].setup(model, options);
    cpu[w].set_state(initial[w]);
    if (hard(w)) {
      loads[w][mechanism.crank].torque = {.1, .3, .7 + .01 * w};
    }
  }
  gpu::BatchSimulator fallback(model, worlds, 0, config);
  fallback.set_states(initial);
  fallback.set_forces(loads);
  // Eigen overwrites structural zeros at the front of the matrix buffer.
  // The next assembly must restore them before PCG reads those systems.
  for (int step = 0; step < 2; ++step) {
    fallback.step(.001, Vec3::Zero());
    const auto states = fallback.states();
    const auto reports = fallback.joint_reports();
    for (int w = 0; w < worlds; ++w) {
      cpu[w].advance(.001, loads[w], Vec3::Zero());
      check_joint_state(states[w], cpu[w].state());
      REQUIRE(reports[w].used_fallback == hard(w));
      REQUIRE(reports[w].rank == (hard(w) ? 17 : -1));
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    }
  }
  config.pcg_fallback = false;
  gpu::BatchSimulator strict(model, worlds, 0, config);
  strict.set_states(initial);
  strict.step(.001, Vec3::Zero());
  const auto before = strict.states();
  const auto reports = strict.joint_reports();
  strict.set_forces(loads);
  REQUIRE_THROWS_AS(strict.step(.001, Vec3::Zero()), std::runtime_error);
  REQUIRE(strict.time() == .001);
  const auto after = strict.states();
  const auto current = strict.joint_reports();
  for (int w = 0; w < worlds; ++w) {
    check_joint_state(after[w], before[w]);
    check_joint_report(current[w], reports[w]);
  }
}

TEST_CASE("CUDA warp solvers reject inconsistent redundant equalities "
          "even with fallback") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, body);
  builder.add_joint(JointType::Fixed, 0, body, {{.1, 0, 0}}, {});
  const auto model = builder.build();
  for (bool fallback : {false, true}) {
    gpu::JointSolverOptions options;
    options.solver = GENERATE(gpu::JointSolver::PCG, gpu::JointSolver::Direct,
                              gpu::JointSolver::MixedDirect);
    options.direct_fallback = fallback;
    options.pcg_fallback = fallback;
    gpu::BatchSimulator batch(model, 2, 0, options);
    REQUIRE_THROWS_AS(batch.step(.001), std::runtime_error);
    REQUIRE(batch.time() == 0);
    REQUIRE(batch.states()[0].bodies[body].pose.position.norm() == 0);
  }
}

TEST_CASE("CUDA warp solvers handle zero RHS and every joint row layout") {
  for (auto type : {JointType::Ball, JointType::Fixed, JointType::Revolute,
                    JointType::Prismatic}) {
    ModelBuilder builder;
    const Pose pose{{.3, .2, .5}, rotation_increment(Vec3{.2, -.1, .4})};
    const auto body = builder.add_body("body", 2, Vec3{1, 2, 3}.asDiagonal(),
                                       pose, {.1, -.2, .3});
    builder.add_joint(type, 0, body, pose, {});
    const auto model = builder.build();
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::Eigen;
    gpu::BatchSimulator eigen(model, 3, 0, config);
    config.solver = GENERATE(gpu::JointSolver::PCG, gpu::JointSolver::Direct,
                             gpu::JointSolver::MixedDirect);
    config.direct_fallback = false;
    config.pcg_fallback = false;
    gpu::BatchSimulator warp(model, 3, 0, config);
    warp.step(.001, Vec3::Zero());
    REQUIRE(warp.joint_reports()[0].iterations == 0);
    std::vector<Forces> loads(3, zero_forces(model));
    loads[1][body].torque = {.1, .3, .2};
    loads[2][body].force = {.2, .1, -.3};
    warp.set_states(std::vector<State>(3, model.initial_state));
    warp.set_forces(loads);
    eigen.set_forces(loads);
    for (int i = 0; i < 30; ++i) {
      warp.step(.001);
      eigen.step(.001);
    }
    const auto a = warp.states(), b = eigen.states();
    for (int w = 0; w < 3; ++w) {
      REQUIRE((a[w].bodies[body].velocity - b[w].bodies[body].velocity).norm() <
              1e-8);
      REQUIRE((a[w].bodies[body].omega - b[w].bodies[body].omega).norm() <
              1e-8);
      REQUIRE(
          (a[w].bodies[body].pose.position - b[w].bodies[body].pose.position)
              .norm() < 1e-8);
      REQUIRE(a[w].bodies[body].pose.orientation.angularDistance(
                  b[w].bodies[body].pose.orientation) < 1e-8);
    }
  }
}

TEST_CASE("CUDA direct impulses satisfy every dependent row without compliance") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 2, Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, body);
  builder.add_joint(JointType::Fixed, 0, body);
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Direct;
  config.direct_fallback = false;
  gpu::BatchSimulator batch(model, 33, 0, config);
  batch.step(.01);
  for (const auto &r : batch.joint_reports()) {
    REQUIRE(r.rank == 6);
    REQUIRE_FALSE(r.used_fallback);
    REQUIRE(r.iterations == 0);
    REQUIRE(r.stabilization_error < 1e-13);
    REQUIRE(std::abs(r.impulses[2] + r.impulses[8] - 2 * 9.81 * .01) < 1e-13);
  }
}

TEST_CASE("CUDA direct dispatch preserves distant couplings in 20-row systems") {
  // All four hinges share the moving hub. They have the same row count as a
  // four-bar, but eliminating a row can update every later block.
  ModelBuilder builder;
  const auto hub = builder.add_body("hub", 2, Mat3::Identity());
  for (int i = 0; i < 4; ++i) {
    const auto link =
        builder.add_body("link" + std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Revolute, hub, link);
  }
  const auto model = builder.build();
  gpu::JointSolverOptions options;
  options.solver = GENERATE(gpu::JointSolver::Direct,
                            gpu::JointSolver::MixedDirect);
  options.direct_fallback = false;
  gpu::BatchSimulator batch(model, 33, 0, options);
  std::vector<Forces> loads(33, zero_forces(model));
  for (int i = 0; i < 33; ++i) {
    loads[i].back().force = {1. + i, 0, 0};
  }
  batch.set_forces(loads);
  batch.step(.001, Vec3::Zero());
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  for (int i = 0; i < 33; ++i) {
    REQUIRE(reports[i].rank == 20);
    REQUIRE(reports[i].stabilization_error <= options.velocity_tolerance);
    const Vec3 expected{.001 * (1. + i) / 6, 0, 0};
    for (std::size_t b = 1; b < model.bodies.size(); ++b) {
      REQUIRE((states[i].bodies[b].velocity - expected).norm() < 1e-12);
    }
  }
}

TEST_CASE("CUDA compact hinges match CPU with rotated frames and offset COMs") {
  ModelBuilder builder;
  for (int i = 1; i <= 4; ++i) {
    const auto link = builder.add_body(
        "link" + std::to_string(i), 1. + .1 * i, Vec3{1., 2., 3.}.asDiagonal(),
        {}, {.02 * i, -.1, .15});
    const Pose a{{.3 * i, -.2, .1}, rotation_increment(Vec3{.2, -.1 * i, .4})};
    const Pose b{a.position,
                 a.orientation * rotation_increment(Vec3{0, 0, .3 * i})};
    if (i % 2 == 0) {
      builder.add_joint(JointType::Revolute, link, link - 1, b, a);
    } else {
      builder.add_joint(JointType::Revolute, link - 1, link, a, b);
    }
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Direct,
                           gpu::JointSolver::MixedDirect);
  config.direct_fallback = false;
  constexpr int worlds = 33;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::vector<Forces> forces(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    forces[w].back().torque = {.03 * w, -.1, .2};
  }
  batch.set_forces(forces);
  for (int i = 0; i < 50; ++i) {
    batch.step(.001);
  }
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  for (int w = 0; w < worlds; ++w) {
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    for (int i = 0; i < 50; ++i) {
      cpu.advance(.001, forces[w], {0, 0, -9.81});
    }
    REQUIRE(reports[w].rank == 20);
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    for (std::size_t i = 1; i < model.bodies.size(); ++i) {
      const auto &a = states[w].bodies[i], &b = cpu.state().bodies[i];
      REQUIRE((a.pose.position - b.pose.position).norm() < 1e-8);
      REQUIRE(a.pose.orientation.angularDistance(b.pose.orientation) < 1e-8);
      REQUIRE((a.velocity - b.velocity).norm() < 1e-8);
      REQUIRE((a.omega - b.omega).norm() < 1e-8);
    }
  }
}

TEST_CASE("CUDA compact hinges recover after a dense eigen retry") {
  ModelBuilder builder;
  for (int i = 0; i < 5; ++i) {
    const auto link =
        builder.add_body("link" + std::to_string(i), 1, Mat3::Identity());
    if (i > 0) {
      builder.add_joint(JointType::Revolute, link - 1, link);
    }
  }
  const auto model = builder.build();
  gpu::JointSolverOptions options;
  options.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::Direct,
                            gpu::JointSolver::MixedDirect);
  options.direct_fallback = GENERATE(true, false);
  options.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                    gpu::ImpulseReconstruction::WarpPerWorld);
  // Each axis has a scaled tridiagonal matrix with diagonal 1 and
  // neighbors -1/2. Force the direct solver to skip the 3/4 pivots.
  // The alternating sine load excites only the largest eigenmode.
  options.rank_threshold = .9;
  gpu::BatchSimulator batch(model, 3, 0, options);
  std::vector<Forces> loads(3, zero_forces(model));
  const double ratio = (1 + std::sqrt(5.)) / 2;
  const double mode[] = {1., -ratio, ratio, -1.};
  for (int i = 0; i < 4; ++i) {
    loads[2][i + 1].force.x() -= mode[i];
    loads[2][i + 2].force.x() += mode[i];
  }
  batch.set_forces(loads);
  if (options.direct_fallback) {
    for (int step = 0; step < 2; ++step) {
      batch.step(.001, Vec3::Zero());
      const auto reports = batch.joint_reports();
      for (int w = 0; w < 3; ++w) {
        const auto &report = reports[w];
        REQUIRE(report.used_fallback == (w == 2));
        REQUIRE(report.rank == (w == 2 ? 5 : 10));
        REQUIRE(report.stabilization_error <= options.velocity_tolerance);
      }
    }
  } else {
    REQUIRE_THROWS_AS(batch.step(.001, Vec3::Zero()), std::runtime_error);
    REQUIRE(batch.time() == 0);
  }
  // A fresh packed step must be independent of overwritten eigenvectors
  // and of the uncommitted candidate after a strict solve failure.
  batch.set_forces(std::vector<Forces>(3, zero_forces(model)));
  batch.step(.001, Vec3::Zero());
  REQUIRE_FALSE(batch.joint_reports()[2].used_fallback);
  const auto states = batch.states();
  for (const auto &body : states[2].bodies) {
    REQUIRE(body.velocity.norm() < 1e-12);
  }
}

TEST_CASE("CUDA mixed direct retries dropped independent pivots in double") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  builder.add_joint(JointType::Ball, 0, body);
  // The two anchors constrain two rotations with scaled pivots near 2.5e-5.
  const Pose offset{{.005, 0, 0}};
  builder.add_joint(JointType::Ball, 0, body, offset, offset);
  const auto model = builder.build();
  gpu::JointSolverOptions options;
  options.solver = gpu::JointSolver::MixedDirect;
  options.direct_fallback = GENERATE(true, false);
  options.profile = true;
  constexpr int worlds = 257;
  gpu::BatchSimulator batch(model, worlds, 0, options);
  batch.step(.01, Vec3::Zero());
  const auto before = batch.joint_reports();
  REQUIRE_FALSE(before.back().used_fallback);
  // Only the final world excites a dropped pivot. The other worlds rotate
  // freely about x and must integrate exactly once, even across blocks.
  std::vector<Forces> loads(worlds, zero_forces(model));
  for (auto &load : loads) {
    load[body].torque = {1, 0, 0};
  }
  loads.back()[body].torque = {0, 1, 0};
  batch.set_forces(loads);
  if (options.direct_fallback) {
    batch.step(.01, Vec3::Zero());
    REQUIRE(batch.time() == .02);
    const auto reports = batch.joint_reports();
    for (int w = 0; w < worlds; ++w) {
      const auto &r = reports[w];
      REQUIRE(r.used_fallback == (w == worlds - 1));
      REQUIRE(r.rank == (w == worlds - 1 ? 5 : 3));
      REQUIRE(r.stabilization_error <= options.velocity_tolerance);
    }
    const auto states = batch.states();
    REQUIRE(states.back().bodies[body].omega.norm() < 1e-10);
    const auto expected = rotation_increment(Vec3{1e-4, 0, 0});
    for (int w = 0; w < worlds - 1; ++w) {
      const auto &link = states[w].bodies[body];
      REQUIRE(std::abs(link.omega.x() - .01) < 1e-12);
      REQUIRE(link.pose.orientation.angularDistance(expected) < 1e-12);
    }
  } else {
    REQUIRE_THROWS_AS(batch.step(.01, Vec3::Zero()), std::runtime_error);
    REQUIRE(batch.time() == .01);
    REQUIRE(batch.joint_reports().back().rank == before.back().rank);
    for (const auto &state : batch.states()) {
      REQUIRE(state.bodies[body].omega.norm() == 0);
    }
  }
  batch.set_forces(std::vector<Forces>(worlds, zero_forces(model)));
  batch.step(.01, Vec3::Zero());
  REQUIRE_FALSE(batch.joint_reports().back().used_fallback);
}

TEST_CASE("CUDA sparse joints match CPU across the warp boundary") {
  const int count = GENERATE(7, 9, 23);
  const bool sliders = GENERATE(false, true);
  ModelBuilder builder;
  // A moving hub gives 45 dense columns, including nonzero terms past
  // the two prefetched targets per lane and a partial final wave batch.
  const auto hub = count == 9 ? builder.add_body("hub", 2., Mat3::Identity()) : 0;
  for (int i = 0; i < count; ++i) {
    const auto id = builder.add_body("link" + std::to_string(i), 1 + .02 * i,
                                     Mat3::Identity(), {}, {.01, .02, .03});
    const Pose frame{{.01 * i, .02, -.03},
                     rotation_increment(Vec3{.01 * i, .05, .02})};
    // Adjacent sliders share a moving body. Their linear axes depend on
    // the current orientation and can couple even at different axis indices.
    const auto kind = sliders && i % 3 ? JointType::Prismatic
                                       : JointType::Revolute;
    builder.add_joint(kind, hub ? hub : id - 1, id, frame, frame);
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  config.direct_fallback = false;
  gpu::BatchSimulator batch(model, 33, 0, config);
  // Give paired worlds different Jacobians on the very first step. All
  // links on the free hub rotate together, so the joints remain closed.
  std::vector<State> initial(33, model.initial_state);
  if (hub) {
    for (int w = 0; w < 33; ++w) {
      const auto q = rotation_increment(Vec3{.02 * w, -.01 * w, 0});
      for (std::size_t b = 1; b < initial[w].bodies.size(); ++b) {
        auto &pose = initial[w].bodies[b].pose;
        pose.position = q * pose.position;
        pose.orientation = q * pose.orientation;
      }
      // The CPU projects supplied states onto the joints, while the GPU
      // accepts the raw COM poses. Start both from the same closed assembly.
      const auto joints = maximal::assemble_constraints(model, initial[w]);
      REQUIRE(joints.residual.norm() < 1e-12);
    }
    batch.set_states(initial);
  }
  std::vector<Forces> forces(33, zero_forces(model));
  for (int i = 0; i < 33; ++i) {
    forces[i].back().force = {.1 * i, -.6, .3};
    forces[i].back().torque = {.1, .3, -.02};
  }
  batch.set_forces(forces);
  for (int i = 0; i < 10; ++i) {
    batch.step(.001);
  }
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  for (int w : {0, 1, 16, 17, 31, 32}) {
    CAPTURE(count, sliders, w);
    SolverOptions opts;
    opts.stabilization = ConstraintStabilization::Baumgarte;
    opts.baumgarte_joint_factor = .01;
    maximal::MaximalBackend cpu;
    cpu.setup(model, opts);
    cpu.set_state(initial[w]);
    for (int k = 0; k < 10; ++k) {
      cpu.advance(.001, forces[w], {0, 0, -9.81});
    }
    REQUIRE(reports[w].rank == 5 * count);
    REQUIRE(reports[w].stabilization_error <= 1e-8);
    for (int r = 0; r < 5 * count; ++r) {
      REQUIRE(std::abs(reports[w].impulses[r] -
                       cpu.report().constraint_impulses[r]) < 1e-8);
    }
    for (int r = 5 * count; r < gpu::max_joint_rows; ++r) {
      REQUIRE(reports[w].impulses[r] == 0);
    }
    check_joint_state(states[w], cpu.state());
  }
}

TEST_CASE("CUDA sparse solve checks all 128 rows even for a dense graph") {
  ModelBuilder builder;
  const auto b = builder.add_body("link", 1, Mat3::Identity());
  for (int i = 0; i < 25; ++i) {
    builder.add_joint(JointType::Revolute, 0, b);
  }
  builder.add_joint(JointType::Ball, 0, b);
  auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  gpu::BatchSimulator batch(model, 2, 0, config);
  batch.step(.001);
  REQUIRE(batch.joint_reports()[1].rank == 5);
  REQUIRE(batch.states()[1].bodies[b].velocity.norm() < 1e-12);
  model.joints.back().frame_a.position.z() = .1;
  gpu::BatchSimulator inconsistent(model, 2, 0, config);
  REQUIRE_THROWS_AS(inconsistent.step(.001), std::runtime_error);
  REQUIRE(inconsistent.time() == 0);
  REQUIRE(inconsistent.joint_reports()[0].rank == 0);
}

TEST_CASE("CUDA sparse and full mixed retries preserve accepted four-bars") {
  // More than one grid stride of FP64 work when every world is rejected.
  constexpr int worlds = 4099;
  const auto mechanism = examples::build_four_bar(.7);
  const auto &model = mechanism.model;
  const auto near = examples::build_four_bar(.002).model.initial_state;
  auto load = zero_forces(model);
  load[mechanism.crank].torque.z() = 1;
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_forces(std::vector<Forces>(worlds, load));

  // Each distinct input has its own CPU trajectory and strict GPU report.
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  State expected[2];
  gpu::JointSolveReport reference[2];
  config.direct_fallback = false;
  for (int hard : {0, 1}) {
    const auto &start = hard ? near : model.initial_state;
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    cpu.set_state(start);
    cpu.advance(.001, load, Vec3::Zero());
    expected[hard] = cpu.state();
    if (hard) {
      config.solver = gpu::JointSolver::Direct;
    }
    gpu::BatchSimulator strict(model, 1, 0, config);
    strict.set_states(std::vector<State>{start});
    strict.set_forces(std::vector<Forces>{load});
    strict.step(.001, Vec3::Zero());
    reference[hard] = strict.joint_reports().front();
    REQUIRE_FALSE(reference[hard].used_fallback);
    reference[hard].used_fallback = hard;
  }

  for (int rejected : {0, 1, 4, worlds, 0}) {
    std::vector<State> initial(worlds, model.initial_state);
    const auto hard = [=](int w) {
      return rejected == worlds || (rejected && w == 3073) ||
             (rejected == 4 && (w == 0 || w == 127 || w == worlds - 1));
    };
    for (int w = 0; w < worlds; ++w) {
      if (hard(w)) {
        initial[w] = near;
      }
    }
    batch.set_states(initial);
    batch.step(.001, Vec3::Zero());
    const auto reports = batch.joint_reports();
    const auto states = batch.states();
    for (int w = 0; w < worlds; ++w) {
      CAPTURE(rejected, w);
      check_joint_report(reports[w], reference[hard(w)]);
      check_joint_state(states[w], expected[hard(w)]);
    }
  }
}

TEST_CASE("CUDA selective retries preserve each solve level and roll back "
          "an unsatisfied eigen equation") {
  // Symmetric anchors give the y and z pairs second pivots of 2.25e-6
  // and 3.6e-5. Mixed drops both. Direct keeps z. Eigen can satisfy
  // symmetric y loads by splitting the impulse across the two anchors.
  ModelBuilder builder;
  const auto body =
      builder.add_body("body", 1, Vec3{16, 1, 16}.asDiagonal());
  for (double x : {-.003, .003}) {
    const Pose anchor{{x, 0, 0}};
    builder.add_joint(JointType::Ball, 0, body, anchor, anchor);
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect,
                           gpu::JointSolver::Direct, gpu::JointSolver::PCG);
  config.reconstruction = GENERATE(gpu::ImpulseReconstruction::ThreadPerWorld,
                                   gpu::ImpulseReconstruction::WarpPerWorld);
  config.rank_threshold = 5e-6;
  config.pcg_max_iterations = 1;
  config.profile = true;
  const bool mixed = config.solver == gpu::JointSolver::MixedDirect;
  const bool pcg = config.solver == gpu::JointSolver::PCG;
  constexpr int worlds = 67;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::vector<Forces> loads(worlds, zero_forces(model));
  const auto y_load = [](int w) { return w == 1 || w == 31 || w == 66; };
  const auto z_load = [](int w) { return w == 0 || w == 32 || w == 51; };
  for (int w = 0; w < worlds; ++w) {
    auto &force = loads[w][body].force;
    force.x() = 100 + w;
    if (y_load(w)) {
      force.y() = 120 + w;
    }
    if (z_load(w)) {
      force.z() = 140 + w;
    }
  }
  batch.set_forces(loads);
  batch.step(.001, Vec3::Zero());
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  for (int w = 0; w < worlds; ++w) {
    CAPTURE(w, mixed, pcg);
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    cpu.advance(.001, loads[w], Vec3::Zero());
    check_joint_state(states[w], cpu.state());
    const auto &r = reports[w];
    const bool eigen = y_load(w) || (pcg && z_load(w));
    REQUIRE(r.used_fallback == (eigen || (mixed && z_load(w))));
    REQUIRE(r.stabilization_error <= config.velocity_tolerance);
    const int initial_rank = pcg ? -1 : (mixed ? 3 : 4);
    REQUIRE(r.rank == (eigen || z_load(w) ? 4 : initial_rank));
    REQUIRE(r.iterations == (pcg && !eigen ? 1 : 0));
    // Only Eigen and PCG split the redundant x impulse. This also
    // distinguishes FP64 Direct and Eigen when they report the same rank.
    const double x = -.001 * loads[w][body].force.x();
    const double second = eigen || pcg ? .5 * x : 0.;
    REQUIRE(std::abs(r.impulses[0] - (x - second)) < 1e-11);
    REQUIRE(std::abs(r.impulses[3] - second) < 1e-11);
  }

  // A z torque excites the discarded antisymmetric y equation. Neither
  // retry can repair it. Keep the earlier successful reports byte-for-byte
  // in their public fields even on repeated failed steps.
  auto incompatible = loads;
  incompatible[31][body].torque.z() = 100;
  batch.set_forces(incompatible);
  const auto timing = batch.timings();
  for (int i = 0; i < 2; ++i) {
    REQUIRE_THROWS_AS(batch.step(.001, Vec3::Zero()), std::runtime_error);
    REQUIRE(batch.time() == .001);
    REQUIRE(batch.timings().decomposition_ms == timing.decomposition_ms);
    const auto after = batch.states();
    const auto current = batch.joint_reports();
    for (int w = 0; w < worlds; ++w) {
      const auto &a = after[w].bodies[body], &b = states[w].bodies[body];
      REQUIRE(a.pose.position == b.pose.position);
      REQUIRE(a.pose.orientation.coeffs() == b.pose.orientation.coeffs());
      REQUIRE(a.velocity == b.velocity);
      REQUIRE(a.omega == b.omega);
      check_joint_report(current[w], reports[w]);
    }
  }
  batch.set_forces(loads);
  batch.step(.001, Vec3::Zero());
  REQUIRE(batch.time() == .002);
  REQUIRE(batch.joint_reports()[31].used_fallback);
}

TEST_CASE("CUDA branch elimination matches robot impulses and states") {
  const auto name = GENERATE("g1", "anymal_c", "g1_arms", "payload", "fr3", "h1");
  const auto model = examples::robot_model(name);
  const int worlds = 9;
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::vector<State> initial;
  std::vector<Forces> loads(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::robot_start(model, name, w));
    loads[w].back().force = {.1 * w, -.7, .1};
  }
  batch.set_states(initial);
  batch.set_forces(loads);
  for (int k = 0; k < 5; ++k) {
    batch.step(.001);
  }
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  SolverOptions opts;
  opts.stabilization = ConstraintStabilization::Baumgarte;
  opts.baumgarte_joint_factor = config.baumgarte_factor;
  for (int w = 0; w < worlds; ++w) {
    CAPTURE(name, w);
    maximal::MaximalBackend cpu;
    cpu.setup(model, opts);
    cpu.set_state(initial[w]);
    for (int k = 0; k < 5; ++k) {
      cpu.advance(.001, loads[w], {0, 0, -9.81});
    }
    check_joint_state(states[w], cpu.state());
    REQUIRE(reports[w].rank == cpu.report().rank);
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    for (int r = 0; r < cpu.report().constraint_rows; ++r) {
      REQUIRE(std::abs(reports[w].impulses[r] -
                       cpu.report().constraint_impulses[r]) < 1e-8);
    }
  }
}

TEST_CASE("CUDA grouped hinge refinement matches physical impulses") {
  // Reuse the first stream's scratch and finish with an odd partial block.
  constexpr int worlds = 16387;
  const auto model = examples::robot_model("g1");
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::vector<State> initial;
  std::vector<Forces> loads(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::robot_start(model, "g1", w));
    loads[w].back().force = {.001 * w, -.7, .1};
  }
  batch.set_states(initial);
  batch.set_forces(loads);
  for (int k = 0; k < 5; ++k) {
    batch.step(.001);
  }
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  for (int w : {0, 1023, 1024, 2047, 2048, 4096, 16383, 16384, worlds - 1}) {
    CAPTURE(w);
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    cpu.set_state(initial[w]);
    for (int k = 0; k < 5; ++k) {
      cpu.advance(.001, loads[w], {0, 0, -9.81});
    }
    check_joint_state(states[w], cpu.state());
    // Builds with more joint rows leave out some FP32 paths and use FP64 there.
    REQUIRE((gpu::wide_joints || !reports[w].used_fallback));
    REQUIRE(reports[w].rank == cpu.report().rank);
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    for (int r = 0; r < cpu.report().constraint_rows; ++r) {
      REQUIRE(std::abs(reports[w].impulses[r] -
                       cpu.report().constraint_impulses[r]) < 1e-8);
    }
  }
}

TEST_CASE("CUDA branch elimination retries a skipped pivot inside a chain") {
  if (gpu::wide_joints) SKIP("Builds with more joint rows use FP64 here");
  const bool grouped = GENERATE(false, true);
  const int links = grouped ? 12 : 7;
  const int worlds = grouped ? 16387 : 3;
  ModelBuilder builder;
  for (int i = 0; i < links; ++i) {
    // The second hinge's translation pivots drop below the mixed cutoff
    // once the first hinge fixes the light link's linear velocity.
    const auto id = builder.add_body("link" + std::to_string(i),
                                     i ? 1e5 : 1., Mat3::Identity());
    builder.add_joint(JointType::Revolute, id - 1, id);
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.direct_fallback = GENERATE(false, true);
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::vector<Forces> loads(worlds, zero_forces(model));
  const auto hard = [](int w) { return w % 3 == 1; };
  for (int w = 0; w < worlds; ++w) {
    // Both accepted and retried worlds must apply their own angular
    // response as well as canceling the hard worlds' linear velocity.
    loads[w].back().torque.x() = .001 * (w + 1);
    if (hard(w)) {
      loads[w][2].force = {1e5, 0., 0.};
    }
  }
  batch.set_forces(loads);
  if (!config.direct_fallback) {
    REQUIRE_THROWS_AS(batch.step(.001, Vec3::Zero()), std::runtime_error);
    REQUIRE(batch.time() == 0.);
    for (const auto &state : batch.states()) {
      check_joint_state(state, model.initial_state);
    }
    return;
  }
  batch.step(.001, Vec3::Zero());
  const auto reports = batch.joint_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].used_fallback == hard(w));
    REQUIRE(reports[w].rank == 5 * links - (hard(w) ? 0 : 3));
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
  }
  for (const auto &state : batch.states()) {
    check_joint_state(state, model.initial_state);
  }
}

TEST_CASE("CUDA cranktrain preserves the net impulse of redundant slider loops") {
  const auto model = examples::inline_four();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, 2, 0, config);
  const std::vector<Forces> loads{
      examples::robot_forces(model, "inline_four", 0),
      examples::robot_forces(model, "inline_four", 7)};
  batch.set_forces(loads);
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = config.baumgarte_factor;
  maximal::MaximalBackend cpu[2];
  for (auto &reference : cpu) {
    reference.setup(model, options);
  }
  for (int step = 0; step < 20; ++step) {
    batch.step(.001);
    const auto actual = batch.states();
    const auto reports = batch.joint_reports();
    for (int w = 0; w < 2; ++w) {
      CAPTURE(step, w);
      const auto joints = maximal::assemble_constraints(model, cpu[w].state());
      cpu[w].advance(.001, loads[w], {0, 0, -9.81});
      check_joint_state(actual[w], cpu[w].state());
      REQUIRE(joints.jacobian.rows() == 65);
      REQUIRE(reports[w].rank == 53);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      // The 12 redundant equations admit different impulse distributions.
      // Compare their physical action on every body before integration.
      const Eigen::Map<const Eigen::VectorXd> p(reports[w].impulses, 65);
      const auto delta = p - cpu[w].report().constraint_impulses;
      REQUIRE((joints.jacobian.transpose() * delta).lpNorm<Eigen::Infinity>() <
              1e-8);
    }
  }
}

TEST_CASE("CUDA branch elimination rolls back a failure in the last branch") {
  // Four independent pairs of almost coincident hinges. Their final
  // antisymmetric translation pivots fall below the chosen cutoff.
  ModelBuilder builder;
  for (int i = 0; i < 4; ++i) {
    const auto id = builder.add_body("body" + std::to_string(i), 1,
                                     Mat3::Identity());
    for (double x : {-.003, .003}) {
      const Pose anchor{{x, 0, 0}};
      builder.add_joint(JointType::Revolute, 0, id, anchor, anchor);
    }
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  config.rank_threshold = 1e-4;
  gpu::BatchSimulator batch(model, 3, 0, config);
  batch.step(.001);
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  REQUIRE(reports.front().rank == 20);
  std::vector<Forces> loads(3, zero_forces(model));
  loads[1].back().torque.z() = 20;
  batch.set_forces(loads);
  REQUIRE_THROWS_AS(batch.step(.001), std::runtime_error);
  REQUIRE(batch.time() == .001);
  const auto after = batch.states();
  const auto current = batch.joint_reports();
  for (int w = 0; w < 3; ++w) {
    check_joint_state(after[w], states[w]);
    check_joint_report(current[w], reports[w]);
  }
  batch.set_forces(std::vector<Forces>(3, zero_forces(model)));
  batch.step(.001);
  REQUIRE(batch.time() == .002);
}

TEST_CASE("CUDA mixed sparse retries only rejected worlds across the grid") {
  ModelBuilder builder;
  const auto id = builder.add_body("rotor", 1, Mat3::Identity());
  builder.add_joint(JointType::Ball, 0, id);
  // Loading the offset anchor requires a pivot below the FP32 cutoff.
  const Pose anchor{{.005, 0, 0}};
  builder.add_joint(JointType::Ball, 0, id, anchor, anchor);
  for (int k = 0; k < 6; ++k) {
    const auto link = builder.add_body("link" + std::to_string(k), 1,
                                       Mat3::Identity());
    builder.add_joint(JointType::Revolute, 0, link);
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.direct_fallback = GENERATE(false, true);
  // The larger batch reuses stream-local retry buffers and ends with a
  // three-world group on both Ada and Blackwell.
  const int worlds = GENERATE(1031, 16387);
  config.profile = true;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.step(.01, Vec3::Zero());
  const auto before = batch.joint_reports();
  const auto timing = batch.timings();
  REQUIRE(timing.decomposition_ms > 0);
  REQUIRE(before.front().rank == 33);
  const auto hard = [](int w) { return w % 3 != 0; };
  std::vector<Forces> loads(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    loads[w][id].torque = hard(w) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
  }
  batch.set_forces(loads);
  if (config.direct_fallback) {
    batch.step(.01, Vec3::Zero());
    REQUIRE(batch.time() == .02);
    const auto after = batch.joint_reports();
    const auto states = batch.states();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(after[w].used_fallback == hard(w));
      REQUIRE(after[w].rank == (hard(w) ? 35 : 33));
      REQUIRE(after[w].stabilization_error <= config.velocity_tolerance);
      const auto expected = hard(w) ? Vec3{0, 0, 0} : Vec3{.01, 0, 0};
      REQUIRE((states[w].bodies[id].omega - expected).norm() < 1e-10);
    }
  } else {
    REQUIRE_THROWS_AS(batch.step(.01, Vec3::Zero()), std::runtime_error);
    REQUIRE(batch.time() == .01);
    REQUIRE(batch.timings().decomposition_ms == timing.decomposition_ms);
    const auto after = batch.joint_reports();
    for (int w = 0; w < worlds; ++w) {
      check_joint_report(after[w], before[w]);
    }
    // An early failure must survive reuse of its stream, and a failure
    // outside the first stream must also roll back every world.
    loads.assign(worlds, zero_forces(model));
    loads[0][id].torque.x() = 1;
    for (int w : {1, worlds - 4, worlds - 1}) {
      loads[w][id].torque.y() = 1;
      batch.set_forces(loads);
      REQUIRE_THROWS_AS(batch.step(.01, Vec3::Zero()), std::runtime_error);
      REQUIRE(batch.time() == .01);
      check_joint_state(batch.states().front(), model.initial_state);
      check_joint_report(batch.joint_reports()[w], before[w]);
      loads[w][id].torque.y() = 0;
    }
  }
  batch.set_forces(std::vector<Forces>(worlds, zero_forces(model)));
  batch.step(.01, Vec3::Zero());
  for (const auto &report : batch.joint_reports()) {
    REQUIRE_FALSE(report.used_fallback);
  }
}

TEST_CASE("CUDA grounded hinges close reversed chains and partial tiles") {
  const auto mode = GENERATE(HingeIntegration::Curvature, HingeIntegration::Projected);
  const auto grouped = GENERATE(false, true);
  auto model = examples::robot_model("g1_arms");
  const int worlds = grouped ? 4099 : 19;
  std::vector<State> initial;
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::robot_start(model, "g1_arms", w));
  }
  auto &edge = model.joints[4];
  std::swap(edge.a, edge.b);
  std::swap(edge.frame_a, edge.frame_b);
  gpu::JointSolverOptions config;
  config.solver = grouped ? gpu::JointSolver::MixedDirect : gpu::JointSolver::Auto;
  config.hinge_integration = mode;
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_states(initial);
  for (int k = 0; k < 4; ++k) {
    batch.step(.001);
  }
  const auto states = batch.states();
  const auto reports = batch.joint_reports();
  SolverOptions opts;
  opts.stabilization = ConstraintStabilization::Baumgarte;
  opts.baumgarte_joint_factor = config.baumgarte_factor;
  opts.hinge_integration = mode;
  for (int w : {0, 15, 16, worlds - 1}) {
    maximal::MaximalBackend cpu;
    cpu.setup(model, opts);
    cpu.set_state(initial[w]);
    for (int k = 0; k < 4; ++k) {
      cpu.advance(.001, zero_forces(model), {0, 0, -9.81});
    }
    check_joint_state(states[w], cpu.state());
    REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
    for (int r = 0; r < cpu.report().constraint_rows; ++r) {
      REQUIRE(std::abs(reports[w].impulses[r] -
                       cpu.report().constraint_impulses[r]) < 1e-8);
    }
  }
}
