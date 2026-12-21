#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace rapide;

namespace {
void check_mf_state(const State &actual, const State &expected,
                    double pos_tol = 1e-8, double vel_tol = 1e-7) {
  REQUIRE(actual.bodies.size() == expected.bodies.size());
  for (std::size_t b = 0; b < actual.bodies.size(); ++b) {
    const auto &a = actual.bodies[b];
    const auto &r = expected.bodies[b];
    REQUIRE((a.pose.position - r.pose.position).norm() < pos_tol);
    REQUIRE(a.pose.orientation.angularDistance(r.pose.orientation) < pos_tol);
    REQUIRE((a.omega - r.omega).norm() < vel_tol);
    REQUIRE((a.velocity - r.velocity).norm() < vel_tol);
  }
}

void check_mf_report(const gpu::JointSolveReport &a,
                     const gpu::JointSolveReport &b) {
  REQUIRE(a.rank == b.rank);
  REQUIRE(a.iterations == b.iterations);
  REQUIRE(a.used_fallback == b.used_fallback);
  REQUIRE(a.stabilization_error == b.stabilization_error);
  for (int i = 0; i < gpu::max_joint_rows; ++i) {
    REQUIRE(a.impulses[i] == b.impulses[i]);
  }
}

Model build_slider_forest(int sliders) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .2, .02, -.01, .02, .3, .015, -.01, .015, .4;
  for (int i = 0; i < sliders; ++i) {
    const Pose pose{{.5 * i, .1 * (i % 7), .2},
                    rotation_increment(Vec3{.05 * (i % 5), -.03, .07})};
    const int body = builder.add_body("slider_" + std::to_string(i),
                                      1. + .1 * (i % 5), inertia, pose,
                                      {.01, -.02, .015});
    const Pose anchor{pose.position, pose.orientation};
    // Exercise static body on both sides (a=0 and b=0).
    if (i % 2 == 0) {
      builder.add_joint(JointType::Prismatic, 0, body, anchor, {});
    } else {
      builder.add_joint(JointType::Prismatic, body, 0, {}, anchor);
    }
  }
  return builder.build();
}

Model build_gpu_hinge_chain(int links, bool close_loop = false) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .02, .003, -.002, .003, .04, .001, -.002, .001, .05;
  int prev = 0;
  Vec3 joint_pos = Vec3::Zero();
  for (int i = 0; i < links; ++i) {
    // Geometrically exact chain; for close_loop, arch slightly and close at exact tip.
    const double angle =
        close_loop ? .15 * std::sin(2. * 3.141592653589793 * i / links)
                   : .15 * std::sin(.1 * i);
    const Eigen::Quaterniond q = rotation_increment(Vec3{0., 0., angle});
    const Vec3 half = q * Vec3{.1, 0., 0.};
    const Pose pose{joint_pos + half, q};
    const int body = builder.add_body("link_" + std::to_string(i),
                                      1. + .05 * (i % 5), inertia, pose);
    const Pose frame_a = i == 0 ? Pose{{0., 0., 0.}} : Pose{{.1, 0., 0.}};
    const Pose frame_b{{-.1, 0., 0.}};
    builder.add_joint(JointType::Revolute, prev, body, frame_a, frame_b);
    joint_pos += 2. * half;
    prev = body;
  }
  if (close_loop && links >= 3) {
    // Reversed static endpoint (dynamic -> static) closing at exact end position.
    builder.add_joint(JointType::Revolute, prev, 0, {{.1, 0., 0.}},
                      {joint_pos});
  }
  return builder.build();
}
} // namespace

TEST_CASE(
    "CUDA matrix-free solver matches CPU on loops, robots and preconditioners") {
  const auto precond = GENERATE(gpu::MatrixFreePreconditioner::Diagonal,
                                gpu::MatrixFreePreconditioner::BlockJacobi,
                                gpu::MatrixFreePreconditioner::BlockSSOR);
  // 1. Four-bar redundant loop (20 rows, rank 17), uneven batch.
  {
    const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
    const auto mechanism = examples::build_four_bar(.7, mount);
    const auto &model = mechanism.model;
    constexpr int worlds = 67;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner = precond;
    config.baumgarte_factor = .2;
    config.profile = true;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == 20);
    REQUIRE(batch.workspace_bytes() > 0);

    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    std::vector<maximal::MaximalBackend> cpu(worlds);
    std::vector<State> initial;
    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      cpu[w].setup(model, cpu_opts);
      const auto variant = examples::build_four_bar(.5 + .004 * w, mount);
      cpu[w].set_state(variant.model.initial_state);
      initial.push_back(cpu[w].state());
      loads[w][mechanism.crank].torque =
          mount.orientation * Vec3{0, 0, .2 + .01 * w};
    }
    batch.set_states(initial);
    batch.set_forces(loads);
    for (int step = 0; step < 30; ++step) {
      batch.step(.001);
      for (int w = 0; w < worlds; ++w) {
        cpu[w].advance(.001, loads[w], {0, 0, -9.81});
      }
    }
    const auto actual = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * 20);
    const auto t = batch.timings();
    REQUIRE(t.rows_ms > 0);
    REQUIRE(t.matrix_ms > 0);
    REQUIRE(t.decomposition_ms > 0);
    REQUIRE(t.integration_ms > 0);
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].iterations > 0);
      REQUIRE_FALSE(reports[w].used_fallback);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      for (int r = 0; r < 20; ++r) {
        REQUIRE(impulses[w * 20 + r] == reports[w].impulses[r]);
      }
      check_mf_state(actual[w], cpu[w].state());
    }
  }

  // 2. Inline-four (65 rows, rank 53), Payload (76 rows), and G1 (115 rows).
  for (const std::string name : {"inline_four", "payload", "g1"}) {
    const Model model = examples::robot_model(name);
    constexpr int worlds = 9;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner = precond;
    config.baumgarte_factor = .2;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    std::vector<State> initial;
    std::vector<Forces> loads;
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::robot_start(model, name, w));
      loads.push_back(examples::robot_forces(model, name, w));
    }
    batch.set_states(initial);
    batch.set_forces(loads);
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    for (int k = 0; k < 5; ++k) {
      batch.step(.001);
    }
    const auto actual = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    const int R = static_cast<int>(batch.joint_row_count());
    for (int w : {0, 4, worlds - 1}) {
      CAPTURE(name, int(precond), w);
      maximal::MaximalBackend cpu;
      cpu.setup(model, cpu_opts);
      cpu.set_state(initial[w]);
      State before_last = initial[w];
      for (int k = 0; k < 5; ++k) {
        if (k == 4) {
          before_last = cpu.state();
        }
        cpu.advance(.001, loads[w], {0, 0, -9.81});
      }
      check_mf_state(actual[w], cpu.state());
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      // Compare net body impulse J^T p for redundant and non-redundant systems.
      const auto joints = maximal::assemble_constraints(model, before_last);
      const Eigen::Map<const Eigen::VectorXd> p_gpu(impulses.data() + w * R, R);
      const auto net_diff = joints.jacobian.transpose() *
                            (p_gpu - cpu.report().constraint_impulses);
      REQUIRE(net_diff.lpNorm<Eigen::Infinity>() < 1e-7);
    }
  }
}

TEST_CASE("CUDA matrix-free removes 128-row cap and scales memory linearly") {
  // Independent sliders sweep across 130, 225, 300, 1025 and 2050 rows.
  std::vector<std::pair<int, std::size_t>> bytes_by_rows;
  for (int sliders : {26, 45, 60, 205, 410}) {
    const int expected_rows = 5 * sliders;
    const Model model = build_slider_forest(sliders);
    constexpr int worlds = 17;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner =
        gpu::MatrixFreePreconditioner::BlockJacobi;
    config.baumgarte_factor = .2;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == std::size_t(expected_rows));
    bytes_by_rows.emplace_back(expected_rows, batch.workspace_bytes());

    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < sliders; ++i) {
        loads[w][i + 1].force = {1. + .05 * w + .01 * i, -2. + .02 * i, 3.};
        loads[w][i + 1].torque = {.2 + .005 * i, -.15, .1 * (w % 5 + 1)};
      }
    }
    batch.set_forces(loads);
    batch.step(.001);
    const auto states = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * expected_rows);

    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    for (int w : {0, worlds - 1}) {
      CAPTURE(expected_rows, w);
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      const double first_imp = impulses[w * expected_rows];
      const double last_imp = impulses[w * expected_rows + expected_rows - 1];
      REQUIRE(std::abs(first_imp) > 1e-6);
      REQUIRE(std::abs(last_imp) > 1e-6);
      const auto c = maximal::assemble_constraints(model, states[w]);
      REQUIRE(c.position_error() < 1e-5);
      REQUIRE(c.orientation_error() < 1e-5);
      for (int idx : {0, sliders - 1}) {
        REQUIRE(states[w].bodies[idx + 1].omega.norm() < 1e-8);
      }
      if (sliders <= 60) {
        maximal::MaximalBackend cpu;
        cpu.setup(model, cpu_opts);
        cpu.advance(.001, loads[w], {0, 0, -9.81});
        check_mf_state(states[w], cpu.state());
        for (int r : {0, expected_rows - 1}) {
          REQUIRE(std::abs(impulses[w * expected_rows + r] -
                           cpu.report().constraint_impulses[r]) < 1e-8);
        }
      }
    }
  }
  // Verify linear storage growth: doubling rows from 1,025 to 2,050 must
  // stay linear (ratio ~ 2.0, nowhere near quadratic 4.0).
  const auto bytes_1025 = bytes_by_rows[3].second;
  const auto bytes_2050 = bytes_by_rows[4].second;
  const double ratio = double(bytes_2050) / double(bytes_1025);
  CAPTURE(bytes_1025, bytes_2050, ratio);
  REQUIRE(ratio > 1.7);
  REQUIRE(ratio < 2.2);
}

TEST_CASE("CUDA matrix-free solves connected 210-hinge 1050-row chain and loop") {
  for (const bool close_loop : {false, true}) {
    const int links = 210;
    const Model model = build_gpu_hinge_chain(links, close_loop);
    const int expected_rows = 5 * (links + (close_loop ? 1 : 0));
    constexpr int worlds = 9;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner =
        gpu::MatrixFreePreconditioner::BlockSSOR;
    config.matrix_free_max_iterations = 4000;
    config.baumgarte_factor = .2;
    config.profile = true;
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    maximal::MaximalBackend cpu;
    cpu.setup(model, cpu_opts);
    const State start_state = cpu.state();

    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == std::size_t(expected_rows));
    batch.set_states(std::vector<State>(worlds, start_state));

    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      loads[w].back().force = {.5 * w, -3. - .5 * w, -5.};
      loads[w][105].torque = {.4, -.3, .2 + .05 * w};
      loads[w][1].force = {2., 1., 0.};
    }
    batch.set_forces(loads);
    batch.step(.001);
    const auto states = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * expected_rows);

    for (int w : {0, worlds - 1}) {
      CAPTURE(close_loop, expected_rows, w, reports[w].iterations,
              reports[w].stabilization_error);
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].iterations > 0);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      // Verify first and last rows contribute.
      const double head_norm = std::abs(impulses[w * expected_rows + 0]) +
                               std::abs(impulses[w * expected_rows + 1]) +
                               std::abs(impulses[w * expected_rows + 2]);
      const double tail_norm =
          std::abs(impulses[w * expected_rows + expected_rows - 5]) +
          std::abs(impulses[w * expected_rows + expected_rows - 4]) +
          std::abs(impulses[w * expected_rows + expected_rows - 3]);
      REQUIRE(head_norm > 1e-6);
      REQUIRE(tail_norm > 1e-6);

      if (w == 0) {
        cpu.advance(.001, loads[w], {0, 0, -9.81});
        check_mf_state(states[w], cpu.state(), 1e-7, 1e-6);
      }
    }
  }
}

TEST_CASE("CUDA matrix-free handles zero RHS, failures and full rollback") {
  ModelBuilder builder;
  const int pinned = builder.add_body("pinned", 1., Mat3::Identity());
  const int free_body = builder.add_body("free", 1., Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, pinned);
  builder.add_joint(JointType::Fixed, 0, pinned); // 6 redundant rows
  const Model model = builder.build();

  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MatrixFree;
  config.matrix_free_preconditioner = gpu::MatrixFreePreconditioner::BlockSSOR;
  config.profile = true;
  gpu::BatchSimulator batch(model, 5, 0, config);

  // Zero-RHS step finishes in 0 iterations.
  batch.step(.001, Vec3::Zero());
  REQUIRE(batch.time() == .001);
  for (const auto &r : batch.joint_reports()) {
    REQUIRE(r.iterations == 0);
    REQUIRE(r.rank == -1);
    REQUIRE(r.stabilization_error <= config.velocity_tolerance);
  }

  // Successful loaded step.
  std::vector<Forces> loads(5, zero_forces(model));
  for (int w = 0; w < 5; ++w) {
    loads[w][pinned].force = {10. + w, -5., 2.};
    loads[w][free_body].force = {1. + w, 0., 0.};
  }
  batch.set_forces(loads);
  batch.step(.001);
  const auto saved_states = batch.states();
  const auto saved_reports = batch.joint_reports();
  const auto saved_impulses = batch.joint_impulses();
  const auto saved_timings = batch.timings();
  const double saved_time = batch.time();

  // Inject solver overflow into world 3 only.
  auto bad_loads = loads;
  bad_loads[3][pinned].force.x() = std::numeric_limits<double>::max();
  batch.set_forces(bad_loads);
  REQUIRE_THROWS_AS(batch.step(2.), std::runtime_error);
  REQUIRE(batch.time() == saved_time);
  REQUIRE(batch.timings().decomposition_ms == saved_timings.decomposition_ms);
  const auto after_states = batch.states();
  const auto after_reports = batch.joint_reports();
  const auto after_impulses = batch.joint_impulses();
  for (int w = 0; w < 5; ++w) {
    check_mf_state(after_states[w], saved_states[w], 1e-15, 1e-15);
    check_mf_report(after_reports[w], saved_reports[w]);
  }
  REQUIRE(after_impulses == saved_impulses);

  // Inject integration overflow on the unpinned free body in world 3.
  bad_loads = loads;
  bad_loads[3][free_body].force.x() = std::numeric_limits<double>::max();
  batch.set_forces(bad_loads);
  REQUIRE_THROWS_AS(batch.step(2.), std::runtime_error);
  REQUIRE(batch.time() == saved_time);
  REQUIRE(batch.joint_impulses() == saved_impulses);

  // Restore valid loads and verify next valid step matches a clean run.
  batch.set_forces(loads);
  batch.step(.001);
  REQUIRE(batch.time() == saved_time + .001);

  gpu::BatchSimulator clean(model, 5, 0, config);
  clean.step(.001, Vec3::Zero());
  clean.set_forces(loads);
  clean.step(.001);
  clean.step(.001);
  const auto recovered = batch.states();
  const auto expected = clean.states();
  for (int w = 0; w < 5; ++w) {
    check_mf_state(recovered[w], expected[w], 1e-14, 1e-14);
  }

  // Inconsistent RHS (conflicting fixed joints) must fail and roll back.
  Model bad_model = model;
  bad_model.joints.back().frame_a.position.x() = .1;
  gpu::BatchSimulator bad_batch(bad_model, 3, 0, config);
  REQUIRE_THROWS_AS(bad_batch.step(.001), std::runtime_error);
  REQUIRE(bad_batch.time() == 0.);
  for (const auto &v : bad_batch.joint_impulses()) {
    REQUIRE(v == 0.);
  }
}
