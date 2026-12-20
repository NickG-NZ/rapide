#include "examples/benchmark_sweep.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace rapide;
using Clock = std::chrono::steady_clock;
constexpr int steps = 50, trials = 3, variants = 8;
constexpr double dt = .001;

static void run(const examples::RobotCase &robot, int worlds, std::ostream &poses,
                const examples::BenchmarkSweep *sweep = nullptr,
                bool mixed = false) {
  const std::string name = robot.name;
  const Model model = examples::robot_model(name);
  std::vector<State> initial, reference;
  std::vector<Forces> loads;
  initial.reserve(worlds);
  loads.reserve(worlds);
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  gpu::JointSolverOptions config;
  if (mixed) {
    config.solver = gpu::JointSolver::MixedDirect;
  }
  if (!sweep || !sweep->defaults) {
    config.baumgarte_factor = .2;
    if (!maximal::grounded_hinges(model).empty()) {
      config.hinge_integration = HingeIntegration::Curvature;
      config.baumgarte_factor = 1.;
    }
  }
  options.baumgarte_joint_factor = config.baumgarte_factor;
  options.hinge_integration = config.hinge_integration;
  for (int w = 0; w < variants; ++w) {
    initial.push_back(examples::robot_start(model, name, w));
    loads.push_back(examples::robot_forces(model, name, w));
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    cpu.set_state(initial.back());
    for (int k = 0; k < steps; ++k) {
      cpu.advance(dt, loads.back(), {0, 0, -9.81});
    }
    if (cpu.report().rank != robot.rank) {
      throw std::runtime_error(name + " CPU rank mismatch");
    }
    reference.push_back(cpu.state());
  }
  for (int w = variants; w < worlds; ++w) {
    initial.push_back(initial[w % variants]);
    loads.push_back(loads[w % variants]);
  }

  std::array<double, trials> wall{};
  double error = 0, residual = 0, gap = 0, angle = 0;
  std::size_t retries = 0;
  {
    gpu::BatchSimulator batch(model, worlds, 0, config);
    batch.set_states(initial);
    batch.set_forces(loads);
    for (int k = 0; k < 10; ++k) {
      batch.step(dt);
    }
    for (double &ms : wall) {
      batch.set_states(initial);
      const auto start = Clock::now();
      for (int k = 0; k < steps; ++k) {
        batch.step(dt);
      }
      ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    const auto reports = batch.joint_reports();
    const auto states = batch.states();
    for (int w = 0; w < worlds; ++w) {
      const auto &report = reports[w];
      if (report.rank != robot.rank || (!mixed && report.used_fallback) ||
          !(report.stabilization_error <= config.velocity_tolerance)) {
        throw std::runtime_error(name + " bad joint diagnostics");
      }
      residual = std::max(residual, report.stabilization_error);
      const auto &state = states[w];
      for (int i = 1; i <= robot.bodies; ++i) {
        const auto &a = state.bodies[i], &b = reference[w % variants].bodies[i];
        for (double value : {(a.pose.position - b.pose.position).norm(),
                             a.pose.orientation.angularDistance(b.pose.orientation),
                             (a.velocity - b.velocity).norm(), (a.omega - b.omega).norm()}) {
          if (!(value <= 1e-8)) {
            throw std::runtime_error(name + " CPU trajectory mismatch");
          }
          error = std::max(error, value);
        }
        if (w < variants && (sweep || worlds == 4096)) {
          const Vec3 origin = world_point(model, state, i, Vec3::Zero());
          const auto &q = a.pose.orientation;
          poses << name << ',' << worlds << ',' << w << ',' << i << ','
                << origin.x() << ',' << origin.y() << ',' << origin.z() << ','
                << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
        }
      }
      if (w < variants) {
        const auto c = maximal::assemble_constraints(model, state);
        gap = std::max(gap, c.position_error());
        angle = std::max(angle, c.orientation_error());
      }
    }
    if (gap > 1e-4 || angle > 1e-4) {
      throw std::runtime_error(name + " joint closure failed");
    }
    // Count all retries on a separate replay, outside both timings.
    if (mixed) {
      batch.set_states(initial);
      for (int k = 0; k < steps; ++k) {
        batch.step(dt);
        for (const auto &report : batch.joint_reports()) {
          retries += report.used_fallback;
          residual = std::max(residual, report.stabilization_error);
          if (report.rank != robot.rank ||
              !(report.stabilization_error <= config.velocity_tolerance)) {
            throw std::runtime_error(name + " bad replay diagnostics");
          }
        }
      }
    }
  }

  // Separate instrumentation from wall timing. Use the same starting states.
  config.profile = true;
  gpu::BatchSimulator profile(model, worlds, 0, config);
  profile.set_states(initial);
  profile.set_forces(loads);
  std::array<double, 4> stage{};
  for (int k = 0; k < steps; ++k) {
    profile.step(dt);
    const auto t = profile.timings();
    stage[0] += t.rows_ms;
    stage[1] += t.matrix_ms;
    stage[2] += t.decomposition_ms + t.reconstruction_ms;
    stage[3] += t.integration_ms;
  }
  std::sort(wall.begin(), wall.end());
  std::cout << name << ',' << worlds << ',' << robot.bodies << ',' << robot.rows
            << ',' << robot.rank << ',' << steps << ',' << trials << ',' << wall[1]
            << ',' << wall[0] << ',' << wall[2] << ',' << worlds * steps * 1000. / wall[1];
  for (double ms : stage) {
    std::cout << ',' << ms / steps;
  }
  std::cout << ',' << error << ',' << residual << ',' << gap << ',' << angle;
  if (mixed) {
    std::cout << ',' << retries;
  }
  std::cout << std::endl;
}

int main(int argc, char **argv) try {
  if (argc != 2 && argc != 4) {
    throw std::invalid_argument(
        "Usage: gpu_robot_benchmark <poses.csv> [worlds default|tuned|mixed]");
  }
  const bool mixed = argc == 4 && std::string_view(argv[3]) == "mixed";
  std::ofstream poses;
  poses.exceptions(std::ios::failbit | std::ios::badbit);
  poses.open(argv[1]);
  poses << std::setprecision(16)
        << "model,worlds,world,body,x,y,z,qx,qy,qz,qw\n";
  std::cout << std::setprecision(10)
            << "model,worlds,bodies,rows,rank,steps,trials,wall_ms,min_ms,max_ms,"
               "world_steps_per_second,rows_ms,matrix_ms,solve_ms,integration_ms,"
               "max_state_error,max_residual,max_gap,max_angle"
            << (mixed ? ",fallback_world_steps" : "") << '\n';
  if (argc == 4) {
    const examples::BenchmarkSweep sweep(argv[2], mixed ? "tuned" : argv[3]);
    int failures = 0;
    for (const auto &robot : examples::robot_cases) {
      if (sweep.worlds > 32768 && std::string_view(robot.name) != "g1") {
        continue;
      }
      try {
        run(robot, sweep.worlds, poses, &sweep, mixed);
      } catch (const std::exception &e) {
        std::cerr << robot.name << ' ' << e.what() << std::endl;
        ++failures;
      }
    }
    return failures != 0;
  }
  for (const auto &robot : examples::robot_cases) {
    run(robot, 4096, poses);
  }
  for (const auto &robot : examples::robot_cases) {
    if (std::string_view(robot.name) == "g1") {
      for (int worlds : {8192, 16384, 32768, 65536}) {
        run(robot, worlds, poses);
      }
    }
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
