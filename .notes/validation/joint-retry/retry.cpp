// Replace examples/gpu_joint_benchmark.cpp in a scratch build to compare
// whole-batch retries with one or many near-singular four-bars.
#include "examples/models/four_bar.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace rapide;
constexpr double dt = .001;
constexpr int worlds = 4096, steps = 50, trials = 3, warmup = 10;

static State reference(const Model &model, const State &initial,
                       const Forces &forces) {
  SolverOptions config;
  config.stabilization = ConstraintStabilization::Baumgarte;
  config.baumgarte_joint_factor = .2;
  maximal::MaximalBackend cpu;
  cpu.setup(model, config);
  cpu.set_state(initial);
  for (int k = 0; k < steps; ++k) {
    cpu.advance(dt, forces, Vec3::Zero());
  }
  return cpu.state();
}

static double error(const State &actual, const State &expected) {
  double maximum = 0;
  for (std::size_t i = 0; i < actual.bodies.size(); ++i) {
    const auto &a = actual.bodies[i], &b = expected.bodies[i];
    for (double e : {(a.pose.position - b.pose.position).norm(),
                     a.pose.orientation.angularDistance(b.pose.orientation),
                     (a.velocity - b.velocity).norm(),
                     (a.omega - b.omega).norm()}) {
      if (!std::isfinite(e) || e > 1e-8) {
        throw std::runtime_error("Four-bar CPU parity failed");
      }
      maximum = std::max(maximum, e);
    }
  }
  return maximum;
}

int main() try {
  const auto mechanism = examples::build_four_bar(.7);
  const auto &model = mechanism.model;
  const auto near = examples::build_four_bar(.002).model.initial_state;
  auto load = zero_forces(model);
  load[mechanism.crank].torque = {0, 0, 1};
  const auto normal_result = reference(model, model.initial_state, load);
  const auto near_result = reference(model, near, load);
  std::cout << std::setprecision(10)
            << "worlds,near_singular,steps,trials,retried_steps,wall_ms,"
               "stepping_world_steps_per_second,max_state_error,max_residual\n";
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_forces(std::vector<Forces>(worlds, load));
  for (int hard : {0, 1, worlds / 64, worlds}) {
    std::vector<State> initial(worlds, model.initial_state);
    std::fill(initial.end() - hard, initial.end(), near);
    batch.set_states(initial);
    for (int k = 0; k < warmup; ++k) {
      batch.step(dt, Vec3::Zero());
    }
    std::vector<double> times;
    double maximum = 0, residual = 0;
    int retried = 0;
    for (int trial = 0; trial <= trials; ++trial) {
      // Inspect every report in a separate pass so downloads never enter
      // the throughput measurements.
      const bool inspect = trial == trials;
      batch.set_states(initial);
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < steps; ++k) {
        batch.step(dt, Vec3::Zero());
        if (inspect) {
          const auto reports = batch.joint_reports();
          retried += reports.front().used_fallback;
          for (const auto &r : reports) {
            if (r.used_fallback != (hard > 0) || r.rank != 17 ||
                !std::isfinite(r.stabilization_error) ||
                r.stabilization_error > config.velocity_tolerance) {
              throw std::runtime_error("Unexpected retry, rank or residual");
            }
            residual = std::max(residual, r.stabilization_error);
          }
        }
      }
      if (!inspect) {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
      }
      const auto states = batch.states();
      for (int w = 0; w < worlds; ++w) {
        const auto &expected = w < worlds - hard ? normal_result : near_result;
        maximum = std::max(maximum, error(states[w], expected));
      }
    }
    std::sort(times.begin(), times.end());
    const double ms = times[trials / 2];
    std::cout << worlds << ',' << hard << ',' << steps << ',' << trials << ','
              << retried << ',' << ms << ',' << worlds * steps * 1000. / ms
              << ',' << maximum << ',' << residual << std::endl;
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
