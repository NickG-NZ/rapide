#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace rapide;

int main() {
  constexpr int worlds = 9, steps = 50;
  constexpr double dt = .001;
  std::cout << std::setprecision(12)
            << "model,mode,worlds,steps,rows,rank,max_impulse_delta,max_cpu_state_error,max_residual,retries\n";
  for (const auto &robot : examples::robot_cases) {
    const Model model = examples::robot_model(robot.name);
    std::vector<State> starts;
    std::vector<Forces> forces;
    SolverOptions options;
    options.stabilization = ConstraintStabilization::Baumgarte;
    options.baumgarte_joint_factor = .2;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MixedDirect;
    config.baumgarte_factor = .2;
    maximal::MaximalBackend cpu[worlds];
    for (int i = 0; i < worlds; ++i) {
      starts.push_back(examples::robot_start(model, robot.name, i % 8));
      forces.push_back(examples::robot_forces(model, robot.name, i % 8));
      cpu[i].setup(model, options);
      cpu[i].set_state(starts.back());
    }
    constexpr int n = 6;
    std::unique_ptr<gpu::BatchSimulator> sims[n];
    double impulse[n]{}, state[n]{}, residual[n]{};
    int retries[n]{};
    for (int v = 0; v < n; ++v) {
      setenv("PROBE", std::to_string(v).c_str(), 1);
      sims[v] = std::make_unique<gpu::BatchSimulator>(model, worlds, 0, config);
      sims[v]->set_states(starts);
      sims[v]->set_forces(forces);
    }
    for (int k = 0; k < steps; ++k) {
      std::vector<gpu::JointSolveReport> reference;
      for (int i = 0; i < worlds; ++i) {
        cpu[i].advance(dt, forces[i], {0, 0, -9.81});
        if (cpu[i].report().rank != robot.rank) return 2;
      }
      for (int v = 0; v < n; ++v) {
        sims[v]->step(dt);
        const auto reports = sims[v]->joint_reports();
        const auto data = sims[v]->states();
        if (v == 0) reference = reports;
        for (int i = 0; i < worlds; ++i) {
          const auto &r = reports[i];
          if (r.rank != robot.rank || !(r.stabilization_error <= 1e-8)) return 3;
          residual[v] = std::max(residual[v], r.stabilization_error);
          retries[v] += r.used_fallback;
          for (int j = 0; j < robot.rows; ++j) {
            const auto d = std::abs(r.impulses[j] - reference[i].impulses[j]);
            if (!std::isfinite(d)) return 4;
            impulse[v] = std::max(impulse[v], d);
          }
          const auto &ref = cpu[i].state();
          for (int j = 1; j <= robot.bodies; ++j) {
            const auto &a = data[i].bodies[j], &b = ref.bodies[j];
            for (double d : {(a.pose.position - b.pose.position).norm(),
                             a.pose.orientation.angularDistance(b.pose.orientation),
                             (a.velocity - b.velocity).norm(), (a.omega - b.omega).norm()}) {
              if (!std::isfinite(d)) return 5;
              state[v] = std::max(state[v], d);
            }
          }
        }
      }
    }
    for (int v = 0; v < n; ++v) {
      std::cout << robot.name << ',' << v << ',' << worlds << ',' << steps << ','
                << robot.rows << ',' << robot.rank << ',' << impulse[v] << ','
                << state[v] << ',' << residual[v] << ',' << retries[v] << '\n';
    }
  }
}
