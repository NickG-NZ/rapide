// Untimed replay. Report all target patterns after every step and verify
// that repeated worlds take the same contact path as their representatives.
#include "examples/foot_ground.hpp"
#include <iostream>

using namespace rapide;

int main() {
  constexpr int n = 4096;
  std::cout << "model,driven,step,pattern,points,sticking,pgs,admm,friction_error\n";
  for (const std::string name : {"anymal_c", "h1", "g1"}) {
    const auto model = examples::robot_model(name);
    const auto feet = examples::robot_feet(name);
    examples::Ground ground(model, feet, n);
    std::vector<State> states(n, examples::foot_start(model, feet, false, 0));
    for (bool driven : {false, true}) {
      gpu::JointSolverOptions config;
      config.solver = gpu::JointSolver::Articulated;
      gpu::BatchSimulator batch(model, n, 0, config);
      if (driven) {
        std::vector<JointDrive> drives;
        std::vector<double> targets;
        for (int j = 0; j < int(model.joints.size()); ++j) {
          drives.push_back({j, 200., 4.});
        }
        for (int w = 0; w < n; ++w) {
          for (int j = 0; j < int(drives.size()); ++j) {
            targets.push_back(((5 * j + 3 * (w % 8)) % 17 - 8) / 1024.);
          }
        }
        batch.set_joint_drives(drives);
        batch.set_joint_targets(targets);
      }
      batch.set_states(states);
      for (int step = 1; step <= 50; ++step) {
        batch.step_with_contacts(.001, ground.detect(batch));
        const auto reports = batch.articulated_reports();
        for (int w = 0; w < n; ++w) {
          const auto &r = reports[w].solve;
          const auto &ref = reports[w % 8].solve;
          if (r.contacts != ref.contacts || r.iterations != ref.iterations ||
              r.sticking_iterations != ref.sticking_iterations ||
              r.redistribution_iterations != ref.redistribution_iterations) {
            throw std::runtime_error("Inconsistent repeated-world reports");
          }
          if (w < 8) {
            std::cout << name << ',' << driven << ',' << step << ',' << w
                      << ',' << r.contacts << ',' << r.sticking_iterations
                      << ',' << r.iterations << ',' << r.redistribution_iterations
                      << ',' << r.friction_error << '\n';
          }
        }
      }
    }
  }
}
