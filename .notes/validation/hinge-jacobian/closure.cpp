#include "examples/models/robots.hpp"
#include "rapide/maximal/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace rapide;

int main() {
  const auto model = examples::robot_model("g1_arms");
  std::cout << std::setprecision(12)
            << "dt_s,baumgarte,time_ms,max_gap_m,max_angle_rad,peak_gap_m,"
               "peak_angle_rad,first_over_limit_s\n";
  for (int substeps : {1, 2, 4}) {
    for (double factor : {.2, .4, .8}) {
      const double dt = .001 / substeps;
      SolverOptions options;
      options.stabilization = ConstraintStabilization::Baumgarte;
      options.baumgarte_joint_factor = factor;
      maximal::MaximalBackend cpu[8];
      std::vector<Forces> loads;
      for (int w = 0; w < 8; ++w) {
        cpu[w].setup(model, options);
        cpu[w].set_state(examples::robot_start(model, "g1_arms", w));
        loads.push_back(examples::robot_forces(model, "g1_arms", w));
      }
      double worst_gap = 0, worst_angle = 0, first_failure = 0;
      for (int step = 1; step <= 250 * substeps; ++step) {
        double gap = 0, angle = 0;
        for (int w = 0; w < 8; ++w) {
          cpu[w].advance(dt, loads[w], {0, 0, -9.81});
          const auto c = maximal::assemble_constraints(model, cpu[w].state());
          gap = std::max(gap, c.position_error());
          angle = std::max(angle, c.orientation_error());
        }
        worst_gap = std::max(worst_gap, gap);
        worst_angle = std::max(worst_angle, angle);
        if (!first_failure && std::max(gap, angle) > 1e-4) {
          first_failure = step * dt;
        }
        if (step % (50 * substeps) == 0) {
          std::cout << dt << ',' << factor << ',' << step / substeps << ','
                    << gap << ',' << angle << ',' << worst_gap << ','
                    << worst_angle << ',' << first_failure << '\n';
        }
      }
    }
  }
}
