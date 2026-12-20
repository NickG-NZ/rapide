#include "examples/models/robots.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace rapide;

int main() {
  const auto model = examples::robot_model("g1_arms");
  std::cout << std::setprecision(12)
            << "mode,beta,time_ms,peak_gap_m,peak_angle_rad,first_failure_ms\n";
  for (auto mode : {HingeIntegration::Standard, HingeIntegration::Curvature,
                    HingeIntegration::Projected}) {
    for (double beta : {.2, 1.}) {
      const auto label = mode == HingeIntegration::Standard ? "control" :
                         mode == HingeIntegration::Curvature ? "curvature" : "project";
      SolverOptions opts;
      opts.stabilization = ConstraintStabilization::Baumgarte;
      opts.baumgarte_joint_factor = beta;
      opts.hinge_integration = mode;
      maximal::MaximalBackend cpu[8];
      for (int w = 0; w < 8; ++w) {
        cpu[w].setup(model, opts);
        cpu[w].set_state(examples::robot_start(model, "g1_arms", w));
      }
      const auto loads = zero_forces(model);
      double gap = 0, angle = 0;
      int first = 0;
      for (int step = 1; step <= 1000; ++step) {
        for (auto &world : cpu) {
          const auto r = world.advance(.001, loads, {0, 0, -9.81});
          gap = std::max(gap, r.position_error);
          angle = std::max(angle, r.orientation_error);
        }
        if (!first && std::max(gap, angle) > 1e-4) {
          first = step;
        }
        if (step == 250 || step == 1000) {
          std::cout << label << ',' << beta << ',' << step << ',' << gap << ','
                    << angle << ',' << first << std::endl;
        }
      }
    }
  }
}
