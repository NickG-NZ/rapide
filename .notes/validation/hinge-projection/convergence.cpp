#include "examples/models/robots.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace rapide;

int main() {
  const auto model = examples::robot_model("g1_arms");
  std::cout << std::setprecision(12)
            << "mode,dt_s,steps,peak_gap_m,peak_angle_rad,peak_residual,"
               "end_position_delta_m,end_orientation_delta_rad,"
               "end_velocity_delta_m_s,end_world_omega_delta_rad_s\n";
  std::vector<State> reference;
  for (int substeps : {8, 4, 2, 1}) {
    for (int i = 0; i < 4; ++i) {
      const auto mode = i == 0 ? HingeIntegration::Standard :
                        i == 1 ? HingeIntegration::Projected : HingeIntegration::Curvature;
      SolverOptions opts;
      opts.stabilization = ConstraintStabilization::Baumgarte;
      opts.baumgarte_joint_factor = i == 3 ? 1. : .2;
      opts.hinge_integration = mode;
      const double dt = .001 / substeps;
      double gap = 0, angle = 0, residual = 0, dx = 0, dq = 0, dv = 0, dw = 0;
      for (int w = 0; w < 8; ++w) {
        maximal::MaximalBackend cpu;
        cpu.setup(model, opts);
        cpu.set_state(examples::robot_start(model, "g1_arms", w));
        const auto load = examples::robot_forces(model, "g1_arms", w);
        for (int k = 0; k < 250 * substeps; ++k) {
          const auto r = cpu.advance(dt, load, {0, 0, -9.81});
          gap = std::max(gap, r.position_error);
          angle = std::max(angle, r.orientation_error);
          residual = std::max(residual, r.stabilization_error);
        }
        if (substeps == 8 && mode == HingeIntegration::Standard) reference.push_back(cpu.state());
        for (size_t i = 1; i < model.bodies.size(); ++i) {
          const auto &a = cpu.state().bodies[i], &b = reference[w].bodies[i];
          dx = std::max(dx, (a.pose.position - b.pose.position).norm());
          dq = std::max(dq, a.pose.orientation.angularDistance(b.pose.orientation));
          dv = std::max(dv, (a.velocity - b.velocity).norm());
          dw = std::max(dw, (a.pose.orientation * a.omega -
                             b.pose.orientation * b.omega).norm());
        }
      }
      std::cout << (mode == HingeIntegration::Standard ? "control" :
                    i == 3 ? "curvature_beta1" : i == 2 ? "curvature" : "project") << ',' << dt << ','
                << 250 * substeps << ',' << gap << ',' << angle << ','
                << residual << ',' << dx << ',' << dq << ',' << dv << ',' << dw
                << std::endl;
    }
  }
}
