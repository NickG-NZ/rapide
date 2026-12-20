#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace rapide;

// A partial last group on both devices. Compare every intermediate state
// and impulse with its independent FP64 CPU reference outside the timer.
int main() {
  constexpr int worlds = 4099, variants = 8;
  constexpr double dt = .001;
  std::cout << std::setprecision(12)
            << "mode,model,worlds,steps,rank,max_state_error,max_impulse_error,"
               "max_residual,retries,max_gap_m,max_angle_rad,max_anchor_distance_m,dx,dq,dv,dw,pass\n";
  for (int n = 0; n < 5; ++n) {
    const auto mode = n == 0 ? HingeIntegration::Standard :
                      n == 4 ? HingeIntegration::Projected : HingeIntegration::Curvature;
    const int steps = 1000;
    const char *names[] = {"control", "curvature_beta1", "curvature_1e12",
                           "curvature_fp64", "project_fp64"};
    const auto label = names[n];
    const auto &robot = examples::robot_cases[0];
    const std::string_view name = robot.name;
    if (name != "fr3") return 1;
    const Model model = examples::robot_model(robot.name);
    std::vector<State> starts;
    std::vector<Forces> loads;
    SolverOptions options;
    options.stabilization = ConstraintStabilization::Baumgarte;
    options.baumgarte_joint_factor = n == 0 || n == 4 ? .2 : 1.;
    gpu::JointSolverOptions config;
    options.hinge_integration = config.hinge_integration = mode;
    config.solver = n >= 3 ? gpu::JointSolver::Auto : gpu::JointSolver::MixedDirect;
    if (n == 2) config.velocity_tolerance = 1e-12;
    config.baumgarte_factor = options.baumgarte_joint_factor;
    maximal::MaximalBackend cpu[variants];
    for (int w = 0; w < worlds; ++w) {
      starts.push_back(examples::robot_start(model, robot.name, w % variants));
      loads.push_back(examples::robot_forces(model, robot.name, w % variants));
      if (w < variants) {
        cpu[w].setup(model, options);
        cpu[w].set_state(starts[w]);
      }
    }
    gpu::BatchSimulator batch(model, worlds, 0, config);
    batch.set_states(starts);
    batch.set_forces(loads);
    double dx = 0, dq = 0, dv = 0, dw = 0;
    double state = 0, impulse = 0, residual = 0;
    double gap = 0, angle = 0, distance = 0;
    int retries = 0;
    for (int k = 1; k <= steps; ++k) {
      for (int i = 0; i < variants; ++i) {
        cpu[i].advance(dt, loads[i], {0, 0, -9.81});
        if (cpu[i].report().rank != robot.rank) return 2;
      }
      batch.step(dt);
      const auto reports = batch.joint_reports();
      const auto states = batch.states();
      for (int w = 0; w < worlds; ++w) {
        const auto &s = states[w];
        for (const auto &j : model.joints) {
          const auto &a = s.bodies[j.a].pose, &b = s.bodies[j.b].pose;
          const Vec3 d = world_point(model, s, j.b, j.frame_b.position) -
                         world_point(model, s, j.a, j.frame_a.position);
          const Vec3 e = rotation_log((a.orientation * j.frame_a.orientation).conjugate() *
                                      (b.orientation * j.frame_b.orientation));
          if (!d.allFinite() || !e.allFinite()) return 7;
          gap = std::max(gap, d.lpNorm<Eigen::Infinity>());
          distance = std::max(distance, d.norm());
          angle = std::max(angle, e.head<2>().lpNorm<Eigen::Infinity>());
        }
        const auto &ref = cpu[w % variants];
        const auto &r = reports[w];
        if (r.rank != robot.rank || !(r.stabilization_error <= config.velocity_tolerance)) return 3;
        residual = std::max(residual, r.stabilization_error);
        retries += r.used_fallback;
        for (int j = 0; j < robot.rows; ++j) {
          const double d = std::abs(r.impulses[j] - ref.report().constraint_impulses[j]);
          if (!std::isfinite(d)) return 4;
          impulse = std::max(impulse, d);
        }
        for (int j = 1; j <= robot.bodies; ++j) {
          const auto &a = states[w].bodies[j], &b = ref.state().bodies[j];
          dx = std::max(dx, (a.pose.position - b.pose.position).norm());
          dq = std::max(dq, a.pose.orientation.angularDistance(b.pose.orientation));
          dv = std::max(dv, (a.velocity - b.velocity).norm());
          dw = std::max(dw, (a.omega - b.omega).norm());
          for (double d : {(a.pose.position - b.pose.position).norm(),
                           a.pose.orientation.angularDistance(b.pose.orientation),
                           (a.velocity - b.velocity).norm(), (a.omega - b.omega).norm()}) {
            if (!std::isfinite(d)) return 5;
            state = std::max(state, d);
          }
        }
      }
      if (k % 250 == 0) {
        std::cout << label << ',' << name << ',' << worlds << ',' << k << ',' << robot.rank << ','
                  << state << ',' << impulse << ',' << residual << ',' << retries
                  << ',' << gap << ',' << angle << ',' << distance
                  << ',' << dx << ',' << dq << ',' << dv << ',' << dw
                  << ',' << (state <= 1e-8 && impulse <= 1e-8 && std::max(gap, angle) <= 1e-4)
                  << std::endl;
      }
    }

  }
}
