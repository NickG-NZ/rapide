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
               "max_residual,retries,max_gap_m,max_angle_rad,max_anchor_distance_m\n";
  for (auto mode : {HingeIntegration::Standard, HingeIntegration::Curvature,
                    HingeIntegration::Projected}) {
    const bool exact = mode == HingeIntegration::Projected;
    const bool control = mode == HingeIntegration::Standard;
    const int steps = exact ? 1000 : 250;
    const auto label = control ? "control" : exact ? "project" : "curvature";
    const auto &robot = examples::robot_cases[2];
    const std::string_view name = robot.name;
    if (name != "g1_arms") return 1;
    const Model model = examples::robot_model(robot.name);
    std::vector<State> starts;
    std::vector<Forces> loads;
    SolverOptions options;
    options.stabilization = ConstraintStabilization::Baumgarte;
    options.baumgarte_joint_factor = .2;
    gpu::JointSolverOptions config;
    options.hinge_integration = config.hinge_integration = mode;
    config.solver = gpu::JointSolver::MixedDirect;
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
        if (r.rank != robot.rank || !(r.stabilization_error <= 1e-8)) return 3;
        residual = std::max(residual, r.stabilization_error);
        retries += r.used_fallback;
        for (int j = 0; j < robot.rows; ++j) {
          const double d = std::abs(r.impulses[j] - ref.report().constraint_impulses[j]);
          if (!std::isfinite(d)) return 4;
          impulse = std::max(impulse, d);
        }
        for (int j = 1; j <= robot.bodies; ++j) {
          const auto &a = states[w].bodies[j], &b = ref.state().bodies[j];
          for (double d : {(a.pose.position - b.pose.position).norm(),
                           a.pose.orientation.angularDistance(b.pose.orientation),
                           (a.velocity - b.velocity).norm(), (a.omega - b.omega).norm()}) {
            if (!std::isfinite(d)) return 5;
            state = std::max(state, d);
          }
        }
      }
      if (k == 50 || k == 250 || k == steps) {
        std::cout << label << ',' << name << ',' << worlds << ',' << k << ',' << robot.rank << ','
                  << state << ',' << impulse << ',' << residual << ',' << retries
                  << ',' << gap << ',' << angle << ',' << distance
                  << std::endl;
      }
    }
    if (state > 1e-8 || impulse > 1e-8) return 6;
    if (!control && std::max(gap, angle) > (exact ? 1e-12 : 1e-4)) return 8;
  }
}
