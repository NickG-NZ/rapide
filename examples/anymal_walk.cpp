// ANYmal C walking under the velocity policy from Newton's walking example,
// on the CPU. Append --aba to select articulated dynamics. Prints the base trajectory as CSV.
#include "examples/models/feet.hpp"
#include "examples/models/policy.hpp"
#include "rapide/simulator.hpp"
#include <iostream>
#include <string_view>

using namespace rapide;

int main(int argc, char **argv) try {
  const bool aba = argc > 1 && std::string_view(argv[argc - 1]) == "--aba";
  if (aba) {
    --argc;
  }
  using Walk = examples::AnymalWalk;
  const double seconds = argc > 1 ? std::stod(argv[1]) : 5;
  const double dt = argc > 2 ? std::stod(argv[2]) : .001;
  const Vec3 command{argc > 3 ? std::stod(argv[3]) : 1., 0, 0};
  // Optional bound on each servo torque [N m].
  const double limit =
      argc > 4 ? std::stod(argv[4]) : std::numeric_limits<double>::infinity();
  const auto model = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  const auto policy = examples::robot_policy("anymal_c");
  auto state = examples::posed(model, Walk::stance);
  double lowest = 1e9;
  for (const auto &f : feet.spheres) {
    lowest = std::min(lowest,
                      world_point(model, state, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < state.bodies.size(); ++i) {
    state.bodies[i].pose.position.z() -= lowest;
  }
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = options.baumgarte_contact_factor = .2;
  options.contact_margin = .005;
  Simulator sim(model, aba ? Backend::ABA : Backend::Maximal, options);
  sim.set_state(state);
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> out;
    for (const auto &f : feet.spheres) {
      Vec3 point = world_point(m, s, f.body, f.center);
      point.z() -= f.radius;
      if (point.z() <= margin) {
        out.push_back({0, f.body, point, Vec3::UnitZ(), point.z(), .75});
      }
    }
    return out;
  });
  const int steps = static_cast<int>(std::lround(seconds / dt));
  const int hold = static_cast<int>(std::lround(Walk::period / dt));
  Eigen::VectorXf action = Eigen::VectorXf::Zero(Walk::joints);
  std::cout << "time,x,y,z,up,forward_speed,contacts,iterations,peak_torque\n";
  long iterations = 0;
  double peak = 0;
  for (int k = 0; k < steps; ++k) {
    if (k % hold == 0) {
      action = policy(Walk::observe(model, sim.state(), command, action));
      const auto targets = Walk::targets(action);
      for (int j = 0; j < Walk::joints; ++j) {
        sim.set_joint_drive(j, Walk::stiffness, Walk::damping, targets[j], 0,
                            Walk::armature, limit);
      }
    }
    const auto report = sim.step(dt);
    iterations += report.contact.iterations;
    // With armature this includes the rotor's reaction, so it can exceed
    // the servo limit.
    peak = std::max(peak, report.drive_impulses.lpNorm<Eigen::Infinity>() / dt);
    if ((k + 1) % hold == 0) {
      const auto &base = sim.state().bodies[1];
      std::cout << (k + 1) * dt << ',' << base.pose.position.x() << ','
                << base.pose.position.y() << ',' << base.pose.position.z() << ','
                << (base.pose.orientation * Vec3::UnitZ()).z() << ','
                << (base.pose.orientation.conjugate() * base.velocity).x() << ','
                << report.contact.contacts.size() << ','
                << double(iterations) / (k + 1) << ',' << peak << std::endl;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
