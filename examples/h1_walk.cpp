// Unitree H1 walking under the velocity policy published with
// unitree_rl_gym, on the CPU, with every URDF collision shape
// in contact with the ground. An optional shove to the torso knocks it over.
// Prints the base trajectory as CSV.
#include "examples/models/policy.hpp"
#include "examples/models/shapes.hpp"
#include "rapide/simulator.hpp"
#include <iostream>
#include <string_view>

using namespace rapide;

int main(int argc, char **argv) try {
  const bool aba = argc > 1 && std::string_view(argv[argc - 1]) == "--aba";
  if (aba) {
    --argc;
  }
  using Walk = examples::H1Walk;
  const double seconds = argc > 1 ? std::stod(argv[1]) : 5;
  const double dt = argc > 2 ? std::stod(argv[2]) : .001;
  const Vec3 command{argc > 3 ? std::stod(argv[3]) : .5, 0, 0};
  // Sideways force on the torso [N] for 0.2 s, starting at the given time.
  const double shove = argc > 4 ? std::stod(argv[4]) : 0;
  const double shove_time = argc > 5 ? std::stod(argv[5]) : 2;
  // Bound each servo torque by its URDF effort limit.
  const bool limited = argc > 6 && std::string(argv[6]) == "limited";
  constexpr int torso = 12;
  constexpr double friction = .8;
  const auto model = examples::robot_model("h1");
  const auto shapes = examples::robot_shapes("h1");
  const auto policy = examples::robot_policy("h1");
  auto state = examples::posed(model, Walk::stance);
  double lowest = 1e9;
  for (const auto &c : examples::ground_contacts(model, state, shapes, 1e9, 0)) {
    lowest = std::min(lowest, c.gap);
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
    return examples::ground_contacts(m, s, shapes, margin, friction);
  });
  const int steps = static_cast<int>(std::lround(seconds / dt));
  const int hold = static_cast<int>(std::lround(Walk::period / dt));
  Eigen::VectorXf action = Eigen::VectorXf::Zero(Walk::legs);
  auto memory = policy.memory();
  std::cout << "time,x,y,z,up,forward_speed,contacts,iterations,"
               "max_iterations,deepest,peak_torque\n";
  long iterations = 0;
  int worst = 0;
  double peak = 0, deepest = 0;
  for (int k = 0; k < steps; ++k) {
    if (k % hold == 0) {
      action = policy(
          Walk::observe(model, sim.state(), command, action, k * dt), memory);
      const auto targets = Walk::targets(action);
      for (int j = 0; j < Walk::joints; ++j) {
        sim.set_joint_drive(j, Walk::stiffness[j], Walk::damping[j], targets[j],
                            0, Walk::armature,
                            limited ? Walk::effort[j]
                                    : std::numeric_limits<double>::infinity());
      }
    }
    auto forces = zero_forces(model);
    const double t = k * dt;
    if (t >= shove_time && t < shove_time + .2) {
      forces[torso].force.y() = shove;
    }
    const auto report = sim.step(dt, forces);
    iterations += report.contact.iterations;
    worst = std::max(worst, report.contact.iterations);
    for (const auto &c : report.contact.contacts) {
      deepest = std::min(deepest, c.gap);
    }
    peak = std::max(peak, report.drive_impulses.lpNorm<Eigen::Infinity>() / dt);
    if ((k + 1) % hold == 0) {
      const auto &base = sim.state().bodies[1];
      std::cout << (k + 1) * dt << ',' << base.pose.position.x() << ','
                << base.pose.position.y() << ',' << base.pose.position.z() << ','
                << (base.pose.orientation * Vec3::UnitZ()).z() << ','
                << (base.pose.orientation.conjugate() * base.velocity).x() << ','
                << report.contact.contacts.size() << ','
                << double(iterations) / (k + 1) << ',' << worst << ','
                << deepest << ',' << peak << std::endl;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
