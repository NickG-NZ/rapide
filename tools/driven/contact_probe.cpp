// Untimed fixtures. Read the same rows as the two Newton adapters.
// Emit world COM poses and velocities, with angular velocity in world axes.
#include "examples/foot_ground.hpp"
#include "examples/models/policy.hpp"
#include <iomanip>
#include <iostream>

using namespace rapide;

int main(int argc, char **argv) {
  try {
    if (argc != 3) return 1;
    const bool robot = std::string(argv[2]) == "robot";
    const bool fp32 = std::string(argv[1]) == "aba32";
    const double tol = std::string(argv[1]) == "aba" ? 1e-8 : 1e-4;
    std::cin.exceptions(std::ios::failbit | std::ios::badbit);
    int n, steps, ns;
    Vec3 inertia;
    std::cin >> n >> steps >> ns >> inertia.x() >> inertia.y() >> inertia.z();
    ModelBuilder builder;
    if (!robot) builder.add_body("load", 1, inertia.asDiagonal());
    const Model m = robot ? examples::robot_model("anymal_c") : builder.build();
    examples::Feet feet{};
    for (int i = 0; i < ns; ++i) {
      examples::FootSphere s{};
      std::cin >> s.body >> s.center.x() >> s.center.y() >> s.center.z() >> s.radius;
      feet.spheres.push_back(s);
    }
    std::vector<State> start(n, robot ? examples::posed(m, examples::AnymalWalk::stance)
                                      : m.initial_state);
    std::vector<Forces> loads(n, zero_forces(m));
    for (int w = 0; w < n; ++w) {
      double z, vx, vz;
      auto &force = loads[w][1].force;
      std::cin >> z >> vx >> vz >> force.x() >> force.z();
      for (size_t b = 1; b < m.bodies.size(); ++b) {
        start[w].bodies[b].pose.position.z() += z;
        start[w].bodies[b].velocity = {vx, 0, vz};
      }
    }
    gpu::JointSolverOptions cfg;
    cfg.solver = fp32 ? gpu::JointSolver::ArticulatedFP32 : gpu::JointSolver::Articulated;
    cfg.velocity_tolerance = tol;
    cfg.baumgarte_factor = .2;
    gpu::BatchSimulator sim(m, n, 0, cfg);
    sim.set_states(start);
    sim.set_forces(loads);
    if (robot) {
      std::vector<JointDrive> drives;
      for (int j = 0; j < 12; ++j)
        drives.push_back({j, 150, 5, examples::AnymalWalk::stance[j], 0, .06});
      sim.set_joint_drives(drives);
    }
    examples::Ground ground(m, feet, n);
    ground.layout.margin = .005;
    ground.layout.friction = .75;
    gpu::ContactSolverOptions options;
    options.tolerance = tol;
    options.joint_baumgarte = options.contact_baumgarte = .2;
    std::cout << std::setprecision(17);
    for (int i = 0; i <= steps; ++i) {
      if (i) sim.step_with_contacts(.001, ground.detect(sim), options);
      for (const auto &state : sim.states()) {
        for (size_t b = 1; b < state.bodies.size(); ++b) {
          const auto &s = state.bodies[b];
          const auto &q = s.pose.orientation;
          std::cout << s.pose.position.transpose() << ' ' << q.coeffs().transpose() << ' '
                    << s.velocity.transpose() << ' ' << (q * s.omega).transpose() << '\n';
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
