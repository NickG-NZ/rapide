#include "rapide/collision/loop_terrain.hpp"
#include "rapide/simulator.hpp"
#include "rapide/contact/implicit_loop_friction.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

// Free rigid wheel, including rotation: deliberately no axle guide or pose reset.
int main(int argc, char **argv) try {
  using namespace rapide;
  const int hz = argc > 1 ? std::stoi(argv[1]) : 100;
  const double friction = argc > 2 ? std::stod(argv[2]) : .8;
  const std::string mode = argc > 3 ? argv[3] : "implicit";
  const double speed = argc > 4 ? std::stod(argv[4]) : 0;
  if (argc > 5 || !std::isfinite(speed) || (mode != "implicit" && mode != "explicit") || hz < 1 || hz > 10000 || !std::isfinite(friction) || friction < 0) {
    throw std::invalid_argument("Usage: loop_tire_drop [hz=100] [friction=0.8] [implicit|explicit] [speed=0]");
  }
  const double dt = 1. / hz;
  ModelBuilder builder;
  const auto id = builder.add_body(
      "wheel", 12, Vec3{.3675, .735, .3675}.asDiagonal(), {{0, 0, .355}});
  Simulator sim(builder.build());
  auto initial = sim.state();
  initial.bodies[id].velocity.x() = speed;
  sim.set_state(initial);
  LoopTire tire;
  tire.friction = friction;
  collision::LoopTerrain terrain;
  terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  LoopTireState history;
  double elapsed = 0;
  std::cout << std::setprecision(12)
            << "time_s,height_m,vz_m_s,omega_rad_s,normal_force_N,"
               "compression_m,penetration_m,compute_ms,vx_m_s\n";
  for (int i = 0; i < 2 * hz; ++i) {
    const auto &body = sim.state().bodies[id];
    const auto start = std::chrono::steady_clock::now();
    const auto result = terrain.compute(tire, body, history, dt);
    const auto load = mode == "implicit"
        ? implicit_loop_friction(tire, sim.model().bodies[id], body,
                                 result.tire, result.contacts, dt).wrench
        : result.tire.wrench;
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    elapsed += ms;
    // Pose and reaction are reported at the same pre-step time.
    std::cout << i * dt << ',' << body.pose.position.z() << ','
              << body.velocity.z() << ',' << body.omega.norm() << ','
              << result.tire.wrench.force.z() << ','
              << result.tire.state.compression.maxCoeff() << ','
              << result.penetration << ',' << ms << ',' << body.velocity.x() << '\n';
    auto forces = zero_forces(sim.model());
    forces[id] = load;
    sim.step(dt, forces);
    history = result.tire.state;
  }
  std::cerr << "Mean tire update: " << elapsed / (2 * hz) << " ms\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
