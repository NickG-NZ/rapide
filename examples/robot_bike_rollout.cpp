#include "examples/models/robot_bike.hpp"
#include "rapide/simulator.hpp"
#include <iomanip>
#include <iostream>
#include <memory>

int main(int argc, char **argv) try {
  using namespace rapide;
  using namespace rapide::examples;
  std::string path;
  bool neutral = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--record" && i + 1 < argc) {
      path = argv[++i];
    } else if (arg == "--neutral") {
      neutral = true;
    } else {
      throw std::invalid_argument(
          "Usage: robot_bike_rollout [--neutral] [--record scene.json]");
    }
  }
  const auto bike = build_robot_bike();
  Simulator sim(bike.model, Backend::Maximal);
  std::unique_ptr<visualization::Recording> recording;
  if (!path.empty()) {
    std::vector<visualization::TireVisual> tires;
    for (auto wheel : {bike.rear, bike.front}) {
      tires.push_back(
          {wheel, bike.tire.radius, bike.tire.rim_radius, bike.tire.width});
    }
    recording = std::make_unique<visualization::Recording>(
        path, bike.model, robot_bike_visuals(bike), 50,
        std::vector<LinearSpring>{}, tires);
    recording->frame(0, sim.state());
  }
  sim.set_force_callback([&](const Model &, const State &state) {
    std::array<double, 3> targets{};
    if (!neutral && sim.time() > .5 && sim.time() < 3.5) {
      const double wave =
          .5 * (1 - std::cos(2 * std::numbers::pi * (sim.time() - .5) / 3));
      targets[2] = bike.actuators[3].upper * wave;
    }
    return robot_bike_forces(bike, state,
                             robot_bike_control(bike, state, targets));
  });
  std::cout << "time,x,lean,steering,hip_roll,opening,torso_tilt,torso_x_"
               "relative,torso_z_relative,rear_load,front_load\n";
  for (int step = 1; step <= 8000; ++step) {
    sim.step(.0005);
    const auto &frame = sim.state().bodies[bike.frame];
    const double lean = std::asin(
        std::clamp((frame.pose.orientation * Vec3::UnitY()).z(), -1., 1.));
    if (!std::isfinite(lean) || std::abs(lean) > .6) {
      throw std::runtime_error("Bicycle fell: no frame-ground collision or "
                               "balance controller in this demonstration");
    }
    if (step % 40) {
      continue;
    }
    if (recording) {
      recording->frame(sim.time(), sim.state());
    }
    const Vec3 torso =
        frame.pose.orientation.conjugate() *
        (world_point(bike.model, sim.state(), bike.upper, bike.upper_tip) -
         world_point(bike.model, sim.state(), bike.frame, bike.mount));
    std::cout << std::setprecision(10) << sim.time() << ','
              << frame.pose.position.x() << ',' << lean;
    for (int i : {0, 2, 3}) {
      std::cout << ','
                << joint_position(bike.model, sim.state(),
                                  bike.actuators[i].joint);
    }
    const Vec3 torso_axis = frame.pose.orientation.conjugate() *
                            sim.state().bodies[bike.upper].pose.orientation *
                            Vec3::UnitX();
    std::cout << ',' << std::atan2(torso_axis.z(), torso_axis.x());
    std::cout
        << ',' << torso.x() << ',' << torso.z() << ','
        << bike.tire.compute(sim.state().bodies[bike.rear]).wrench.force.z()
        << ','
        << bike.tire.compute(sim.state().bodies[bike.front]).wrench.force.z()
        << '\n';
  }
  if (recording) {
    recording->finish();
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
