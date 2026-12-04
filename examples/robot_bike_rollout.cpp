#include "examples/models/robot_bike.hpp"
#include "rapide/simulator.hpp"
#include <iomanip>
#include <iostream>
#include <memory>

int main(int argc, char **argv) try {
  using namespace rapide;
  using namespace rapide::examples;
  std::string path;
  bool neutral = false, jump = false;
  constexpr double jump_target = .63;
  double dt = .0005;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--record" && i + 1 < argc) {
      path = argv[++i];
    } else if (arg == "--jump") {
      jump = true;
    } else if (arg == "--dt" && i + 1 < argc) {
      dt = std::stod(argv[++i]);
    } else if (arg == "--neutral") {
      neutral = true;
    } else {
      throw std::invalid_argument(
          "Usage: robot_bike_rollout [--neutral | --jump] [--record "
          "scene.json] [--dt seconds]");
    }
  }
  if ((neutral && jump) || !std::isfinite(dt) || dt < 1e-5 || dt > .001 ||
      std::abs(.02 / dt - std::round(.02 / dt)) > 1e-8) {
    throw std::invalid_argument("Choose one maneuver and a timestep dividing "
                                "0.02 s between 1e-5 and 0.001 s");
  }
  const int samples = static_cast<int>(std::round(.02 / dt));
  auto bike = build_robot_bike();
  if (jump) {
    bike.actuators[3].stiffness = 12000;
    bike.actuators[3].damping = 300;
    bike.actuators[3].torque_limit = 450;
  }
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
  std::array<double, 4> applied{};
  sim.set_force_callback([&](const Model &, const State &state) {
    std::array<double, 3> targets{};
    if (jump) {
      targets[2] = sim.time() < 1 ? 0 : jump_target;
    } else if (!neutral && sim.time() > .5 && sim.time() < 3.5) {
      const double wave =
          .5 * (1 - std::cos(2 * std::numbers::pi * (sim.time() - .5) / 3));
      targets[2] = bike.actuators[3].upper * wave;
    }
    applied = robot_bike_control(bike, state, targets);
    return robot_bike_forces(bike, state, applied);
  });
  std::cout << "time,x,lean,steering,hip_roll,opening,torso_tilt,torso_x_"
               "relative,torso_z_relative,rear_load,front_load,rear_clearance,"
               "front_clearance,com_z,com_vz,opening_rate,opening_torque,"
               "opening_torque_limit\n";
  bool airborne = false, landed = false;
  double air_time = 0, max_clearance = 0;
  for (int step = 1; step <= 200 * samples; ++step) {
    sim.step(dt);
    const double clearance =
        std::min(sim.state().bodies[bike.rear].pose.position.z(),
                 sim.state().bodies[bike.front].pose.position.z()) -
        bike.tire.radius;
    if (clearance > .001) {
      airborne = true;
      air_time += dt;
      max_clearance = std::max(max_clearance, clearance);
      for (auto wheel : {bike.rear, bike.front}) {
        if (bike.tire.compute(sim.state().bodies[wheel]).wrench.force.norm() >
            1e-6) {
          throw std::runtime_error("Airborne wheel still has a ground force");
        }
      }
    } else if (airborne &&
               bike.tire.compute(sim.state().bodies[bike.rear])
                       .wrench.force.z() > 1 &&
               bike.tire.compute(sim.state().bodies[bike.front])
                       .wrench.force.z() > 1) {
      landed = true;
    }
    const auto &frame = sim.state().bodies[bike.frame];
    const double lean = std::asin(
        std::clamp((frame.pose.orientation * Vec3::UnitY()).z(), -1., 1.));
    if (!std::isfinite(lean) || std::abs(lean) > .6) {
      throw std::runtime_error("Bicycle fell: no frame-ground collision or "
                               "balance controller in this demonstration");
    }
    if (step % samples) {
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
        << ','
        << sim.state().bodies[bike.rear].pose.position.z() - bike.tire.radius
        << ','
        << sim.state().bodies[bike.front].pose.position.z() - bike.tire.radius;
    double mass = 0, com_z = 0, com_vz = 0;
    for (std::size_t i = 1; i < bike.model.bodies.size(); ++i) {
      const double m = bike.model.bodies[i].mass;
      mass += m;
      com_z += m * sim.state().bodies[i].pose.position.z();
      com_vz += m * sim.state().bodies[i].velocity.z();
    }
    std::cout << ',' << com_z / mass << ',' << com_vz / mass << ','
              << joint_velocity(bike.model, sim.state(),
                                bike.actuators[3].joint)
              << ',' << applied[3] << ',' << bike.actuators[3].torque_limit
              << '\n';
  }
  if (jump) {
    if (!airborne || !landed) {
      throw std::runtime_error("Jump did not lift both wheels and land");
    }
    std::cerr << "Verified jump: airborne=" << air_time
              << " s, peak simultaneous wheel clearance=" << max_clearance
              << " m; landed on both wheels.\n";
  }
  if (recording) {
    recording->finish();
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
