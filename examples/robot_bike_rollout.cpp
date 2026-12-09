#include "examples/models/robot_bike.hpp"
#include "rapide/simulator.hpp"
#include <algorithm>
#include <numbers>
#include <iomanip>
#include <limits>
#include <iostream>
#include <memory>

int main(int argc, char **argv) try {
  using namespace rapide;
  using namespace rapide::examples;
  std::string path;
  bool neutral = false, jump = false, suspension = false;
  double jump_target = .63, jump_torque = 450, jump_time = 1, speed = 2;
  double step_edge = std::numeric_limits<double>::infinity(), step_height = 0;
  double duration = 4;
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
    } else if (arg == "--suspension") {
      suspension = true;
    } else if (arg == "--jump-torque" && i + 1 < argc) {
      jump_torque = std::stod(argv[++i]);
    } else if (arg == "--jump-target" && i + 1 < argc) {
      jump_target = std::stod(argv[++i]);
    } else if (arg == "--jump-time" && i + 1 < argc) {
      jump_time = std::stod(argv[++i]);
    } else if (arg == "--speed" && i + 1 < argc) {
      speed = std::stod(argv[++i]);
    } else if (arg == "--step" && i + 2 < argc) {
      step_edge = std::stod(argv[++i]);
      step_height = std::stod(argv[++i]);
    } else if (arg == "--duration" && i + 1 < argc) {
      duration = std::stod(argv[++i]);
    } else {
      throw std::invalid_argument(
          "Usage: robot_bike_rollout [--neutral | --jump] [--suspension] "
          "[--jump-torque Nm] [--jump-target rad] [--jump-time s] "
          "[--speed m/s] [--step edge_x height] [--duration s] "
          "[--record scene.json] [--dt seconds]");
    }
  }
  if ((neutral && jump) || !std::isfinite(dt) || dt < 1e-5 || dt > .001 ||
      std::abs(.02 / dt - std::round(.02 / dt)) > 1e-8) {
    throw std::invalid_argument("Choose one maneuver and a timestep dividing "
                                "0.02 s between 1e-5 and 0.001 s");
  }
  const int samples = static_cast<int>(std::round(.02 / dt));
  RobotBikeParameters parameters;
  parameters.rear_suspension = suspension;
  parameters.front_suspension = suspension;
  parameters.forward_speed = speed;
  auto bike = build_robot_bike(parameters);
  bike.terrain = {step_edge, step_height};
  if (jump) {
    bike.actuators[3].stiffness = 12000;
    bike.actuators[3].damping = 300;
    bike.actuators[3].torque_limit = jump_torque;
  }
  Simulator sim(bike.model, Backend::Maximal);
  std::unique_ptr<visualization::Recording> recording;
  if (!path.empty()) {
    std::vector<visualization::TireVisual> tires;
    for (auto wheel : {bike.rear, bike.front}) {
      tires.push_back(
          {wheel, bike.tire.radius, bike.tire.rim_radius, bike.tire.width});
    }
    auto visuals = robot_bike_visuals(bike);
    if (std::isfinite(step_edge) && step_height > 0) {
      visuals.push_back({0,
                         {20, 12, step_height},
                         {{step_edge + 10, 0, step_height / 2}},
                         0x5E666E});
    }
    recording = std::make_unique<visualization::Recording>(
        path, bike.model, visuals, 50,
        suspension ? std::vector<LinearSpring>{bike.shock}
                   : std::vector<LinearSpring>{},
        tires);
    recording->frame(0, sim.state());
  }
  std::array<double, 4> applied{};
  // After take-off the torso folds back down over tuck_time, drawing the
  // bike up toward it in the air.
  constexpr double tuck_time = .3;
  double take_off = std::numeric_limits<double>::infinity();
  double touch_down = std::numeric_limits<double>::infinity();
  // After landing on a step, the torso rolls smoothly to the left while a
  // lean-to-steer balance loop steers into the resulting lean: a left turn.
  const bool turn = jump && std::isfinite(step_edge);
  constexpr double turn_delay = .15, turn_ramp = .8, turn_roll = -.45;
  sim.set_force_callback([&](const Model &, const State &state) {
    std::array<double, 3> targets{};
    if (jump) {
      const double tuck =
          std::clamp((sim.time() - take_off) / tuck_time, 0., 1.);
      targets[2] = sim.time() < jump_time ? 0 : jump_target * (1 - tuck);
    } else if (!neutral && sim.time() > .5 && sim.time() < 3.5) {
      const double wave =
          .5 * (1 - std::cos(2 * std::numbers::pi * (sim.time() - .5) / 3));
      targets[2] = bike.actuators[3].upper * wave;
    }
    if (turn && std::isfinite(touch_down)) {
      const double s = std::clamp(
          (sim.time() - touch_down - turn_delay) / turn_ramp, 0., 1.);
      targets[0] = robot_balance_steering(bike, state);
      targets[1] = turn_roll * .5 * (1 - std::cos(std::numbers::pi * s));
    }
    applied = robot_bike_control(bike, state, targets, speed);
    return robot_bike_forces(bike, state, applied);
  });
  std::cout << "time,x,lean,steering,hip_roll,opening,torso_tilt,torso_x_"
               "relative,torso_z_relative,rear_load,front_load,rear_clearance,"
               "front_clearance,com_z,com_vz,opening_rate,opening_torque,"
               "opening_torque_limit,swing_angle,shock_length,rear_x,rear_z,front_x,"
               "front_z,fork_travel,y,heading\n";
  bool airborne = false, landed = false;
  double air_time = 0, max_clearance = 0;
  const auto contact = [&](BodyId wheel) {
    return robot_tire_contact(bike, sim.state().bodies[wheel])
        .compute(sim.state().bodies[wheel]);
  };
  // Wheel bottom above the terrain directly beneath it.
  const auto wheel_clearance = [&](BodyId wheel) {
    const Vec3 c = sim.state().bodies[wheel].pose.position;
    return c.z() - bike.tire.radius - robot_terrain_height(bike, c.x());
  };
  const int steps = static_cast<int>(std::round(duration / .02)) * samples;
  for (int step = 1; step <= steps; ++step) {
    sim.step(dt);
    const double clearance =
        std::min(wheel_clearance(bike.rear), wheel_clearance(bike.front));
    if (clearance > .001) {
      airborne = true;
      take_off = std::min(take_off, sim.time());
      air_time += dt;
      max_clearance = std::max(max_clearance, clearance);
      for (auto wheel : {bike.rear, bike.front}) {
        if (contact(wheel).wrench.force.norm() > 1e-6) {
          throw std::runtime_error("Airborne wheel touches the step edge");
        }
      }
    } else if (airborne && contact(bike.rear).wrench.force.z() > 1 &&
               contact(bike.front).wrench.force.z() > 1) {
      landed = true;
      touch_down = std::min(touch_down, sim.time());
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
        << contact(bike.rear).wrench.force.z() << ','
        << contact(bike.front).wrench.force.z() << ','
        << wheel_clearance(bike.rear) << ',' << wheel_clearance(bike.front);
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
              << ',' << applied[3] << ',' << bike.actuators[3].torque_limit;
    if (suspension) {
      std::cout << ',' << robot_swing_angle(bike, sim.state()) << ','
                << (world_point(bike.model, sim.state(), bike.shock.a,
                                bike.shock.point_a) -
                    world_point(bike.model, sim.state(), bike.shock.b,
                                bike.shock.point_b))
                       .norm();
    } else {
      std::cout << ",0,0";
    }
    for (auto wheel : {bike.rear, bike.front}) {
      std::cout << ',' << sim.state().bodies[wheel].pose.position.x() << ','
                << sim.state().bodies[wheel].pose.position.z();
    }
    std::cout << ','
              << (suspension ? joint_position(bike.model, sim.state(),
                                              bike.fork_slide)
                             : 0.);
    const Vec3 forward = frame.pose.orientation * Vec3::UnitX();
    std::cout << ',' << frame.pose.position.y() << ','
              << std::atan2(forward.y(), forward.x());
    std::cout << '\n';
  }
  if (jump) {
    if (!airborne || !landed) {
      throw std::runtime_error("Jump did not lift both wheels and land");
    }
    if (std::isfinite(step_edge) &&
        (sim.state().bodies[bike.rear].pose.position.x() < step_edge ||
         wheel_clearance(bike.rear) < -.02)) {
      throw std::runtime_error("Bike did not finish on top of the step");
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
