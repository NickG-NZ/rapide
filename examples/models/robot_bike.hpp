#pragma once
#include "rapide/contact/compliant_tire.hpp"
#include "rapide/visualization/recording.hpp"
#include <array>
#include <numbers>

namespace rapide::examples {

struct RobotBikeParameters {
  double wheel_radius = .254, wheelbase = 1.05;
  double lower_length = .4, coupler_length = .12;
  double follower_mass = 1.5;
  double frame_mass = 12, fork_mass = 2, wheel_mass = 1.5;
  double carrier_mass = 1, lower_mass = 3, upper_mass = 2, torso_mass = 45;
  double forward_speed = 2;
};

struct RobotActuator {
  JointId joint;
  double lower, upper, torque_limit, stiffness, damping;
};

struct RobotBike {
  Model model;
  BodyId frame, fork, rear, front, carrier, lower, upper, follower;
  JointId front_spin;
  // Steering, rear drive, lateral roll, four-bar opening. Positions are
  // deviations from the folded pose. Only the input link is driven in plane.
  std::array<RobotActuator, 4> actuators;
  Tire tire;
  Vec3 mount, lower_tip, upper_tip, head, rear_axle, front_axle;
  Vec3 follower_base, follower_tip;
  double follower_length;
  Vec3 torso_size{.44, .34, .24};
  RobotBikeParameters parameters;
};

inline Mat3 robot_box_inertia(double mass, const Vec3 &size) {
  return (mass / 12 *
          Vec3{size.y() * size.y() + size.z() * size.z(),
               size.x() * size.x() + size.z() * size.z(),
               size.x() * size.x() + size.y() * size.y()})
      .asDiagonal();
}

inline Mat3 robot_parallel_axis(double mass, const Vec3 &r) {
  return mass * (r.squaredNorm() * Mat3::Identity() - r * r.transpose());
}

inline Mat3 robot_link_inertia(double mass, const Vec3 &tip) {
  const auto q = Eigen::Quaterniond::FromTwoVectors(Vec3::UnitZ(), tip);
  return q.toRotationMatrix() *
         robot_box_inertia(mass, {.06, .06, tip.norm()}) *
         q.toRotationMatrix().transpose();
}

struct TorsoLinkagePose {
  Vec3 input_tip, follower_tip;
  Eigen::Quaterniond torso_orientation;
};

// Circle intersection on the authored rearward assembly branch. The coupler
// points from the follower tip toward the input tip, along the torso's long X
// axis.
inline TorsoLinkagePose robot_linkage_pose(const RobotBike &b, double opening) {
  const Vec3 c = rotation_increment(Vec3{0, opening, 0}) * b.lower_tip;
  const Vec3 delta = b.follower_base - c;
  const double distance = delta.norm(), length = b.parameters.coupler_length;
  const double along =
      (length * length - b.follower_length * b.follower_length +
       distance * distance) /
      (2 * distance);
  const double height2 = length * length - along * along;
  if (!std::isfinite(opening) || distance < 1e-10 || height2 <= 1e-12) {
    throw std::invalid_argument(
        "Four-bar configuration reaches a toggle or cannot close");
  }
  const Vec3 e = delta / distance;
  const Vec3 d = c + along * e + std::sqrt(height2) * Vec3{e.z(), 0, -e.x()};
  const double tilt = std::atan2((c - d).z(), (c - d).x());
  return {c, d, rotation_increment(Vec3{0, -tilt, 0})};
}

inline RobotBike build_robot_bike(RobotBikeParameters p = {}) {
  for (double value :
       {p.wheel_radius, p.wheelbase, p.lower_length, p.coupler_length,
        p.follower_mass, p.frame_mass, p.fork_mass, p.wheel_mass,
        p.carrier_mass, p.lower_mass, p.upper_mass, p.torso_mass}) {
    if (!std::isfinite(value) || value <= 0) {
      throw std::invalid_argument(
          "Robot bicycle dimensions and masses must be positive");
    }
  }
  if (!std::isfinite(p.forward_speed)) {
    throw std::invalid_argument("Invalid robot bicycle speed");
  }
  RobotBike bike{};
  bike.parameters = p;
  bike.tire.radius = p.wheel_radius;
  bike.tire.rim_radius = .8 * p.wheel_radius;
  bike.tire.width = .05;
  bike.tire.stiffness = 60000;
  bike.tire.damping = 400;
  bike.tire.longitudinal_slip_stiffness = 800;
  bike.tire.lateral_slip_stiffness = 1200;
  const double mass = p.frame_mass + p.fork_mass + 2 * p.wheel_mass +
                      p.carrier_mass + p.lower_mass + p.upper_mass +
                      p.follower_mass + p.torso_mass;
  const double height =
      p.wheel_radius - mass * 9.81 / (2 * bike.tire.stiffness);
  if (height <= bike.tire.rim_radius) {
    throw std::invalid_argument(
        "Robot bicycle tire preload exceeds tire depth");
  }
  const Vec3 origin{0, 0, height + .24};
  bike.mount = {.22, 0, .24};
  bike.head = {p.wheelbase / 2 - .175, 0, .06};
  bike.rear_axle = {-p.wheelbase / 2, 0, -.24};
  bike.front_axle = {p.wheelbase / 2, 0, -.24};
  const auto direction = [](double degrees) {
    const double a = degrees * std::numbers::pi / 180;
    return Vec3{std::cos(a), 0, std::sin(a)};
  };
  bike.lower_tip = p.lower_length * direction(160);
  bike.upper_tip = {.18, 0, 0}; // Torso center in coupler coordinates.
  const Vec3 d0 = bike.lower_tip - p.coupler_length * direction(20);
  const Vec3 d1 =
      p.lower_length * direction(120) - p.coupler_length * direction(75);
  // Synthesize the fixed follower pivot to close at both desired torso poses.
  const double bz = -.15;
  const double bx =
      (d1.squaredNorm() - d0.squaredNorm() - 2 * bz * (d1.z() - d0.z())) /
      (2 * (d1.x() - d0.x()));
  bike.follower_base = {bx, 0, bz};
  bike.follower_tip = d0 - bike.follower_base;
  bike.follower_length = bike.follower_tip.norm();
  const auto folded = robot_linkage_pose(bike, 0);
  for (int i = 0; i <= 100; ++i) {
    const auto pose =
        robot_linkage_pose(bike, (40 * std::numbers::pi / 180) * i / 100);
    if (i == 100 &&
        (pose.torso_orientation * Vec3::UnitX() - direction(75)).norm() >
            1e-6) {
      throw std::invalid_argument(
          "Four-bar parameters select the wrong assembly branch");
    }
  }
  ModelBuilder b;
  bike.frame =
      b.add_body("rigid_frame", p.frame_mass,
                 robot_box_inertia(p.frame_mass, {.75, .12, .40}), {origin});
  const Vec3 fork_tip = bike.front_axle - bike.head;
  bike.fork = b.add_body("rigid_fork", p.fork_mass,
                         robot_link_inertia(p.fork_mass, fork_tip),
                         {origin + bike.head}, fork_tip / 2);
  const double wheel_i = p.wheel_mass * p.wheel_radius * p.wheel_radius;
  const Mat3 wheel_inertia =
      Vec3{wheel_i / 2, wheel_i, wheel_i / 2}.asDiagonal();
  bike.rear = b.add_body("rear_wheel", p.wheel_mass, wheel_inertia,
                         {origin + bike.rear_axle});
  bike.front = b.add_body("front_wheel", p.wheel_mass, wheel_inertia,
                          {origin + bike.front_axle});
  bike.carrier =
      b.add_body("hip_roll_carrier", p.carrier_mass,
                 robot_link_inertia(p.carrier_mass, bike.follower_base),
                 {origin + bike.mount}, bike.follower_base / 2);
  bike.lower = b.add_body("four_bar_input", p.lower_mass,
                          robot_link_inertia(p.lower_mass, bike.lower_tip),
                          {origin + bike.mount}, bike.lower_tip / 2);
  bike.follower = b.add_body(
      "four_bar_follower", p.follower_mass,
      robot_link_inertia(p.follower_mass, bike.follower_tip),
      {origin + bike.mount + bike.follower_base}, bike.follower_tip / 2);
  // Rigid torso and coupler, combined with full parallel-axis inertia.
  const Vec3 coupler_tip{-p.coupler_length, 0, 0};
  const double upper_mass = p.upper_mass + p.torso_mass;
  const Vec3 com =
      (p.upper_mass * coupler_tip / 2 + p.torso_mass * bike.upper_tip) /
      upper_mass;
  const Mat3 inertia =
      robot_link_inertia(p.upper_mass, coupler_tip) +
      robot_parallel_axis(p.upper_mass, coupler_tip / 2 - com) +
      robot_box_inertia(p.torso_mass, bike.torso_size) +
      robot_parallel_axis(p.torso_mass, bike.upper_tip - com);
  bike.upper = b.add_body(
      "four_bar_coupler_and_torso", upper_mass, inertia,
      {origin + bike.mount + bike.lower_tip, folded.torso_orientation}, com);
  const auto axis = [](const Vec3 &v) {
    return Eigen::Quaterniond::FromTwoVectors(Vec3::UnitZ(), v);
  };
  const auto axle = axis(Vec3::UnitY());
  const double rake = 20 * std::numbers::pi / 180;
  const auto steer = axis({-std::sin(rake), 0, std::cos(rake)});
  const auto steering = b.add_joint(JointType::Revolute, bike.frame, bike.fork,
                                    {bike.head, steer}, {{0, 0, 0}, steer});
  const auto drive = b.add_joint(JointType::Revolute, bike.frame, bike.rear,
                                 {bike.rear_axle, axle}, {{0, 0, 0}, axle});
  bike.front_spin = b.add_joint(JointType::Revolute, bike.fork, bike.front,
                                {fork_tip, axle}, {{0, 0, 0}, axle});
  const auto roll = b.add_joint(JointType::Revolute, bike.frame, bike.carrier,
                                {bike.mount, axis(Vec3::UnitX())},
                                {{0, 0, 0}, axis(Vec3::UnitX())});
  const auto pitch = b.add_joint(JointType::Revolute, bike.carrier, bike.lower,
                                 {{0, 0, 0}, axle}, {{0, 0, 0}, axle});
  const auto upper_axis = folded.torso_orientation.conjugate() * axle;
  b.add_joint(JointType::Revolute, bike.lower, bike.upper,
              {bike.lower_tip, axle}, {{0, 0, 0}, upper_axis});
  b.add_joint(JointType::Revolute, bike.carrier, bike.follower,
              {bike.follower_base, axle}, {{0, 0, 0}, axle});
  b.add_joint(JointType::Revolute, bike.follower, bike.upper,
              {bike.follower_tip, axle},
              {{-p.coupler_length, 0, 0}, upper_axis});
  bike.actuators = {{{steering, -.65, .65, 35, 120, 20},
                     {drive, 0, 0, 25, 0, 0},
                     {roll, -.55, .55, 180, 600, 100},
                     {pitch, 0, 40 * std::numbers::pi / 180, 400, 1200, 180}}};
  bike.model = b.build();
  for (auto &body : bike.model.initial_state.bodies) {
    body.velocity.x() = p.forward_speed;
  }
  bike.model.initial_state.bodies[0].velocity.setZero();
  for (auto wheel : {bike.rear, bike.front}) {
    bike.model.initial_state.bodies[wheel].omega.y() = p.forward_speed / height;
  }
  bike.model.validate();
  return bike;
}

// Torque interface: four actuator efforts, in N m. Passive compliant end stops
// act independently of motor saturation; the rear wheel has unrestricted
// travel.
inline Forces robot_bike_forces(const RobotBike &bike, const State &state,
                                const std::array<double, 4> &efforts) {
  auto forces = zero_forces(bike.model);
  for (auto wheel : {bike.rear, bike.front}) {
    forces[wheel] = bike.tire.compute(state.bodies[wheel]).wrench;
  }
  for (std::size_t i = 0; i < efforts.size(); ++i) {
    const auto &a = bike.actuators[i];
    if (!std::isfinite(efforts[i])) {
      throw std::invalid_argument("Nonfinite robot actuator effort");
    }
    double torque = std::clamp(efforts[i], -a.torque_limit, a.torque_limit);
    if (i != 1) {
      const double q = joint_position(bike.model, state, a.joint);
      const double v = joint_velocity(bike.model, state, a.joint);
      if (q < a.lower) {
        torque += 3000 * (a.lower - q) - 80 * std::min(v, 0.);
      }
      if (q > a.upper) {
        torque += 3000 * (a.upper - q) - 80 * std::max(v, 0.);
      }
    }
    add_joint_effort(bike.model, state, forces, a.joint, torque);
  }
  return forces;
}

// Position servos for steering/arm, speed servo for drive. No balance forces or
// prescribed poses: all reactions enter through equal-and-opposite joint
// torques.
inline std::array<double, 4>
robot_bike_control(const RobotBike &bike, const State &state,
                   const std::array<double, 3> &targets = {},
                   double speed = 2) {
  std::array<double, 4> efforts{};
  if (!std::isfinite(speed)) {
    throw std::invalid_argument("Invalid speed target");
  }
  for (int i : {0, 2, 3}) {
    const auto &a = bike.actuators[i];
    const double target = targets[i == 0 ? 0 : i - 1];
    if (!std::isfinite(target)) {
      throw std::invalid_argument("Invalid joint target");
    }
    efforts[i] = a.stiffness * (std::clamp(target, a.lower, a.upper) -
                                joint_position(bike.model, state, a.joint)) -
                 a.damping * joint_velocity(bike.model, state, a.joint);
    if (i == 2) {
      const auto &j = bike.model.joints[a.joint];
      const Vec3 pivot =
          world_point(bike.model, state, j.a, j.frame_a.position);
      const Vec3 axis = state.bodies[j.a].pose.orientation *
                        j.frame_a.orientation * Vec3::UnitZ();
      for (auto body : {bike.carrier, bike.lower, bike.follower, bike.upper}) {
        efforts[i] -= axis.dot(
            (state.bodies[body].pose.position - pivot)
                .cross(Vec3{0, 0, -9.81 * bike.model.bodies[body].mass}));
      }
    } else if (i == 3) {
      // Differentiate gravitational potential along the CLOSED mechanism,
      // not an open-chain subtree: passive follower/coupler torques are zero.
      const double q = joint_position(bike.model, state, a.joint), eps = 1e-5;
      const auto weighted_com = [&](double angle) -> Vec3 {
        const auto k = robot_linkage_pose(bike, angle);
        return bike.parameters.lower_mass * k.input_tip / 2 +
               bike.parameters.follower_mass *
                   (bike.follower_base + k.follower_tip) / 2 +
               bike.model.bodies[bike.upper].mass *
                   (k.input_tip +
                    k.torso_orientation * bike.model.bodies[bike.upper].com);
      };
      const Vec3 derivative =
          (weighted_com(q + eps) - weighted_com(q - eps)) / (2 * eps);
      efforts[i] +=
          9.81 * (state.bodies[bike.carrier].pose.orientation * derivative).z();
    }
  }
  const Vec3 forward =
      state.bodies[bike.frame].pose.orientation * Vec3::UnitX();
  efforts[1] = 12 * (speed - state.bodies[bike.frame].velocity.dot(forward));
  for (std::size_t i = 0; i < efforts.size(); ++i) {
    efforts[i] = std::clamp(efforts[i], -bike.actuators[i].torque_limit,
                            bike.actuators[i].torque_limit);
  }
  return efforts;
}

inline std::vector<visualization::BoxVisual>
robot_bike_visuals(const RobotBike &b) {
  using visualization::BoxVisual;
  std::vector<BoxVisual> out{{0, {18, 5, .04}, {{6, 0, -.02}}, 0x718096}};
  const auto bar = [&](BodyId body, const Vec3 &a, const Vec3 &c,
                       unsigned color, double width = .035) {
    out.push_back({body,
                   {(c - a).norm(), width, width},
                   {(a + c) / 2,
                    Eigen::Quaterniond::FromTwoVectors(Vec3::UnitX(), c - a)},
                   color});
  };
  const Vec3 bottom{-.12, 0, -.18}, seat{-.12, 0, .02};
  for (const auto &edge :
       std::vector<std::pair<Vec3, Vec3>>{{b.rear_axle, seat},
                                          {b.rear_axle, bottom},
                                          {seat, bottom},
                                          {seat, b.head},
                                          {bottom, b.head},
                                          {bottom, b.mount},
                                          {b.head, b.mount}}) {
    bar(b.frame, edge.first, edge.second, 0xE68A32);
  }
  for (double y : {-.06, .06}) {
    bar(b.fork, {0, y, 0}, b.front_axle - b.head + Vec3{0, y, 0}, 0x23364A);
  }
  bar(b.fork, {0, 0, 0}, {-.04, 0, .16}, 0x23364A);
  bar(b.fork, {-.04, -.28, .16}, {-.04, .28, .16}, 0x23364A);
  bar(b.carrier, Vec3::Zero(), b.follower_base, 0x335577, .055);
  out.push_back({b.carrier, {.12, .16, .10}, {}, 0x335577});
  bar(b.lower, Vec3::Zero(), b.lower_tip, 0x38B5C8, .06);
  bar(b.follower, Vec3::Zero(), b.follower_tip, 0x7C91CE, .035);
  bar(b.upper, {-b.parameters.coupler_length, 0, 0}, b.upper_tip, 0x38B5C8,
      .05);
  out.push_back({b.upper, b.torso_size, {b.upper_tip}, 0xDA5467});
  out.push_back({b.lower, {.10, .14, .10}, {b.lower_tip}, 0x335577});
  return out;
}

} // namespace rapide::examples
