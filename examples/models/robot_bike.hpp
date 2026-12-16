#pragma once
#include "rapide/contact/compliant_tire.hpp"
#include "rapide/visualization/recording.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <numbers>
#include <utility>

namespace rapide::examples {

struct RobotBikeParameters {
  double wheel_radius = .254, wheelbase = 1.05;
  double lower_length = .4, coupler_length = .12;
  double follower_mass = 1.5;
  double frame_mass = 3, fork_mass = 2, wheel_mass = 1.5;
  double carrier_mass = 1, lower_mass = 3, upper_mass = 2, torso_mass = 25;
  double forward_speed = 2;
  // Optional linkage-driven rear suspension: the rear triangle becomes a
  // swingarm pivoting near the bottom bracket; a link drives a rocker that
  // compresses a coil-over shock anchored on the down tube. The suspension
  // parts take their mass from frame_mass, so the total mass is unchanged.
  bool rear_suspension = false;
  double swingarm_mass = .9, rocker_mass = .2, link_mass = .1;
  double shock_stiffness = 60000, shock_damping = 1500;
  double rear_sag = .02; // Static wheel compression set by the shock preload.
  // Optional telescopic front fork: the lower legs slide on a prismatic joint
  // along the steering axis against a preloaded spring-damper. The lowers take
  // their mass from fork_mass.
  bool front_suspension = false;
  double fork_lower_mass = .8;
  double fork_stiffness = 6000, fork_damping = 500; // N/m, N s/m.
  double front_sag = .025;  // Static travel from full extension, m.
  double fork_travel = .1;  // Full extension to bottom-out, m.
};

// Ground with an optional step: flat at z=0 for x < edge, raised to `height`
// for x >= edge. Infinite edge means flat ground.
struct RobotTerrain {
  double edge = std::numeric_limits<double>::infinity(), height = 0;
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
  RobotTerrain terrain;
  // Rear suspension (rear_suspension only; bodies are -1 otherwise). Points
  // are in frame coordinates at assembly.
  BodyId swingarm = -1, rocker = -1, link = -1;
  Vec3 swing_pivot{-.10, 0, -.14}, swing_link{-.24, 0, -.17};
  Vec3 rocker_pivot{-.13, 0, -.02}, rocker_link{-.23, 0, .01};
  Vec3 rocker_shock{-.03, 0, .045}, shock_mount{0, 0, -.165};
  LinearSpring shock{};
  double swing_droop = -.06, swing_bump = .2; // Swingarm travel, radians.
  // Front suspension (front_suspension only; -1 otherwise). The fork joint
  // coordinate is compression along the steering axis, zero at static sag.
  BodyId fork_lower = -1;
  JointId fork_slide = -1;
  double fork_preload = 0; // Spring force at zero fork travel, N.
};

/** Tire with its contact plane set to the terrain feature nearest the wheel:
 *  the ground, the step top, the step face or the plane tangent to the step's
 *  corner. The compliant tire then responds to that one feature. */
inline Tire robot_tire_contact(const RobotBike &bike, const BodyState &wheel) {
  Tire tire = bike.tire;
  const auto &t = bike.terrain;
  const Vec3 c = wheel.pose.position;
  if (!std::isfinite(t.edge) || t.height <= 0) {
    return tire;
  }
  if (c.x() >= t.edge) {
    tire.ground_height = t.height;
    return tire;
  }
  // Candidates: ground (distance c.z), face (edge - x) or corner.
  double best = c.z();
  if (c.z() <= t.height) {
    if (t.edge - c.x() < best) {
      tire.ground_normal = -Vec3::UnitX();
      tire.ground_height = -t.edge;
      return tire;
    }
    return tire;
  }
  const Vec3 corner{t.edge, c.y(), t.height};
  const Vec3 offset = c - corner;
  if (offset.norm() < best) {
    tire.ground_normal = offset.normalized();
    tire.ground_height = tire.ground_normal.dot(corner);
  }
  return tire;
}

/** Height of the terrain directly below a point. */
inline double robot_terrain_height(const RobotBike &bike, double x) {
  return x >= bike.terrain.edge ? bike.terrain.height : 0;
}

/** Swingarm angle relative to the frame (radians, positive lifts the axle). */
inline double robot_swing_angle(const RobotBike &bike, const State &state) {
  const Eigen::Quaterniond relative =
      state.bodies[bike.frame].pose.orientation.conjugate() *
      state.bodies[bike.swingarm].pose.orientation;
  return 2 * std::atan2(relative.y(), relative.w());
}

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
  const double suspension_mass =
      p.rear_suspension ? p.swingarm_mass + p.rocker_mass + p.link_mass : 0;
  const double frame_mass = p.frame_mass - suspension_mass;
  if (p.rear_suspension &&
      (frame_mass <= 0 || p.swingarm_mass <= 0 || p.rocker_mass <= 0 ||
       p.link_mass <= 0 || !(p.shock_stiffness > 0) ||
       !(p.shock_damping >= 0) || !(p.rear_sag >= 0))) {
    throw std::invalid_argument("Invalid robot bicycle suspension parameters");
  }
  ModelBuilder b;
  bike.frame =
      b.add_body("rigid_frame", frame_mass,
                 robot_box_inertia(frame_mass, {.75, .12, .40}), {origin});
  const Vec3 fork_tip = bike.front_axle - bike.head;
  if (p.front_suspension &&
      (!(p.fork_lower_mass > 0) || !(p.fork_lower_mass < p.fork_mass) ||
       !(p.fork_stiffness > 0) || !(p.fork_damping >= 0) ||
       !(p.front_sag >= 0) || !(p.fork_travel > p.front_sag))) {
    throw std::invalid_argument("Invalid robot bicycle fork parameters");
  }
  const double fork_upper_mass =
      p.front_suspension ? p.fork_mass - p.fork_lower_mass : p.fork_mass;
  bike.fork = b.add_body(
      p.front_suspension ? "fork_upper" : "rigid_fork", fork_upper_mass,
      robot_link_inertia(fork_upper_mass, fork_tip), {origin + bike.head},
      fork_tip * (p.front_suspension ? .3 : .5));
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
  JointId drive;
  if (p.rear_suspension) {
    // Closed loop frame-swingarm-link-rocker, plus the rear wheel.
    const Vec3 arm = bike.rear_axle - bike.swing_pivot;
    bike.swingarm = b.add_body("swingarm", p.swingarm_mass,
                               robot_link_inertia(p.swingarm_mass, arm),
                               {origin + bike.swing_pivot}, arm / 2);
    // Triangle centroid, relative to the rocker pivot.
    const Vec3 rocker_com = (bike.rocker_link + bike.rocker_shock -
                             2 * bike.rocker_pivot) /
                            3;
    bike.rocker = b.add_body(
        "rocker", p.rocker_mass,
        robot_box_inertia(p.rocker_mass, {.16, .03, .08}),
        {origin + bike.rocker_pivot}, rocker_com);
    const Vec3 rod = bike.rocker_link - bike.swing_link;
    bike.link = b.add_body("shock_link", p.link_mass,
                           robot_link_inertia(p.link_mass, rod),
                           {origin + bike.swing_link}, rod / 2);
    b.add_joint(JointType::Revolute, bike.frame, bike.swingarm,
                {bike.swing_pivot, axle}, {{0, 0, 0}, axle});
    b.add_joint(JointType::Revolute, bike.swingarm, bike.link,
                {bike.swing_link - bike.swing_pivot, axle}, {{0, 0, 0}, axle});
    b.add_joint(JointType::Revolute, bike.link, bike.rocker,
                {rod, axle}, {bike.rocker_link - bike.rocker_pivot, axle});
    b.add_joint(JointType::Revolute, bike.frame, bike.rocker,
                {bike.rocker_pivot, axle}, {{0, 0, 0}, axle});
    drive = b.add_joint(JointType::Revolute, bike.swingarm, bike.rear,
                        {arm, axle}, {{0, 0, 0}, axle});
  } else {
    drive = b.add_joint(JointType::Revolute, bike.frame, bike.rear,
                        {bike.rear_axle, axle}, {{0, 0, 0}, axle});
  }
  BodyId wheel_carrier = bike.fork;
  if (p.front_suspension) {
    // Lower legs share the upper fork's origin at the head; they slide along
    // the steering axis (+ compresses).
    bike.fork_lower = b.add_body(
        "fork_lower", p.fork_lower_mass,
        robot_link_inertia(p.fork_lower_mass, fork_tip / 2),
        {origin + bike.head}, fork_tip * .75);
    bike.fork_slide =
        b.add_joint(JointType::Prismatic, bike.fork, bike.fork_lower,
                    {{0, 0, 0}, steer}, {{0, 0, 0}, steer});
    wheel_carrier = bike.fork_lower;
  }
  bike.front_spin = b.add_joint(JointType::Revolute, wheel_carrier, bike.front,
                                {fork_tip, axle}, {{0, 0, 0}, axle});
  // The suspension variant rolls the carrier about its own line, so the
  // hip-roll motor's shaft is the carrier; the original rolls about X.
  const auto roll_axis =
      axis(p.rear_suspension ? Vec3(-bike.follower_base.normalized())
                             : Vec3::UnitX());
  const auto roll = b.add_joint(JointType::Revolute, bike.frame, bike.carrier,
                                {bike.mount, roll_axis}, {{0, 0, 0}, roll_axis});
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
  if (p.rear_suspension) {
    // Shock preload: support the static rear load at the authored geometry
    // compressed by rear_sag, so the bike starts near equilibrium.
    const auto &bodies = bike.model.bodies;
    const auto &init = bike.model.initial_state.bodies;
    double mass_total = 0, moment = 0;
    for (std::size_t i = 1; i < bodies.size(); ++i) {
      mass_total += bodies[i].mass;
      moment += bodies[i].mass * init[i].pose.position.x();
    }
    const double x_com = moment / mass_total;
    const double x_rear = init[bike.rear].pose.position.x();
    const double x_front = init[bike.front].pose.position.x();
    const double rear_load =
        mass_total * 9.81 * (x_front - x_com) / (x_front - x_rear) -
        p.wheel_mass * 9.81 - .5 * p.swingarm_mass * 9.81;
    // Leverage dl/dz by virtual work over a small swingarm rotation.
    const auto shock_length = [&](double angle) {
      // Positive rotation about +Y lifts the rearward-pointing swingarm.
      const Vec3 link_point =
          bike.swing_pivot + rotation_increment(Vec3{0, angle, 0}) *
                                 (bike.swing_link - bike.swing_pivot);
      const double rl = (bike.rocker_link - bike.rocker_pivot).norm();
      const double ll = (bike.rocker_link - bike.swing_link).norm();
      const Vec3 delta = link_point - bike.rocker_pivot;
      const double distance = delta.norm();
      const double along = (rl * rl - ll * ll + distance * distance) /
                           (2 * distance);
      const Vec3 e = delta / distance;
      const Vec3 n{-e.z(), 0, e.x()};
      const Vec3 base_dir = bike.rocker_link - bike.rocker_pivot;
      const double sign = n.dot(base_dir - along * e) >= 0 ? 1 : -1;
      const Vec3 r = along * e + sign * std::sqrt(rl * rl - along * along) * n;
      const double turn = std::atan2(r.z(), r.x()) -
                          std::atan2(base_dir.z(), base_dir.x());
      const Vec3 shock_point =
          bike.rocker_pivot + rotation_increment(Vec3{0, -turn, 0}) *
                                  (bike.rocker_shock - bike.rocker_pivot);
      return (shock_point - bike.shock_mount).norm();
    };
    const auto axle_height = [&](double angle) {
      return (rotation_increment(Vec3{0, angle, 0}) *
              (bike.rear_axle - bike.swing_pivot))
          .z();
    };
    const double h = 1e-5;
    const double leverage = (shock_length(h) - shock_length(-h)) /
                            (axle_height(h) - axle_height(-h));
    if (!(leverage < 0)) {
      throw std::logic_error("Rear shock must compress as the wheel rises");
    }
    const double length = shock_length(0);
    const double force = rear_load / -leverage;
    // At the sagged position the shock is shorter by |leverage| * sag and
    // must carry `force`.
    const double rest = length + p.rear_sag * leverage +
                        force / p.shock_stiffness;
    bike.shock.a = bike.rocker;
    bike.shock.point_a = bike.rocker_shock - bike.rocker_pivot;
    bike.shock.b = bike.frame;
    bike.shock.point_b = bike.shock_mount;
    bike.shock.stiffness = p.shock_stiffness;
    bike.shock.damping = p.shock_damping;
    bike.shock.rest_length = rest;
  }
  if (p.front_suspension) {
    // Fork preload: the sprung front load along the steering axis, so the
    // bike starts at its static sag.
    const auto &bodies = bike.model.bodies;
    const auto &init = bike.model.initial_state.bodies;
    double mass_total = 0, moment = 0;
    for (std::size_t i = 1; i < bodies.size(); ++i) {
      mass_total += bodies[i].mass;
      moment += bodies[i].mass * init[i].pose.position.x();
    }
    const double x_rear = init[bike.rear].pose.position.x();
    const double x_front = init[bike.front].pose.position.x();
    const double front_load =
        mass_total * 9.81 * (moment / mass_total - x_rear) /
            (x_front - x_rear) -
        (p.wheel_mass + p.fork_lower_mass) * 9.81;
    bike.fork_preload = front_load / std::cos(rake);
  }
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
    forces[wheel] =
        robot_tire_contact(bike, state.bodies[wheel]).compute(state.bodies[wheel])
            .wrench;
  }
  if (bike.parameters.front_suspension) {
    // Preloaded spring-damper with compliant top-out and bottom-out stops.
    const auto &p = bike.parameters;
    const double travel = joint_position(bike.model, state, bike.fork_slide);
    double effort =
        -bike.fork_preload - p.fork_stiffness * travel -
        p.fork_damping * joint_velocity(bike.model, state, bike.fork_slide);
    if (travel < -p.front_sag) {
      effort += 100000 * (-p.front_sag - travel);
    } else if (travel > p.fork_travel - p.front_sag) {
      effort -= 100000 * (travel - (p.fork_travel - p.front_sag));
    }
    add_joint_effort(bike.model, state, forces, bike.fork_slide, effort);
  }
  if (bike.parameters.rear_suspension) {
    add_spring(bike.model, state, forces, bike.shock);
    // Compliant bump and droop stops on the swingarm.
    const double angle = robot_swing_angle(bike, state);
    double stop = 0;
    if (angle > bike.swing_bump) {
      stop = -20000 * (angle - bike.swing_bump);
    } else if (angle < bike.swing_droop) {
      stop = 20000 * (bike.swing_droop - angle);
    }
    if (stop != 0) {
      // Positive stop torque lifts the axle (rotation about +Y).
      const Vec3 axis = state.bodies[bike.frame].pose.orientation *
                        Vec3::UnitY();
      forces[bike.swingarm].torque += stop * axis;
      forces[bike.frame].torque -= stop * axis;
    }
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
// Frame lean, positive to the right, and its rate.
inline std::pair<double, double> robot_lean(const RobotBike &bike,
                                            const State &state) {
  const auto &frame = state.bodies[bike.frame];
  const Vec3 forward = frame.pose.orientation * Vec3::UnitX();
  const double lean = std::asin(
      std::clamp((frame.pose.orientation * Vec3::UnitY()).z(), -1., 1.));
  return {lean, forward.dot(frame.pose.orientation * frame.omega)};
}

// Steering target that steers into the lean, as a rider balances: a lean to
// the left steers left, bringing the wheels back under the bike. With a
// target lean it first steers away from that side, as a rider countersteers,
// so the bike falls into the lean, then steers into it to hold the turn.
inline double robot_balance_steering(const RobotBike &bike, const State &state,
                                     double lean_gain = 3,
                                     double rate_gain = .6,
                                     double target_lean = 0) {
  const auto [lean, rate] = robot_lean(bike, state);
  return -(lean_gain * (lean - target_lean) + rate_gain * rate);
}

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
  // tools/viewer/render_bike_hop.py draws bars (square sections) as
  // cylinders; other boxes stay boxes.
  const auto bar = [&](BodyId body, const Vec3 &a, const Vec3 &c,
                       unsigned color, double width = .035) {
    out.push_back({body,
                   {(c - a).norm(), width, width},
                   {(a + c) / 2,
                    Eigen::Quaterniond::FromTwoVectors(Vec3::UnitX(), c - a)},
                   color});
  };
  const Vec3 bottom{-.12, 0, -.18}, seat{-.12, 0, .02};
  if (b.parameters.rear_suspension) {
    // Palette and parts of the reference design: charcoal frame, silver
    // swingarm, orange rocker, telescopic fork and a trimmed payload box.
    constexpr unsigned charcoal = 0x2B2F35, silver = 0xC3C9D0,
                       orange = 0xF07A1A, black = 0x1C1E22;
    // Front triangle: a top tube from the top of the seat tube rises to the
    // four-bar's lower pivot on the carrier, and a brace joins the torso
    // linkage mount to the head tube; a single down tube runs
    // from the head tube to the motor housing at the bottom bracket, which
    // also carries the shock's lower eye.
    const double tube = .04;
    const Vec3 housing{.02, 0, -.17};
    // The down tube meets the head tube high up, beside the steering motor.
    const double head_rake = 20 * std::numbers::pi / 180;
    const Vec3 head_up =
        .06 * Vec3{-std::sin(head_rake), 0, std::cos(head_rake)};
    for (const auto &edge : std::vector<std::pair<Vec3, Vec3>>{
             {seat, b.mount + b.follower_base}, {b.mount, b.head},
             {b.head + head_up, housing},
             {seat, bottom}}) {
      bar(b.frame, edge.first, edge.second, charcoal, tube);
    }
    out.push_back({b.frame, {.17, .10, .09}, {{-.06, 0, -.2}}, black});
    const Vec3 arm = b.rear_axle - b.swing_pivot;
    for (double y : {-.045, .045}) {
      bar(b.swingarm, {0, y, 0}, arm + Vec3{0, y, 0}, silver, .024);
    }
    // Pivots are short cylinders across the bike on their hinge axes.
    const auto pivot = [&](BodyId body, const Vec3 &at, double half,
                           double diameter) {
      bar(body, at - Vec3{0, half, 0}, at + Vec3{0, half, 0}, black, diameter);
    };
    pivot(b.swingarm, Vec3::Zero(), .06, .045);
    pivot(b.swingarm, b.swing_link - b.swing_pivot, .03, .03);
    bar(b.swingarm, {arm.x() * .35, -.05, arm.z() * .35},
        {arm.x() * .35, .05, arm.z() * .35}, silver, .025);
    const Vec3 link = b.rocker_link - b.swing_link;
    bar(b.link, Vec3::Zero(), link, silver, .025);
    const Vec3 rl = b.rocker_link - b.rocker_pivot,
               rs = b.rocker_shock - b.rocker_pivot;
    // Twin rocker plates either side of the seat tube, joined by pins at the
    // pivot, link and shock eyes.
    for (double y : {-.055, .055}) {
      const Vec3 side{0, y, 0};
      bar(b.rocker, side, rl + side, orange, .022);
      bar(b.rocker, side, rs + side, orange, .022);
      bar(b.rocker, rl + side, rs + side, orange, .022);
    }
    for (const Vec3 &pin : {Vec3::Zero().eval(), rl, rs}) {
      bar(b.rocker, pin + Vec3{0, -.065, 0}, pin + Vec3{0, .065, 0}, silver,
          .012);
    }
    // Fork legs run parallel to the steering axis, set forward at the crown
    // by the fork offset so they reach the axle; the steering motor is a drum
    // on the steering axis above the crown.
    const double rake = 20 * std::numbers::pi / 180;
    const Vec3 steer_axis{-std::sin(rake), 0, std::cos(rake)};
    const Vec3 fork = b.front_axle - b.head;
    const Vec3 offset = fork - fork.dot(steer_axis) * steer_axis;
    const Vec3 crown = offset - .02 * steer_axis;
    for (double y : {-.06, .06}) {
      const Vec3 side{0, y, 0};
      bar(b.fork, crown + side, crown + (fork - crown) * .55 + side, silver,
          .03);
      bar(b.fork_lower >= 0 ? b.fork_lower : b.fork, crown + (fork - crown) * .45 + side,
          fork + side, black, .045);
    }
    bar(b.fork, crown + Vec3{0, -.075, 0}, crown + Vec3{0, .075, 0}, silver,
        .035);
    bar(b.fork, -.02 * steer_axis, crown, silver, .035);
    bar(b.fork, Vec3::Zero(), steer_axis * .075, black, .085);
    bar(b.carrier, Vec3::Zero(), b.follower_base, silver, .03);
    // Hip-roll motor: a drum on the roll axis, which runs along the
    // carrier, set forward of the torso mount clear of the opening pivot.
    const Vec3 roll_axis = -b.follower_base.normalized();
    bar(b.carrier, .045 * roll_axis, .13 * roll_axis, black, .11);
    bar(b.carrier, Vec3::Zero(), .045 * roll_axis, silver, .03);
    bar(b.lower, Vec3::Zero(), b.lower_tip, silver, .06);
    bar(b.follower, Vec3::Zero(), b.follower_tip, silver, .035);
    // The payload box has a slot open at its rear and underside, so the
    // coupler and the input link's pivot sit inside it and the input link
    // swings through it without passing through the box. The coupler runs
    // along the slot's ceiling to its front wall. Four boxes of one colour
    // make the slotted box; the renderer joins same-coloured boxes on a
    // body into one solid.
    constexpr double slot_end = .28, slot_half_width = .075,
                     slot_ceiling = .032;
    const Vec3 box_min = b.upper_tip - b.torso_size / 2,
               box_max = b.upper_tip + b.torso_size / 2;
    const auto block = [&](const Vec3 &low, const Vec3 &high) {
      out.push_back({b.upper, high - low, {(low + high) / 2}, 0x2A2C31});
    };
    block({slot_end, box_min.y(), box_min.z()}, box_max);
    block({box_min.x(), box_min.y(), slot_ceiling},
          {slot_end, box_max.y(), box_max.z()});
    block({box_min.x(), slot_half_width, box_min.z()},
          {slot_end, box_max.y(), slot_ceiling});
    block({box_min.x(), box_min.y(), box_min.z()},
          {slot_end, -slot_half_width, slot_ceiling});
    bar(b.upper, {-b.parameters.coupler_length, 0, 0}, {slot_end, 0, 0},
        silver, .05);
    // Four-bar pivots: the opening motor at the mount, the follower's ground
    // pivot, and the two coupler pivots.
    pivot(b.carrier, Vec3::Zero(), .06, .075);
    pivot(b.carrier, b.follower_base, .04, .045);
    pivot(b.lower, b.lower_tip, .05, .06);
    pivot(b.follower, b.follower_tip, .04, .045);
    return out;
  }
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
