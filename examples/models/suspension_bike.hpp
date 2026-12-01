#pragma once
#include "rapide/model/forces.hpp"
#include <numbers>

namespace rapide::examples {
struct SuspensionBike {
  Model model;
  BodyId chassis, lower, upper, carrier, fork, rear, front;
  JointId fork_slide, rear_axle;
  LinearSpring shock;
};

/** Free 3D chassis, closed four-bar rear suspension and telescopic front fork.
 * Fixed steering. The rear axle carrier has two separate pivoting links.
 */
inline SuspensionBike build_suspension_bike(double speed = 1.2) {
  ModelBuilder b;
  const Vec3 frame{0, 0, .75}, low{-.45, 0, .525}, up{-.45, 0, .725},
      upright{-.65, 0, .55}, front_fork{.60, 0, .52}, rear_center{-.65, 0, .35},
      front_center{.65, 0, .35};
  const auto chassis =
      b.add_body("chassis", 22, Vec3{1.2, 3, 3}.asDiagonal(), {{frame}});
  const auto lower =
      b.add_body("lower_link", 1, Vec3{.02, .05, .05}.asDiagonal(), {{low}});
  const auto upper =
      b.add_body("upper_link", 1, Vec3{.02, .05, .05}.asDiagonal(), {{up}});
  const auto carrier = b.add_body(
      "axle_carrier", 1, Vec3{.02, .04, .04}.asDiagonal(), {{upright}});
  const auto fork =
      b.add_body("fork", 1.5, Vec3{.02, .06, .06}.asDiagonal(), {{front_fork}});
  const Mat3 inertia = Vec3{.091875, .18375, .091875}.asDiagonal();
  const auto rear = b.add_body("rear_wheel", 3, inertia, {{rear_center}});
  const auto front = b.add_body("front_wheel", 3, inertia, {{front_center}});
  const auto hinge = rotation_increment(Vec3{-std::numbers::pi / 2, 0, 0});
  const auto pin = [&](BodyId a, Vec3 pa, BodyId c, Vec3 pc, Vec3 point) {
    return b.add_joint(JointType::Revolute, a, c, {point - pa, hinge},
                       {point - pc, hinge});
  };
  pin(chassis, frame, lower, low, {-.25, 0, .60});
  pin(lower, low, carrier, upright, {-.65, 0, .45});
  pin(carrier, upright, upper, up, {-.65, 0, .65});
  pin(upper, up, chassis, frame, {-.25, 0, .80});
  const auto rear_axle = pin(carrier, upright, rear, rear_center, rear_center);
  const auto axis = Eigen::Quaterniond::FromTwoVectors(
      Vec3::UnitZ(), Vec3{-.2, 0, 1}.normalized());
  const Vec3 fork_mount{.53, 0, .85};
  const auto slide =
      b.add_joint(JointType::Prismatic, chassis, fork,
                  {fork_mount - frame, axis}, {fork_mount - front_fork, axis});
  pin(fork, front_fork, front, front_center, front_center);
  LinearSpring shock{chassis,
                     lower,
                     Vec3{-.10, 0, .88} - frame,
                     Vec3{-.48, 0, .51375} - low,
                     7000,
                     200,
                     0};
  shock.rest_length =
      (frame + shock.point_a - low - shock.point_b).norm() + .035;
  auto model = b.build();
  // A small initial lean makes the lateral stabilizer visibly do real work.
  const auto lean = rotation_increment(Vec3{.015, 0, 0});
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    if (!model.bodies[i].dynamic()) {
      continue;
    }
    auto &state = model.initial_state.bodies[i];
    state.pose.position = lean * state.pose.position;
    state.pose.orientation = lean;
    state.velocity = Vec3{speed, .015, 0};
  }
  model.initial_state.bodies[rear].omega.y() = speed / .35;
  model.initial_state.bodies[front].omega.y() = speed / .35;
  return {std::move(model),
          chassis,
          lower,
          upper,
          carrier,
          fork,
          rear,
          front,
          slide,
          rear_axle,
          shock};
}

inline double stabilize_bicycle(const Model &model, const State &state,
                                Forces &forces, BodyId chassis) {
  const auto &body = state.bodies[chassis];
  const Vec3 axle = body.pose.orientation * Vec3::UnitY();
  const double roll = std::atan2(axle.z(), std::hypot(axle.x(), axle.y()));
  const double roll_rate = (body.pose.orientation * body.omega).x();
  const double fy =
      std::clamp(800 * roll + 100 * roll_rate - 15 * body.pose.position.y() -
                     25 * body.velocity.y(),
                 -120., 120.);
  add_force_at_point(model, state, forces, chassis, {0, 0, .4}, {0, fy, 0});
  return fy;
}
} // namespace rapide::examples
