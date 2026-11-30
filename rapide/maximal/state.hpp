#pragma once
#include "rapide/integration/configuration.hpp"
#include "rapide/model/model.hpp"

namespace rapide::maximal {
inline Eigen::VectorXd velocities(const Model &model, const State &state) {
  Eigen::VectorXd v(model.nv);
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    const int offset = model.bodies[i].velocity_offset;
    if (offset < 0) {
      continue;
    }
    v.segment<3>(offset) = state.bodies[i].omega;
    v.segment<3>(offset + 3) = state.bodies[i].velocity;
  }
  return v;
}

inline void set_velocities(const Model &model, State &state,
                           const Eigen::VectorXd &v) {
  if (v.size() != model.nv || !v.allFinite()) {
    throw std::invalid_argument("Invalid velocity vector");
  }
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    const int offset = model.bodies[i].velocity_offset;
    if (offset < 0) {
      continue;
    }
    state.bodies[i].omega = v.segment<3>(offset);
    state.bodies[i].velocity = v.segment<3>(offset + 3);
  }
}

/** Apply body-axis rotation and world-axis translation increments. Preserve
 *  world angular velocity while updating orientation; pose correction uses
 *  correct_poses instead. */
inline void retract(const Model &model, State &state,
                    const Eigen::VectorXd &delta) {
  if (delta.size() != model.nv || !delta.allFinite()) {
    throw std::invalid_argument("Invalid pose increment");
  }
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    const int offset = model.bodies[i].velocity_offset;
    if (offset < 0) {
      continue;
    }
    auto &s = state.bodies[i];
    const Eigen::Quaterniond dq = rotation_increment(delta.segment<3>(offset));
    s.pose.orientation =
        integration::apply_body_rotation(s.pose.orientation, dq);
    s.pose.position = integration::advance_linear(
        s.pose.position, delta.segment<3>(offset + 3), 1.);
    s.omega = dq.conjugate() * s.omega;
  }
}

/** Correct poses without changing each body's linear or total world angular
 *  momentum. Translation changes orbital momentum, so its change is subtracted
 *  from COM spin momentum. Final constraint impulses may then alter velocities.
 *  This is a numerical correction, not a physical integration or energy
 * invariant. */
inline void correct_poses(const Model &model, State &state,
                          const Eigen::VectorXd &delta) {
  if (delta.size() != model.nv || !delta.allFinite()) {
    throw std::invalid_argument("Invalid pose correction");
  }
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    const auto &body = model.bodies[i];
    const int offset = body.velocity_offset;
    if (offset < 0) {
      continue;
    }
    auto &s = state.bodies[i];
    const Vec3 translation = delta.segment<3>(offset + 3);
    const Vec3 spin = s.pose.orientation * (body.inertia * s.omega) -
                      translation.cross(body.mass * s.velocity);
    s.pose.orientation = integration::apply_body_rotation(
        s.pose.orientation, rotation_increment(delta.segment<3>(offset)));
    s.pose.position += translation;
    s.omega = body.inverse_inertia * (s.pose.orientation.conjugate() * spin);
  }
}

} // namespace rapide::maximal
