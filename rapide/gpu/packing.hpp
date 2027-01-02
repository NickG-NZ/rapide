#pragma once
#include "rapide/gpu/joints.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/model/forces.hpp"
#include <limits>
#include <span>

namespace rapide::gpu::detail {
inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b) {
    throw std::length_error("GPU batch size overflows addressable storage");
  }
  return a * b;
}

inline std::size_t batch_entries(const Model &model, std::size_t worlds) {
  if (!worlds) {
    throw std::invalid_argument("GPU batch must contain at least one world");
  }
  const auto count = checked_product(model.bodies.size(), worlds);
  checked_product(checked_product(count, state_fields), sizeof(double));
  return count;
}

inline Vector pack_vector(const Vec3 &v) { return {v.x(), v.y(), v.z()}; }

inline Vec3 unpack_vector(Vector v) { return {v.x, v.y, v.z}; }

inline PackedBodyState pack_body(const BodyState &s) {
  return {pack_vector(s.pose.position),
          {s.pose.orientation.w(), s.pose.orientation.x(),
           s.pose.orientation.y(), s.pose.orientation.z()},
          pack_vector(s.omega),
          pack_vector(s.velocity)};
}

inline BodyState unpack_body(const PackedBodyState &s) {
  return {{unpack_vector(s.position),
           Eigen::Quaterniond{s.orientation.w, s.orientation.x, s.orientation.y,
                              s.orientation.z}},
          unpack_vector(s.omega),
          unpack_vector(s.velocity)};
}

inline std::vector<BodyProperties> pack_model(const Model &model) {
  model.validate();
  std::vector<BodyProperties> out(model.bodies.size());
  for (std::size_t i = 0; i < model.bodies.size(); ++i) {
    const auto &body = model.bodies[i];
    if (!body.dynamic()) {
      continue;
    }
    out[i].inverse_mass = 1 / body.mass;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        out[i].inertia.values[3 * row + col] = body.inertia(row, col);
        out[i].inverse_inertia.values[3 * row + col] =
            body.inverse_inertia(row, col);
      }
    }
  }
  return out;
}

inline JointRow pack_joint(const Model &model, const Joint &joint) {
  const auto pack_q = [](const Eigen::Quaterniond &q) {
    return Quaternion{q.w(), q.x(), q.y(), q.z()};
  };
  return {joint.a, joint.b, 0, false, joint.type == JointType::Prismatic,
          pack_vector(joint.frame_a.position - model.bodies[joint.a].com),
          pack_vector(joint.frame_b.position - model.bodies[joint.b].com),
          pack_q(joint.frame_a.orientation), pack_q(joint.frame_b.orientation)};
}

inline void check_axis_rows(const Model &model, std::size_t rows) {
  const bool hinges = std::all_of(model.joints.begin(), model.joints.end(), [](const auto &joint) {
    return joint.type == JointType::Revolute;
  });
  if (!hinges && rows > max_axis_rows) {
    throw std::invalid_argument("Models with joints other than hinges have at most " +
                                std::to_string(max_axis_rows) + " joint rows");
  }
}

inline std::vector<JointRow> pack_joints(const Model &model,
                                       bool enforce_limit = true) {
  model.validate();
  std::vector<JointRow> out;
  for (const auto &joint : model.joints) {
    const maximal::JointConstraints layout(joint.type);
    for (int k = 0; k < layout.rows(); ++k) {
      const bool angular = k >= layout.linear_rows;
      auto row = pack_joint(model, joint);
      row.angular = angular;
      row.axis = angular ? k - layout.linear_rows : k;
      out.push_back(row);
    }
    if (enforce_limit && out.size() > max_joint_rows) {
      throw std::invalid_argument(
          "Joint rows exceed RAPIDE_GPU_JOINT_ROWS");
    }
  }
  if (enforce_limit) {
    check_axis_rows(model, out.size());
  }
  return out;
}

// Joint rows with one or two rows per drive; see DriveGain. Interleaved
// drive rows follow their own joint's hard rows, so the joint solver can
// eliminate them. Otherwise they follow every hard row. The map gives
// each row's entry of gains, or -1. Without limits every drive is one
// row that keeps its limit only as a number, the layout of the fast pass.
struct DrivenRows {
  std::vector<JointRow> rows;
  std::vector<DriveGain> gains;
  std::vector<int> map;
  // Rows of each model joint, including interleaved drive rows.
  std::vector<int> joint_rows;
};

inline DrivenRows pack_drives(const Model &model,
                              std::span<const JointDrive> drives,
                              bool interleave, bool limits = true) {
  const auto hard = pack_joints(model);
  DrivenRows out;
  const auto add = [&](int id) {
    const auto &drive = drives[id];
    validate_drive(model, drive);
    const auto &joint = model.joints[drive.joint];
    if (drive.target_velocity != 0) {
      throw std::invalid_argument("Maximal CUDA drives need zero target velocity");
    }
    // The third row of the joint frame measures the joint coordinate.
    const bool turns = joint.type == JointType::Revolute;
    auto row = pack_joint(model, joint);
    row.axis = 2;
    row.angular = turns;
    const double unbounded = std::numeric_limits<double>::infinity();
    const auto push = [&](DriveGain gain) {
      gain.turns = turns;
      out.map.push_back(static_cast<int>(out.gains.size()));
      out.rows.push_back(row);
      out.gains.push_back(gain);
    };
    if (!limits) {
      // The fast pass applies the limit through DriveInput::clamps.
      push({drive.stiffness, drive.damping, drive.armature, drive.effort_limit,
            id});
    } else if (std::isfinite(drive.effort_limit) && drive.armature > 0) {
      // Bound the servo impulse only, not the rotor's reaction.
      push({0, 0, drive.armature, unbounded, id});
      push({drive.stiffness, drive.damping, 0, drive.effort_limit, id});
    } else {
      push({drive.stiffness, drive.damping, drive.armature, drive.effort_limit,
            id});
    }
  };
  std::size_t next = 0;
  for (std::size_t j = 0; j < model.joints.size(); ++j) {
    const int count = maximal::JointConstraints(model.joints[j].type).rows();
    const auto before = out.rows.size();
    out.rows.insert(out.rows.end(), hard.begin() + next,
                    hard.begin() + next + count);
    out.map.insert(out.map.end(), count, -1);
    next += count;
    for (std::size_t d = 0; interleave && d < drives.size(); ++d) {
      if (drives[d].joint == static_cast<JointId>(j)) {
        add(static_cast<int>(d));
      }
    }
    out.joint_rows.push_back(static_cast<int>(out.rows.size() - before));
  }
  for (std::size_t d = 0; !interleave && d < drives.size(); ++d) {
    add(static_cast<int>(d));
  }
  if (out.rows.size() > max_joint_rows) {
    throw std::invalid_argument(
        "Joint rows and drive rows exceed RAPIDE_GPU_JOINT_ROWS");
  }
  check_axis_rows(model, out.rows.size());
  return out;
}

inline std::vector<double> pack_states(const Model &model,
                                       std::span<const State> states) {
  const auto count = batch_entries(model, states.size());
  std::vector<double> out(count * state_fields);
  for (std::size_t world = 0; world < states.size(); ++world) {
    model.validate_state(states[world]);
    for (std::size_t body = 0; body < model.bodies.size(); ++body) {
      store_state(out.data(), count, body * states.size() + world,
                  pack_body(states[world].bodies[body]));
    }
  }
  return out;
}

inline std::vector<State> unpack_states(const Model &model, std::size_t worlds,
                                        std::span<const double> data) {
  const auto count = batch_entries(model, worlds);
  if (data.size() != count * state_fields) {
    throw std::invalid_argument("GPU state buffer size does not match batch");
  }
  std::vector<State> states(worlds, model.initial_state);
  for (std::size_t world = 0; world < worlds; ++world) {
    for (std::size_t body = 0; body < model.bodies.size(); ++body) {
      states[world].bodies[body] =
          unpack_body(load_state(data.data(), count, body * worlds + world));
    }
    model.validate_state(states[world]);
  }
  return states;
}

inline std::vector<double> pack_forces(const Model &model,
                                       std::span<const Forces> forces) {
  const auto count = batch_entries(model, forces.size());
  std::vector<double> out(count * force_fields);
  for (std::size_t world = 0; world < forces.size(); ++world) {
    if (forces[world].size() != model.bodies.size()) {
      throw std::invalid_argument("Force count does not match model");
    }
    for (std::size_t body = 0; body < model.bodies.size(); ++body) {
      const auto &f = forces[world][body];
      if (!f.force.allFinite() || !f.torque.allFinite()) {
        throw std::invalid_argument("Nonfinite force");
      }
      for (int axis = 0; axis < 3; ++axis) {
        out[axis * count + body * forces.size() + world] = f.force(axis);
        out[(axis + 3) * count + body * forces.size() + world] = f.torque(axis);
      }
    }
  }
  return out;
}
} // namespace rapide::gpu::detail
