#pragma once
#include "examples/models/robots.hpp"
#include <array>
#include <cmath>
#include <span>

namespace rapide::examples {

/** Affine layers separated by ELU, as written by tools/export_policy.py. */
struct Policy {
  struct Layer {
    Eigen::MatrixXf weight;
    Eigen::VectorXf bias;
  };
  std::vector<Layer> layers;

  Eigen::VectorXf operator()(Eigen::VectorXf x) const {
    for (std::size_t i = 0; i < layers.size(); ++i) {
      x = layers[i].weight * x + layers[i].bias;
      if (i + 1 < layers.size()) {
        x = x.unaryExpr([](float v) { return v > 0 ? v : std::expm1(v); });
      }
    }
    return x;
  }
};

inline Policy robot_policy(const std::string &name) {
  const auto file = std::filesystem::path(__FILE__).parent_path() / "robots" /
                    (name + ".policy");
  std::ifstream input(file);
  int count = 0;
  input >> count;
  Policy policy;
  for (int i = 0; i < count; ++i) {
    int rows = 0, cols = 0;
    input >> rows >> cols;
    auto &layer = policy.layers.emplace_back();
    layer.weight.resize(rows, cols);
    layer.bias.resize(rows);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        input >> layer.weight(r, c);
      }
    }
    for (int r = 0; r < rows; ++r) {
      input >> layer.bias(r);
    }
  }
  if (!input || policy.layers.empty()) {
    throw std::runtime_error("Cannot read " + file.string());
  }
  return policy;
}

/** Place every hinge at the given angle, keeping the root pose. */
inline State posed(const Model &model, std::span<const double> angles) {
  State state = model.initial_state;
  for (std::size_t i = 0; i < model.joints.size(); ++i) {
    const auto &j = model.joints[i];
    const auto &a = state.bodies[j.a].pose;
    auto &b = state.bodies[j.b].pose;
    const Vec3 origin_a = a.position - a.orientation * model.bodies[j.a].com;
    b.orientation = a.orientation * j.frame_a.orientation *
                    rotation_increment(Vec3{0, 0, angles[i]}) *
                    j.frame_b.orientation.conjugate();
    const Vec3 origin_b = origin_a + a.orientation * j.frame_a.position -
                          b.orientation * j.frame_b.position;
    b.position = origin_b + b.orientation * model.bodies[j.b].com;
  }
  return state;
}

/** Interface of the ANYmal C velocity policy in Newton's walking example:
 *  48 observations, 12 position targets at 50 Hz. The policy orders joints
 *  by type across legs LF, LH, RF, RH. The model orders them by leg. */
struct AnymalWalk {
  static constexpr int joints = 12;
  static constexpr double stiffness = 150, damping = 5, armature = .06;
  static constexpr double action_scale = .5, period = .02;
  // Model joint of each policy slot.
  static constexpr std::array<int, joints> order{0, 6, 3, 9, 1, 7, 4, 10,
                                                 2, 8, 5, 11};
  // Standing angles in model order: HAA, HFE, KFE for LF, RF, LH, RH.
  static constexpr std::array<double, joints> stance{
      0, .4, -.8, 0, .4, -.8, 0, -.4, .8, 0, -.4, .8};

  static Eigen::VectorXf observe(const Model &model, const State &state,
                                 const Vec3 &command,
                                 const Eigen::VectorXf &last_action) {
    const auto &base = state.bodies[1];
    const Vec3 spin = base.pose.orientation * base.omega;
    const Vec3 origin_velocity =
        base.velocity - spin.cross(base.pose.orientation * model.bodies[1].com);
    Eigen::VectorXf obs(48);
    obs.segment<3>(0) =
        (base.pose.orientation.conjugate() * origin_velocity).cast<float>();
    obs.segment<3>(3) = base.omega.cast<float>();
    obs.segment<3>(6) =
        (base.pose.orientation.conjugate() * Vec3{0, 0, -1}).cast<float>();
    obs.segment<3>(9) = command.cast<float>();
    for (int k = 0; k < joints; ++k) {
      const int j = order[k];
      obs(12 + k) = static_cast<float>(joint_position(model, state, j) - stance[j]);
      obs(24 + k) = static_cast<float>(joint_velocity(model, state, j));
    }
    obs.segment<joints>(36) = last_action;
    return obs;
  }

  /** Position target of each model joint. */
  static std::array<double, joints> targets(const Eigen::VectorXf &action) {
    std::array<double, joints> out{};
    for (int k = 0; k < joints; ++k) {
      out[order[k]] = stance[order[k]] + action_scale * action(k);
    }
    return out;
  }
};
} // namespace rapide::examples
