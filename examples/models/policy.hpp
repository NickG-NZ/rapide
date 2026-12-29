#pragma once
#include "examples/models/robots.hpp"
#include <array>
#include <cmath>
#include <span>

namespace rapide::examples {

/** Affine layers separated by ELU, optionally after one LSTM layer, as
 *  written by tools/assets/export_policy.py. */
struct Policy {
  struct Layer {
    Eigen::MatrixXf weight;
    Eigen::VectorXf bias;
  };
  /** Hidden and cell state of the LSTM, one per robot. */
  struct Memory {
    Eigen::VectorXf hidden, cell;
  };
  // LSTM gates stacked as input, forget, cell, output. Empty without one.
  Layer input;
  Eigen::MatrixXf recurrent;
  std::vector<Layer> layers;

  Memory memory() const {
    const auto n = recurrent.cols();
    return {Eigen::VectorXf::Zero(n), Eigen::VectorXf::Zero(n)};
  }

  Eigen::VectorXf operator()(Eigen::VectorXf x) const {
    for (std::size_t i = 0; i < layers.size(); ++i) {
      x = layers[i].weight * x + layers[i].bias;
      if (i + 1 < layers.size()) {
        x = x.unaryExpr([](float v) { return v > 0 ? v : std::expm1(v); });
      }
    }
    return x;
  }

  /** Advance the LSTM state by one observation, then apply the layers. */
  Eigen::VectorXf operator()(const Eigen::VectorXf &x, Memory &m) const {
    const auto n = recurrent.cols();
    const Eigen::VectorXf g = input.weight * x + recurrent * m.hidden + input.bias;
    const auto gate = [](float v) { return 1 / (1 + std::exp(-v)); };
    const auto squash = [](float v) { return std::tanh(v); };
    m.cell = g.segment(n, n).unaryExpr(gate).cwiseProduct(m.cell) +
             g.head(n).unaryExpr(gate).cwiseProduct(
                 g.segment(2 * n, n).unaryExpr(squash));
    m.hidden = g.tail(n).unaryExpr(gate).cwiseProduct(m.cell.unaryExpr(squash));
    return (*this)(m.hidden);
  }
};

inline Policy robot_policy(const std::string &name) {
  const auto file = std::filesystem::path(__FILE__).parent_path() / "robots" /
                    (name + ".policy");
  std::ifstream input(file);
  const auto read = [&](Eigen::MatrixXf &matrix, int rows, int cols) {
    matrix.resize(rows, cols);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        input >> matrix(r, c);
      }
    }
  };
  Policy policy;
  if (input.peek() == 'l') {
    std::string tag;
    int inputs = 0, hidden = 0;
    input >> tag >> inputs >> hidden;
    Eigen::MatrixXf bias;
    read(policy.input.weight, 4 * hidden, inputs);
    read(policy.recurrent, 4 * hidden, hidden);
    read(bias, 4 * hidden, 1);
    policy.input.bias = bias;
  }
  int count = 0;
  input >> count;
  for (int i = 0; i < count; ++i) {
    int rows = 0, cols = 0;
    input >> rows >> cols;
    auto &layer = policy.layers.emplace_back();
    Eigen::MatrixXf bias;
    read(layer.weight, rows, cols);
    read(bias, rows, 1);
    layer.bias = bias;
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

/** Interface of the Unitree H1 velocity policy published with
 *  unitree_rl_gym: 41 observations into an LSTM, ten leg position targets at
 *  50 Hz. Policy and model both order a leg as hip yaw, hip roll, hip pitch,
 *  knee, ankle, left leg first. The policy was trained with the torso and
 *  arm joints welded; here stiff drives hold them at zero. */
struct H1Walk {
  static constexpr int joints = 19, legs = 10;
  static constexpr double action_scale = .25, period = .02, gait = .8;
  static constexpr double armature = .01;
  // Per model joint: legs, then torso, then four joints of each arm.
  static constexpr std::array<double, joints> stiffness{
      150, 150, 150, 200, 40,  150, 150, 150, 200, 40,
      300, 100, 100, 100, 100, 100, 100, 100, 100};
  static constexpr std::array<double, joints> damping{
      2, 2, 2, 4, 2, 2, 2, 2, 4, 2, 10, 5, 5, 5, 5, 5, 5, 5, 5};
  // URDF effort limits [N m].
  static constexpr std::array<double, joints> effort{
      200, 200, 200, 300, 40, 200, 200, 200, 300, 40,
      200, 40,  40,  18,  18, 40,  40,  18,  18};
  static constexpr std::array<double, joints> stance{
      0, 0, -.1, .3, -.2, 0, 0, -.1, .3, -.2};

  static Eigen::VectorXf observe(const Model &model, const State &state,
                                 const Vec3 &command,
                                 const Eigen::VectorXf &last_action,
                                 double time) {
    const auto &base = state.bodies[1];
    Eigen::VectorXf obs(41);
    obs.segment<3>(0) = (.25 * base.omega).cast<float>();
    obs.segment<3>(3) =
        (base.pose.orientation.conjugate() * Vec3{0, 0, -1}).cast<float>();
    obs.segment<3>(6) =
        Vec3{2 * command.x(), 2 * command.y(), .25 * command.z()}.cast<float>();
    for (int j = 0; j < legs; ++j) {
      obs(9 + j) = static_cast<float>(joint_position(model, state, j) - stance[j]);
      obs(19 + j) = static_cast<float>(.05 * joint_velocity(model, state, j));
    }
    obs.segment<legs>(29) = last_action;
    const double phase = 2 * std::numbers::pi * std::fmod(time, gait) / gait;
    obs(39) = static_cast<float>(std::sin(phase));
    obs(40) = static_cast<float>(std::cos(phase));
    return obs;
  }

  /** Position target of each model joint. */
  static std::array<double, joints> targets(const Eigen::VectorXf &action) {
    std::array<double, joints> out = stance;
    for (int j = 0; j < legs; ++j) {
      out[j] += action_scale * action(j);
    }
    return out;
  }
};
} // namespace rapide::examples
