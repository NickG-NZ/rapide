#pragma once
#include "examples/models/robots.hpp"
#include "rapide/collision/sphere.hpp"

namespace rapide::examples {
using FootSphere = collision::Sphere;

struct Feet {
  double height;
  std::vector<FootSphere> spheres;
};

inline Feet robot_feet(const std::string &name,
                       const std::filesystem::path &directory =
                           std::filesystem::path(__FILE__).parent_path() / "robots") {
  const auto file = directory / (name + ".feet");
  std::ifstream input(file);
  Feet result{};
  FootSphere s;
  if (!(input >> result.height)) {
    throw std::runtime_error("Cannot read " + file.string());
  }
  while (input >> s.body) {
    if (!(input >> s.center.x() >> s.center.y() >> s.center.z() >> s.radius) ||
        s.body <= 0 || s.radius <= 0) {
      throw std::runtime_error("Invalid foot sphere in " + file.string());
    }
    result.spheres.push_back(s);
  }
  if (!input.eof() || result.spheres.empty()) {
    throw std::runtime_error("Invalid foot data in " + file.string());
  }
  return result;
}

inline State foot_start(const Model &model, const Feet &feet, bool landing,
                        int w) {
  auto state = model.initial_state;
  for (std::size_t i = 1; i < state.bodies.size(); ++i) {
    auto &body = state.bodies[i];
    body.pose.position.z() += feet.height;
    if (landing) {
      body.pose.position.z() += .003 + .0002 * (w % 8);
      body.velocity = {.12, 0, -.25};
    }
  }
  return state;
}
} // namespace rapide::examples
