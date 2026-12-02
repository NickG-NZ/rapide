#pragma once
#include "rapide/math/rotation.hpp"
#include "rapide/model/forces.hpp"

namespace rapide::test_gpu {
inline Model model() {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << 2, .1, .2, .1, 3, -.1, .2, -.1, 4;
  builder.add_body("rotor", 2, inertia,
                   {{1, 2, 3}, rotation_increment(Vec3{.2, -.3, .4})},
                   {.1, .2, -.1});
  builder.add_static("mount",
                     {{-2, 3, 1}, rotation_increment(Vec3{.3, .1, 0})});
  builder.add_body("second", 3, Vec3{1, 2, 3}.asDiagonal(), {{-1, 0, 2}});
  return builder.build();
}

inline std::vector<State> states(const Model &m, std::size_t worlds) {
  std::vector<State> out(worlds, m.initial_state);
  for (std::size_t w = 0; w < worlds; ++w) {
    for (std::size_t b = 0; b < m.bodies.size(); ++b) {
      if (!m.bodies[b].dynamic()) {
        continue;
      }
      auto &s = out[w].bodies[b];
      s.pose.position.x() += .01 * w;
      s.pose.orientation = (s.pose.orientation *
                            rotation_increment(Vec3{.001 * w, .01 * b, -.02}))
                               .normalized();
      s.omega = {.1 * (w % 5), .2 * b, -.3};
      s.velocity = {.01 * w, .1 * b, -.2};
    }
  }
  return out;
}

inline std::vector<Forces> forces(const Model &m, std::size_t worlds) {
  std::vector<Forces> out(worlds, zero_forces(m));
  for (std::size_t w = 0; w < worlds; ++w) {
    for (std::size_t b = 0; b < m.bodies.size(); ++b) {
      // Static-body forces are deliberately included: they must not move it.
      out[w][b].force = {.01 * w, -.2 * b, .5};
      out[w][b].torque = {.1, .03 * b, -.01 * w};
    }
  }
  return out;
}
} // namespace rapide::test_gpu
