#pragma once
#include "rapide/deformable/shell.hpp"
#include <cmath>

namespace oxford {
using namespace rapide;
using namespace rapide::deformable;
constexpr double radius = .070, mass = .8839,
                 inertia = .4 * mass * radius * radius;
constexpr double top = .185, hole = .072, half = .300, skin = .00018;
constexpr double mu = .293218;
const Vec3 gravity(0, 0, -9.81);
constexpr double stiff = 2904.55425, nu = .3;
const ShellMaterial material{1.76818, stiff / (2 * (1 + nu)),
                             stiff * nu / (1 - nu * nu), 4.77659e-5};

inline TriangleMesh grid(int n) {
  // Half the width per cell near the aperture. A vertex lies at the center.
  auto mesh = rectangle_sheet(.8, .8, n, n);
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    for (int j = 0; j < 2; ++j) {
      double u = mesh.vertices(j, i) - .4;
      mesh.vertices(j, i) =
          std::copysign(std::abs(u) < .16 ? .625 * std::abs(u)
                                          : .1 + 1.25 * (std::abs(u) - .16),
                        u);
    }
    mesh.vertices(2, i) = .186;
  }
  return mesh;
}

} // namespace oxford
