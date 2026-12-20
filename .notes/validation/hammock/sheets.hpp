#pragma once
#include "rapide/deformable/drag.hpp"

namespace rapide::deformable {
// Private experiment only. Both shells use the same rest mesh, vertex order
// and pattern directions. Keep the first material below the vertex split.
struct TwoSheets {
  static void combine(Shell &both, AirDrag &air, const Shell &upper,
                      const AirDrag &upper_air, int split) {
    air.validate();
    upper_air.validate();
    if (split <= 0 || split >= both.vertex_count() ||
        both.vertex_count() != upper.vertex_count() ||
        both.triangles_ != upper.triangles_ || both.hinges_ != upper.hinges_ ||
        both.material_.membrane_damping_time ||
        upper.material_.membrane_damping_time ||
        air.density != upper_air.density ||
        air.coefficient != upper_air.coefficient ||
        air.velocity != upper_air.velocity) {
      throw std::invalid_argument("Incompatible sheet inputs");
    }
    both.sheet_laws_.assign(both.triangles_.size(), both.membrane_);
    for (size_t i = 0; i < both.triangles_.size(); ++i) {
      const auto [a, b, c] = both.triangles_[i];
      if ((a >= split) != (b >= split) || (a >= split) != (c >= split)) {
        throw std::invalid_argument("Vertex split crosses a triangle");
      }
      if (a >= split) {
        both.sheet_laws_[i] = upper.membrane_;
      }
    }
    const int n = both.vertex_count() - split;
    both.masses_.tail(n) = upper.masses_.tail(n);
    for (size_t h = 0; h < both.hinges_.size(); ++h) {
      if (both.hinges_[h][0] >= split) {
        both.hinge_rest_[h] = upper.hinge_rest_[h];
      }
    }
    air.upper = AirDrag::Upper{split, upper.material_.area_density,
                               upper_air.normal_damping_rate,
                               upper_air.added_mass_ratio};
  }
};
} // namespace rapide::deformable
