#pragma once
#include "rapide/gpu/contacts.hpp"

namespace rapide::examples {
// Fixed layout for the three benchmark fixtures. Pose export uses COM frames.
struct FootLayout {
  struct Sphere {
    int body, slot;
    gpu::detail::Vector offset;
    double radius;
  };

  static constexpr int limit = 32;
  Sphere spheres[limit];
  int count = 0;
  // For mixed G1 manifolds, only every Nth world has extra sole samples.
  int dense_every = 1;
  // Report spheres within this height of the plane.
  double margin = .001, friction = .6;
};

void detect_feet(FootLayout layout, const double *poses, int worlds,
                 gpu::DeviceContact *contacts, int *counts, int *status);
} // namespace rapide::examples
