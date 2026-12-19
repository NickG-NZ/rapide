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

  Sphere spheres[8];
  int count = 0;
};

void detect_feet(FootLayout layout, const double *poses, int worlds,
                 gpu::DeviceContact *contacts, int *counts, int *status);
} // namespace rapide::examples
