#pragma once
#include "rapide/model/body.hpp"

namespace rapide::collision {
/** A sphere with its center in authored body coordinates. */
struct Sphere {
  BodyId body;
  Vec3 center;
  double radius;
};
} // namespace rapide::collision
