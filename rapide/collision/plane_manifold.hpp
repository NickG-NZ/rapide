#pragma once
#include "rapide/math/linalg.hpp"
#include <algorithm>
#include <cmath>
#include <coal/collision_object.h>
#include <coal/shape/geometric_shapes.h>
#include <numbers>
#include <optional>
#include <vector>

namespace rapide::collision {

struct PlaneManifoldPoint {
  Vec3 on_a, on_b, normal;
  double gap;
};

/** Build box/cylinder contacts against an infinite plane or halfspace. Each
 *  point keeps its own geometric gap. nullopt leaves unsupported shape pairs
 *  to Coal; an empty vector means a supported pair has no nearby contacts. */
inline std::optional<std::vector<PlaneManifoldPoint>>
plane_manifold(const coal::CollisionObject &a, const coal::CollisionObject &b,
               double margin) {
  const auto is_plane = [](const coal::CollisionObject &object) {
    const auto type = object.collisionGeometry()->getNodeType();
    return type == coal::GEOM_HALFSPACE || type == coal::GEOM_PLANE;
  };
  const bool plane_a = is_plane(a);
  if (plane_a == is_plane(b)) {
    return std::nullopt;
  }
  const auto &plane = plane_a ? a : b;
  const auto &shape = plane_a ? b : a;
  const auto *geometry = shape.collisionGeometry().get();
  const auto type = geometry->getNodeType();
  if (type != coal::GEOM_BOX && type != coal::GEOM_CYLINDER) {
    return std::nullopt;
  }
  const auto &plane_geometry =
      static_cast<const coal::ShapeBase &>(*plane.collisionGeometry());
  if (static_cast<const coal::ShapeBase &>(*geometry).getSweptSphereRadius() !=
          0 ||
      plane_geometry.getSweptSphereRadius() != 0) {
    return std::nullopt;
  }
  Vec3 local_normal;
  double offset;
  const bool two_sided = plane_geometry.getNodeType() == coal::GEOM_PLANE;
  if (two_sided) {
    const auto &p = static_cast<const coal::Plane &>(plane_geometry);
    local_normal = p.n;
    offset = p.d;
  } else {
    const auto &p = static_cast<const coal::Halfspace &>(plane_geometry);
    local_normal = p.n;
    offset = p.d;
  }
  const auto &plane_pose = plane.getTransform();
  const auto &shape_pose = shape.getTransform();
  Vec3 normal = plane_pose.getRotation() * local_normal;
  offset += normal.dot(plane_pose.getTranslation());
  if (two_sided && normal.dot(shape_pose.getTranslation()) < offset) {
    normal = -normal;
    offset = -offset;
  }
  const Vec3 direction = shape_pose.getRotation().transpose() * normal;
  std::vector<Vec3> vertices;
  double size = 0;
  if (type == coal::GEOM_BOX) {
    const Vec3 half = static_cast<const coal::Box &>(*geometry).halfSide;
    size = half.norm();
    for (int x : {-1, 1}) {
      for (int y : {-1, 1}) {
        for (int z : {-1, 1}) {
          vertices.emplace_back(x * half.x(), y * half.y(), z * half.z());
        }
      }
    }
  } else {
    const auto &cylinder = static_cast<const coal::Cylinder &>(*geometry);
    const double radius = cylinder.radius, half = cylinder.halfLength;
    size = std::max(radius, half);
    const double radial = direction.head<2>().norm();
    for (int end : {-1, 1}) {
      if (radial > 1e-14) {
        vertices.emplace_back(-radius * direction.x() / radial,
                              -radius * direction.y() / radial, end * half);
      }
      if (2 * radius * radial <= std::max(margin, 1e-12 * size)) {
        for (int i = 0; i < 8; ++i) {
          const double angle = 2 * std::numbers::pi * i / 8;
          vertices.emplace_back(radius * std::cos(angle),
                                radius * std::sin(angle), end * half);
        }
      }
    }
  }
  std::vector<PlaneManifoldPoint> result;
  const double duplicate_tolerance = 1e-10 * size;
  for (const auto &vertex : vertices) {
    const Vec3 point =
        shape_pose.getRotation() * vertex + shape_pose.getTranslation();
    const double gap = normal.dot(point) - offset;
    if (gap > margin) {
      continue;
    }
    bool duplicate = false;
    for (const auto &previous : result) {
      const Vec3 &previous_point = plane_a ? previous.on_b : previous.on_a;
      duplicate |= (point - previous_point).norm() <= duplicate_tolerance;
    }
    if (duplicate) {
      continue;
    }
    const Vec3 projected = point - gap * normal;
    result.push_back(plane_a
                         ? PlaneManifoldPoint{projected, point, normal, gap}
                         : PlaneManifoldPoint{point, projected, -normal, gap});
  }
  return result;
}

} // namespace rapide::collision
