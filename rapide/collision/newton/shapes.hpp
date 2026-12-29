#pragma once
#include "rapide/collision/newton/complex.hpp"
#include "rapide/gpu/contacts.hpp"
#include "rapide/model/body.hpp"
#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

namespace rapide::collision::newton {

/** Convex shapes of Newton's narrow phase. Sizes follow Newton:
 *  Plane      infinite, through the shape origin, normal along shape +Z;
 *  Sphere     radius in size.x;
 *  Capsule    radius in size.x, half-height in size.y, axis along shape +Z;
 *  Ellipsoid  semi-axes;
 *  Cylinder   radius in size.x, half-height in size.y, axis along shape +Z;
 *  Cone       base radius in size.x, half-height in size.y, apex at shape +Z;
 *  Box        half-extents;
 *  ConvexHull the hull of a NewtonMesh's vertices, at unit scale. */
enum class ShapeType {
  Plane,
  Sphere,
  Capsule,
  Ellipsoid,
  Cylinder,
  Cone,
  Box,
  ConvexHull
};

struct Shape {
  ShapeType type = ShapeType::Sphere;
  BodyId body = 0;
  Pose pose; // shape frame in the body frame
  Vec3 size = Vec3::Zero();
  const NewtonMesh *hull = nullptr; // ConvexHull only; must outlive the query
};

/** Shape indices to test against each other, and the pair's friction. */
struct ShapePair {
  int a = 0, b = 0;
  double friction = 0;
};

/** Contacts between explicit pairs of convex shapes in many worlds sharing one
 *  model, in the format BatchSimulator::step_with_contacts takes.
 *
 *  Each pair uses the routine Newton's narrow phase uses for it: an analytic
 *  routine where Newton has one, its GJK/MPR manifold otherwise. There is no
 *  broad phase and no contact reduction; every listed pair is tested in every
 *  world. Newton computes in single precision. Each query runs in a frame
 *  translated to one of its shapes, so world offsets cost no accuracy, but
 *  shape dimensions and separations keep single-precision resolution.
 *
 *  Construct and destroy on the CUDA device that holds the simulator and any
 *  hull meshes. Construction allocates all device memory; collide allocates
 *  nothing and does not synchronize. An instance is not safe for concurrent
 *  use. */
class ShapeContacts {
public:
  static constexpr int max_capacity = 1024;

  /** capacity is the number of contact slots per world. margin is the largest
   *  separation at which a contact is still reported [m]. */
  ShapeContacts(std::span<const Shape> shapes,
                std::span<const ShapePair> pairs, std::size_t bodies,
                std::size_t worlds, int capacity, double margin);
  ~ShapeContacts();
  ShapeContacts(const ShapeContacts &) = delete;
  ShapeContacts &operator=(const ShapeContacts &) = delete;

  /** body_poses is device memory in the layout written by
   *  BatchSimulator::copy_poses_to_device. Launches on stream and returns;
   *  synchronize the stream before reading contacts(). */
  void collide(const double *body_poses, cudaStream_t stream = nullptr);

  /** Contacts of the last collide, in pair order within each world. Normals
   *  point from the first body of a contact to the second. A world's status is
   *  1 if its contacts exceeded capacity and 2 if a query returned a point
   *  that is not finite or has no unit normal, which Newton does for some
   *  deeply overlapping curved shapes; its count is then zero and
   *  step_with_contacts rejects the world. */
  gpu::DeviceContactBatch contacts() const;

  std::size_t world_count() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace rapide::collision::newton
