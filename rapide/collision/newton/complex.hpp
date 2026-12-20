#pragma once
#include "rapide/gpu/contacts.hpp"
#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>

namespace rapide::collision::newton {
// Native Warp mesh/BVH ownership. Construct and destroy outside graph capture,
// on the same current CUDA device/context. Mesh vertices are local float32 xyz.
// For convex queries, the vertices are interpreted as their convex hull.
class NewtonMesh {
public:
  NewtonMesh(std::span<const float> points, std::span<const int> triangles);
  ~NewtonMesh();
  NewtonMesh(const NewtonMesh &) = delete;
  NewtonMesh &operator=(const NewtonMesh &) = delete;

  std::uint64_t id() const { return id_; }

  double radius() const { return radius_; }

  // Mean of the vertices, an interior point of their convex hull, and the
  // half-extents about it of the box enclosing every vertex.
  const std::array<double, 3> &center() const { return center_; }

  const std::array<double, 3> &half_extent() const { return half_extent_; }

private:
  std::uint64_t id_ = 0;
  float *points_ = nullptr;
  int *triangles_ = nullptr;
  double radius_ = 0;
  std::array<double, 3> center_{}, half_extent_{};
};

// Explicit independent pairs sharing meshes. Mesh A is either a convex hull or
// triangle mesh; B is convex. Poses: 14 doubles per query, A xyz/xyzw then B
// xyz/xyzw. World-space normals and midpoint/gap convention match bridge.hpp.
// Input quaternions must be unit and poses finite. All buffers are on the same
// CUDA device as the meshes. Contact storage: pairs * capacity * 7 doubles.
// Status: 0 success, 1 capacity overflow, 2 nonfinite geometry. The caller must
// reject the entire query on any nonzero status (partial contacts are invalid).
// No cross-triangle manifold reduction is performed. No allocation or host
// synchronization during queries; caller keeps meshes/buffers alive until done.
void newton_complex_contacts(int pairs, const NewtonMesh &a,
                             const NewtonMesh &b, bool triangle_mesh,
                             const double *poses, double margin, int capacity,
                             int *counts, int *status, double *contacts,
                             cudaStream_t stream = nullptr);

// Convert the query output to Rapide's solver format on the same stream.
// counts/status remain those of the Newton query. Synchronize this stream
// before handing the buffers to BatchSimulator::step_with_contacts.
void pack_newton_contacts(int worlds, int capacity, int body_a, int body_b,
                          double friction, const int *counts,
                          const double *geometry, gpu::DeviceContact *contacts,
                          cudaStream_t stream = nullptr);
} // namespace rapide::collision::newton
