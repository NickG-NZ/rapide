#include "rapide/collision/newton/shapes.hpp"
#include "rapide/collision/newton/shapes_kernels.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rapide::collision::newton {
namespace {
void checked(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

// Newton's GeoType values. Its narrow phase expects the lower type first.
int geo_type(ShapeType type) {
  switch (type) {
  case ShapeType::Plane:
    return 1;
  case ShapeType::Sphere:
    return 3;
  case ShapeType::Capsule:
    return 4;
  case ShapeType::Ellipsoid:
    return 5;
  case ShapeType::Cylinder:
    return 6;
  case ShapeType::Box:
    return 7;
  case ShapeType::Cone:
    return 9;
  case ShapeType::ConvexHull:
    return 10;
  }
  throw std::invalid_argument("Unknown Newton shape type");
}

int dimensions(ShapeType type) {
  switch (type) {
  case ShapeType::Plane:
  case ShapeType::ConvexHull:
    return 0;
  case ShapeType::Sphere:
    return 1;
  case ShapeType::Capsule:
  case ShapeType::Cylinder:
  case ShapeType::Cone:
    return 2;
  case ShapeType::Ellipsoid:
  case ShapeType::Box:
    return 3;
  }
  throw std::invalid_argument("Unknown Newton shape type");
}

template <class T> T *allocate(std::size_t entries) {
  T *data = nullptr;
  checked(cudaMalloc(reinterpret_cast<void **>(&data), entries * sizeof(T)));
  return data;
}

template <class T> T *upload(const std::vector<T> &host) {
  T *data = allocate<T>(host.size());
  if (const auto error =
          cudaMemcpy(data, host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice);
      error != cudaSuccess) {
    cudaFree(data);
    checked(error);
  }
  return data;
}
} // namespace

struct ShapeContacts::Impl {
  detail::ShapeBuffers buffers;

  ~Impl() {
    auto &b = buffers;
    for (void *pointer :
         {static_cast<void *>(b.type), static_cast<void *>(b.body),
          static_cast<void *>(b.pair), static_cast<void *>(b.mesh),
          static_cast<void *>(b.data), static_cast<void *>(b.friction),
          static_cast<void *>(b.pair_counts),
          static_cast<void *>(b.pair_status), static_cast<void *>(b.geometry),
          static_cast<void *>(b.contacts), static_cast<void *>(b.counts),
          static_cast<void *>(b.status)}) {
      cudaFree(pointer);
    }
  }
};

ShapeContacts::ShapeContacts(std::span<const Shape> shapes,
                             std::span<const ShapePair> pairs,
                             std::size_t bodies, std::size_t worlds,
                             int capacity, double margin)
    : impl_(std::make_unique<Impl>()) {
  constexpr std::size_t limit = 1u << 30;
  if (shapes.empty() || pairs.empty() || !bodies || !worlds || capacity < 1 ||
      capacity > max_capacity || shapes.size() > limit || pairs.size() > limit ||
      bodies > limit || worlds > limit || !std::isfinite(margin) ||
      margin < 0 || margin >= 1e9) {
    throw std::invalid_argument("Invalid Newton shape query dimensions/margin");
  }
  // Index arithmetic in the kernels is 32-bit.
  const std::size_t queries = worlds * pairs.size();
  if (queries * detail::pair_slots * 7 >
          std::size_t(std::numeric_limits<int>::max()) ||
      worlds * bodies * 7 > std::size_t(std::numeric_limits<int>::max()) ||
      worlds * std::size_t(capacity) >
          std::size_t(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Newton shape query is too large");
  }
  std::vector<int> type, body;
  std::vector<std::uint64_t> mesh;
  std::vector<double> data;
  for (const Shape &shape : shapes) {
    validate_pose(shape.pose);
    if (shape.body < 0 || std::size_t(shape.body) >= bodies) {
      throw std::invalid_argument("Invalid Newton shape body");
    }
    Vec3 size = Vec3::Zero(), center = Vec3::Zero(), bounds = Vec3::Zero();
    for (int axis = 0; axis < dimensions(shape.type); ++axis) {
      size[axis] = shape.size[axis];
      if (!std::isfinite(size[axis]) || size[axis] <= 0 ||
          size[axis] > std::numeric_limits<float>::max()) {
        throw std::invalid_argument("Invalid Newton shape size");
      }
    }
    const bool hull = shape.type == ShapeType::ConvexHull;
    if (hull != (shape.hull != nullptr)) {
      throw std::invalid_argument("Only a convex hull shape takes a mesh");
    }
    if (hull) {
      size = Vec3::Ones();
      for (int axis = 0; axis < 3; ++axis) {
        center[axis] = shape.hull->center()[axis];
        bounds[axis] = shape.hull->half_extent()[axis];
      }
    }
    const auto &q = shape.pose.orientation;
    type.push_back(geo_type(shape.type));
    body.push_back(shape.body);
    mesh.push_back(hull ? shape.hull->id() : 0);
    for (double value :
         {size.x(), size.y(), size.z(), shape.pose.position.x(),
          shape.pose.position.y(), shape.pose.position.z(), q.x(), q.y(),
          q.z(), q.w(), center.x(), center.y(), center.z(), bounds.x(),
          bounds.y(), bounds.z()}) {
      data.push_back(value);
    }
  }
  std::vector<int> pair;
  std::vector<double> friction;
  for (const ShapePair &p : pairs) {
    if (p.a < 0 || p.b < 0 || std::size_t(p.a) >= shapes.size() ||
        std::size_t(p.b) >= shapes.size() || p.a == p.b ||
        !std::isfinite(p.friction) || p.friction < 0 || p.friction > 1e6) {
      throw std::invalid_argument("Invalid Newton shape pair");
    }
    if (body[p.a] == body[p.b]) {
      throw std::invalid_argument("Newton shape pair shares one body");
    }
    if (type[p.a] == 1 && type[p.b] == 1) {
      throw std::invalid_argument("Two planes cannot form a contact pair");
    }
    const bool swap = type[p.a] > type[p.b];
    pair.push_back(swap ? p.b : p.a);
    pair.push_back(swap ? p.a : p.b);
    friction.push_back(p.friction);
  }
  auto &b = impl_->buffers;
  b.shapes = static_cast<int>(shapes.size());
  b.pairs = static_cast<int>(pairs.size());
  b.bodies = static_cast<int>(bodies);
  b.worlds = static_cast<int>(worlds);
  b.capacity = capacity;
  b.margin = static_cast<float>(margin);
  checked(cudaFree(nullptr)); // Establish the CUDA runtime's primary context.
  b.type = upload(type);
  b.body = upload(body);
  b.mesh = upload(mesh);
  b.data = upload(data);
  b.pair = upload(pair);
  b.friction = upload(friction);
  b.pair_counts = allocate<int>(queries);
  b.pair_status = allocate<int>(queries);
  b.geometry = allocate<double>(queries * detail::pair_slots * 7);
  b.contacts = allocate<gpu::DeviceContact>(worlds * capacity);
  b.counts = allocate<int>(worlds);
  b.status = allocate<int>(worlds);
  // Before the first collide every world reports no contacts.
  checked(cudaMemset(b.contacts, 0,
                     worlds * capacity * sizeof(gpu::DeviceContact)));
  checked(cudaMemset(b.counts, 0, worlds * sizeof(int)));
  checked(cudaMemset(b.status, 0, worlds * sizeof(int)));
}

ShapeContacts::~ShapeContacts() = default;

void ShapeContacts::collide(const double *body_poses, cudaStream_t stream) {
  if (!body_poses) {
    throw std::invalid_argument("Null Newton body pose buffer");
  }
  detail::launch_shape_queries(impl_->buffers, body_poses, stream);
  detail::launch_shape_packing(impl_->buffers, stream);
  checked(cudaGetLastError());
}

gpu::DeviceContactBatch ShapeContacts::contacts() const {
  const auto &b = impl_->buffers;
  return {b.contacts, b.counts, b.status, b.capacity};
}

std::size_t ShapeContacts::world_count() const {
  return static_cast<std::size_t>(impl_->buffers.worlds);
}
} // namespace rapide::collision::newton
