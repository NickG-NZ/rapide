#include "aot.h"
#include "rapide/collision/newton/complex.hpp"
#include "version.h"
#include "warp.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>

// Keep generated cast macros out of standard-library and Warp headers.
#include "newton_complex_generated.cu"
#undef float
#undef int

namespace rapide::collision::newton {
namespace {
void checked(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}
} // namespace

NewtonMesh::NewtonMesh(std::span<const float> points,
                       std::span<const int> triangles) {
  if (points.empty() || triangles.empty() || points.size() % 3 ||
      triangles.size() % 3 || points.size() > 30000000 ||
      triangles.size() > 30000000) {
    throw std::invalid_argument("Invalid Newton mesh dimensions");
  }
  for (size_t i = 0; i < points.size(); i += 3) {
    double squared = 0;
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(points[i + axis])) {
        throw std::invalid_argument("Nonfinite Newton mesh vertex");
      }
      squared += double(points[i + axis]) * points[i + axis];
    }
    radius_ = std::max(radius_, std::sqrt(squared));
  }
  const double vertices = double(points.size() / 3);
  for (size_t i = 0; i < points.size(); ++i) {
    center_[i % 3] += points[i] / vertices;
  }
  for (size_t i = 0; i < points.size(); ++i) {
    half_extent_[i % 3] =
        std::max(half_extent_[i % 3], std::abs(points[i] - center_[i % 3]));
  }
  for (int index : triangles) {
    if (index < 0 || size_t(index) >= points.size() / 3) {
      throw std::invalid_argument("Invalid Newton triangle index");
    }
  }
  checked(cudaFree(nullptr)); // Establish the CUDA runtime's primary context.
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    if (wp_init(WP_VERSION_STRING) != 0) {
      throw std::runtime_error(wp_get_error_string());
    }
  });
  try {
    checked(
        cudaMalloc(reinterpret_cast<void **>(&points_), points.size_bytes()));
    checked(cudaMalloc(reinterpret_cast<void **>(&triangles_),
                       triangles.size_bytes()));
    checked(cudaMemcpy(points_, points.data(), points.size_bytes(),
                       cudaMemcpyHostToDevice));
    checked(cudaMemcpy(triangles_, triangles.data(), triangles.size_bytes(),
                       cudaMemcpyHostToDevice));
    id_ = wp_mesh_create_device(
        wp_cuda_context_get_current(),
        wp::array_t<wp::vec3>(reinterpret_cast<wp::vec3 *>(points_),
                              points.size() / 3),
        wp::array_t<wp::vec3>(), wp::array_t<int>(triangles_, triangles.size()),
        points.size() / 3, triangles.size() / 3, 0, BVH_CONSTRUCTOR_LBVH,
        nullptr, 4);
    if (!id_) {
      throw std::runtime_error(wp_get_error_string());
    }
    // Mesh/BVH construction is setup work, complete before using other streams.
    checked(cudaDeviceSynchronize());
  } catch (...) {
    if (id_) {
      wp_mesh_destroy_device(id_);
    }
    cudaFree(triangles_);
    cudaFree(points_);
    throw;
  }
}

NewtonMesh::~NewtonMesh() {
  if (id_) {
    wp_mesh_destroy_device(id_);
  }
  cudaFree(triangles_);
  cudaFree(points_);
}

void newton_complex_contacts(int pairs, const NewtonMesh &a,
                             const NewtonMesh &b, bool triangle_mesh,
                             const double *poses, double margin, int capacity,
                             int *counts, int *status, double *contacts,
                             cudaStream_t stream) {
  if (pairs < 0 || pairs > 1000000 || capacity < 1 || capacity > 128 ||
      !std::isfinite(margin) || margin < 0 || margin >= 1.e9 ||
      !std::isfinite(b.radius()) || b.radius() <= 0) {
    throw std::invalid_argument(
        "Invalid Newton complex query dimensions/margin");
  }
  if (!pairs) {
    return;
  }
  if (!poses || !counts || !status || !contacts) {
    throw std::invalid_argument("Null Newton complex query buffer");
  }
  wp::launch_bounds_t<1> bounds = {
      {static_cast<unsigned>(pairs)}, size_t(pairs), 1};
  newton_complex_cuda_kernel_forward<<<(pairs + 63) / 64, 64, 0, stream>>>(
      bounds, a.id(), b.id(), int(triangle_mesh),
      static_cast<float>(b.radius() * (1 + 1.e-6)),
      b.radius(),
      wp::array_t<wp::float64>(const_cast<double *>(poses), pairs * 14),
      float(margin), capacity, wp::array_t<wp::int32>(counts, pairs),
      wp::array_t<wp::int32>(status, pairs),
      wp::array_t<wp::float64>(contacts, pairs * capacity * 7));
}
} // namespace rapide::collision::newton
