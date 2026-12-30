#pragma once
#include "rapide/collision/newton/shapes.hpp"
#include "rapide/collision/sphere.hpp"
#include "rapide/gpu/batch.hpp"
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace rapide::collision::newton {

/** Newton shape queries for a batch, with shape poses relative to authored
 *  body origins. Use on the batch's CUDA device. The batch and any hulls
 *  must outlive the query. */
class BatchContacts {
public:
  BatchContacts(const gpu::BatchSimulator &batch, std::vector<Shape> shapes,
                std::span<const ShapePair> pairs, int capacity, double margin)
      : batch_(batch), query_(centered(batch.model(), std::move(shapes)), pairs,
                              batch.model().bodies.size(), batch.world_count(),
                              capacity, margin),
        entries_(batch.model().bodies.size() * batch.world_count() * 7) {
    check(cudaMalloc(reinterpret_cast<void **>(&poses_),
                     entries_ * sizeof(double)));
  }

  ~BatchContacts() { cudaFree(poses_); }

  BatchContacts(const BatchContacts &) = delete;
  BatchContacts &operator=(const BatchContacts &) = delete;

  /** The result is ready for step_with_contacts and valid until the next
   *  call or destruction. No poses or contacts cross the host boundary. */
  gpu::DeviceContactBatch detect() {
    batch_.copy_poses_to_device(poses_, entries_);
    query_.collide(poses_);
    // The solver consumes contacts on its own nonblocking stream.
    check(cudaStreamSynchronize(nullptr));
    return query_.contacts();
  }

  /** Same-stream asynchronous detection with no host synchronization.
   *  Safe for CUDA stream capture when called on the simulator's stream. */
  gpu::DeviceContactBatch detect_async(cudaStream_t stream) {
    batch_.copy_poses_to_device_async(poses_, entries_, stream);
    query_.collide(poses_, stream);
    return query_.contacts();
  }

private:
  static std::vector<Shape> centered(const Model &model,
                                     std::vector<Shape> shapes) {
    // BatchSimulator exports COM poses, including the body's orientation.
    for (auto &shape : shapes) {
      shape.pose.position -= model.bodies.at(shape.body).com;
    }
    return shapes;
  }

  static void check(cudaError_t error) {
    if (error != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(error));
    }
  }

  const gpu::BatchSimulator &batch_;
  ShapeContacts query_;
  std::size_t entries_;
  double *poses_ = nullptr;
};

/** Pair each sphere with the world plane at z=0. An empty set disables
 *  contact processing for the batch. */
inline std::unique_ptr<BatchContacts>
ground_contacts(const gpu::BatchSimulator &batch,
                std::span<const Sphere> spheres, double margin,
                double friction) {
  if (spheres.empty()) {
    return nullptr;
  }
  if (spheres.size() > ShapeContacts::max_capacity) {
    throw std::invalid_argument("Too many sphere-plane pairs for Newton");
  }
  const auto &bodies = batch.model().bodies;
  std::vector<Shape> shapes{{ShapeType::Plane, 0, {}}};
  std::vector<ShapePair> pairs;
  for (const auto &s : spheres) {
    if (s.body <= 0 || std::size_t(s.body) >= bodies.size() ||
        !bodies[s.body].dynamic()) {
      throw std::invalid_argument("Ground contact needs a dynamic body");
    }
    pairs.push_back({0, int(shapes.size()), friction});
    shapes.push_back({ShapeType::Sphere, s.body, {s.center}, {s.radius, 0, 0}});
  }
  // Newton emits at most one contact per sphere-plane pair.
  return std::make_unique<BatchContacts>(batch, std::move(shapes), pairs,
                                         int(pairs.size()), margin);
}
} // namespace rapide::collision::newton
