#pragma once
#include "rapide/gpu/contacts.hpp"
#include <cstdint>
#include <cuda_runtime_api.h>

namespace rapide::collision::newton::detail {
// Layouts shared with generate_shapes.py.
inline constexpr int shape_stride = 16, pair_slots = 6;

struct ShapeBuffers {
  int shapes = 0, pairs = 0, bodies = 0, worlds = 0, capacity = 0;
  float margin = 0;
  int *type = nullptr, *body = nullptr, *pair = nullptr;
  std::uint64_t *mesh = nullptr;
  double *data = nullptr, *friction = nullptr;
  // One entry per world and pair, then the packed result per world.
  int *pair_counts = nullptr, *pair_status = nullptr;
  double *geometry = nullptr;
  gpu::DeviceContact *contacts = nullptr;
  int *counts = nullptr, *status = nullptr;
};

void launch_shape_queries(const ShapeBuffers &buffers, const double *poses,
                          cudaStream_t stream);
void launch_shape_packing(const ShapeBuffers &buffers, cudaStream_t stream);
} // namespace rapide::collision::newton::detail
