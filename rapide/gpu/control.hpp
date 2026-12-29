#pragma once
#include "rapide/gpu/joints.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail::control {
// Body and joint indices are independent. A thread can gather both at the
// same index, including on a loop where there is no unique parent joint.
struct ObservationSlot {
  Vector com{};
  JointRow joint{};
  bool fixed = false;
};

void observe(const ObservationSlot *slots, const double *state, std::size_t worlds,
             int bodies, int joints, float *body_out, float *joint_out,
             cudaStream_t stream);
void targets(const float *input, std::size_t worlds, std::size_t count,
             double *output, int *invalid, cudaStream_t stream);
} // namespace rapide::gpu::detail::control
