#include "rapide/gpu/control.hpp"
#include <algorithm>
#include <cuda_runtime.h>

namespace rapide::gpu::detail::control {
namespace {
constexpr int threads = 256;

__device__ void put(float *out, Vector v) {
  out[0] = float(v.x);
  out[1] = float(v.y);
  out[2] = float(v.z);
}

// Compute differences on the authored endpoints in FP64 before narrowing.
__global__ void snapshot(const ObservationSlot *slots, const double *state,
                         std::size_t worlds, int bodies, int joints,
                         float *body_out, float *joint_out) {
  const std::size_t count = worlds * bodies;
  const std::size_t entries = worlds * (bodies > joints ? bodies : joints);
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < entries;
       i += blockDim.x * gridDim.x) {
    const int b = int(i / worlds);
    const std::size_t w = i % worlds;
    const auto &slot = slots[b];
    if (body_out && b < bodies) {
      const auto s = load_state(state, count, i);
      auto *out = body_out + (w * bodies + b) * 13;
      const auto q = s.orientation;
      const auto offset = q.rotate(slot.com);
      const auto spin = q.rotate(s.omega);
      put(out, s.position - offset);
      put(out + 3, {q.x, q.y, q.z});
      out[6] = float(q.w);
      put(out + 7, s.velocity - spin.cross(offset));
      put(out + 10, spin);
    }
    if (!joint_out || b >= joints) continue;
    auto *out = joint_out + 2 * (w * joints + b);
    if (slot.fixed) {
      out[0] = out[1] = 0;
      continue;
    }
    const auto &j = slot.joint;
    const auto a = load_state(state, count, j.a * worlds + w);
    const auto d = load_state(state, count, j.b * worlds + w);
    const auto g = joint_geometry(j, a, d, !j.prismatic);
    const Vector axis = g.qa.rotate({0, 0, 1});
    const auto wa = a.orientation.rotate(a.omega);
    const auto wd = d.orientation.rotate(d.omega);
    if (j.prismatic) {
      const auto va = a.velocity + wa.cross(g.arm_a);
      const auto vd = d.velocity + wd.cross(g.arm_b);
      out[0] = float(dot(axis, g.gap));
      out[1] = float(dot(axis, vd - va) + dot(wa.cross(axis), g.gap));
    } else {
      out[0] = float(g.error.z);
      out[1] = float(dot(axis, wd - wa));
    }
  }
}

__global__ void validate_targets(const float *input, std::size_t count,
                                 int *invalid) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    if (!finite(double(input[i]))) atomicExch(invalid, 1);
  }
}

__global__ void pack_targets(const float *input, std::size_t worlds,
                             std::size_t count, double *out, const int *invalid) {
  if (*invalid) return;
  const auto drives = count / worlds;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    out[i] = input[(i % worlds) * drives + i / worlds];
  }
}

int blocks(std::size_t count) {
  return int(std::min<std::size_t>((count + threads - 1) / threads, 65535));
}
} // namespace

void observe(const ObservationSlot *slots, const double *state, std::size_t worlds,
             int bodies, int joints, float *body_out, float *joint_out,
             cudaStream_t stream) {
  snapshot<<<blocks(worlds * std::max(bodies, joints)), threads, 0, stream>>>(
      slots, state, worlds, bodies, joints, body_out, joint_out);
}

void targets(const float *input, std::size_t worlds, std::size_t count,
             double *output, int *invalid, cudaStream_t stream) {
  validate_targets<<<blocks(count), threads, 0, stream>>>(input, count, invalid);
  pack_targets<<<blocks(count), threads, 0, stream>>>(input, worlds, count, output, invalid);
}
} // namespace rapide::gpu::detail::control
