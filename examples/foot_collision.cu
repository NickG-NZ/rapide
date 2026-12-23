#include "examples/foot_collision.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace rapide::examples {
namespace {
__global__ void sphere_plane(FootLayout layout, const double *poses, int worlds,
                             gpu::DeviceContact *contacts, int *counts,
                             int *status) {
  using namespace gpu::detail;
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w >= worlds) {
    return;
  }
  int n = 0;
  status[w] = 0;
  const int samples = layout.dense_every > 1 && w % layout.dense_every
                          ? 8
                          : layout.count;
  for (int i = 0; i < samples; ++i) {
    const auto s = layout.spheres[i];
    const double *p =
        poses + 14 * ((s.slot / 2) * worlds + w) + 7 * (s.slot % 2);
    const Quaternion q{p[6], p[3], p[4], p[5]};
    const auto point = Vector{p[0], p[1], p[2] - s.radius} + q.rotate(s.offset);
    if (!finite(point)) {
      status[w] = 1;
    } else if (point.z <= layout.margin) {
      contacts[w * layout.count + n++] = {0,         s.body,  point,
                                          {0, 0, 1}, point.z, layout.friction};
    }
  }
  counts[w] = n;
}
} // namespace

void detect_feet(FootLayout layout, const double *poses, int worlds,
                 gpu::DeviceContact *contacts, int *counts, int *status) {
  sphere_plane<<<(worlds + 127) / 128, 128>>>(layout, poses, worlds, contacts,
                                              counts, status);
  if (const auto error = cudaStreamSynchronize(nullptr); error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}
} // namespace rapide::examples
