#include "rapide/collision/newton/shapes_kernels.hpp"
#include <algorithm>

namespace rapide::collision::newton::detail {
namespace {
// One thread per world keeps the contact order fixed: pair order, then the
// order Newton wrote the points of each pair.
__global__ void pack(ShapeBuffers b) {
  for (int world = blockIdx.x * blockDim.x + threadIdx.x; world < b.worlds;
       world += blockDim.x * gridDim.x) {
    gpu::DeviceContact *output = b.contacts + size_t(world) * b.capacity;
    int count = 0, status = 0;
    for (int pair = 0; pair < b.pairs; ++pair) {
      const size_t query = size_t(world) * b.pairs + pair;
      if (b.pair_status[query] > status) {
        status = b.pair_status[query];
      }
      const int a = b.body[b.pair[pair * 2]], c = b.body[b.pair[pair * 2 + 1]];
      for (int slot = 0; slot < b.pair_counts[query]; ++slot) {
        if (count == b.capacity) {
          status = status ? status : 1;
          break;
        }
        const double *g = b.geometry + (query * pair_slots + slot) * 7;
        output[count++] = {a,          c,    {g[1], g[2], g[3]},
                           {g[4], g[5], g[6]}, g[0], b.friction[pair]};
      }
    }
    if (status) {
      count = 0;
    }
    for (int slot = count; slot < b.capacity; ++slot) {
      output[slot] = gpu::DeviceContact{};
    }
    b.counts[world] = count;
    b.status[world] = status;
  }
}
} // namespace

void launch_shape_packing(const ShapeBuffers &buffers, cudaStream_t stream) {
  const int blocks = std::min((buffers.worlds + 127) / 128, 65535);
  pack<<<blocks, 128, 0, stream>>>(buffers);
}
} // namespace rapide::collision::newton::detail
