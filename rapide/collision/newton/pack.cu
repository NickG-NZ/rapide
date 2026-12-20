#include "rapide/collision/newton/complex.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rapide::collision::newton {
namespace {
__global__ void pack(int worlds, int capacity, int a, int b, double mu,
                     const int *counts, const double *geometry,
                     gpu::DeviceContact *output) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < worlds * capacity;
       i += blockDim.x * gridDim.x) {
    const int world = i / capacity, slot = i % capacity;
    gpu::DeviceContact contact{};
    if (counts[world] >= 0 && counts[world] <= capacity &&
        slot < counts[world]) {
      const double *g = geometry + i * 7;
      contact = {a, b, {g[1], g[2], g[3]}, {g[4], g[5], g[6]}, g[0], mu};
    }
    output[i] = contact;
  }
}
} // namespace

void pack_newton_contacts(int worlds, int capacity, int a, int b, double mu,
                          const int *counts, const double *geometry,
                          gpu::DeviceContact *contacts, cudaStream_t stream) {
  if (worlds < 1 || worlds > 1000000 || capacity < 1 || capacity > 128 ||
      a < 0 || b < 0 || a == b || !std::isfinite(mu) || mu < 0 || mu > 1e6 ||
      !counts || !geometry || !contacts) {
    throw std::invalid_argument("Invalid Newton contact packing arguments");
  }
  const int blocks = std::min((worlds * capacity + 127) / 128, 65535);
  pack<<<blocks, 128, 0, stream>>>(worlds, capacity, a, b, mu, counts, geometry,
                                   contacts);
}
} // namespace rapide::collision::newton
