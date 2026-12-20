#include "aot.h"
#include "rapide/collision/newton/bridge.hpp"
#include "newton_generated.cu"
#include <cmath>
#include <stdexcept>
#undef float
#undef int

namespace rapide::collision::newton {
void newton_contacts(int pairs, const int *kinds, const double *geometry,
                     double margin, int *counts, double *contacts,
                     cudaStream_t stream) {
  if (pairs < 0 || pairs > 1000000 || !std::isfinite(margin) || margin < 0 ||
      margin >= 1.e9) {
    throw std::invalid_argument("Invalid Newton query count or margin");
  }
  if (!pairs) {
    return;
  }
  if (!kinds || !geometry || !counts || !contacts) {
    throw std::invalid_argument("Null Newton query buffer");
  }
  wp::launch_bounds_t<1> bounds = {{static_cast<unsigned>(pairs)}, size_t(pairs), 1};
  newton_contacts_cuda_kernel_forward<<<(pairs + 127) / 128, 128, 0, stream>>>(
      bounds, wp::array_t<wp::int32>(const_cast<int *>(kinds), pairs),
      wp::array_t<wp::float64>(const_cast<double *>(geometry), pairs * 16),
      float(margin), wp::array_t<wp::int32>(counts, pairs),
      wp::array_t<wp::float64>(contacts, pairs * 28));
}
} // namespace rapide::collision::newton
