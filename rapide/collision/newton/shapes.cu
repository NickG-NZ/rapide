#include "aot.h"
#include "rapide/collision/newton/shapes_kernels.hpp"

// Keep generated cast macros out of standard-library and Warp headers.
#include "newton_shapes_generated.cu"
#undef float
#undef int

namespace rapide::collision::newton::detail {
void launch_shape_queries(const ShapeBuffers &b, const double *poses,
                          cudaStream_t stream) {
  const size_t queries = size_t(b.worlds) * b.pairs;
  wp::launch_bounds_t<1> bounds = {{static_cast<unsigned>(queries)}, queries,
                                   1};
  newton_shapes_cuda_kernel_forward<<<(queries + 63) / 64, 64, 0, stream>>>(
      bounds, b.pairs, b.bodies, wp::array_t<wp::int32>(b.type, b.shapes),
      wp::array_t<wp::int32>(b.body, b.shapes),
      wp::array_t<wp::uint64>(b.mesh, b.shapes),
      wp::array_t<wp::float64>(b.data, b.shapes * shape_stride),
      wp::array_t<wp::int32>(b.pair, b.pairs * 2),
      wp::array_t<wp::float64>(const_cast<double *>(poses),
                               b.worlds * b.bodies * 7),
      b.margin, wp::array_t<wp::int32>(b.pair_counts, queries),
      wp::array_t<wp::int32>(b.pair_status, queries),
      wp::array_t<wp::float64>(b.geometry, queries * pair_slots * 7));
}
} // namespace rapide::collision::newton::detail
