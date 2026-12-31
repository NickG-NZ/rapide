#pragma once
#include "rapide/gpu/articulated.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail::articulated {
inline constexpr int tile_size = 12 * 13;

struct Results {
  ArticulatedSolveReport *reports = nullptr;
  Vector *impulses = nullptr;
  int capacity = 0;
};

struct IslandDesc {
  int world = 0;
  int offset = 0;
  int count = 0;
  int min_dof = 0;
};

struct IslandWorkspace {
  const int *dof_node = nullptr;
  const int *tree_dof_offset = nullptr;
  int num_trees = 0;

  int *contact_order = nullptr;
  IslandDesc *islands = nullptr;
  int *buckets[4] = {};
  int *bucket_counts = nullptr; // [0..3]: per-bucket counts, [4]: total islands
  int *uf_scratch = nullptr;    // [worlds * 5 * num_trees] when num_trees > 64
  int capacity = 0;
  int max_islands_per_world = 0;
};

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            const IslandWorkspace &islands, int *failure, cudaStream_t stream);
} // namespace rapide::gpu::detail::articulated
