#pragma once
#include "rapide/gpu/articulated.hpp"
#include <cuda_runtime_api.h>

namespace rapide::gpu::detail::articulated {
inline constexpr int tile_size = 12 * 13;
inline constexpr int wide_newton_blocks = 512;
inline constexpr std::size_t wide_newton_stride = 96 * 96 + 96 * 97 / 2;

struct WarmKey {
  int a = -1;
  int b = -1;
  float px = 0;
  float py = 0;
  float pz = 0;
  int pad = 0;
};

struct Results {
  ArticulatedSolveReport *reports = nullptr;
  Vector *impulses = nullptr;
  WarmKey *keys = nullptr;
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
  const int *tree_body_offset = nullptr;
  const int *tree_bodies = nullptr;
  int num_trees = 0;

  int *contact_order = nullptr;
  IslandDesc *islands = nullptr;
  int *buckets[4] = {};
  int *hard_buckets[3] = {};
  // [0..3]: per-bucket counts, [4]: total islands,
  // [5]: hard block48 count, [6]: hard block96 count, [7]: hard bucket-3 count.
  int *bucket_counts = nullptr;
  int *uf_scratch = nullptr; // [worlds * 7 * num_trees] when num_trees > 64
  // Per-block global scratch [wide_newton_blocks * wide_newton_stride] doubles
  // for block96 dense Gauss-Jordan + LM Newton when J + J'J exceeds shared mem.
  double *wide_newton = nullptr;
  // Persistent per-(world, tree) equilibrium sleep state (allocated lazily
  // when ContactSolverOptions::enable_sleeping is enabled).
  unsigned char *tree_awake = nullptr;
  unsigned char *tree_still = nullptr;
  int *tree_sleep_contacts = nullptr;
  int capacity = 0;
  int max_islands_per_world = 0;
};

struct LaunchOptions {
  // Optional per-world mask [worlds]: when non-null, only nonzero worlds run.
  const int *only = nullptr;
  // Optional device scalar guard [1]: when non-null and *only_any == 0, every
  // kernel exits immediately without touching per-world buffers (for CUDA
  // Graph conditional FP64 fallback).
  const int *only_any = nullptr;
  // Optional per-world failure flags [worlds]: set to 1 on any world failure.
  int *world_failed = nullptr;
  // Allow ContactSolverOptions::fallback_tolerance on definitive passes.
  bool allow_fallback_tol = true;
  // Mark succeeded worlds in this pass with ArticulatedSolveReport::used_fallback.
  bool mark_used_fallback = false;
  // Precomputed max contacts/island for block96 (configured outside capture).
  int wide_limit = 32;
};

int configure_wide_limit(int device, bool fp32);

void check_drive_limits(const Node *nodes, const HingeDrive *drives,
                        int bodies, std::size_t worlds, const double *current,
                        const double *candidate, double dt, const int *only,
                        const int *world_failed, Results scratch,
                        int *changed_worlds, int *changed_count,
                        bool single_flip, cudaStream_t stream);

template <class Real>
void launch(StepT<Real> step, DeviceContactBatch contacts,
            ContactSolverOptions options, Results scratch, Results previous,
            int dofs, const int *levels, int depth, Real *matrix,
            const IslandWorkspace &islands, int *failure, cudaStream_t stream,
            LaunchOptions launch_opts = {});
} // namespace rapide::gpu::detail::articulated
