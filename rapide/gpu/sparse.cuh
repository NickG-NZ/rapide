// Included inside rapide::gpu::detail in kernels.cu.
// One copy of each physical coefficient. Fill entries start at zero because
// the two rows have no moving endpoint in common.
__global__ void assemble_sparse(const BodyProperties *bodies,
                                const JointRow *joints, int rows,
                                std::size_t worlds, JointWorkspace ws) {
  const auto stride = std::size_t(blockDim.x) * gridDim.x;
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < worlds * ws.pair_count; i += stride) {
    const int pair = ws.pairs[i % ws.pair_count];
    const int a = pair % max_joint_rows, b = pair / max_joint_rows;
    const auto offset = (i / ws.pair_count) * rows;
    ws.matrix[i] = delassus(joints[a], ws.rows[offset + a], joints[b],
                            ws.rows[offset + b], bodies);
  }
}

// One warp owns a world. Lanes stride over sparse entries rather than owning
// rows, so any column may span more than 32 rows. Factors and RHS use the
// symbolic ordering, with body-facing vectors indexed in original row order.
template <bool use_scratch>
__global__ void solve_sparse(int rows, JointSolverOptions options,
                             JointWorkspace ws, int *failure) {
  extern __shared__ double storage[];
  const auto world = std::size_t(blockIdx.x);
  const auto offset = world * rows;
  const auto base = world * ws.pair_count;
  const int lane = threadIdx.x;
  const auto plan = ws.sparse;
  auto *scale = storage;
  auto *factor = use_scratch ? plan.scratch + base + offset : scale + rows;
  auto *rhs = factor + ws.pair_count;
  bool valid = true;
  for (int r = lane; r < rows; r += 32) {
    scale[r] = ws.scale[offset + r];
    rhs[r] = ws.rhs[offset + r] * scale[r];
    valid &= finite(scale[r]) && scale[r] > 0 && finite(rhs[r]);
  }
  __syncwarp();
  for (int i = lane; i < ws.pair_count; i += 32) {
    const int pair = ws.pairs[i];
    factor[i] = ws.matrix[base + i] * scale[pair % max_joint_rows] *
                scale[pair / max_joint_rows];
  }
  __syncwarp();

  int rank = 0;
  for (int k = 0; k < plan.wave_count; ++k) {
    const auto wave = plan.waves[k];
    bool keep = false;
    if (lane < max_branches) {
      const auto col = plan.columns[k * max_branches + lane];
      if (col.end) {
        const double pivot = factor[col.first];
        keep = pivot > options.rank_threshold;
        valid &= finite(pivot) && pivot >= -options.rank_threshold;
        factor[col.first] = keep ? 1 / pivot : 0;
      }
    }
    rank += __popc(__ballot_sync(0xffffffffu, keep));
    __syncwarp();
    // All targets in a wave are distinct. The pivot columns and their
    // RHS entries stay read-only until the next wave.
#pragma unroll 2
    for (int i = wave.begin + lane; i < wave.end; i += 32) {
      const auto u = plan.updates[i];
      factor[u.target] -= (factor[u.left] * factor[u.inverse]) * factor[u.right];
    }
    __syncwarp();
  }

  // Back substitution reverses the wave order. Each eight-lane group
  // reduces a single column, striding over longer columns as needed.
  constexpr int width = 32 / max_branches;
  const int group = lane / width, local = lane % width;
  const unsigned mask = ((1u << width) - 1) << (group * width);
  for (int k = plan.wave_count - 1; k >= 0; --k) {
    const auto col = plan.columns[k * max_branches + group];
    if (col.end) {
      double sum = 0;
      for (int i = col.first + 1 + local; i < col.end; i += width) {
        sum += factor[i] * rhs[ws.pairs[i] % max_joint_rows];
      }
      for (int shift = width / 2; shift; shift /= 2) {
        sum += __shfl_down_sync(mask, sum, shift, width);
      }
      if (local == 0) {
        rhs[col.row] = (rhs[col.row] - sum) * factor[col.first];
      }
    }
    __syncwarp();
  }

  auto &report = ws.reports[world];
  for (int r = lane; r < rows; r += 32) {
    rhs[r] *= scale[r];
    ws.impulses[offset + r] = rhs[r];
    report.impulses[r] = rhs[r];
    valid &= finite(rhs[r]);
  }
  __syncwarp();
  // Check original, unscaled physical equations, including skipped pivots.
  double error = 0;
  for (int r = lane; r < rows; r += 32) {
    double residual = -ws.rhs[offset + r];
    for (int i = plan.offsets[r]; i < plan.offsets[r + 1]; ++i) {
      const auto t = plan.terms[i];
      residual += ws.matrix[base + t.slot] * rhs[t.other];
    }
    valid &= finite(residual);
    error = fmax(error, fabs(residual));
  }
  const bool accepted = __all_sync(0xffffffffu, valid);
  error = warp_max(error);
  if (lane == 0) {
    report.rank = rank;
    report.iterations = 0;
    report.used_fallback = false;
    report.stabilization_error = error;
    if (!accepted || error > options.velocity_tolerance) {
      atomicExch(failure, 1);
    }
  }
}

static void launch_sparse(int rows, std::size_t worlds, JointSolverOptions options,
                          JointWorkspace ws, int *failure, cudaStream_t stream) {
  // Select the address space at launch so that the common path uses
  // shared-memory instructions throughout elimination and substitution.
  if (ws.sparse.scratch) {
    solve_sparse<true><<<worlds, 32, rows * sizeof(double), stream>>>(
        rows, options, ws, failure);
  } else {
    const int doubles = 2 * rows + ws.pair_count;
    solve_sparse<false><<<worlds, 32, doubles * sizeof(double), stream>>>(
        rows, options, ws, failure);
  }
}
