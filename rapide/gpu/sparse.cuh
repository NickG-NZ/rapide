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
__global__ void solve_sparse(int rows, JointSolverOptions options,
                             JointWorkspace ws, int *failure) {
  extern __shared__ double storage[];
  const auto world = std::size_t(blockIdx.x);
  const auto offset = world * rows;
  const auto base = world * ws.pair_count;
  const int lane = threadIdx.x;
  const auto plan = ws.sparse;
  auto *rhs = storage;
  auto *scale = rhs + rows;
  auto *factor = plan.scratch ? plan.scratch + base : scale + rows;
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
  for (int k = 0; k < rows; ++k) {
    const auto col = plan.columns[k];
    const double pivot = factor[col.first];
    const bool keep = pivot > options.rank_threshold;
    valid &= finite(pivot) && pivot >= -options.rank_threshold;
    rank += keep;
    if (keep) {
      const double inv = 1 / pivot;
      const int row = ws.pairs[col.first] % max_joint_rows;
      const double y = rhs[row] * inv;
      // Targets are distinct for a given pivot. Keep off-diagonal
      // column entries intact for back substitution.
      for (int i = col.first + 1 + lane; i < col.end; i += 32) {
        rhs[ws.pairs[i] % max_joint_rows] -= factor[i] * y;
      }
      for (int i = col.update_begin + lane; i < col.update_end; i += 32) {
        const auto u = plan.updates[i];
        factor[u.target] -= (factor[u.left] * inv) * factor[u.right];
      }
      // Only the diagonal is overwritten. Keep its reciprocal for
      // back substitution so each accepted pivot needs one division.
      __syncwarp();
      if (lane == 0) {
        factor[col.first] = inv;
      }
    } else if (lane == 0) {
      factor[col.first] = 0;
    }
    __syncwarp();
  }
  for (int k = rows - 1; k >= 0; --k) {
    const auto col = plan.columns[k];
    double sum = 0;
    for (int i = col.first + 1 + lane; i < col.end; i += 32) {
      sum += factor[i] * rhs[ws.pairs[i] % max_joint_rows];
    }
    for (int shift = 16; shift; shift >>= 1) {
      sum += __shfl_down_sync(0xffffffffu, sum, shift);
    }
    if (lane == 0) {
      const int row = ws.pairs[col.first] % max_joint_rows;
      rhs[row] = (rhs[row] - sum) * factor[col.first];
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
  const int doubles = 2 * rows + (ws.sparse.scratch ? 0 : ws.pair_count);
  solve_sparse<<<worlds, 32, doubles * sizeof(double), stream>>>(
      rows, options, ws, failure);
}
