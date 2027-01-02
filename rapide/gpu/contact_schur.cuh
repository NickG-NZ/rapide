// Rebuild the dense matrix for full ADMM. The structural zeros within
// the joint block were cleared when reserving the contact workspace.
__device__ void expand_joints(int nb, JointWorkspace jw, ContactWorkspace ws,
                              int *failure) {
  const auto world = std::size_t(blockIdx.x);
  double *h = ws.matrix + world * ws.stride * ws.stride;
  bool valid = true;
  for (int i = threadIdx.x; i < jw.pair_count; i += blockDim.x) {
    const int pair = jw.pairs[i];
    const int r = pair % max_joint_rows, c = pair / max_joint_rows;
    const double v = jw.matrix[world * jw.pair_count + i];
    h[r * ws.stride + c] = h[c * ws.stride + r] = v;
    valid &= finite(v);
  }
  if (!__all_sync(full_warp, valid)) {
    if (threadIdx.x == 0) {
      ws.reports[world].status = 2;
      atomicExch(failure, 1);
    }
    return;
  }
  // Dense ADMM needs explicit zeros, even where an earlier contact used
  // the same slot on another body.
  const int m = ws.reports[world].rows - nb;
  for (int i = threadIdx.x; i < nb * m; i += blockDim.x) {
    const int r = nb + i / nb, c = i % nb;
    const auto span = ws.ids[world * ws.stride + r];
    if (c < span.first || c >= span.end) {
      h[r * ws.stride + c] = 0.;
    }
    h[c * ws.stride + r] = h[r * ws.stride + c];
  }
}

// If every column of B touches one of at most two hinges, write
// B = E W. E selects their rows and W holds the coefficients. Only one
// solve per row of those hinges is needed for A^-1 E regardless of the
// point count.
struct HingeBasis {
  static constexpr int width = hinge_rows;
  static constexpr int columns = 2 * width;
  int first, second;
  bool active;

  __device__ int row(int column) const {
    return (column < width ? first : second) + column % width;
  }

  // A single hinge uses just the first half, even if both bases coincide.
  __device__ int offset(int start) const { return start == first ? 0 : width; }
};

// The compact path keeps the factor and every basis column in shared memory.
__host__ __device__ inline bool basis_fits(const JointWorkspace &jw) {
  const int nb = jw.joint_count * hinge_rows;
  return !wide_joints || jw.pair_count + nb * (HingeBasis::columns + 1) <= 6144;
}

// Mechanisms too large for 32 response columns in 48 KiB take fewer at a
// time. When even eight do not fit beside the factor, read it from global
// memory.
struct ResponseTile {
  int columns;
  bool global;
};
__host__ __device__ inline ResponseTile tile_layout(int nb, const JointWorkspace &jw) {
  const int beside = (6144 - jw.pair_count) / nb - 1;
  return beside >= 8 ? ResponseTile{beside < 32 ? beside : 32, false}
                     : ResponseTile{6144 / nb - 1 < 32 ? 6144 / nb - 1 : 32, true};
}

// All warps see the same immutable contact spans. Recompute this choice
// in recovery so the compact and general paths need no extra global state.
__device__ HingeBasis contact_basis(const JointWorkspace &jw,
                                    const ContactEndpoints *spans, int m,
                                    bool allow_small = false) {
  // The intermediate E' A^-1 E W must fit in the retired factor buffer.
  if (!basis_fits(jw) || !jw.revolute_only || m <= 0 ||
      (!allow_small && m <= HingeBasis::columns) ||
      jw.pair_count < HingeBasis::columns * m) {
    return {};
  }
  const int k = threadIdx.x % warp_rows;
  const int first = spans[0].first;
  int second = first;
  for (int start = 0; start < m; start += warp_rows) {
    const auto span = spans[start + k < m ? start + k : 0];
    if (second == first) {
      const auto other = __ballot_sync(full_warp, span.first != first);
      second = __shfl_sync(full_warp, span.first, other ? __ffs(other) - 1 : 0);
    }
    if (!__all_sync(full_warp,
                    span.end == span.first + HingeBasis::width &&
                        (span.first == first || span.first == second))) {
      return {};
    }
  }
  return {first, second, true};
}

// Factor without reserving shared storage for the response columns.
// Each resident warp works on a different world. The second kernel
// reuses the same scratch range once it has loaded the factor.
template <class Scalar>
__global__ void factor_contact_joints(int nb, JointWorkspace jw,
                                      ContactWorkspace ws, int *failure,
                                      int limit = reduced_rows,
                                      bool allow_cold = false) {
  extern __shared__ double storage[];
  auto *factor = reinterpret_cast<Scalar *>(storage);
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  const int lane = threadIdx.x;
  constexpr bool mixed = std::is_same_v<Scalar, float>;
  if (report.used_mixed_precision || (report.status && !report.used_fallback)) {
    return;
  }
  if constexpr (mixed) {
    if (!allow_cold && !matching_history(ws, world, report)) {
      return;
    }
    // The 25/30-row predictor projects through a compact hinge basis.
    // Flight needs just the factored free RHS. Other layouts go directly
    // to the regular pass, including changes that preserve the row count.
    const int m = report.rows - nb;
    if (m > warp_rows) {
      return;
    }
    if (jw.sparse.serial_rows == serial_long && m &&
        !contact_basis(jw, ws.ids + base + nb, m, true).active) {
      return;
    }
  } else if (report.status) {
    // A numerical rejection has not touched the physical matrix or RHS.
    // An invalid input (status 1) must never be retried.
    __syncwarp();
    if (!lane) {
      report.status = 0;
      report.eliminated_joints = false;
    }
  }
  if constexpr (!mixed) {
    // Linked robots solve their contacts together, outside this workspace.
    if (report.rows - nb > (ws.coupled && ws.coupled[world] ? lanes : limit)) {
      expand_joints(nb, jw, ws, failure);
      return;
    }
  }
  // Validate packed entries during the existing load. The full solver
  // checks them during expansion, including when a pivot is rejected.
  bool valid = true;
  auto *matrix = jw.matrix + world * jw.pair_count;
  for (int i = lane; i < jw.pair_count; i += warp_rows) {
    if (!jw.refinement.angular) {
      factor[i] = Scalar(matrix[i]);
    } else if constexpr (mixed) {
      factor[i] = reinterpret_cast<const float *>(matrix)[i];
    } else {
      // Reconstruct only cold or rejected worlds. Retain the original
      // row scales shared with the contact border and the physical RHS.
      const auto pair = jw.sparse.couplings[i];
      const auto *jac = jw.refinement.angular + 2 * nb * world;
      const auto *scale = ws.scale + base;
      const double w = hinge_entry(jw, jac, nb, pair, world);
      factor[i] = matrix[i] =
          scale[pair.p % max_joint_rows] * scale[pair.q % max_joint_rows] * w;
    }
    valid &= finite(factor[i]);
  }
  const auto *rhs = mixed ? ws.impulses : ws.rhs;
  for (int i = lane; i < nb; i += warp_rows) {
    factor[jw.pair_count + i] = Scalar(rhs[base + i]);
    valid &= finite(factor[jw.pair_count + i]);
  }
  __syncwarp();
  // As in the mixed joint-only solver, leave small pivots to FP64.
  constexpr Scalar cutoff = mixed ? Scalar(1e-4) : Scalar(1e-10);
  auto tail = jw.sparse;
  int rank = 0;
  if (tail.branch_groups) {
    rank = factor_branches(tail, factor, factor + jw.pair_count, cutoff, valid);
    const int skip = tail.branch_groups * panel_rows;
    tail.wave_count -= skip;
    tail.waves += skip;
    tail.columns += skip * max_branches;
  }
  rank += factor_sparse(tail, factor, cutoff, valid);
  // Closed loops repeat joint equations. Dropping the repeats does not change
  // the response to contacts, and linked robots have no other solver here.
  const bool redundant = !mixed && ws.coupled && ws.coupled[world];
  if (!__all_sync(full_warp, valid && (rank == nb || redundant))) {
    if constexpr (mixed) {
      if (!lane) {
        report.status = 2;
        report.used_fallback = true;
      }
    } else {
      expand_joints(nb, jw, ws, failure);
    }
    return;
  }
  for (int i = lane; i < jw.pair_count + nb; i += warp_rows) {
    ws.factor[base * ws.stride + i] = factor[i];
  }
  if (lane == 0) {
    report.eliminated_joints = true;
  }
}

// Column k retains the diagonal, the common external rows and the
// remaining panel rows. Its packed length decreases by one each time.
__device__ __forceinline__ int panel_start(SparseColumn head, int k) {
  return head.first + k * (head.end - head.first) - k * (k - 1) / 2;
}

// One lane owns a right hand side. Keep the five values in registers
// across the triangular solve. The scalar ordering within each sum is
// important for redundant contact systems.
template <bool backward, class Scalar>
__device__ __forceinline__ void
substitute_panel(SparseColumn head, const Scalar *factor, const int *pairs,
                 Scalar *column, int pitch) {
  const int count = head.end - head.first - panel_rows;
  const int prefix = head.prefix;
  Scalar y[panel_rows];
  bool loaded = false;
#pragma unroll
  for (int k = 0; k < panel_rows; ++k) {
    y[k] = column[(head.row + k) * pitch];
    loaded |= y[k] != 0.;
  }
  if (!backward && !loaded) {
    return;
  }
  // Back substitution consumes lower-numbered external targets first.
  if constexpr (backward) {
    for (int i = 0; i < prefix; ++i) {
      const int r = pairs[head.first + 1 + i] % max_joint_rows;
      const Scalar v = column[r * pitch];
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        y[k] -= factor[panel_start(head, k) + 1 + i] * v;
      }
    }
  }
#pragma unroll
  for (int step = 0; step < panel_rows; ++step) {
    const int k = backward ? panel_rows - 1 - step : step;
    const int first = panel_start(head, k);
    if constexpr (!backward) {
      // Store the unscaled intermediate for the reverse sweep.
      column[(head.row + k) * pitch] = y[k];
      y[k] *= factor[first];
    }
#pragma unroll
    for (int j = k + 1; j < panel_rows; ++j) {
      const Scalar a = factor[first + prefix + j - k];
      if constexpr (backward) {
        y[k] -= a * y[j];
      } else {
        y[j] -= a * y[k];
      }
    }
    if constexpr (backward) {
#pragma unroll 5
      for (int i = prefix; i < count; ++i) {
        const int r = pairs[head.first + panel_rows + i] % max_joint_rows;
        y[k] -= factor[first + panel_rows - k + i] * column[r * pitch];
      }
      y[k] *= factor[first];
      column[(head.row + k) * pitch] = y[k];
    }
  }
  if constexpr (!backward) {
    // Read and write each external row just once for all five pivots.
#pragma unroll 5
    for (int i = 0; i < count; ++i) {
      const int offset = i < prefix ? 1 : panel_rows;
      const int r = pairs[head.first + offset + i] % max_joint_rows;
      Scalar v = column[r * pitch];
#pragma unroll
      for (int k = 0; k < panel_rows; ++k) {
        const int slot =
            panel_start(head, k) + (i < prefix ? 1 : panel_rows - k) + i;
        v -= factor[slot] * y[k];
      }
      column[r * pitch] = v;
    }
  }
}

// Advance the first pivots of a packed lower triangle. Keep the unscaled
// values for reverse substitution. Each target sees the same sequence
// of multiply-subtracts as in the individual panels.
template <int pivots, int rows, class Scalar>
__device__ __forceinline__ void forward_triangle(const Scalar *factor,
                                                 Scalar *y) {
#pragma unroll
  for (int i = 0; i < pivots; ++i) {
    const int first = i * rows - i * (i - 1) / 2;
    const Scalar v = y[i] * factor[first];
#pragma unroll
    for (int j = i + 1; j < rows; ++j) {
      y[j] -= factor[first + j - i] * v;
    }
  }
}

// One lane owns a response through the entire serial part. The planner
// verified the order of the packed factor, including any fill entries.
template <int rows, class Scalar>
__device__ __forceinline__ void forward_serial(const SparseColumn *tail,
                                              const Scalar *factor,
                                              Scalar *column, int pitch) {
  Scalar y[rows];
#pragma unroll
  for (int i = 0; i < rows; i += panel_rows) {
    const int row = tail[i * max_branches].row;
#pragma unroll
    for (int j = 0; j < panel_rows; ++j) {
      y[i + j] = column[(row + j) * pitch];
    }
  }
  if constexpr (rows == serial_long) {
    // Two triangles share the middle panel. The pivots of the first two
    // hinges update it and the second triangle consumes it exactly once.
    constexpr int pair = 2 * panel_rows, triple = 3 * panel_rows;
    forward_triangle<pair, triple>(factor + tail->first, y);
    forward_triangle<triple, triple>(factor + tail[pair * max_branches].first,
                                     y + pair);
  } else {
    static_assert(rows == serial_short);
    forward_triangle<serial_short, serial_short>(factor + tail->first, y);
  }
#pragma unroll
  for (int i = 0; i < rows; i += panel_rows) {
    const int row = tail[i * max_branches].row;
#pragma unroll
    for (int j = 0; j < panel_rows; ++j) {
      column[(row + j) * pitch] = y[i + j];
    }
  }
}

constexpr int cache_limit = 1536;

// Only use the deferred layout for verified serial tails and one tile.
// Recovery caches the entire factor before reusing that space to verify
// the original joint matrix. Both launches must choose the same layout.
bool defer_substitution(int nb, const JointWorkspace &jw,
                        const ContactWorkspace &ws,
                        const ContactSolverOptions &options = {}) {
  return nb > warp_rows &&
         (ws.prefer_deferred || use_mixed_contact_solver(ws, options)) &&
         jw.sparse.forward_paths &&
         (jw.sparse.serial_rows == serial_short ||
          jw.sparse.serial_rows == serial_long) &&
         ws.stride - nb <= warp_rows && jw.pair_count <= cache_limit;
}

// Each tile has up to one warp of right-hand sides. When paths is set,
// stop after forward substitution and record each column's support.
template <bool cache_rows, bool compact, bool panels, int serial, class Scalar>
__device__ __forceinline__ void solve_columns(
    int nb, const JointWorkspace &jw, const ContactWorkspace &ws,
    std::size_t base, const double *h, Scalar *factor, int start, int columns,
    HingeBasis basis, HingeMask *paths = nullptr, Scalar *vectors = nullptr) {
  const int stride = ws.stride, lane = threadIdx.x;
  Scalar *b = vectors ? vectors : factor + jw.pair_count;
  Scalar *x = b + nb;
  // Small response sets use half a warp per branch. Synchronization
  // between waves always covers the entire block.
  const int width = panels ? blockDim.x / max_branches : warp_rows;
  const int branch = lane / width, j = lane % width;
  const auto plan = jw.sparse;
  // Both sweeps repeatedly look up the row of each coefficient.
  // Keep just that byte in shared memory when the block has room.
  auto *target = reinterpret_cast<RowIndex *>(x + nb * columns);
  if constexpr (cache_rows) {
    for (int i = lane; i < jw.pair_count; i += blockDim.x) {
      target[i] = jw.pairs[i] % max_joint_rows;
    }
  }
  for (int i = lane; i < nb * columns; i += blockDim.x) {
    const int r = i / columns, c = i % columns;
    if constexpr (compact) {
      x[i] = r == basis.row(c) ? 1. : 0.;
    } else {
      const auto span = ws.ids[base + nb + start + c];
      x[i] = r >= span.first && r < span.end ? h[(nb + start + c) * stride + r]
                                             : 0.;
    }
  }
  __syncthreads();
  constexpr int step = panels ? panel_rows : 1;
  if (panels && (!compact || paths)) {
    // Each contact column has a single owner, so it can follow its own
    // path without waiting for other branches between panels.
    if (lane < columns) {
      auto span = ws.ids[base + nb + start + lane];
      if constexpr (compact) {
        span.first = basis.row(lane);
        span.end = span.first + 1;
      }
      HingeMask support = 0;
      if (span.first < span.end) {
        const int count = nb / panel_rows;
        const int first = span.first / panel_rows;
        const int source = (span.end - 1) / panel_rows == first ? first : count;
        const auto *path = plan.forward_paths + source * count;
        for (int i = 0; i < count; ++i) {
          const auto col = path[i];
          if (!col.end) {
            break;
          }
          support |= (one_hinge << (col.row / panel_rows));
          substitute_panel<false>(col, factor, jw.pairs, x + lane, columns);
        }
      }
      if (paths) {
        for (int k = 0; k < serial; k += panel_rows) {
          const auto *tail = plan.columns + (plan.wave_count - serial) * max_branches;
          const int r = tail[k * max_branches].row;
          support |= (one_hinge << (r / panel_rows));
        }
        paths[lane] = support;
      }
    }
    __syncthreads();
  } else {
    for (int k = 0; k < plan.wave_count - serial; k += step) {
      const auto col = plan.columns[k * max_branches + branch];
      if (col.end && j < columns) {
        if constexpr (panels) {
          substitute_panel<false>(col, factor, jw.pairs, x + j, columns);
        } else {
          const Scalar v = x[col.row * columns + j];
          // Limbs outside the contact path can have an entirely zero column.
          if (v != 0.) {
            const Scalar value = v * factor[col.first];
#pragma unroll 4
            for (int i = col.first + 1; i < col.end; ++i) {
              const int r = cache_rows ? target[i] : jw.pairs[i] % max_joint_rows;
              x[r * columns + j] -= factor[i] * value;
            }
          }
        }
      }
      __syncthreads();
    }
  }
  if constexpr (serial) {
    if (lane < columns) {
      const auto *tail = plan.columns + (plan.wave_count - serial) * max_branches;
      forward_serial<serial>(tail, factor, x + lane, columns);
    }
    __syncthreads();
  }
  if (paths) {
    return;
  }
  // Lane zero handles the free response too at the 32-column limit.
  for (int k = plan.wave_count - step; k >= 0; k -= step) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end) {
      for (int c = j; c < columns + (start == 0); c += width) {
        Scalar *column = c == columns ? b : x + c;
        const int pitch = c == columns ? 1 : columns;
        if constexpr (panels) {
          substitute_panel<true>(col, factor, jw.pairs, column, pitch);
        } else {
          Scalar v = column[col.row * pitch];
#pragma unroll 4
          for (int i = col.first + 1; i < col.end; ++i) {
            const int r = cache_rows ? target[i] : jw.pairs[i] % max_joint_rows;
            v -= factor[i] * column[r * pitch];
          }
          column[col.row * pitch] = v * factor[col.first];
        }
      }
    }
    __syncthreads();
  }
}

// Large contact sets reuse the shared tile, keeping every individual row.
// The factor is loaded before writing any responses into its global storage.
template <bool cache_rows, bool panels, int serial>
__device__ void eliminate_wide_contacts(int nb, int m, const JointWorkspace &jw,
                                        const ContactWorkspace &ws,
                                        std::size_t base, const double *h,
                                        double *factor, double *b,
                                        int width = warp_rows) {
  const int stride = ws.stride, lane = threadIdx.x;
  double *response = ws.factor + base * stride;
  double *x = b + nb;
  // A single warp reads a small system column by column.
  const bool small = m <= warp_rows;
  double *packed = response + nb * stride;
  // The first tile also finishes the free response, even without contacts.
  for (int start = 0; start == 0 || start < m; start += width) {
    const int columns = min(width, m - start);
    solve_columns<cache_rows, false, panels, serial>(
        nb, jw, ws, base, h, factor, start, columns, {}, nullptr, b);
    for (int i = lane; i < nb * columns; i += blockDim.x) {
      const int c = i / nb, r = i % nb;
      response[(start + c) * nb + r] = x[r * columns + c];
    }
    for (int i = lane; i < m * columns; i += blockDim.x) {
      const int row = nb + i / columns, c = i % columns;
      const auto span = ws.ids[base + row];
      double v = h[row * stride + nb + start + c];
      for (int r = span.first; r < span.end; ++r) {
        v -= h[row * stride + r] * x[r * columns + c];
      }
      (small ? packed[(start + c) * m + row - nb]
             : response[row * stride + start + c]) = v;
    }
    __syncthreads();
  }
  // There can be more joint or contact rows than lanes.
  for (int i = lane; i < nb; i += blockDim.x) {
    response[m * nb + i] = b[i];
  }
  for (int i = lane; i < m; i += blockDim.x) {
    const int row = nb + i;
    const auto span = ws.ids[base + row];
    double v = ws.rhs[base + row];
    for (int r = span.first; r < span.end; ++r) {
      v -= h[row * stride + r] * b[r];
    }
    (small ? packed[m * m + i] : response[row * stride + m]) = v;
  }
}

// In scaled coordinates write the system as [ A B ; B' C ]. Form
// C - B' A^-1 B and c - B' A^-1 b across independent branches.
template <bool cache_rows, bool compact, bool panels = false, int serial = 0,
          bool deferred = false, class Scalar = double>
__global__ void eliminate_contacts(int nb, JointWorkspace jw,
                                   ContactWorkspace ws) {
  extern __shared__ double storage[];
  auto *factor = reinterpret_cast<Scalar *>(storage);
  // Reverse the factor kernel's block mapping to favor recently written
  // factors in L2. Worlds are independent of the order blocks execute.
  const std::size_t world = gridDim.x - 1 - blockIdx.x;
  const auto base = world * ws.stride;
  const auto &report = ws.reports[world];
  if (!report.eliminated_joints || report.used_mixed_precision) {
    return;
  }
  const int stride = ws.stride, m = report.rows - nb, lane = threadIdx.x;
  const double *h = ws.matrix + base * stride;
  constexpr bool mixed = std::is_same_v<Scalar, float>;
  static_assert(!mixed || (deferred && (compact == (serial == serial_long))));
  const double *rhs = (mixed ? ws.impulses : ws.rhs) + base;
  Scalar *b = factor + jw.pair_count;
  Scalar *x = b + nb;
  // The 20/24-row predictor uses one column per contact direction.
  const auto basis =
      mixed && !compact
          ? HingeBasis{}
          : contact_basis(jw, ws.ids + base + nb, m, mixed && compact);
  if (compact != basis.active) {
    return;
  }
  const int columns = compact ? HingeBasis::columns : m;
  if constexpr (wide_joints && !compact && !deferred && !cache_rows) {
    if (jw.pair_count + nb * (min(ws.stride - nb, warp_rows) + 1) > 6144) {
      const auto tile = tile_layout(nb, jw);
      double *source = ws.factor + base * stride;
      double *local = storage;
      double *vectors = tile.global ? storage : storage + jw.pair_count;
      if (tile.global) {
        // Responses overwrite the front of this block, never its end.
        local = source + nb * stride - jw.pair_count;
      }
      for (int i = lane; i < jw.pair_count; i += blockDim.x) {
        local[i] = source[i];
      }
      for (int i = lane; i < nb; i += blockDim.x) {
        vectors[i] = source[jw.pair_count + i];
      }
      __syncthreads();
      eliminate_wide_contacts<false, panels, serial>(nb, m, jw, ws, base, h, local, vectors, tile.columns);
      return;
    }
  }
  for (int i = lane; i < jw.pair_count + nb; i += blockDim.x) {
    factor[i] = ws.factor[base * stride + i];
  }
  if constexpr (!compact && !deferred) {
    if (m > warp_rows) {
      // Forward paths omit the serial tail. Use the same plan for every tile.
      eliminate_wide_contacts<cache_rows, panels, serial>(nb, m, jw, ws, base,
                                                         h, factor, factor + jw.pair_count);
      return;
    }
  }
  double *response = ws.factor + base * stride;
  double *gram = nullptr;
  if constexpr (deferred) {
    static_assert(panels && (serial == serial_short || serial == serial_long));
    __shared__ Scalar diagonal[max_joint_rows];
    __shared__ HingeMask paths[warp_rows + 1];
    if constexpr (compact) {
      constexpr int width = HingeBasis::columns;
      __shared__ double values[width * (width + 1)];
      gram = values;
    }
    if (lane == 0) {
      paths[columns] = ~HingeMask(0); // The free RHS can touch any joint.
    }
    solve_columns<false, compact, true, serial>(nb, jw, ws, base, h, factor,
                                               0, columns, basis, paths);
    // With A = L D L', the reduced system needs Y' D^-1 [Y, f]
    // for Y = L^-1 B (or L^-1 E) and f = L^-1 b. Save Y after the
    // unmodified packed factor and f so recovery can solve only once.
    for (int i = lane; i < jw.sparse.wave_count * max_branches; i += blockDim.x) {
      const auto col = jw.sparse.columns[i];
      if (col.end) {
        diagonal[col.row] = factor[col.first];
      }
    }
    // The factor has at most nb*(nb+1)/2 entries. Since nb > 32,
    // factor, f and Y fit below the reduced matrix at nb * stride.
    double *saved = response + jw.pair_count + nb;
    for (int r = lane; r < nb; r += blockDim.x) {
      for (int c = 0; c < columns; ++c) {
        saved[c * nb + r] = x[r * columns + c];
      }
    }
    __syncthreads();
    // One lane per upper-triangle element, then the RHS. Structural
    // zeros outside either column's reachable panels contribute nothing.
    for (int t = lane; t < columns * (columns + 3) / 2; t += blockDim.x) {
      const int c = int((sqrtf(float(8 * t + 1)) - 1.f) * .5f);
      const int r = t - c * (c + 1) / 2;
      const int i = r + c * columns;
      const Scalar *v = c == columns ? b : x + c;
      const int pitch = c == columns ? 1 : columns;
      Scalar sum = 0;
      HingeMask used = paths[r] & paths[c];
      while (used) {
        const int row = ((wide_joints ? __ffsll(used) : __ffs(unsigned(used))) - 1) * panel_rows;
        used &= used - 1;
#pragma unroll
        for (int j = 0; j < panel_rows; ++j) {
          const int k = row + j;
          sum += (x[k * columns + r] * diagonal[k]) * v[k * pitch];
        }
      }
      if constexpr (compact) {
        gram[i] = sum;
        if (r != c && c < columns) {
          gram[r * columns + c] = sum;
        }
      } else {
        double *out = response + nb * stride;
        const double value =
            (c == m ? rhs[nb + r] : h[(nb + r) * stride + nb + c]) - sum;
        out[i] = value;
        if (r != c && c < columns) {
          out[r * m + c] = value;
        }
      }
    }
    if constexpr (!compact) {
      return;
    }
    __syncthreads();
  } else {
    solve_columns<cache_rows, compact, panels, serial>(nb, jw, ws, base, h,
                                                       factor, 0, columns, basis);
    // Pack each response column into nb consecutive doubles, followed by b.
    for (int r = lane; r < nb; r += blockDim.x) {
      response[columns * nb + r] = b[r];
#pragma unroll 5
      for (int c = 0; c < columns; ++c) {
        response[c * nb + r] = x[r * columns + c];
      }
    }
  }
  if constexpr (compact) {
    // Keep both contractions with the contact border in FP64. Rounding
    // the intermediate to float spoils cancellation at redundant points.
    // Even in floats, factor + RHS + X fits this many doubles because
    // pair_count >= 10*m (contact_basis) and nb > 32 >= m.
    for (int i = lane; i < HingeBasis::columns * m; i += blockDim.x) {
      const int t = i / m, c = i % m;
      const int r = basis.row(t);
      const int start = ws.ids[base + nb + c].first;
      const int offset = basis.offset(start);
      double v = 0.;
#pragma unroll
      for (int j = 0; j < HingeBasis::width; ++j) {
        const double a = deferred ? gram[(offset + j) * columns + t]
                                  : x[r * columns + offset + j];
        v += a * h[(nb + c) * stride + start + j];
      }
      storage[i] = v;
    }
    __syncthreads();
  }
  // The deferred Gram product is symmetric. Compute one triangle
  // of the compact projection, then its RHS in the last column.
  constexpr bool triangular = compact && deferred;
  const int entries = triangular ? m * (m + 3) / 2 : m * (m + 1);
  for (int i = lane; i < entries; i += blockDim.x) {
    const int c = triangular ? int((sqrtf(float(8 * i + 1)) - 1.f) * .5f)
                             : i % (m + 1);
    const int row = nb + (triangular ? i - c * (c + 1) / 2 : i / (m + 1));
    double v = c == m ? rhs[row] : h[row * stride + nb + c];
    const auto span = ws.ids[base + row];
    if constexpr (compact) {
      const int t = basis.offset(span.first);
#pragma unroll
      for (int j = 0; j < HingeBasis::width; ++j) {
        const int r = span.first + j;
        const double free = deferred ? gram[columns * columns + t + j] : b[r];
        v -= h[row * stride + r] * (c == m ? free : storage[(t + j) * m + c]);
      }
    } else {
      for (int r = span.first; r < span.end; ++r) {
        v -= h[row * stride + r] * (c == m ? b[r] : x[r * m + c]);
      }
    }
    // Pack the warp solver's columns, including the last column (RHS).
    // Keep larger blocks in the row layout used by the tiled solver.
    if (m <= warp_rows) {
      response[nb * stride + c * m + (row - nb)] = v;
      if (triangular && c < m && row != nb + c) {
        response[nb * stride + (row - nb) * m + c] = v;
      }
    } else {
      response[row * stride + c] = v;
    }
  }
}

// One warp solves for the combined load. In the verified serial tail,
// column entries correspond to consecutive pivots in elimination order.
// A 25-row tail has two overlapping triangles, so stop at col.end.
template <class Scalar = double>
__device__ void reverse_contact_load(const JointWorkspace &jw,
                                     const Scalar *factor, Scalar *z) {
  const int lane = threadIdx.x;
  const int rows = jw.sparse.serial_rows;
  const int tail = jw.sparse.wave_count - rows;
  const auto *columns = jw.sparse.columns;
  const auto col = columns[(tail + (lane < rows ? lane : 0)) * max_branches];
  Scalar v = z[col.row];
  const Scalar inv = factor[col.first];
#pragma unroll 4
  for (int j = rows - 1; j >= 0; --j) {
    const Scalar pivot = __shfl_sync(full_warp, v * inv, j);
    const int slot = col.first + j - lane;
    if (lane < j && slot < col.end) {
      v -= factor[slot] * pivot;
    }
  }
  if (lane < rows) {
    z[col.row] = v * inv;
  }
  __syncwarp();
  for (int k = tail - panel_rows; k >= 0; k -= panel_rows) {
    if (lane < max_branches) {
      const auto head = columns[k * max_branches + lane];
      if (head.end) {
        substitute_panel<true>(head, factor, jw.pairs, z, 1);
      }
    }
    __syncwarp();
  }
}

// Recover joint impulses, then verify the uncondensed physical equations,
// including cone feasibility, complementarity and Coulomb stationarity.
// refine_mode: 0 = single pass,
// 1 = fused pass 1 (emit & solve L^-1 r_j + reduced contact RHS in-place),
// 2 = pass 2 (consume refined impulses and reject to FP64 on failure).
template <int threads, bool deferred, bool predict_delta = false,
          int refine_mode = 0>
__global__ void RAPIDE_CONTACT_BOUND(threads)
recover_contacts(int nb, DeviceContactBatch input, ContactSolverOptions options,
                 JointWorkspace jw, ContactWorkspace ws, int *failure) {
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  if (report.status || !report.eliminated_joints || report.used_mixed_precision) {
    return;
  }
  const int n = report.rows, m = n - nb, lane = threadIdx.x;
  __shared__ double z[threads], residual[threads], load[HingeBasis::columns];
  __shared__ ContactEndpoints spans[threads];
  // Both endpoints of each off-diagonal term need the same coefficient.
  // Load the packed matrix in order before the first barrier. Bound the
  // cache at 12 KiB and read larger matrices directly during verification.
  __shared__ double coefficients[cache_limit];
  const double *matrix = jw.matrix + world * jw.pair_count;
  const bool cached = deferred || jw.pair_count <= cache_limit;
  double *out_packed = ws.factor + base * ws.stride;
  const double *packed = out_packed;
  const bool float_reverse =
      predict_delta && deferred &&
      (jw.refinement.angular != nullptr || refine_mode == 1);
  float *factor_f = reinterpret_cast<float *>(coefficients);
  if (cached) {
    if (float_reverse) {
      for (int i = lane; i < jw.pair_count; i += threads) {
        factor_f[i] = float(packed[i]);
      }
    } else {
      for (int i = lane; i < jw.pair_count; i += threads) {
        coefficients[i] = deferred ? packed[i] : matrix[i];
      }
    }
  }
  const double scale = lane < n ? ws.scale[base + lane] : 1.;
  static_assert(!predict_delta || deferred);
  double prior = 0.;
  if (predict_delta && lane < n) {
    if constexpr (refine_mode == 2) {
      prior = lane < nb ? report.impulses[lane] : predicted_load(ws, world)[lane];
    } else if (matching_history(ws, world, report)) {
      prior = jw.sparse.serial_rows == serial_long
                  ? predicted_load(ws, world)[lane]
                  : ws.previous[world].impulses[lane];
    }
  }
  if (lane >= nb && lane < n) {
    spans[lane - nb] = ws.ids[base + lane];
    z[lane] = (report.impulses[lane] - prior) / scale;
  }
  __syncthreads();
  const auto basis =
      predict_delta && jw.sparse.serial_rows == serial_short
          ? HingeBasis{}
          : contact_basis(jw, spans, m,
                          predict_delta && jw.sparse.serial_rows == serial_long);
  if (basis.active) {
    // Form W z once per world, then contract A^-1 E with that load.
    if (lane < HingeBasis::columns) {
      const int offset = lane < HingeBasis::width ? 0 : HingeBasis::width;
      const int row = basis.row(lane);
      double v = 0.;
      for (int j = 0; j < m; ++j) {
        if (basis.offset(spans[j].first) == offset) {
          v += ws.matrix[(base + nb + j) * ws.stride + row] * z[nb + j];
        }
      }
      load[lane] = v;
    }
    __syncthreads();
  }
  if (lane < nb) {
    const int width = basis.active ? HingeBasis::columns : m;
    const double *response =
        packed + lane + (deferred ? jw.pair_count + nb : 0);
    double v = packed[lane + (deferred ? jw.pair_count : width * nb)];
    if (basis.active) {
#pragma unroll
      for (int j = 0; j < HingeBasis::columns; ++j) {
        v -= response[j * nb] * load[j];
      }
    } else {
#pragma unroll 4
      for (int j = 0; j < m; ++j) {
        v -= response[j * nb] * z[nb + j];
      }
    }
    z[lane] = v;
  }
  if constexpr (deferred) {
    // Finish D and L' only after subtracting the actual contact load.
    if (float_reverse) {
      float *zf = reinterpret_cast<float *>(residual);
      if (lane < nb) {
        zf[lane] = float(z[lane]);
      }
      __syncthreads();
      if (lane < warp_rows) {
        reverse_contact_load<float>(jw, factor_f, zf);
      }
      __syncthreads();
      if (lane < nb) {
        z[lane] = double(zf[lane]);
      }
      if (!(predict_delta && jw.refinement.angular)) {
        __syncthreads();
        for (int i = lane; i < jw.pair_count; i += threads) {
          coefficients[i] = matrix[i];
        }
      }
    } else {
      __syncthreads();
      if (lane < warp_rows) {
        reverse_contact_load<double>(jw, coefficients, z);
      }
      __syncthreads();
      if (!(predict_delta && jw.refinement.angular)) {
        for (int i = lane; i < jw.pair_count; i += threads) {
          coefficients[i] = matrix[i];
        }
      }
    }
  }
  if (lane < nb) {
    const double impulse = z[lane] * scale;
    report.impulses[lane] = ws.impulses[base + lane] =
        predict_delta ? prior + impulse : impulse;
  }
  // Only the deferred predictor uses contact differences. Its barrier
  // above ensures the joint lanes have finished reading those values.
  if (lane < nb || (predict_delta && lane < n)) {
    z[lane] = report.impulses[lane] / scale;
  }
  __syncthreads();
  const bool matrix_free = predict_delta && jw.refinement.angular;
  __shared__ Vector velocity[2 * max_response_bodies];
  if (matrix_free) {
    // The FP32 matrix is dead. A rejected attempt reconstructs it from
    // the original axes before retrying, so this space can hold loads.
    auto *loads = reinterpret_cast<Vector *>(jw.matrix + world * jw.pair_count);
    const auto *jac = jw.refinement.angular + 2 * world * nb;
    hinge_body_response(jw, nb, jac, report.impulses, velocity, loads);
    __syncthreads();
  }
  double scaled_res = 0.;
  if (lane < n) {
    scaled_res = contact_residual(
        lane, nb, n, base, z, spans, cached ? coefficients : matrix, jw, ws,
        matrix_free ? velocity : nullptr);
    residual[lane] = scaled_res / scale;
  }
  __syncthreads();
  const bool normal =
      report.cones && lane >= nb && lane < n && (lane - nb) % 3 == 0;
  const double mu =
      normal ? input.contacts[world * input.capacity + (lane - nb) / 3].friction
             : 0.;
  const auto [fe, ce, fre] =
      physical_errors(nb, n, report.cones, mu, options.friction_model, residual,
                      report.impulses, 1.);
  // Only lane zero needs the block maxima. Publish all three warp peaks
  // together using the barrier already required for the finiteness check.
  constexpr int warps = threads / warp_rows;
  static_assert(threads % warp_rows == 0);
  __shared__ PhysicalErrors peaks[warps];
  const PhysicalErrors peak{warp_max(fe), warp_max(ce), warp_max(fre)};
  if (lane % warp_rows == 0) {
    peaks[lane / warp_rows] = peak;
  }
  const bool bad = __syncthreads_or(
      (lane < n && (!finite(z[lane]) || !finite(residual[lane]))) ||
      !finite(fe) || !finite(ce) || !finite(fre));
  // Publish the joint report in parallel while the impulses are resident.
  // Full ADMM still publishes its report in apply_contacts.
  for (int r = lane; r < max_joint_rows; r += threads) {
    jw.reports[world].impulses[r] = r < nb ? report.impulses[r] : 0.;
  }
  __shared__ bool do_refine;
  if (lane == 0) {
    double f = 0., c = 0., fr = 0.;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
      f = fmax(f, peaks[w].feasibility);
      c = fmax(c, peaks[w].complementarity);
      fr = fmax(fr, peaks[w].friction);
    }
    auto &joint = jw.reports[world];
    joint.rank = -1;
    joint.iterations = report.iterations;
    joint.stabilization_error = f;
    joint.used_fallback = report.used_fallback;
    report.feasibility_error = f;
    report.complementarity_error = c;
    report.friction_error = fr;
    const double limit = (!predict_delta && report.accepted_fallback &&
                          options.fallback_tolerance > options.tolerance)
                             ? options.fallback_tolerance
                             : options.tolerance;
    do_refine = false;
    const bool admm_loose =
        refine_mode == 1 && (report.primal_error > options.impulse_tolerance ||
                             report.dual_error > options.tolerance);
    if (bad || f > limit || c > limit || fr > limit || admm_loose) {
      if constexpr (refine_mode == 1) {
        if (!bad && finite(f) && f < 1e-1) {
          do_refine = true;
        } else {
          report.status = 3;
          reject_contact(report, failure);
        }
      } else {
        report.status = 3;
        reject_contact(report, failure);
      }
    } else {
      report.used_mixed_precision = predict_delta;
    }
  }
  if constexpr (refine_mode == 1) {
    __syncthreads();
    if (!do_refine) {
      return;
    }
    // Fused RHS update: factor_f is already resident in shared memory when
    // matrix_free is true. Avoid an extra kernel launch and global re-reads.
    if (!matrix_free) {
      for (int i = lane; i < jw.pair_count; i += threads) {
        factor_f[i] = float(packed[i]);
      }
    }
    float *b = reinterpret_cast<float *>(residual);
    if (lane < nb) {
      b[lane] = float(-scaled_res);
    }
    __syncthreads();
    const auto plan = jw.sparse;
    if (lane < warp_rows) {
      if (plan.branch_groups > 0) {
        substitute_branches<true>(plan, factor_f, b);
      }
      if (lane == 0) {
        const int skip = plan.branch_groups * panel_rows;
        const int tail_start = plan.wave_count - plan.serial_rows;
        for (int k = skip; k < tail_start; k += panel_rows) {
          for (int br = 0; br < max_branches; ++br) {
            const auto col = plan.columns[k * max_branches + br];
            if (col.end) {
              substitute_panel<false>(col, factor_f, jw.pairs, b, 1);
            }
          }
        }
        const auto *tail = plan.columns + tail_start * max_branches;
        if (plan.serial_rows == serial_long) {
          forward_serial<serial_long>(tail, factor_f, b, 1);
        } else {
          forward_serial<serial_short>(tail, factor_f, b, 1);
        }
      }
    }
    __syncthreads();
    if (lane < nb) {
      out_packed[jw.pair_count + lane] = double(b[lane]);
    }
    if (m == 0) {
      return;
    }
    __shared__ float diag_f[max_joint_rows];
    __shared__ double gram_d[warp_rows];
    for (int i = lane; i < plan.wave_count * max_branches; i += threads) {
      const auto col = plan.columns[i];
      if (col.end) {
        diag_f[col.row] = factor_f[col.first];
      }
    }
    __syncthreads();
    const int columns = basis.active ? HingeBasis::columns : m;
    const double *saved = packed + jw.pair_count + nb;
    if (lane < columns) {
      float sum = 0.f;
      for (int k = 0; k < nb; ++k) {
        sum += (float(saved[lane * nb + k]) * diag_f[k]) * b[k];
      }
      gram_d[lane] = double(sum);
    }
    __syncthreads();
    if (lane >= nb && lane < n) {
      const int ci = lane - nb;
      double v = -scaled_res;
      if (basis.active) {
        const auto span = spans[ci];
        const int t = basis.offset(span.first);
#pragma unroll
        for (int j = 0; j < HingeBasis::width; ++j) {
          v -= ws.matrix[(base + lane) * ws.stride + span.first + j] *
               gram_d[t + j];
        }
      } else {
        v -= gram_d[ci];
      }
      out_packed[nb * ws.stride + m * m + ci] = v;
      predicted_load(ws, world)[lane] = report.impulses[lane];
    }
  }
}
