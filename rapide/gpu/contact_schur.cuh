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

// Factor without reserving shared storage for the response columns.
// Each resident warp works on a different world. The second kernel
// reuses the same scratch range once it has loaded the factor.
__global__ void factor_contact_joints(int nb, JointWorkspace jw,
                                      ContactWorkspace ws, int *failure) {
  extern __shared__ double factor[];
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  const int lane = threadIdx.x;
  if (report.status) {
    return;
  }
  if (report.rows - nb > reduced_rows) {
    expand_joints(nb, jw, ws, failure);
    return;
  }
  // Validate packed entries during the existing load. The full solver
  // checks them during expansion, including when a pivot is rejected.
  bool valid = true;
  for (int i = lane; i < jw.pair_count; i += warp_rows) {
    const double v = jw.matrix[world * jw.pair_count + i];
    factor[i] = v;
    valid &= finite(v);
  }
  for (int i = lane; i < nb; i += warp_rows) {
    factor[jw.pair_count + i] = ws.rhs[base + i];
  }
  __syncwarp();
  auto tail = jw.sparse;
  int rank = 0;
  if (tail.branch_groups) {
    rank = factor_branches(tail, factor, factor + jw.pair_count, 1e-10, valid);
    const int skip = tail.branch_groups * panel_rows;
    tail.wave_count -= skip;
    tail.waves += skip;
    tail.columns += skip * max_branches;
  }
  rank += factor_sparse(tail, factor, 1e-10, valid);
  if (!__all_sync(full_warp, valid && rank == nb)) {
    expand_joints(nb, jw, ws, failure);
    return;
  }
  for (int i = lane; i < jw.pair_count + nb; i += warp_rows) {
    ws.factor[base * ws.stride + i] = factor[i];
  }
  if (lane == 0) {
    report.eliminated_joints = true;
  }
}

// If every column of B touches one of at most two five-row hinges,
// write B = E W. E selects their rows and W holds the coefficients.
// Only ten solves for A^-1 E are needed regardless of the point count.
struct HingeBasis {
  static constexpr int width = 5;
  static constexpr int columns = 2 * width;
  int first, second;
  bool active;

  __device__ int row(int column) const {
    return (column < width ? first : second) + column % width;
  }

  // A single hinge uses just the first half, even if both bases coincide.
  __device__ int offset(int start) const { return start == first ? 0 : width; }
};

// All warps see the same immutable contact spans. Recompute this choice
// in recovery so the compact and general paths need no extra global state.
__device__ HingeBasis contact_basis(const JointWorkspace &jw,
                                    const ContactEndpoints *spans, int m) {
  // The intermediate E' A^-1 E W must fit in the retired factor buffer.
  if (!jw.revolute_only || m <= HingeBasis::columns ||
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

// Column k retains the diagonal, the common external rows and the
// remaining panel rows. Its packed length decreases by one each time.
__device__ __forceinline__ int panel_start(SparseColumn head, int k) {
  return head.first + k * (head.end - head.first) - k * (k - 1) / 2;
}

// One lane owns a right hand side. Keep the five values in registers
// across the triangular solve. The scalar ordering within each sum is
// important for redundant contact systems.
template <bool backward>
__device__ __forceinline__ void
substitute_panel(SparseColumn head, const double *factor, const int *pairs,
                 double *column, int pitch) {
  const int count = head.end - head.first - panel_rows;
  const int prefix = head.prefix;
  double y[panel_rows];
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
      const double v = column[r * pitch];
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
      const double a = factor[first + prefix + j - k];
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
      double v = column[r * pitch];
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
template <int pivots, int rows>
__device__ __forceinline__ void forward_triangle(const double *factor,
                                                 double *y) {
#pragma unroll
  for (int i = 0; i < pivots; ++i) {
    const int first = i * rows - i * (i - 1) / 2;
    const double v = y[i] * factor[first];
#pragma unroll
    for (int j = i + 1; j < rows; ++j) {
      y[j] -= factor[first + j - i] * v;
    }
  }
}

// One lane owns a response through the entire serial part. The planner
// verified the order of the packed factor, including any fill entries.
template <int rows>
__device__ __forceinline__ void forward_serial(const SparseColumn *tail,
                                              const double *factor,
                                              double *column, int pitch) {
  double y[rows];
#pragma unroll
  for (int i = 0; i < rows; i += panel_rows) {
    const int row = tail[i * max_branches].row;
#pragma unroll
    for (int j = 0; j < panel_rows; ++j) {
      y[i + j] = column[(row + j) * pitch];
    }
  }
  if constexpr (rows == 25) {
    // Two triangles share the middle panel. The first ten pivots
    // update it and the second triangle consumes it exactly once.
    forward_triangle<10, 15>(factor + tail->first, y);
    forward_triangle<15, 15>(factor + tail[10 * max_branches].first, y + 10);
  } else {
    static_assert(rows == 20);
    forward_triangle<20, 20>(factor + tail->first, y);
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

// Each tile solves up to one warp of right-hand sides against the same
// joint factor. Only the first tile back-substitutes the free response b.
template <bool cache_rows, bool compact, bool panels, int serial>
__device__ __forceinline__ void solve_columns(
    int nb, const JointWorkspace &jw, const ContactWorkspace &ws,
    std::size_t base, const double *h, double *factor, int start, int columns,
    HingeBasis basis) {
  const int stride = ws.stride, lane = threadIdx.x;
  double *b = factor + jw.pair_count;
  double *x = b + nb;
  // Small response sets use half a warp per branch. Synchronization
  // between waves always covers the entire block.
  const int width = panels ? blockDim.x / max_branches : warp_rows;
  const int branch = lane / width, j = lane % width;
  const auto plan = jw.sparse;
  // Both sweeps repeatedly look up the row of each coefficient.
  // Keep just that byte in shared memory when the block has room.
  auto *target = reinterpret_cast<unsigned char *>(x + nb * columns);
  if constexpr (cache_rows) {
    static_assert(max_joint_rows <= 256);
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
  if constexpr (panels && !compact) {
    // Each contact column has a single owner, so it can follow its own
    // path without waiting for other branches between panels.
    if (lane < columns) {
      const auto span = ws.ids[base + nb + start + lane];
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
          substitute_panel<false>(col, factor, jw.pairs, x + lane, columns);
        }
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
          const double v = x[col.row * columns + j];
          // Limbs outside the contact path can have an entirely zero column.
          if (v != 0.) {
            const double value = v * factor[col.first];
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
  // Lane zero handles the free response too at the 32-column limit.
  for (int k = plan.wave_count - step; k >= 0; k -= step) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end) {
      for (int c = j; c < columns + (start == 0); c += width) {
        double *column = c == columns ? b : x + c;
        const int pitch = c == columns ? 1 : columns;
        if constexpr (panels) {
          substitute_panel<true>(col, factor, jw.pairs, column, pitch);
        } else {
          double v = column[col.row * pitch];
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
                                        double *factor) {
  const int stride = ws.stride, lane = threadIdx.x;
  double *response = ws.factor + base * stride;
  double *b = factor + jw.pair_count;
  double *x = b + nb;
  for (int start = 0; start < m; start += warp_rows) {
    const int columns = min(warp_rows, m - start);
    solve_columns<cache_rows, false, panels, serial>(
        nb, jw, ws, base, h, factor, start, columns, {});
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
      response[row * stride + start + c] = v;
    }
    __syncthreads();
  }
  if (lane < nb) {
    response[m * nb + lane] = b[lane];
  }
  if (lane < m) {
    const int row = nb + lane;
    const auto span = ws.ids[base + row];
    double v = ws.rhs[base + row];
    for (int r = span.first; r < span.end; ++r) {
      v -= h[row * stride + r] * b[r];
    }
    response[row * stride + m] = v;
  }
}

// In scaled coordinates write the system as [ A B ; B' C ]. Form
// C - B' A^-1 B and c - B' A^-1 b across independent branches.
template <bool cache_rows, bool compact, bool panels = false, int serial = 0>
__global__ void eliminate_contacts(int nb, JointWorkspace jw,
                                   ContactWorkspace ws) {
  extern __shared__ double factor[];
  // Reverse the factor kernel's block mapping to favor recently written
  // factors in L2. Worlds are independent of the order blocks execute.
  const std::size_t world = gridDim.x - 1 - blockIdx.x;
  const auto base = world * ws.stride;
  const auto &report = ws.reports[world];
  if (!report.eliminated_joints) {
    return;
  }
  const int stride = ws.stride, m = report.rows - nb, lane = threadIdx.x;
  const double *h = ws.matrix + base * stride;
  const double *rhs = ws.rhs + base;
  double *b = factor + jw.pair_count;
  double *x = b + nb;
  const auto basis = contact_basis(jw, ws.ids + base + nb, m);
  if (compact != basis.active) {
    return;
  }
  const int columns = compact ? HingeBasis::columns : m;
  for (int i = lane; i < jw.pair_count + nb; i += blockDim.x) {
    factor[i] = ws.factor[base * stride + i];
  }
  if constexpr (!compact) {
    if (m > warp_rows) {
      // Forward paths omit the serial tail. Use the same plan for every tile.
      eliminate_wide_contacts<cache_rows, panels, serial>(nb, m, jw, ws, base,
                                                         h, factor);
      return;
    }
  }
  solve_columns<cache_rows, compact, panels, serial>(nb, jw, ws, base, h,
                                                     factor, 0, columns, basis);
  // Pack each response column into nb consecutive doubles, followed by b.
  // A lane keeps the same joint row across columns. The reduced matrix
  // starts at nb * stride, beyond (columns + 1) * nb even at warp capacity.
  double *response = ws.factor + base * stride;
  for (int r = lane; r < nb; r += blockDim.x) {
    response[columns * nb + r] = b[r];
#pragma unroll 5
    for (int c = 0; c < columns; ++c) {
      response[c * nb + r] = x[r * columns + c];
    }
  }
  if constexpr (compact) {
    // Only the ten hinge rows enter the Schur product. Reuse the
    // factor's shared storage for these rows of A^-1 B.
    for (int i = lane; i < HingeBasis::columns * m; i += blockDim.x) {
      const int t = i / m, c = i % m;
      const int r = basis.row(t);
      const int start = ws.ids[base + nb + c].first;
      const int offset = basis.offset(start);
      double v = 0.;
#pragma unroll
      for (int j = 0; j < HingeBasis::width; ++j) {
        v += x[r * columns + offset + j] * h[(nb + c) * stride + start + j];
      }
      factor[i] = v;
    }
    __syncthreads();
  }
  for (int i = lane; i < m * (m + 1); i += blockDim.x) {
    const int row = nb + i / (m + 1), c = i % (m + 1);
    double v = c == m ? rhs[row] : h[row * stride + nb + c];
    const auto span = ws.ids[base + row];
    if constexpr (compact) {
      const int t = basis.offset(span.first);
#pragma unroll
      for (int j = 0; j < HingeBasis::width; ++j) {
        const int r = span.first + j;
        v -= h[row * stride + r] * (c == m ? b[r] : factor[(t + j) * m + c]);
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
    } else {
      response[row * stride + c] = v;
    }
  }
}

// Recover joint impulses, then verify the uncondensed physical equations,
// including cone feasibility, complementarity and Coulomb stationarity.
template <int threads>
__global__ void recover_contacts(int nb, DeviceContactBatch input,
                                 ContactSolverOptions options,
                                 JointWorkspace jw, ContactWorkspace ws,
                                 int *failure) {
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  if (report.status || !report.eliminated_joints) {
    return;
  }
  const int n = report.rows, m = n - nb, lane = threadIdx.x;
  __shared__ double z[threads], residual[threads], load[HingeBasis::columns];
  __shared__ ContactEndpoints spans[reduced_rows];
  // Both endpoints of each off-diagonal term need the same coefficient.
  // Load the packed matrix in order before the first barrier. Bound the
  // cache at 8 KiB and read larger matrices directly during verification.
  constexpr int cache_limit = 1024;
  __shared__ double coefficients[cache_limit];
  const double *matrix = jw.matrix + world * jw.pair_count;
  const bool cached = jw.pair_count <= cache_limit;
  if (cached) {
    for (int i = lane; i < jw.pair_count; i += threads) {
      coefficients[i] = matrix[i];
    }
  }
  const double scale = lane < n ? ws.scale[base + lane] : 1.;
  if (lane >= nb && lane < n) {
    spans[lane - nb] = ws.ids[base + lane];
    z[lane] = report.impulses[lane] / scale;
  }
  __syncthreads();
  const auto basis = contact_basis(jw, spans, m);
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
    const double *response = ws.factor + base * ws.stride + lane;
    double v = response[width * nb];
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
    report.impulses[lane] = ws.impulses[base + lane] = v * scale;
    z[lane] = report.impulses[lane] / scale;
  }
  __syncthreads();
  if (lane < n) {
    const double *h = ws.matrix + base * ws.stride + lane;
    double v = -ws.rhs[base + lane];
    // Verify against the original coefficients. Sparse terms contain
    // both endpoints of every physical pair and exclude all factor fill.
    if (lane < nb) {
      const auto plan = jw.sparse;
      const auto row = plan.residual_rows[lane];
      for (int i = row.first; i < row.end; i += residual_stride) {
        const auto t = plan.terms[i];
        const double a = cached ? coefficients[t.slot] : matrix[t.slot];
        v += a * z[t.other];
      }
      for (int j = 0; j < m; ++j) {
        if (lane >= spans[j].first && lane < spans[j].end) {
          v += h[(nb + j) * ws.stride] * z[nb + j];
        }
      }
    } else {
      const auto span = spans[lane - nb];
      for (int j = span.first; j < span.end; ++j) {
        v += ws.matrix[(base + lane) * ws.stride + j] * z[j];
      }
      for (int j = nb; j < n; ++j) {
        v += h[j * ws.stride] * z[j];
      }
    }
    residual[lane] = v / scale;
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
    joint.used_fallback = false;
    report.feasibility_error = f;
    report.complementarity_error = c;
    report.friction_error = fr;
    if (bad || f > options.tolerance || c > options.tolerance ||
        fr > options.tolerance) {
      report.status = 3;
      atomicExch(failure, 1);
    }
  }
}
