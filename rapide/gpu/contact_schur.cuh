// Rebuild the dense matrix for full ADMM. The structural zeros within
// the joint block were cleared when reserving the contact workspace.
__device__ void expand_joints(int nb, JointWorkspace jw, ContactWorkspace ws) {
  const auto world = std::size_t(blockIdx.x);
  double *h = ws.matrix + world * ws.stride * ws.stride;
  for (int i = threadIdx.x; i < jw.pair_count; i += blockDim.x) {
    const int pair = jw.pairs[i];
    const int r = pair % max_joint_rows, c = pair / max_joint_rows;
    const double v = jw.matrix[world * jw.pair_count + i];
    h[r * ws.stride + c] = h[c * ws.stride + r] = v;
  }
  // Dense ADMM needs explicit zeros, even where an earlier contact used
  // the same slot on another body.
  const int m = ws.reports[world].rows - nb;
  for (int i = threadIdx.x; i < nb * m; i += blockDim.x) {
    const int r = nb + i / nb, c = i % nb;
    const auto span = ws.ids[world * ws.stride + r];
    if (c < span.first || c >= span.end) {
      h[r * ws.stride + c] = h[c * ws.stride + r] = 0.;
    }
  }
}

// Factor without reserving shared storage for the response columns.
// Each resident warp works on a different world. The second kernel
// reuses the same scratch range once it has loaded the factor.
__global__ void factor_contact_joints(int nb, JointWorkspace jw,
                                      ContactWorkspace ws) {
  extern __shared__ double factor[];
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  const int lane = threadIdx.x;
  if (report.status) {
    return;
  }
  if (report.rows - nb > warp_rows) {
    expand_joints(nb, jw, ws);
    return;
  }
  for (int i = lane; i < jw.pair_count; i += warp_rows) {
    factor[i] = jw.matrix[world * jw.pair_count + i];
  }
  for (int i = lane; i < nb; i += warp_rows) {
    factor[jw.pair_count + i] = ws.rhs[base + i];
  }
  __syncwarp();
  bool valid = true;
  const int rank = factor_sparse(jw.sparse, factor, 1e-10, valid);
  if (!__all_sync(full_warp, valid && rank == nb)) {
    expand_joints(nb, jw, ws);
    return;
  }
  for (int i = lane; i < jw.pair_count + nb; i += warp_rows) {
    ws.factor[base * ws.stride + i] = factor[i];
  }
  if (lane == 0) {
    report.eliminated_joints = true;
  }
}

// In scaled coordinates write the system as [ A B ; B' C ]. Form
// C - B' A^-1 B and c - B' A^-1 b with a warp per independent branch.
template <bool cache_rows>
__global__ void eliminate_contacts(int nb, JointWorkspace jw,
                                   ContactWorkspace ws) {
  extern __shared__ double factor[];
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  const auto &report = ws.reports[world];
  if (!report.eliminated_joints) {
    return;
  }
  const int stride = ws.stride, m = report.rows - nb, lane = threadIdx.x;
  const double *h = ws.matrix + base * stride;
  const double *rhs = ws.rhs + base;
  double *b = factor + jw.pair_count;
  double *x = b + nb;
  const int branch = lane / warp_rows, j = lane % warp_rows;
  const auto plan = jw.sparse;
  // Both sweeps repeatedly look up the row of each coefficient.
  // Keep just that byte in shared memory when the block has room.
  auto *target = reinterpret_cast<unsigned char *>(x + nb * m);
  if constexpr (cache_rows) {
    static_assert(max_joint_rows <= 256);
    for (int i = lane; i < jw.pair_count; i += blockDim.x) {
      target[i] = jw.pairs[i] % max_joint_rows;
    }
  }
  for (int i = lane; i < jw.pair_count + nb; i += blockDim.x) {
    factor[i] = ws.factor[base * stride + i];
  }
  for (int i = lane; i < nb * m; i += blockDim.x) {
    const int r = i / m, c = nb + i % m;
    const auto span = ws.ids[base + c];
    x[i] = r >= span.first && r < span.end ? h[r * stride + c] : 0.;
  }
  __syncthreads();
  for (int k = 0; k < plan.wave_count; ++k) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end && j < m) {
      const double v = x[col.row * m + j];
      // Limbs outside the contact path can have an entirely zero column.
      if (v != 0.) {
        const double value = v * factor[col.first];
#pragma unroll 4
        for (int i = col.first + 1; i < col.end; ++i) {
          const int r = cache_rows ? target[i] : jw.pairs[i] % max_joint_rows;
          x[r * m + j] -= factor[i] * value;
        }
      }
    }
    __syncthreads();
  }
  // Assign the free response its own lane whenever possible. For 32
  // active rows lane zero handles both columns before the wave barrier.
  for (int k = plan.wave_count - 1; k >= 0; --k) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end) {
      for (int c = j; c <= m; c += warp_rows) {
        double *column = c == m ? b : x + c;
        const int pitch = c == m ? 1 : m;
        double v = column[col.row * pitch];
#pragma unroll 4
        for (int i = col.first + 1; i < col.end; ++i) {
          const int r = cache_rows ? target[i] : jw.pairs[i] % max_joint_rows;
          v -= factor[i] * column[r * pitch];
        }
        column[col.row * pitch] = v * factor[col.first];
      }
    }
    __syncthreads();
  }
  // Store the transposed response and free joint solution in the first
  // m+1 rows of the idle factor buffer. The reduced matrix with RHS in
  // column m starts at row nb. Both fit because m <= 32 < nb.
  double *response = ws.factor + base * stride;
  for (int i = lane; i < nb * (m + 1); i += blockDim.x) {
    const int r = i % nb, c = i / nb;
    response[c * stride + r] = c == m ? b[r] : x[r * m + c];
  }
  for (int i = lane; i < m * (m + 1); i += blockDim.x) {
    const int row = nb + i / (m + 1), c = i % (m + 1);
    double v = c == m ? rhs[row] : h[row * stride + nb + c];
    const auto span = ws.ids[base + row];
    for (int r = span.first; r < span.end; ++r) {
      v -= h[row * stride + r] * (c == m ? b[r] : x[r * m + c]);
    }
    response[row * stride + c] = v;
  }
}

// Recover joint impulses, then verify the uncondensed physical equations,
// including cone feasibility, complementarity and Coulomb stationarity.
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
  __shared__ double z[lanes], residual[lanes], scratch[lanes];
  __shared__ ContactEndpoints spans[warp_rows];
  const double scale = lane < n ? ws.scale[base + lane] : 1.;
  if (lane >= nb && lane < n) {
    spans[lane - nb] = ws.ids[base + lane];
    z[lane] = report.impulses[lane] / scale;
  }
  __syncthreads();
  if (lane < nb) {
    const double *response = ws.factor + base * ws.stride + lane;
    double v = response[m * ws.stride];
    for (int j = 0; j < m; ++j) {
      v -= response[j * ws.stride] * z[nb + j];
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
      for (int i = plan.offsets[lane]; i < plan.offsets[lane + 1]; ++i) {
        const auto t = plan.terms[i];
        v += jw.matrix[world * jw.pair_count + t.slot] * z[t.other];
      }
      for (int j = 0; j < m; ++j) {
        if (lane >= spans[j].first && lane < spans[j].end) {
          v += h[(nb + j) * ws.stride] * z[nb + j];
        }
      }
    } else {
      const auto span = spans[lane - nb];
      for (int j = span.first; j < span.end; ++j) {
        v += h[j * ws.stride] * z[j];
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
  const bool bad = __syncthreads_or(
      (lane < n && (!finite(z[lane]) || !finite(residual[lane]))) ||
      !finite(fe) || !finite(ce) || !finite(fre));
  const double f = maximum<lanes>(fe, scratch);
  const double c = maximum<lanes>(ce, scratch);
  const double fr = maximum<lanes>(fre, scratch);
  if (lane == 0) {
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
