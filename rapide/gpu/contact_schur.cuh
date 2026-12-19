// Materialize the joint block only for worlds using full ADMM. The fixed
// structural zeros were cleared when reserving the contact workspace.
__device__ void expand_joints(JointWorkspace jw, ContactWorkspace ws) {
  const auto world = std::size_t(blockIdx.x);
  double *h = ws.matrix + world * ws.stride * ws.stride;
  for (int i = threadIdx.x; i < jw.pair_count; i += blockDim.x) {
    const int pair = jw.pairs[i];
    const int r = pair % max_joint_rows, c = pair / max_joint_rows;
    const double v = jw.matrix[world * jw.pair_count + i];
    h[r * ws.stride + c] = h[c * ws.stride + r] = v;
  }
}

// Included in contact_kernels.cu. In scaled coordinates write the system as
// [ A B ; B' C ] with bilateral rows first. Factor A once, then form
// C - B' A^-1 B and c - B' A^-1 b. ADMM operates only on live contact rows.
// On a deficient pivot leave the original full system for the shifted solver.
__global__ void eliminate_contacts(int nb, JointWorkspace jw,
                                   ContactWorkspace ws) {
  extern __shared__ double factor[];
  const auto world = std::size_t(blockIdx.x), base = world * ws.stride;
  auto &report = ws.reports[world];
  const int m = report.rows - nb, lane = threadIdx.x;
  if (report.status) {
    return;
  }
  if (m > warp_rows) {
    expand_joints(jw, ws);
    return;
  }
  const int stride = ws.stride;
  const double *h = ws.matrix + base * stride;
  const double *rhs = ws.rhs + base;
  double *b = factor + jw.pair_count;
  double *x = b + nb;
  // The first warp factors the joint block. The other warps load the
  // contact columns while it works. Each warp then takes one independent
  // branch per wave, with one RHS per lane.
  const int branch = lane / warp_rows, j = lane % warp_rows;
  const auto plan = jw.sparse;
  bool valid = true;
  if (branch == 0) {
    for (int i = lane; i < jw.pair_count; i += warp_rows) {
      factor[i] = jw.matrix[world * jw.pair_count + i];
    }
    for (int i = lane; i < nb; i += warp_rows) {
      b[i] = rhs[i];
    }
    __syncwarp();
    const int rank = factor_sparse(plan, factor, 1e-10, valid);
    valid &= rank == nb;
  } else {
    for (int i = lane - warp_rows; i < nb * m; i += blockDim.x - warp_rows) {
      x[i] = h[(i / m) * stride + nb + i % m];
    }
  }
  if (!__syncthreads_and(valid)) {
    expand_joints(jw, ws);
    return;
  }
  for (int k = 0; k < plan.wave_count; ++k) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end && j < m) {
      const double value = x[col.row * m + j] * factor[col.first];
      for (int i = col.first + 1; i < col.end; ++i) {
        x[(jw.pairs[i] % max_joint_rows) * m + j] -= factor[i] * value;
      }
    }
    __syncthreads();
  }
  for (int k = plan.wave_count - 1; k >= 0; --k) {
    const auto col = plan.columns[k * max_branches + branch];
    if (col.end && (j < m || j == 0)) {
      double v = j < m ? x[col.row * m + j] : 0.;
      double y = j == 0 ? b[col.row] : 0.;
      for (int i = col.first + 1; i < col.end; ++i) {
        const int r = jw.pairs[i] % max_joint_rows;
        if (j < m) {
          v -= factor[i] * x[r * m + j];
        }
        if (j == 0) {
          y -= factor[i] * b[r];
        }
      }
      if (j < m) {
        x[col.row * m + j] = v * factor[col.first];
      }
      if (j == 0) {
        b[col.row] = y * factor[col.first];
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
    for (int r = 0; r < nb; ++r) {
      v -= h[row * stride + r] * (c == m ? b[r] : x[r * m + c]);
    }
    response[row * stride + c] = v;
  }
  if (lane == 0) {
    report.eliminated_joints = true;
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
  const double scale = lane < n ? ws.scale[base + lane] : 1.;
  if (lane >= nb && lane < n) {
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
    }
    for (int j = lane < nb ? nb : 0; j < n; ++j) {
      v += h[j * ws.stride] * z[j];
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
