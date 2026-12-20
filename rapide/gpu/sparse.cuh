// Included inside rapide::gpu::detail in kernels.cu.

// In a forward sweep the pivot is known and we scatter its contribution.
// A reverse sweep gathers from the same entries to solve for the pivot.
template <bool forward, class Scalar>
__device__ __forceinline__ void substitute_entry(Scalar coefficient, Scalar &rhs,
                                                 Scalar &value) {
  if constexpr (forward) {
    rhs -= coefficient * value;
  } else {
    value += coefficient * rhs;
  }
}

template <bool forward, bool panels, class Scalar>
__device__ __forceinline__ void sparse_substitute(const SparseWorkspace &plan,
                                                  const int *pairs,
                                                  const Scalar *factor,
                                                  Scalar *rhs) {
  constexpr int width = lanes_per_column;
  // Shorter groups keep fewer records live on SM89. On both targets
  // one less wave in FP64 avoids a slowdown on small sparse systems.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr int batch = std::is_same_v<Scalar, float> ? 4 : 3;
#else
  // Keep the register footprint down when the same warp handles panels.
  constexpr int batch = panels ? 4 : (std::is_same_v<Scalar, float> ? 8 : 7);
#endif
  const int lane = threadIdx.x, local = lane % width;
  const unsigned mask = ((1u << width) - 1) << (lane - local);
  for (int step = 0; step < plan.wave_count; step += batch) {
    // Only the indices are independent across waves. Fetch them together,
    // then consume numerical values after the preceding wave commits.
    SubstitutionLane work[batch];
#pragma unroll
    for (int j = 0; j < batch; ++j) {
      const int k = forward ? step + j : plan.wave_count - 1 - step - j;
      const int wave = step + j < plan.wave_count ? k : 0;
      work[j] = plan.substitutions[wave * 32 + lane];
    }
#pragma unroll
    for (int j = 0; j < batch; ++j) {
      if (step + j >= plan.wave_count) {
        break;
      }
      const auto col = work[j];
      const int first = col.first + 1 + local;
      Scalar value = 0;
      if (forward && col.length) {
        value = rhs[col.row] * factor[col.first];
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int i = first + k * width;
        if (1 + local + k * width < col.length) {
          substitute_entry<forward>(factor[i], rhs[col.targets[k]], value);
        }
      }
      const int end = col.first + col.length;
      for (int i = first + 2 * width; i < end; i += width) {
        substitute_entry<forward>(factor[i], rhs[pairs[i] % max_joint_rows], value);
      }
      if constexpr (!forward) {
        for (int shift = width / 2; shift; shift /= 2) {
          value += __shfl_down_sync(mask, value, shift, width);
        }
        if (local == 0 && col.length) {
          rhs[col.row] = (rhs[col.row] - value) * factor[col.first];
        }
      }
      __syncwarp();
    }
  }
}

// A rejected world no longer needs its float matrix. Rebuild only that
// world's physical entries and scaling before the regular double solve.
__device__ inline void rebuild_hinge_matrix(const JointWorkspace &ws,
                                            const Vector *jac, int rows,
                                            double *matrix, double *scale) {
  for (int i = threadIdx.x; i < ws.pair_count; i += 32) {
    const auto pair = ws.sparse.couplings[i];
    const int a = pair.p % max_joint_rows, b = pair.q % max_joint_rows;
    double w = 0;
    for (int k = 0; k < pair.count; ++k) {
      const int p = (pair.p / max_joint_rows) ^ k;
      const int q = (pair.q / max_joint_rows) ^ k;
      const auto &joint = ws.refinement.joints[a];
      const auto &body = ws.refinement.bodies[p ? joint.b : joint.a];
      w += dot(jac[a + p * rows], body.inverse_inertia * jac[b + q * rows]) +
           pair.linear * body.inverse_mass;
    }
    matrix[i] = w;
    if (a == b) {
      scale[a] = w > 0 ? 1 / sqrt(w) : 1;
    }
  }
  __syncwarp();
}

// After the last physical check this world's matrix is dead. Store
// the velocity changes there until integration. The grouped path has
// over 256 doubles per world and uses at most 32 bodies times 6 doubles.
__device__ inline Vector *hinge_deltas(const JointWorkspace &ws,
                                       std::size_t world) {
  return reinterpret_cast<Vector *>(ws.matrix + world * ws.pair_count);
}

// Evaluate M^-1 J^T p once per body for all incident rows and integration.
__device__ inline void hinge_response(const JointWorkspace &ws, int rows,
                                      const Vector *jac, const double *impulse,
                                      Vector *velocity) {
  const int id = threadIdx.x;
  if (id < ws.refinement.body_count) {
    const auto &body = ws.refinement.bodies[id];
    Vector angular{}, linear{};
    if (body.inverse_mass) {
      accumulate_joint_impulses<true, true>(ws, 0, id, rows, impulse, angular,
                                            linear, jac);
    }
    velocity[id] = body.inverse_inertia * angular;
    velocity[id + ws.refinement.body_count] = linear * body.inverse_mass;
  }
  __syncwarp();
}

// One warp owns a world. Float factors fit in shared memory even for a
// full triangle. Double factors may require scratch for dense graphs.
template <class Scalar, bool use_scratch, bool panels, bool float_matrix = false>
__device__ __forceinline__ void
solve_sparse_world(int rows, std::size_t world, JointSolverOptions options,
                   const JointWorkspace &ws, StepStatus *failure,
                   double *storage) {
  constexpr bool mixed = std::is_same_v<Scalar, float>;
  const auto offset = world * rows;
  const auto base = world * ws.pair_count;
  const int lane = threadIdx.x;
  const auto plan = ws.sparse;
  auto *scale = storage;
  auto *factor = reinterpret_cast<Scalar *>(scale + rows);
  if constexpr (use_scratch) {
    factor = plan.scratch + base + offset;
  }
  auto *rhs = factor + ws.pair_count;
  const auto &ref = ws.refinement;
  const auto *jac = ref.angular ? ref.angular + 2 * offset : nullptr;
  Vector *velocity = nullptr;
  if constexpr (float_matrix) {
    static_assert(mixed && panels);
    // Align double vectors after the float factor and RHS.
    velocity = reinterpret_cast<Vector *>(rhs + rows + (ws.pair_count + rows) % 2);
  } else if constexpr (!mixed) {
    if (jac) {
      rebuild_hinge_matrix(ws, jac, rows, ws.matrix + base, ws.scale + offset);
    }
  }
  bool valid = true;
  for (int r = lane; r < rows; r += 32) {
    scale[r] = ws.scale[offset + r];
    rhs[r] = ws.rhs[offset + r] * scale[r];
    valid &= finite(scale[r]) && scale[r] > 0 && finite(rhs[r]);
  }
  __syncwarp();
  for (int i = lane; i < ws.pair_count; i += 32) {
    if constexpr (float_matrix) {
      factor[i] = reinterpret_cast<const float *>(ws.matrix + base)[i];
    } else {
      const int pair = ws.pairs[i];
      factor[i] = ws.matrix[base + i] * scale[pair % max_joint_rows] *
                  scale[pair / max_joint_rows];
    }
  }
  __syncwarp();

  const Scalar cutoff = mixed ? fmax(options.rank_threshold, 1e-4)
                              : options.rank_threshold;
  auto tail = plan;
  int rank = 0;
  if constexpr (panels) {
    static_assert(mixed && !use_scratch);
    rank = factor_branches(plan, factor, rhs, cutoff, valid);
    const int skip = plan.branch_groups * panel_rows;
    tail.wave_count -= skip;
    tail.waves += skip;
    tail.columns += skip * max_branches;
    tail.substitutions += skip * 32;
  }
  rank += factor_sparse(tail, factor, cutoff, valid);
  auto &report = ws.reports[world];
  double *impulse;
  if constexpr (mixed) {
    // All columns have already been scaled. Reuse the shared scale
    // vector for the FP64 accumulator and reread scales in row order.
    impulse = scale;
  } else {
    impulse = rhs;
  }

  double error = 0;
  for (int pass = 0; pass < (mixed ? 2 : 1); ++pass) {
    if (pass) {
      if constexpr (panels) {
        substitute_branches<true>(plan, factor, rhs);
      }
      sparse_substitute<true, panels>(tail, ws.pairs, factor, rhs);
    }
    sparse_substitute<false, panels>(tail, ws.pairs, factor, rhs);
    if constexpr (panels) {
      substitute_branches<false>(plan, factor, rhs);
    }
    for (int r = lane; r < rows; r += 32) {
      const double s = mixed ? ws.scale[offset + r] : scale[r];
      const double delta = double(rhs[r]) * s;
      impulse[r] = pass ? impulse[r] + delta : delta;
      valid &= finite(impulse[r]);
    }
    __syncwarp();
    // Verify every original unscaled row, including skipped pivots.
    if constexpr (float_matrix) {
      hinge_response(ws, rows, jac, impulse, velocity);
    }
    error = 0;
    for (int r = lane; r < rows; r += 32) {
      double residual = -ws.rhs[offset + r];
      if constexpr (float_matrix) {
        const auto &joint = ref.joints[r];
        residual += dot(jac[r], velocity[joint.a]) +
                    dot(jac[r + rows], velocity[joint.b]);
        if (r % 5 < 3) {
          const auto *linear = velocity + ref.body_count;
          residual += component(linear[joint.b] - linear[joint.a], r % 5);
        }
      } else {
        const auto row = plan.residual_rows[r];
        for (int i = row.first; i < row.end; i += residual_stride) {
          const auto t = plan.terms[i];
          residual += ws.matrix[base + t.slot] * impulse[t.other];
        }
      }
      valid &= finite(residual);
      error = fmax(error, fabs(residual));
      if (mixed && pass == 0) {
        rhs[r] = -residual * ws.scale[offset + r];
      }
    }
    __syncwarp();
  }
  for (int r = lane; r < rows; r += 32) {
    if constexpr (!float_matrix) {
      ws.impulses[offset + r] = impulse[r];
    }
    report.impulses[r] = impulse[r];
  }
  if constexpr (float_matrix) {
    // Reuse the FP64 response of the corrected impulse. A rejected
    // world rebuilds its matrix and replaces both deltas on retry.
    if (lane < ref.body_count) {
      auto *delta = hinge_deltas(ws, world);
      delta[lane] = velocity[lane];
      delta[lane + ref.body_count] = velocity[lane + ref.body_count];
    }
  } else if constexpr (!mixed) {
    if (jac) {
      hinge_response(ws, rows, jac, impulse, hinge_deltas(ws, world));
    }
  }
  const bool accepted = __all_sync(0xffffffffu, valid);
  error = warp_max(error);
  if (lane == 0) {
    report.rank = rank;
    report.iterations = 0;
    report.used_fallback = ws.selection != nullptr;
    report.stabilization_error = error;
    if (!accepted || error > options.velocity_tolerance) {
      if (mixed && options.direct_fallback) {
        ws.rejected[atomicAdd(&failure->mixed, 1)] = int(world);
      } else {
        atomicExch(&failure->solve, 1);
      }
    }
  }
}

template <class Scalar, bool use_scratch = false>
__global__ void solve_sparse(int rows, JointSolverOptions options,
                             JointWorkspace ws, StepStatus *failure) {
  extern __shared__ double storage[];
  const unsigned count = ws.selection ? failure->mixed : gridDim.x;
  for (unsigned slot = blockIdx.x; slot < count; slot += gridDim.x) {
    const auto world = ws.selection ? ws.selection[slot] : slot;
    solve_sparse_world<Scalar, use_scratch, false>(
        rows, world, options, ws, failure, storage);
    __syncwarp();
  }
}

// Only the first mixed attempt uses panels. Every block owns one world.
// On SM120 the extra live panel values can push short systems past an
// occupancy threshold. Leave the scalar kernels and other targets alone.
template <bool float_matrix>
__global__ void
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
__maxnreg__(80)
#endif
solve_sparse_branches(int rows, JointSolverOptions options, JointWorkspace ws,
                      StepStatus *failure) {
  extern __shared__ double storage[];
  solve_sparse_world<float, false, true, float_matrix>(
      rows, blockIdx.x, options, ws, failure, storage);
}

static void launch_sparse(int rows, std::size_t worlds, JointSolverOptions options,
                          JointWorkspace ws, StepStatus *failure,
                          cudaStream_t stream) {
  if (options.solver == JointSolver::MixedDirect) {
    constexpr int limit = max_joint_rows;
    static_assert((limit * (limit + 1) / 2 + limit + 1) * sizeof(float) +
                      limit * sizeof(double) + 64 * sizeof(Vector) <= 48 * 1024);
    const int bytes = rows * sizeof(double) +
                      (ws.pair_count + rows) * sizeof(float);
    if (ws.refinement.angular) {
      const int extra = sizeof(float) + 2 * ws.refinement.body_count * sizeof(Vector);
      solve_sparse_branches<true><<<worlds, 32, bytes + extra, stream>>>(
          rows, options, ws, failure);
    } else if (ws.sparse.branch_groups) {
      solve_sparse_branches<false><<<worlds, 32, bytes, stream>>>(
          rows, options, ws, failure);
    } else {
      solve_sparse<float><<<worlds, 32, bytes, stream>>>(rows, options, ws, failure);
    }
    if (!options.direct_fallback) {
      return;
    }
    // An empty queue costs only the count check. Larger retry sets
    // reuse blocks without another host synchronization.
    ws.selection = ws.rejected;
    worlds = std::min<std::size_t>(512, worlds);
  }
  // Select the address space at launch so that the common path uses
  // shared-memory instructions throughout elimination and substitution.
  if (ws.sparse.scratch) {
    solve_sparse<double, true><<<worlds, 32, rows * sizeof(double), stream>>>(
        rows, options, ws, failure);
  } else {
    const int doubles = 2 * rows + ws.pair_count;
    solve_sparse<double><<<worlds, 32, doubles * sizeof(double), stream>>>(
        rows, options, ws, failure);
  }
}
