#pragma once
#include "rapide/gpu/joints.hpp"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace rapide::gpu::detail {

// Pairs use original row numbers, even after reordering. Each column starts
// with its diagonal. Updates target the lower triangle of the trailing system.
struct alignas(16) SparseColumn {
  int first, end, update_begin, update_end;
};
struct SparseUpdate {
  int left, right, target;
};
struct SparseTerm {
  int slot, other;
};

struct SparsePlan {
  std::vector<int> pairs;
  std::vector<SparseColumn> columns;
  std::vector<SparseUpdate> updates;
  std::vector<int> offsets;
  std::vector<SparseTerm> terms;
  // Group incident rows (or the first row per hinge) by body for application.
  std::vector<int> body_offsets, endpoints;
};

// Symbolic minimum-degree elimination, once per model. Include fill slots
// in the factor but only physical couplings in the residual traversal.
inline SparsePlan plan_sparse(int n, const std::vector<int> &physical) {
  if (n < 1 || n > max_joint_rows) {
    throw std::invalid_argument("Invalid sparse joint dimension");
  }
  std::vector<int> graph(n * n), slot(n * n, -1);
  for (int pair : physical) {
    const int a = pair % n, b = pair / n;
    graph[a * n + b] = graph[b * n + a] = 1;
  }
  SparsePlan plan;
  std::vector<bool> active(n, true);
  for (int step = 0; step < n; ++step) {
    int pivot = -1, best = n + 1;
    for (int i = 0; i < n; ++i) {
      if (!active[i]) {
        continue;
      }
      int degree = 0;
      for (int j = 0; j < n; ++j) {
        degree += active[j] && graph[i * n + j];
      }
      if (degree < best) {
        best = degree;
        pivot = i;
      }
    }
    active[pivot] = false;
    const auto append = [&](int row) {
      slot[row * n + pivot] = slot[pivot * n + row] =
          static_cast<int>(plan.pairs.size());
      plan.pairs.push_back(row + n * pivot);
    };
    const int first = static_cast<int>(plan.pairs.size());
    append(pivot);
    for (int i = 0; i < n; ++i) {
      if (active[i] && graph[pivot * n + i]) {
        append(i);
      }
    }
    const int end = static_cast<int>(plan.pairs.size());
    plan.columns.push_back({first, end, 0, 0});
    for (int i = first + 1; i < end; ++i) {
      for (int j = first + 1; j < end; ++j) {
        graph[(plan.pairs[i] % n) * n + plan.pairs[j] % n] = 1;
      }
    }
  }
  for (auto &col : plan.columns) {
    col.update_begin = static_cast<int>(plan.updates.size());
    for (int i = col.first + 1; i < col.end; ++i) {
      for (int j = col.first + 1; j <= i; ++j) {
        const int target = slot[(plan.pairs[i] % n) * n + plan.pairs[j] % n];
        plan.updates.push_back({i, j, target});
      }
    }
    col.update_end = static_cast<int>(plan.updates.size());
  }

  std::vector<std::vector<SparseTerm>> terms(n);
  for (int pair : physical) {
    const int a = pair % n, b = pair / n;
    terms[a].push_back({slot[pair], b});
    if (a != b) {
      terms[b].push_back({slot[pair], a});
    }
  }
  plan.offsets.push_back(0);
  for (const auto &row : terms) {
    plan.terms.insert(plan.terms.end(), row.begin(), row.end());
    plan.offsets.push_back(static_cast<int>(plan.terms.size()));
  }
  return plan;
}
} // namespace rapide::gpu::detail
