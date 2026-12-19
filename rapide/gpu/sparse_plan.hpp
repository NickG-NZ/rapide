#pragma once
#include "rapide/gpu/joints.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rapide::gpu::detail {

// One warp processes a wave of independent pivots. Use 16-bit offsets
// within a world, but keep 32-bit indices into the full update stream.
inline constexpr int max_branches = 4;
using SparseIndex = std::uint16_t;
static_assert(max_joint_rows * (max_joint_rows + 1) / 2 + max_joint_rows <=
              65535);

struct alignas(8) SparseColumn {
  SparseIndex first, end, row; // Diagonal first. Zero end denotes an idle lane.
  SparseIndex prefix = 0; // External rows before the rest of a five-row panel.
};
struct alignas(8) SparseWave {
  int begin, end;
};
struct alignas(8) SparseUpdate {
  SparseIndex left, right, inverse, target;
};
struct SparseTerm {
  int slot, other;
};

struct SparsePlan {
  std::vector<int> pairs;
  std::vector<SparseWave> waves;
  std::vector<SparseColumn> columns; // max_branches per wave
  std::vector<SparseUpdate> updates;
  std::vector<int> offsets;
  std::vector<SparseTerm> terms;
  // Group incident rows (or the first row per hinge) by body for application.
  std::vector<int> body_offsets, endpoints;
};

// Combine five waves only when each active branch is one dense triangular
// panel with a common set of external rows. At the first wave the branches
// already have disjoint supports, so no inter-branch barrier is needed
// within such a panel. A failed check leaves the scalar schedule usable.
inline constexpr int panel_rows = 5;

inline bool mark_response_panels(int n, SparsePlan &plan) {
  if (plan.waves.empty() || plan.waves.size() % panel_rows) {
    return false;
  }
  for (std::size_t wave = 0; wave < plan.waves.size(); wave += panel_rows) {
    for (int branch = 0; branch < max_branches; ++branch) {
      const auto index = wave * max_branches + branch;
      auto &head = plan.columns[index];
      int prefix = 0;
      if (head.end) {
        if (head.end - head.first < panel_rows) {
          return false;
        }
        while (head.first + 1 + prefix < head.end &&
               plan.pairs[head.first + 1 + prefix] % n < head.row) {
          ++prefix;
        }
        if (head.first + prefix + panel_rows > head.end) {
          return false;
        }
        for (int j = 1; j < panel_rows; ++j) {
          if (plan.pairs[head.first + prefix + j] % n != head.row + j) {
            return false;
          }
        }
      }
      int next = head.end;
      for (int j = 1; j < panel_rows; ++j) {
        const auto col = plan.columns[index + j * max_branches];
        if (!head.end && !col.end) {
          continue;
        }
        if (col.first != next || col.row != head.row + j ||
            col.end - col.first != head.end - head.first - j) {
          return false;
        }
        // The first j internal rows have disappeared from the sorted
        // off-diagonal list. Every other slot must have the same target.
        for (int t = 1; t < col.end - col.first; ++t) {
          const int slot = head.first + t + (t <= prefix ? 0 : j);
          if (plan.pairs[col.first + t] % n != plan.pairs[slot] % n) {
            return false;
          }
        }
        next = col.end;
      }
      head.prefix = SparseIndex(prefix);
    }
  }
  return true;
}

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
  std::vector<int> ready(n), counts;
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

    // A column touches its pivot and all remaining neighbors, including
    // fill. Each neighbor's diagonal and RHS will be modified, so distinct
    // pivots sharing even one neighbor must retain their original order.
    int wave = 0;
    for (int i = first; i < end; ++i) {
      wave = std::max(wave, ready[plan.pairs[i] % n]);
    }
    while (wave < int(counts.size()) && counts[wave] == max_branches) {
      ++wave;
    }
    if (wave == int(counts.size())) {
      counts.push_back(0);
      plan.columns.resize(counts.size() * max_branches);
    }
    plan.columns[wave * max_branches + counts[wave]++] = {
        SparseIndex(first), SparseIndex(end), SparseIndex(pivot)};
    for (int i = first; i < end; ++i) {
      ready[plan.pairs[i] % n] = wave + 1;
    }

    for (int i = first + 1; i < end; ++i) {
      for (int j = first + 1; j < end; ++j) {
        graph[(plan.pairs[i] % n) * n + plan.pairs[j] % n] = 1;
      }
    }
  }

  // Treat the RHS as an extra column after the packed factor. Emit the
  // RHS and lower-triangle Schur updates together for all lanes to share.
  const int rhs = static_cast<int>(plan.pairs.size());
  for (int w = 0; w < int(counts.size()); ++w) {
    const int begin = static_cast<int>(plan.updates.size());
    for (int k = 0; k < counts[w]; ++k) {
      const auto col = plan.columns[w * max_branches + k];
      for (int i = col.first + 1; i < col.end; ++i) {
        const int row = plan.pairs[i] % n;
        plan.updates.push_back({SparseIndex(rhs + col.row), SparseIndex(i),
                                col.first, SparseIndex(rhs + row)});
        for (int j = col.first + 1; j <= i; ++j) {
          const int target = slot[row * n + plan.pairs[j] % n];
          plan.updates.push_back({SparseIndex(i), SparseIndex(j), col.first,
                                  SparseIndex(target)});
        }
      }
    }
    plan.waves.push_back({begin, static_cast<int>(plan.updates.size())});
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
