#pragma once
#include "rapide/gpu/joints.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace rapide::gpu::detail {

// One warp processes a wave of independent pivots. Use 16-bit offsets
// within a world, but keep 32-bit indices into the full update stream.
inline constexpr int max_branches = 4;
using SparseIndex = std::uint16_t;
// Rows and packed widths fit a byte in the default build.
using RowIndex = std::conditional_t<wide_joints, std::uint16_t, std::uint8_t>;
// One bit per hinge.
using HingeMask = std::conditional_t<wide_joints, std::uint64_t, unsigned>;
inline constexpr HingeMask one_hinge = 1;

struct alignas(8) SparseColumn {
  SparseIndex first, end, row; // Diagonal first. Zero end denotes an idle lane.
  SparseIndex prefix = 0; // External rows before the rest of a hinge's panel.
};
// Each lane visits every eighth off-diagonal entry. Include the first
// two destinations with the pivot to avoid dependent index loads on
// short columns. Longer columns continue through the original pair list.
inline constexpr int lanes_per_column = 32 / max_branches;
struct alignas(8) SubstitutionLane {
  SparseIndex first;
  RowIndex row, length; // Includes diagonal. Zero length denotes an idle lane.
  RowIndex targets[2];
};
static_assert(sizeof(SubstitutionLane) == (wide_joints ? 16 : 8));
struct alignas(8) SparseWave {
  int begin, end;
};
struct alignas(8) SparseUpdate {
  SparseIndex left, right, inverse, target;
};

// One hinge's elimination with exactly one neighboring hinge. The
// neighbor's self block receives the Schur update. It may be embedded
// in a wider column with other neighbors before or after its triangle.
struct alignas(8) BranchPanel {
  SparseIndex first;
  RowIndex row, neighbor; // Equal for an unused branch.
  SparseIndex neighbor_first;
  RowIndex width, prefix;
};
static_assert(sizeof(BranchPanel) == (wide_joints ? 16 : 8));
// Residual rows are interleaved in groups of 32. A lane advances one
// stride per term, preserving the order of the original physical entries.
inline constexpr int residual_stride = 32;
static_assert(max_joint_rows % residual_stride == 0);
struct alignas(4) SparseTerm {
  SparseIndex slot, other;
};
struct alignas(4) ResidualRow {
  SparseIndex first, end;
};

// Endpoint indices address the two halves of the matrix kernel's shared
// arrays. The low bits retain the row even for an initially zero fill slot.
struct alignas(4) RowCoupling {
  RowIndex p, q;
  std::uint8_t count;
  std::int8_t linear;
};

inline RowCoupling row_coupling(int a, int b,
                                const std::vector<JointRow> &joints,
                                const std::vector<BodyProperties> &bodies) {
  RowCoupling pair{RowIndex(a), RowIndex(b), 0, 0};
  for (int s = 0; s < 2; ++s) {
    const int id = s ? joints[a].b : joints[a].a;
    if (bodies[id].inverse_mass == 0 ||
        (id != joints[b].a && id != joints[b].b)) {
      continue;
    }
    // If both bodies match, the second term flips both endpoints and
    // therefore has the same sign on the linear contribution.
    if (pair.count++ == 0) {
      const int t = id == joints[b].b;
      pair.p = a + s * max_joint_rows;
      pair.q = b + t * max_joint_rows;
      // Prismatic axes rotate with their joint frame. Assembly evaluates
      // their dot product in the current world.
      if (!joints[a].angular && !joints[b].angular &&
          (joints[a].prismatic || joints[b].prismatic ||
           joints[a].axis == joints[b].axis)) {
        pair.linear = s == t ? 1 : -1;
      }
    }
  }
  return pair;
}

struct SparsePlan {
  std::vector<int> pairs;
  std::vector<SparseWave> waves;
  std::vector<SparseColumn> columns; // max_branches per wave
  std::vector<SubstitutionLane> substitutions; // 32 lanes per wave
  std::vector<SparseColumn> forward_paths;
  SparseIndex serial_rows = 0; // Final pivots handled outside the forward paths.
  std::vector<SparseUpdate> updates;
  std::vector<BranchPanel> branches;
  std::vector<ResidualRow> residual_rows;
  std::vector<SparseTerm> terms;
  // Group incident rows (or the first row per hinge) by body for application.
  std::vector<int> body_offsets, endpoints;
};

// Combine one hinge's waves only when each active branch is one dense
// triangular panel with a common set of external rows. At the first wave
// the branches already have disjoint supports, so no inter-branch barrier
// is needed within such a panel. A failed check leaves the scalar schedule
// usable. A hinge has five rows, or six with a drive row. The planners
// take that count as panel.
inline constexpr int panel_rows = 5;

// Recognize a prefix of the original pivot order. A valid panel touches
// all rows of both hinges in its first wave, so the wave scheduler already guarantees
// that separate branches cannot race on a shared neighbor.
inline void plan_branch_panels(int n, SparsePlan &plan,
                               int panel_rows = detail::panel_rows) {
  plan.branches.clear();
  std::vector<SparseColumn> by_row(n);
  for (auto col : plan.columns) {
    if (col.end) {
      by_row[col.row] = col;
    }
  }
  for (std::size_t w = 0; w + panel_rows <= plan.waves.size(); w += panel_rows) {
    BranchPanel group[max_branches]{};
    for (int lane = 0; lane < max_branches; ++lane) {
      const auto *cols = plan.columns.data() + w * max_branches + lane;
      const auto head = *cols;
      if (!head.end) {
        for (int j = 1; j < panel_rows; ++j) {
          if (cols[j * max_branches].end) {
            return;
          }
        }
        continue;
      }
      if (head.end - head.first != 2 * panel_rows) {
        return;
      }
      const int a = head.row;
      const bool before = plan.pairs[head.first + 1] % n < a;
      const int b = plan.pairs[head.first + (before ? 1 : panel_rows)] % n;
      if (std::abs(a - b) < panel_rows || std::max(a, b) + panel_rows > n) {
        return;
      }
      const auto parent = by_row[b];
      const int width = parent.end - parent.first;
      int prefix = 0;
      while (prefix + 1 < width && plan.pairs[parent.first + prefix + 1] % n < b) {
        ++prefix;
      }
      if (width < prefix + panel_rows) {
        return;
      }
      // Check the exact packed offsets used by the register operations,
      // including the remaining four columns of the neighbor's triangle.
      int first = head.first, next = parent.first;
      for (int j = 0; j < panel_rows; ++j) {
        const auto col = cols[j * max_branches];
        const auto out = by_row[b + j];
        if (col.row != a + j || col.first != first ||
            col.end != first + 2 * panel_rows - j || out.first != next ||
            out.end != next + width - j) {
          return;
        }
        for (int k = 0; k < panel_rows; ++k) {
          const int external = first + (before ? 1 : panel_rows - j) + k;
          const int internal = first + (before ? panel_rows : 0) + k - j;
          if (plan.pairs[external] % n != b + k ||
              (k > j && (plan.pairs[internal] % n != a + k ||
                         plan.pairs[next + prefix + k - j] % n != b + k))) {
            return;
          }
        }
        first = col.end;
        next = out.end;
      }
      group[lane] = {head.first, RowIndex(a), RowIndex(b), parent.first,
                     RowIndex(width), RowIndex(prefix)};
    }
    plan.branches.insert(plan.branches.end(), group, group + max_branches);
  }
}

inline bool mark_response_panels(int n, SparsePlan &plan,
                                 int panel_rows = detail::panel_rows) {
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

// A dense triangle of four hinges, or two triangles of three hinges that
// share one, can finish the forward solve in registers. Check the packed slots and
// target order as well as the shape. Row numbers may jump between panels.
inline SparseIndex serial_forward_rows(int n, const SparsePlan &plan,
                                       int panel_rows = detail::panel_rows) {
  const int waves = static_cast<int>(plan.waves.size());
  for (int rows : {5 * panel_rows, 4 * panel_rows}) {
    if (waves < rows) {
      continue;
    }
    const auto *tail = plan.columns.data() + (waves - rows) * max_branches;
    int slot = tail->first;
    bool matches = true;
    for (int i = 0; i < rows && matches; ++i) {
      const auto *wave = tail + i * max_branches;
      // Wave branches are populated left to right. Only the first may
      // be active here, including on the last pivot in each panel.
      const int end = rows == 5 * panel_rows && i < 2 * panel_rows
                          ? 3 * panel_rows
                          : rows;
      if (wave[1].end || wave->first != slot || wave->end != slot + end - i) {
        matches = false;
        break;
      }
      for (int j = i; j < end; ++j) {
        if (plan.pairs[slot++] % n != tail[j * max_branches].row) {
          matches = false;
          break;
        }
      }
    }
    if (matches && slot == static_cast<int>(plan.pairs.size())) {
      return SparseIndex(rows);
    }
  }
  return 0;
}

// A right hand side supported on one panel can reach only that panel
// and its later neighbors through the factor, including fill. Keep the
// original wave order and a final, unrestricted path for wider supports.
inline void plan_forward_paths(int n, SparsePlan &plan,
                               int panel_rows = detail::panel_rows) {
  plan.forward_paths.clear();
  plan.serial_rows = 0;
  // Paths track reachable hinges in a mask. Larger models use every wave.
  if (n / panel_rows > int(8 * sizeof(HingeMask)) ||
      !mark_response_panels(n, plan, panel_rows)) {
    return;
  }
  plan.serial_rows = serial_forward_rows(n, plan, panel_rows);
  const auto waves = plan.waves.size() - plan.serial_rows;
  const int count = n / panel_rows;
  // The verified panels partition the rows into consecutive hinges. Each path has count slots with zero end marking unused slots.
  plan.forward_paths.resize((count + 1) * count);
  for (int source = 0; source <= count; ++source) {
    auto *next = plan.forward_paths.data() + source * count;
    HingeMask reached = source == count ? ~HingeMask(0) : one_hinge << source;
    for (std::size_t w = 0; w < waves; w += panel_rows) {
      for (int branch = 0; branch < max_branches; ++branch) {
        const auto head = plan.columns[w * max_branches + branch];
        if (!head.end || !(reached & (one_hinge << (head.row / panel_rows)))) {
          continue;
        }
        *next++ = head;
        // Every external row occurs in the first column of the panel.
        for (int i = head.first + 1; i < head.end; ++i) {
          reached |= one_hinge << ((plan.pairs[i] % n) / panel_rows);
        }
      }
    }
  }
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

  if (plan.pairs.size() + n > 65535) {
    throw std::invalid_argument("Joint graph has too much fill for the sparse solver");
  }

  // Store the substitution schedule in lane order for a coalesced read
  // per wave. Relative lengths let lanes check bounds without the offset.
  plan.substitutions.reserve(plan.columns.size() * lanes_per_column);
  for (const auto &col : plan.columns) {
    for (int lane = 0; lane < lanes_per_column; ++lane) {
      SubstitutionLane item{col.first, RowIndex(col.row),
                            RowIndex(col.end - col.first), {}};
      int i = col.first + 1 + lane;
      for (auto &target : item.targets) {
        if (i < col.end) {
          target = RowIndex(plan.pairs[i] % n);
        }
        i += lanes_per_column;
      }
      plan.substitutions.push_back(item);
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
    terms[a].push_back({SparseIndex(slot[pair]), SparseIndex(b)});
    if (a != b) {
      terms[b].push_back({SparseIndex(slot[pair]), SparseIndex(a)});
    }
  }
  for (int first = 0; first < n; first += residual_stride) {
    const int end = std::min(first + residual_stride, n);
    const auto base = plan.terms.size();
    std::size_t height = 0;
    for (int r = first; r < end; ++r) {
      height = std::max(height, terms[r].size());
    }
    plan.terms.resize(base + residual_stride * height);
    for (int r = first; r < end; ++r) {
      const auto start = base + (r - first);
      auto next = start;
      for (auto term : terms[r]) {
        plan.terms[next] = term;
        next += residual_stride;
      }
      if (next > 65535) {
        throw std::invalid_argument("Joint graph is too dense for the sparse solver");
      }
      plan.residual_rows.push_back({SparseIndex(start), SparseIndex(next)});
    }
  }
  return plan;
}
} // namespace rapide::gpu::detail
