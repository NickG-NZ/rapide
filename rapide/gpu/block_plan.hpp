#pragma once
#include "rapide/gpu/packing.hpp"
#include <algorithm>
#include <map>
#include <set>

namespace rapide::gpu::detail {
// Elimination of one mechanism's joints, a dense block per joint. A joint
// of any type has at most six rows, including its drive. Joints couple when
// they share a moving body. Closed loops only add blocks.
inline constexpr int block_rows = 6;

// A diagonal block stores the inverse of its triangular factor.
struct JointBlock {
  int first, width; // joint rows
  int diagonal;
  int before, after, end; // couplings to earlier joints, then to later ones
};
// One row of a block: subtract the products of the terms, then multiply by
// the inverse factor of the column's joint.
struct FactorRow {
  int out, diagonal;
  int begin, end;
  short row, width;
};
struct FactorTerm {
  int left, right, width;
};
// One row of the matrix before elimination.
struct MatrixRow {
  int row, first, out, width;
};
struct Coupling {
  int block, joint;
};
struct BlockLevel {
  int diagonal_begin, diagonal_end; // in factor_rows
  int cross_end;                    // the other blocks of these columns
  int rows_begin, rows_end;         // in row_order
};

struct BlockPlan {
  std::vector<JointRow> rows;
  std::vector<DriveGain> gains;
  std::vector<int> gain_of_row, joint_of_row;
  std::vector<JointBlock> joints;
  std::vector<BlockLevel> levels;
  std::vector<int> row_order;
  std::vector<FactorRow> factor_rows;
  std::vector<FactorTerm> factor_terms;
  std::vector<MatrixRow> matrix_rows;
  std::vector<Coupling> couplings;
  // Joints that a load on each body reaches, in elimination order. place
  // gives the first row of each joint in a column that stores only those.
  std::vector<int> path_begin, path, place, path_rows;
  // Joints at each moving body, as 2 * joint + (the body is its second).
  std::vector<int> incident_begin, incident;
  int size = 0, longest = 0;
  bool loops = false; // joints can be redundant
};

inline BlockPlan plan_blocks(const Model &model, std::span<const JointDrive> drives) {
  BlockPlan p;
  const auto hard = pack_joints(model, false);
  const int count = int(model.joints.size()), bodies = int(model.bodies.size());
  std::vector<int> drive_of(count, -1);
  for (std::size_t d = 0; d < drives.size(); ++d) {
    validate_drive(model, drives[d]);
    if (drives[d].target_velocity != 0) {
      throw std::invalid_argument("Maximal CUDA drives need zero target velocity");
    }
    auto &slot = drive_of.at(drives[d].joint);
    if (slot >= 0) {
      throw std::invalid_argument("A joint can have only one drive");
    }
    slot = int(d);
  }
  std::size_t next = 0;
  for (int j = 0; j < count; ++j) {
    JointBlock b{int(p.rows.size())};
    const auto type = model.joints[j].type;
    for (int k = maximal::JointConstraints(type).rows(); k > 0; --k) {
      p.rows.push_back(hard[next++]);
      p.gain_of_row.push_back(-1);
    }
    if (const int d = drive_of[j]; d >= 0) {
      // The third row of the joint frame measures the joint coordinate.
      auto row = pack_joint(model, model.joints[j]);
      row.axis = 2;
      row.angular = type == JointType::Revolute;
      p.gain_of_row.push_back(int(p.gains.size()));
      p.rows.push_back(row);
      p.gains.push_back({drives[d].stiffness, drives[d].damping, drives[d].armature,
                         drives[d].effort_limit, d, row.angular});
    }
    b.width = int(p.rows.size()) - b.first;
    p.joint_of_row.insert(p.joint_of_row.end(), b.width, j);
    p.joints.push_back(b);
  }

  std::vector<std::set<int>> graph(count);
  std::vector<std::vector<int>> at(bodies);
  std::vector<int> root(bodies);
  p.incident_begin.push_back(0);
  for (int b = 0; b < bodies; ++b) {
    const bool moves = model.bodies[b].dynamic();
    root[b] = moves ? b : -1;
    for (int j = 0; moves && j < count; ++j) {
      const auto &joint = model.joints[j];
      if (joint.a == b || joint.b == b) {
        at[b].push_back(j);
        p.incident.push_back(2 * j + (joint.b == b));
      }
    }
    p.incident_begin.push_back(int(p.incident.size()));
    for (int i : at[b]) {
      for (int j : at[b]) {
        if (i != j) {
          graph[i].insert(j);
        }
      }
    }
  }
  // All fixed bodies are one.
  const auto find = [&](int b) {
    while (b >= 0 && root[b] != b) {
      b = root[b];
    }
    return b;
  };
  for (const auto &j : model.joints) {
    const int a = find(j.a), b = find(j.b);
    p.loops |= a == b;
    if (a != b) {
      root[std::max(a, b)] = std::min(a, b);
    }
  }
  const auto physical = graph;

  // Eliminate the joint that couples the fewest rows. In a tie prefer the
  // one that waits for the fewest others, which keeps the levels few.
  std::vector<std::vector<int>> later(count), earlier(count);
  std::vector<int> rank(count, -1), level(count), sequence;
  for (int step = 0; step < count; ++step) {
    int best = -1, least = 0;
    for (int j = 0; j < count; ++j) {
      int cost = 0;
      for (int i : graph[j]) {
        cost += p.joints[i].width;
      }
      if (rank[j] < 0 && (best < 0 || cost < least ||
                          (cost == least && level[j] < level[best]))) {
        best = j;
        least = cost;
      }
    }
    rank[best] = step;
    sequence.push_back(best);
    later[best].assign(graph[best].begin(), graph[best].end());
    for (int i : later[best]) {
      graph[i].erase(best);
      level[i] = std::max(level[i], level[best] + 1);
      for (int j : later[best]) {
        if (i != j) {
          graph[i].insert(j);
        }
      }
    }
  }
  std::map<std::pair<int, int>, int> block;
  for (int j : sequence) {
    auto &b = p.joints[j];
    std::sort(later[j].begin(), later[j].end(),
              [&](int a, int c) { return rank[a] < rank[c]; });
    b.diagonal = block[{j, j}] = p.size;
    p.size += b.width * b.width;
    for (int i : later[j]) {
      block[{i, j}] = p.size;
      p.size += p.joints[i].width * b.width;
      earlier[i].push_back(j);
    }
  }
  for (const auto &[key, start] : block) {
    const auto [i, j] = key;
    for (int r = 0; (i == j || physical[i].count(j)) && r < p.joints[i].width; ++r) {
      p.matrix_rows.push_back({p.joints[i].first + r, p.joints[j].first,
                               start + r * p.joints[j].width, p.joints[j].width});
    }
  }
  for (int j = 0; j < count; ++j) {
    auto &b = p.joints[j];
    b.before = int(p.couplings.size());
    for (int k : earlier[j]) {
      p.couplings.push_back({block[{j, k}], k});
    }
    b.after = int(p.couplings.size());
    for (int i : later[j]) {
      p.couplings.push_back({block[{i, j}], i});
    }
    b.end = int(p.couplings.size());
  }
  const int depth = count ? *std::max_element(level.begin(), level.end()) + 1 : 0;
  for (int l = 0; l < depth; ++l) {
    BlockLevel out{};
    out.rows_begin = int(p.row_order.size());
    const auto add = [&](int i, int j) {
      const int begin = int(p.factor_terms.size());
      for (int k : earlier[j]) {
        if (const auto left = block.find({i, k}); left != block.end()) {
          p.factor_terms.push_back({left->second, block[{j, k}], p.joints[k].width});
        }
      }
      const int width = p.joints[j].width;
      for (int r = 0; r < p.joints[i].width; ++r) {
        p.factor_rows.push_back({block[{i, j}] + r * width, p.joints[j].diagonal, begin,
                                 int(p.factor_terms.size()), short(r), short(width)});
      }
    };
    out.diagonal_begin = int(p.factor_rows.size());
    for (int j : sequence) {
      if (level[j] == l) {
        add(j, j);
        for (int r = 0; r < p.joints[j].width; ++r) {
          p.row_order.push_back(p.joints[j].first + r);
        }
      }
    }
    out.diagonal_end = int(p.factor_rows.size());
    for (int j : sequence) {
      for (int i : level[j] == l ? later[j] : std::vector<int>{}) {
        add(i, j);
      }
    }
    out.cross_end = int(p.factor_rows.size());
    out.rows_end = int(p.row_order.size());
    p.levels.push_back(out);
  }
  p.path_begin.push_back(0);
  for (int b = 0; b < bodies; ++b) {
    std::vector<bool> reached(count);
    for (int j : at[b]) {
      reached[j] = true;
    }
    int rows = 0;
    const auto first = p.place.size();
    p.place.resize(first + count, -1);
    for (int j : sequence) {
      if (reached[j]) {
        p.place[first + j] = rows;
        rows += p.joints[j].width;
        p.path.push_back(j);
        for (int i : later[j]) {
          reached[i] = true;
        }
      }
    }
    p.path_begin.push_back(int(p.path.size()));
    p.path_rows.push_back(rows);
    p.longest = std::max(p.longest, rows);
  }
  return p;
}
} // namespace rapide::gpu::detail
