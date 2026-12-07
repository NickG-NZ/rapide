#pragma once

#include "rapide/deformable/shell.hpp"
#include <algorithm>
#include <deque>
#include <vector>

namespace rapide::deformable {

/** Vertex neighbors through triangle edges. */
inline std::vector<std::vector<int>>
vertex_neighbors(const std::vector<std::array<int, 3>> &triangles,
                 int vertex_count) {
  std::vector<std::vector<int>> neighbors(vertex_count);
  for (const auto &t : triangles) {
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        if (a != b) {
          neighbors[t[a]].push_back(t[b]);
        }
      }
    }
  }
  for (auto &list : neighbors) {
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
  }
  return neighbors;
}

/** Greedy graph aggregation (as in smoothed-aggregation multigrid): every
 *  vertex whose whole `radius`-hop ball is still unassigned seeds an
 *  aggregate containing that ball; leftover vertices then join the nearest
 *  aggregate by breadth-first growth. Returns the aggregate of each vertex
 *  and the number of aggregates. Components without a seed form their own
 *  aggregate. */
inline std::vector<int>
aggregate_vertices(const std::vector<std::vector<int>> &neighbors, int radius,
                   int &count) {
  const int n = static_cast<int>(neighbors.size());
  std::vector<int> owner(n, -1), depth(n, -1), ball;
  count = 0;
  const auto collect = [&](int seed) {
    ball.clear();
    ball.push_back(seed);
    depth[seed] = 0;
    for (size_t k = 0; k < ball.size(); ++k) {
      const int v = ball[k];
      if (depth[v] == radius) {
        continue;
      }
      for (int u : neighbors[v]) {
        if (depth[u] < 0) {
          depth[u] = depth[v] + 1;
          ball.push_back(u);
        }
      }
    }
    for (int v : ball) {
      depth[v] = -1;
    }
  };
  for (int seed = 0; seed < n; ++seed) {
    if (owner[seed] >= 0) {
      continue;
    }
    collect(seed);
    if (std::all_of(ball.begin(), ball.end(),
                    [&](int v) { return owner[v] < 0; })) {
      for (int v : ball) {
        owner[v] = count;
      }
      ++count;
    }
  }
  // Leftovers join an adjacent aggregate, growing outward.
  std::deque<int> queue;
  for (int v = 0; v < n; ++v) {
    if (owner[v] >= 0) {
      queue.push_back(v);
    }
  }
  while (true) {
    while (!queue.empty()) {
      const int v = queue.front();
      queue.pop_front();
      for (int u : neighbors[v]) {
        if (owner[u] < 0) {
          owner[u] = owner[v];
          queue.push_back(u);
        }
      }
    }
    const auto it = std::find(owner.begin(), owner.end(), -1);
    if (it == owner.end()) {
      break;
    }
    *it = count++;
    queue.push_back(static_cast<int>(it - owner.begin()));
  }
  return owner;
}

/** A set of vertices solved together, with every element touching them. */
struct Patch {
  std::vector<int> vertices, triangles, hinges;
};

/** Patches covering the mesh and a coloring: patches of one color share no
 *  vertex and no element, so they can be solved in parallel. */
struct PatchSet {
  std::vector<Patch> patches;
  std::vector<std::vector<int>> colors;
};

/** Aggregates of the given hop radius, each grown by `overlap` rings. */
inline PatchSet make_patches(const Shell &shell, int radius, int overlap) {
  const int n = shell.vertex_count();
  const auto neighbors = vertex_neighbors(shell.triangles(), n);
  int count = 0;
  const auto owner = aggregate_vertices(neighbors, radius, count);
  PatchSet set;
  set.patches.resize(count);
  for (int v = 0; v < n; ++v) {
    set.patches[owner[v]].vertices.push_back(v);
  }
  std::vector<char> inside(n, 0);
  std::vector<int> mark_t(shell.triangles().size(), -1),
      mark_h(shell.hinges().size(), -1);
  for (int p = 0; p < count; ++p) {
    auto &patch = set.patches[p];
    for (int v : patch.vertices) {
      inside[v] = 1;
    }
    for (int ring = 0; ring < overlap; ++ring) {
      const auto current = patch.vertices;
      for (int v : current) {
        for (int u : neighbors[v]) {
          if (!inside[u]) {
            inside[u] = 1;
            patch.vertices.push_back(u);
          }
        }
      }
    }
    std::sort(patch.vertices.begin(), patch.vertices.end());
    for (int v : patch.vertices) {
      inside[v] = 0;
      for (const auto &[t, local] : shell.triangle_incidence(v)) {
        if (mark_t[t] != p) {
          mark_t[t] = p;
          patch.triangles.push_back(t);
        }
      }
      for (const auto &[h, local] : shell.hinge_incidence(v)) {
        if (mark_h[h] != p) {
          mark_h[h] = p;
          patch.hinges.push_back(h);
        }
      }
    }
  }
  // Conflict: two patches touching a common element (this includes sharing
  // a vertex). Greedy coloring of the conflict graph.
  std::vector<std::vector<int>> by_triangle(shell.triangles().size()),
      by_hinge(shell.hinges().size());
  for (int p = 0; p < count; ++p) {
    for (int t : set.patches[p].triangles) {
      by_triangle[t].push_back(p);
    }
    for (int h : set.patches[p].hinges) {
      by_hinge[h].push_back(p);
    }
  }
  std::vector<int> color(count, -1);
  std::vector<int> used;
  for (int p = 0; p < count; ++p) {
    used.assign(used.size(), 0);
    const auto block = [&](const std::vector<int> &others) {
      for (int q : others) {
        if (color[q] >= 0) {
          if (color[q] >= static_cast<int>(used.size())) {
            used.resize(color[q] + 1, 0);
          }
          used[color[q]] = 1;
        }
      }
    };
    for (int t : set.patches[p].triangles) {
      block(by_triangle[t]);
    }
    for (int h : set.patches[p].hinges) {
      block(by_hinge[h]);
    }
    int c = 0;
    while (c < static_cast<int>(used.size()) && used[c]) {
      ++c;
    }
    color[p] = c;
    if (c >= static_cast<int>(set.colors.size())) {
      set.colors.resize(c + 1);
    }
    set.colors[c].push_back(p);
  }
  return set;
}

} // namespace rapide::deformable
