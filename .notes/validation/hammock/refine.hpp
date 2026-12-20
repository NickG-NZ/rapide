#pragma once
#include "rapide/deformable/contact.hpp"
#include "rapide/deformable/mesh.hpp"
#include <map>

namespace rapide::deformable {
// Split each triangle into four without moving any boundary vertex.
// Regenerating an equilateral grid would change the release height and pins.
inline TriangleMesh bisect_edges(const TriangleMesh &input) {
  const SelfContact topology(input.triangles);
  TriangleMesh result;
  result.vertices.resize(3, input.vertex_count() + topology.edges().size());
  result.vertices.leftCols(input.vertex_count()) = input.vertices;
  std::map<std::pair<int, int>, int> ids;
  int id = input.vertex_count();
  for (auto [i, j] : topology.edges()) {
    result.vertices.col(id) =
        .5 * (input.vertices.col(i) + input.vertices.col(j));
    ids.emplace(std::make_pair(i, j), id++);
  }
  for (auto [a, b, c] : input.triangles) {
    const int ab = ids.at(std::minmax(a, b)), bc = ids.at(std::minmax(b, c)),
              ca = ids.at(std::minmax(c, a));
    result.triangles.insert(
        result.triangles.end(),
        {{a, ab, ca}, {ab, b, bc}, {ca, bc, c}, {ab, bc, ca}});
  }
  return result;
}

// Same independent edge vs face test as count_self_intersections, pruning
// disjoint boxes before testing the segment against the triangle interior.
inline int crossings(const Eigen::Matrix3Xd &x, const SelfContact &mesh,
                     const std::vector<std::array<int, 3>> &faces) {
  HashGrid grid(.015);
  for (size_t i = 0; i < faces.size(); i++) {
    auto [a, b, c] = faces[i];
    grid.insert(x.col(a).cwiseMin(x.col(b)).cwiseMin(x.col(c)),
                x.col(a).cwiseMax(x.col(b)).cwiseMax(x.col(c)), int(i));
  }
  int count = 0, edge = 0;
  std::vector<int> seen(faces.size(), -1);
  for (auto [u, v] : mesh.edges()) {
    grid.query(x.col(u).cwiseMin(x.col(v)), x.col(u).cwiseMax(x.col(v)),
               [&](int i) {
                 if (seen[i] == edge) {
                   return;
                 }
                 seen[i] = edge;
                 auto [a, b, c] = faces[i];
                 if (a == u || b == u || c == u || a == v || b == v || c == v) {
                   return;
                 }
                 count += segment_intersects_triangle(
                     x.col(u), x.col(v), x.col(a), x.col(b), x.col(c));
               });
    ++edge;
  }
  return count;
}
} // namespace rapide::deformable
