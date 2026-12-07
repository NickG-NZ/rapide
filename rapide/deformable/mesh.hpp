#pragma once
#include "rapide/math/linalg.hpp"
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace rapide::deformable {

/** Indexed triangle surface; columns of vertices are positions. */
struct TriangleMesh {
  Eigen::Matrix3Xd vertices;
  std::vector<std::array<int, 3>> triangles;

  int vertex_count() const { return static_cast<int>(vertices.cols()); }

  void validate() const {
    if (!vertices.allFinite()) {
      throw std::invalid_argument("Nonfinite mesh vertex");
    }
    for (const auto &t : triangles) {
      for (int i : t) {
        if (i < 0 || i >= vertex_count()) {
          throw std::invalid_argument("Triangle vertex index out of range");
        }
      }
      if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
        throw std::invalid_argument("Degenerate triangle indices");
      }
    }
  }
};

/** Interior edge (v0, v1) shared by triangles (v0, v1, v2) and (v1, v0, v3),
 *  stored as {v0, v1, v2, v3}. */
using HingeStencil = std::array<int, 4>;

/** Interior edges of a consistently oriented manifold mesh. Throws on
 *  non-manifold edges (more than two incident triangles) or inconsistent
 *  orientation. */
inline std::vector<HingeStencil> hinge_stencils(const TriangleMesh &mesh) {
  struct Side {
    int opposite = -1;
    int count = 0;
  };
  std::map<std::pair<int, int>, Side> directed;
  for (const auto &t : mesh.triangles) {
    for (int k = 0; k < 3; ++k) {
      auto &side = directed[{t[k], t[(k + 1) % 3]}];
      if (++side.count > 1) {
        throw std::invalid_argument(
            "Non-manifold or inconsistently oriented triangle mesh");
      }
      side.opposite = t[(k + 2) % 3];
    }
  }
  std::vector<HingeStencil> hinges;
  for (const auto &[edge, side] : directed) {
    const auto [a, b] = edge;
    if (a > b) {
      continue;
    }
    const auto other = directed.find({b, a});
    if (other != directed.end()) {
      hinges.push_back({a, b, side.opposite, other->second.opposite});
    }
  }
  return hinges;
}

/** Rectangular sheet in the z = 0 plane spanning [0, width] x [0, height],
 *  split into right triangles with alternating diagonals. */
inline TriangleMesh rectangle_sheet(double width, double height, int nx,
                                    int ny) {
  if (!(width > 0) || !(height > 0) || nx < 1 || ny < 1) {
    throw std::invalid_argument("Invalid rectangle sheet");
  }
  TriangleMesh mesh;
  mesh.vertices.resize(3, (nx + 1) * (ny + 1));
  const auto index = [&](int i, int j) { return j * (nx + 1) + i; };
  for (int j = 0; j <= ny; ++j) {
    for (int i = 0; i <= nx; ++i) {
      mesh.vertices.col(index(i, j)) =
          Vec3{width * i / nx, height * j / ny, 0};
    }
  }
  for (int j = 0; j < ny; ++j) {
    for (int i = 0; i < nx; ++i) {
      const int a = index(i, j), b = index(i + 1, j), c = index(i + 1, j + 1),
                d = index(i, j + 1);
      if ((i + j) % 2 == 0) {
        mesh.triangles.push_back({a, b, c});
        mesh.triangles.push_back({a, c, d});
      } else {
        mesh.triangles.push_back({a, b, d});
        mesh.triangles.push_back({b, c, d});
      }
    }
  }
  return mesh;
}

/** Sheet of near-equilateral triangles with edge length `spacing` in the
 *  z = 0 plane. Rows run along x; odd rows are offset by half a spacing.
 *  Covers roughly [0, width] x [0, height]. */
inline TriangleMesh equilateral_sheet(double width, double height,
                                      double spacing) {
  if (!(width > 0) || !(height > 0) || !(spacing > 0)) {
    throw std::invalid_argument("Invalid equilateral sheet");
  }
  const int columns = std::max(1, static_cast<int>(std::round(width / spacing)));
  const double row_height = spacing * std::sqrt(3.) / 2;
  const int rows = std::max(1, static_cast<int>(std::round(height / row_height)));
  TriangleMesh mesh;
  mesh.vertices.resize(3, (columns + 1) * (rows + 1));
  const auto index = [&](int i, int j) { return j * (columns + 1) + i; };
  for (int j = 0; j <= rows; ++j) {
    const double offset = j % 2 ? .5 * spacing : 0;
    for (int i = 0; i <= columns; ++i) {
      mesh.vertices.col(index(i, j)) =
          Vec3{offset + spacing * i, row_height * j, 0};
    }
  }
  for (int j = 0; j < rows; ++j) {
    for (int i = 0; i < columns; ++i) {
      const int a = index(i, j), b = index(i + 1, j), c = index(i + 1, j + 1),
                d = index(i, j + 1);
      if (j % 2 == 0) {
        // The upper row is shifted right: d sits above the midpoint of a-b.
        mesh.triangles.push_back({a, b, d});
        mesh.triangles.push_back({b, c, d});
      } else {
        // The lower row is shifted right: c sits above the midpoint of a-b.
        mesh.triangles.push_back({a, b, c});
        mesh.triangles.push_back({a, c, d});
      }
    }
  }
  return mesh;
}

} // namespace rapide::deformable
