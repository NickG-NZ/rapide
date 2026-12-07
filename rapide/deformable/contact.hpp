#pragma once
#include "rapide/deformable/elements.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

/** Self-contact primitives for triangle meshes: point-triangle and edge-edge
 *  squared distances with exact gradients and Hessians, the IPC log barrier,
 *  additive continuous collision detection (Li et al. 2021), and a hash-grid
 *  broad phase. */
namespace rapide::deformable {

/** Second-order forward-mode number over 12 variables: value, gradient and
 *  Hessian. Used to differentiate the closed-form squared distances. */
struct Jet {
  double v = 0;
  Vec12 g = Vec12::Zero();
  Mat12 h = Mat12::Zero();

  static Jet variable(double value, int index) {
    Jet j;
    j.v = value;
    j.g(index) = 1;
    return j;
  }
};

inline Jet operator+(const Jet &a, const Jet &b) {
  return {a.v + b.v, a.g + b.g, a.h + b.h};
}

inline Jet operator-(const Jet &a, const Jet &b) {
  return {a.v - b.v, a.g - b.g, a.h - b.h};
}

inline Jet operator*(const Jet &a, const Jet &b) {
  return {a.v * b.v, a.v * b.g + b.v * a.g,
          a.v * b.h + b.v * a.h + a.g * b.g.transpose() +
              b.g * a.g.transpose()};
}

inline Jet operator/(const Jet &a, const Jet &b) {
  const double r = 1 / b.v;
  const Jet inverse{r, -r * r * b.g,
                    -r * r * b.h + 2 * r * r * r * b.g * b.g.transpose()};
  return a * inverse;
}

template <typename T> using Vec3T = std::array<T, 3>;

template <typename T> Vec3T<T> sub(const Vec3T<T> &a, const Vec3T<T> &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

template <typename T> T dot(const Vec3T<T> &a, const Vec3T<T> &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T> Vec3T<T> cross(const Vec3T<T> &a, const Vec3T<T> &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

/** Squared distance formulas, valid in their own region. */
template <typename T>
T point_point_squared(const Vec3T<T> &p, const Vec3T<T> &q) {
  const auto d = sub(p, q);
  return dot(d, d);
}

template <typename T>
T point_line_squared(const Vec3T<T> &p, const Vec3T<T> &a,
                     const Vec3T<T> &b) {
  const auto e = sub(b, a);
  const auto c = cross(sub(p, a), e);
  return dot(c, c) / dot(e, e);
}

template <typename T>
T point_plane_squared(const Vec3T<T> &p, const Vec3T<T> &a, const Vec3T<T> &b,
                      const Vec3T<T> &c) {
  const auto n = cross(sub(b, a), sub(c, a));
  const T s = dot(sub(p, a), n);
  return s * s / dot(n, n);
}

template <typename T>
T line_line_squared(const Vec3T<T> &a0, const Vec3T<T> &a1,
                    const Vec3T<T> &b0, const Vec3T<T> &b1) {
  const auto n = cross(sub(a1, a0), sub(b1, b0));
  const T s = dot(sub(b0, a0), n);
  return s * s / dot(n, n);
}

/** Which closed-form expression gives the distance: the closest-feature
 *  pair. Indices refer to the four stencil points (0..3). */
struct DistanceType {
  enum Kind { PointPoint, PointLine, PointPlane, LineLine } kind;
  std::array<int, 4> points;
};

/** Closest-feature classification for point p = x[0] and triangle
 *  x[1], x[2], x[3] (Ericson, Real-Time Collision Detection 5.1.5). */
inline DistanceType point_triangle_type(const std::array<Vec3, 4> &x) {
  const Vec3 &p = x[0], &a = x[1], &b = x[2], &c = x[3];
  const Vec3 ab = b - a, ac = c - a, ap = p - a;
  const double d1 = ab.dot(ap), d2 = ac.dot(ap);
  if (d1 <= 0 && d2 <= 0) {
    return {DistanceType::PointPoint, {0, 1}};
  }
  const Vec3 bp = p - b;
  const double d3 = ab.dot(bp), d4 = ac.dot(bp);
  if (d3 >= 0 && d4 <= d3) {
    return {DistanceType::PointPoint, {0, 2}};
  }
  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    return {DistanceType::PointLine, {0, 1, 2}};
  }
  const Vec3 cp = p - c;
  const double d5 = ab.dot(cp), d6 = ac.dot(cp);
  if (d6 >= 0 && d5 <= d6) {
    return {DistanceType::PointPoint, {0, 3}};
  }
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    return {DistanceType::PointLine, {0, 1, 3}};
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    return {DistanceType::PointLine, {0, 2, 3}};
  }
  return {DistanceType::PointPlane, {0, 1, 2, 3}};
}

/** Closest-feature classification for segments x[0]-x[1] and x[2]-x[3].
 *  Nearly parallel segments use the closest endpoint-segment pair. */
inline DistanceType edge_edge_type(const std::array<Vec3, 4> &x) {
  const Vec3 d1 = x[1] - x[0], d2 = x[3] - x[2], r = x[0] - x[2];
  const double a = d1.squaredNorm(), e = d2.squaredNorm(), f = d2.dot(r);
  const double c = d1.dot(r), b = d1.dot(d2);
  const double denominator = a * e - b * b;
  // Endpoint-to-segment candidates: (point, segment start, segment end).
  const auto endpoint = [&]() -> DistanceType {
    const std::array<std::array<int, 3>, 4> options{
        {{0, 2, 3}, {1, 2, 3}, {2, 0, 1}, {3, 0, 1}}};
    double best = std::numeric_limits<double>::infinity();
    DistanceType result{DistanceType::PointPoint, {0, 2}};
    for (const auto &[p, s0, s1] : options) {
      const Vec3 seg = x[s1] - x[s0];
      const double t = std::clamp((x[p] - x[s0]).dot(seg) / seg.squaredNorm(),
                                  0., 1.);
      const double d = (x[p] - x[s0] - t * seg).squaredNorm();
      if (d < best) {
        best = d;
        if (t <= 0) {
          result = {DistanceType::PointPoint, {p, s0}};
        } else if (t >= 1) {
          result = {DistanceType::PointPoint, {p, s1}};
        } else {
          result = {DistanceType::PointLine, {p, s0, s1}};
        }
      }
    }
    return result;
  };
  if (denominator <= 1e-10 * a * e) {
    return endpoint();
  }
  const double s = (b * f - c * e) / denominator;
  const double t = (a * f - b * c) / denominator;
  if (s > 0 && s < 1 && t > 0 && t < 1) {
    return {DistanceType::LineLine, {0, 1, 2, 3}};
  }
  return endpoint();
}

/** Squared distance of a classified stencil, evaluated in scalar type T. */
template <typename T>
T stencil_squared(const DistanceType &type,
                  const std::array<Vec3T<T>, 4> &x) {
  const auto &i = type.points;
  switch (type.kind) {
  case DistanceType::PointPoint:
    return point_point_squared(x[i[0]], x[i[1]]);
  case DistanceType::PointLine:
    return point_line_squared(x[i[0]], x[i[1]], x[i[2]]);
  case DistanceType::PointPlane:
    return point_plane_squared(x[i[0]], x[i[1]], x[i[2]], x[i[3]]);
  case DistanceType::LineLine:
    return line_line_squared(x[i[0]], x[i[1]], x[i[2]], x[i[3]]);
  }
  return T{};
}

enum class PairKind { PointTriangle, EdgeEdge };

inline DistanceType classify(PairKind kind, const std::array<Vec3, 4> &x) {
  return kind == PairKind::PointTriangle ? point_triangle_type(x)
                                         : edge_edge_type(x);
}

inline double squared_distance(PairKind kind, const std::array<Vec3, 4> &x) {
  std::array<Vec3T<double>, 4> p;
  for (int k = 0; k < 4; ++k) {
    p[k] = {x[k].x(), x[k].y(), x[k].z()};
  }
  return stencil_squared(classify(kind, x), p);
}

/** Squared distance with gradient and Hessian over the 12 coordinates. */
inline Jet squared_distance_jet(PairKind kind, const std::array<Vec3, 4> &x) {
  std::array<Vec3T<Jet>, 4> p;
  for (int k = 0; k < 4; ++k) {
    for (int a = 0; a < 3; ++a) {
      p[k][a] = Jet::variable(x[k](a), 3 * k + a);
    }
  }
  return stencil_squared(classify(kind, x), p);
}

/** IPC barrier on squared distance s with activation s_hat:
 *  -(s - s_hat)^2 log(s / s_hat) for 0 < s < s_hat, zero beyond. */
struct Barrier {
  double value = 0, first = 0, second = 0;
};

inline Barrier barrier(double s, double s_hat) {
  if (s >= s_hat) {
    return {};
  }
  if (!(s > 0)) {
    return {std::numeric_limits<double>::infinity(), 0, 0};
  }
  const double d = s - s_hat, l = std::log(s / s_hat);
  return {-d * d * l, -2 * d * l - d * d / s,
          -2 * l - 4 * d / s + d * d / (s * s)};
}

/** Additive CCD (Li et al. 2021): the largest t in [0, t_max] such that
 *  moving the stencil from x along dx keeps its distance above
 *  `separation` times the starting gap. Conservative: never steps through
 *  contact. */
inline double additive_ccd(PairKind kind, std::array<Vec3, 4> x,
                           std::array<Vec3, 4> dx, double t_max = 1,
                           double separation = .1) {
  // Remove common motion and bound relative displacement.
  Vec3 mean = Vec3::Zero();
  for (const auto &d : dx) {
    mean += d;
  }
  mean /= 4;
  for (auto &d : dx) {
    d -= mean;
  }
  double bound;
  if (kind == PairKind::PointTriangle) {
    bound = dx[0].norm() +
            std::max({dx[1].norm(), dx[2].norm(), dx[3].norm()});
  } else {
    bound = std::max(dx[0].norm(), dx[1].norm()) +
            std::max(dx[2].norm(), dx[3].norm());
  }
  if (bound == 0) {
    return t_max;
  }
  double distance = std::sqrt(squared_distance(kind, x));
  const double gap = separation * distance;
  double t = 0, step = (1 - separation) * distance / bound;
  for (int iteration = 0; iteration < 10000; ++iteration) {
    for (int k = 0; k < 4; ++k) {
      x[k] += step * dx[k];
    }
    distance = std::sqrt(squared_distance(kind, x));
    if (t > 0 && distance < gap) {
      break;
    }
    t += step;
    if (t >= t_max) {
      return t_max;
    }
    step = .9 * distance / bound;
  }
  return t;
}

/** Uniform hash grid over axis-aligned boxes. */
class HashGrid {
public:
  explicit HashGrid(double cell) : cell_(cell) {}

  void insert(const Vec3 &low, const Vec3 &high, int id) {
    visit(low, high, [&](std::int64_t key) { cells_[key].push_back(id); });
  }

  template <typename F>
  void query(const Vec3 &low, const Vec3 &high, F &&found) const {
    visit(low, high, [&](std::int64_t key) {
      const auto it = cells_.find(key);
      if (it != cells_.end()) {
        for (int id : it->second) {
          found(id);
        }
      }
    });
  }

private:
  template <typename F>
  void visit(const Vec3 &low, const Vec3 &high, F &&f) const {
    const auto index = [&](double v) {
      return static_cast<std::int64_t>(std::floor(v / cell_));
    };
    for (auto i = index(low.x()); i <= index(high.x()); ++i) {
      for (auto j = index(low.y()); j <= index(high.y()); ++j) {
        for (auto k = index(low.z()); k <= index(high.z()); ++k) {
          f(((i * 73856093) ^ (j * 19349663) ^ (k * 83492791)));
        }
      }
    }
  }

  double cell_;
  std::unordered_map<std::int64_t, std::vector<int>> cells_;
};

/** A candidate contact: four vertex indices (point + triangle, or two
 *  edges) and its kind. */
struct ContactPair {
  PairKind kind;
  std::array<int, 4> vertices;
};

/** Self-contact topology of a triangle mesh: unique edges and broad phase
 *  over positions swept from x0 to x1, inflated by `margin`. Pairs sharing a
 *  vertex are excluded. */
class SelfContact {
public:
  explicit SelfContact(const std::vector<std::array<int, 3>> &triangles)
      : triangles_(triangles) {
    std::vector<std::array<int, 2>> edges;
    for (const auto &t : triangles) {
      for (int k = 0; k < 3; ++k) {
        edges.push_back({std::min(t[k], t[(k + 1) % 3]),
                         std::max(t[k], t[(k + 1) % 3])});
      }
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    edges_ = std::move(edges);
  }

  const std::vector<std::array<int, 2>> &edges() const { return edges_; }

  std::vector<ContactPair> candidates(const Eigen::Matrix3Xd &x0,
                                      const Eigen::Matrix3Xd &x1,
                                      double margin) const {
    const auto box = [&](auto indices, Vec3 &low, Vec3 &high) {
      low = Vec3::Constant(std::numeric_limits<double>::infinity());
      high = -low;
      for (int v : indices) {
        low = low.cwiseMin(x0.col(v)).cwiseMin(x1.col(v));
        high = high.cwiseMax(x0.col(v)).cwiseMax(x1.col(v));
      }
      low.array() -= margin;
      high.array() += margin;
    };
    // Cell size: mean edge length plus margin keeps candidate lists short.
    double length = 0;
    for (const auto &e : edges_) {
      length += (x0.col(e[0]) - x0.col(e[1])).norm();
    }
    const double cell = length / std::max<size_t>(1, edges_.size()) + 2 * margin;
    std::vector<ContactPair> pairs;
    Vec3 low, high;
    HashGrid triangles(cell);
    for (size_t t = 0; t < triangles_.size(); ++t) {
      box(triangles_[t], low, high);
      triangles.insert(low, high, static_cast<int>(t));
    }
    std::vector<int> seen;
    for (int v = 0; v < x0.cols(); ++v) {
      box(std::array<int, 1>{v}, low, high);
      seen.clear();
      triangles.query(low, high, [&](int t) { seen.push_back(t); });
      std::sort(seen.begin(), seen.end());
      seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
      for (int t : seen) {
        const auto &tri = triangles_[t];
        if (tri[0] == v || tri[1] == v || tri[2] == v) {
          continue;
        }
        Vec3 tl, th;
        box(tri, tl, th);
        if (overlap(low, high, tl, th)) {
          pairs.push_back({PairKind::PointTriangle, {v, tri[0], tri[1], tri[2]}});
        }
      }
    }
    HashGrid edges(cell);
    for (size_t e = 0; e < edges_.size(); ++e) {
      box(edges_[e], low, high);
      edges.insert(low, high, static_cast<int>(e));
    }
    for (size_t e = 0; e < edges_.size(); ++e) {
      const auto &a = edges_[e];
      box(a, low, high);
      seen.clear();
      edges.query(low, high, [&](int f) {
        if (f > static_cast<int>(e)) {
          seen.push_back(f);
        }
      });
      std::sort(seen.begin(), seen.end());
      seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
      for (int f : seen) {
        const auto &b = edges_[f];
        if (a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1]) {
          continue;
        }
        Vec3 bl, bh;
        box(b, bl, bh);
        if (overlap(low, high, bl, bh)) {
          pairs.push_back({PairKind::EdgeEdge, {a[0], a[1], b[0], b[1]}});
        }
      }
    }
    return pairs;
  }

  static std::array<Vec3, 4> gather(const Eigen::Matrix3Xd &x,
                                    const ContactPair &pair) {
    return {x.col(pair.vertices[0]), x.col(pair.vertices[1]),
            x.col(pair.vertices[2]), x.col(pair.vertices[3])};
  }

private:
  static bool overlap(const Vec3 &al, const Vec3 &ah, const Vec3 &bl,
                      const Vec3 &bh) {
    return (al.array() <= bh.array()).all() && (bl.array() <= ah.array()).all();
  }

  std::vector<std::array<int, 3>> triangles_;
  std::vector<std::array<int, 2>> edges_;
};

/** Exact test for a segment crossing a triangle's interior (used to verify
 *  that meshes are intersection-free). */
inline bool segment_intersects_triangle(const Vec3 &p, const Vec3 &q,
                                        const Vec3 &a, const Vec3 &b,
                                        const Vec3 &c) {
  const Vec3 n = (b - a).cross(c - a);
  const double dp = (p - a).dot(n), dq = (q - a).dot(n);
  if ((dp > 0 && dq > 0) || (dp < 0 && dq < 0) || dp == dq) {
    return false;
  }
  const Vec3 x = p + dp / (dp - dq) * (q - p);
  const double u = (b - a).cross(x - a).dot(n), v = (c - b).cross(x - b).dot(n),
               w = (a - c).cross(x - c).dot(n);
  return (u > 0 && v > 0 && w > 0) || (u < 0 && v < 0 && w < 0);
}

/** Count edge-triangle crossings between elements sharing no vertex. */
inline int count_self_intersections(
    const Eigen::Matrix3Xd &x, const std::vector<std::array<int, 3>> &triangles) {
  const SelfContact topology(triangles);
  int count = 0;
  for (const auto &e : topology.edges()) {
    for (const auto &t : triangles) {
      if (t[0] == e[0] || t[1] == e[0] || t[2] == e[0] || t[0] == e[1] ||
          t[1] == e[1] || t[2] == e[1]) {
        continue;
      }
      count += segment_intersects_triangle(x.col(e[0]), x.col(e[1]),
                                           x.col(t[0]), x.col(t[1]),
                                           x.col(t[2]));
    }
  }
  return count;
}

} // namespace rapide::deformable
