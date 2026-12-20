// Perspective depth-buffer renderer for the two saved shell trajectories.
// Geometry and fabric coordinates are read from the simulation at each frame.
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using V = Eigen::Vector3d;
using UV = Eigen::Vector2d;
using Face = std::array<int, 3>;
using Points = std::vector<V>;
constexpr int scale = 3, W = 640 * scale, H = 560 * scale, N = 768;
constexpr double focal = 980. * scale;

double sat(double t) { return std::clamp(t, 0., 1.); }

double smooth(double t) {
  t = sat(t);
  return t * t * (3 - 2 * t);
}

double line(double u, double w, double aa) {
  return smooth(.5 - std::abs(u) / aa + w / aa);
}

double repeat(double u, double period) {
  return u - period * std::round(u / period);
}

struct Frame {
  int base, hz;
  std::array<int, 4> pins;
  Points x, norm, face;
  std::vector<UV> uv;
  std::vector<Face> tris;
  std::ifstream file;

  Frame(const fs::path &path) {
    std::ifstream meta(path / "scene.txt");
    int flying;
    if (!(meta >> base >> flying >> hz)) {
      throw std::runtime_error("Missing scene");
    }
    for (auto &v : pins) {
      meta >> v;
    }
    Face t;
    while (meta >> t[0] >> t[1] >> t[2]) {
      tris.push_back(t);
    }
    file.open(path / "xyz.bin", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    x.resize(base + flying);
    read(0);
    for (int i = 0; i < int(x.size()); ++i) {
      if (i < base) {
        uv.push_back(x[i].head<2>());
      } else {
        uv.emplace_back(x[i].dot(V{std::sqrt(.75), .5, 0}),
                        x[i].z() - .03 - .015 * std::sqrt(.75) * 14);
      }
    }
  }

  void read(int k) {
    const size_t bytes = x.size() * 3 * sizeof(double);
    static_assert(sizeof(V) == 3 * sizeof(double));
    file.seekg(k * bytes);
    file.read(reinterpret_cast<char *>(x.data()), bytes);
    norm.assign(x.size(), V::Zero());
    face.clear();
    for (auto [a, b, c] : tris) {
      V n = (x[b] - x[a]).cross(x[c] - x[a]).normalized();
      face.push_back(n);
      for (int i : {a, b, c}) {
        norm[i] += n;
      }
    }
    for (auto &n : norm) {
      n.normalize();
    }
  }

  // Interpolate homogeneous coordinates for the perspective camera and
  // ordinary barycentric coordinates for the orthographic shadow maps.
  template <bool camera, class F>
  void raster(const Points &p, int width, int height, F visit) const {
    for (size_t f = 0; f < tris.size(); f++) {
      auto [i, j, k] = tris[f];
      const V a = p[i], b = p[j], c = p[k], u = b - a, v = c - a;
      const double det = u.x() * v.y() - u.y() * v.x();
      if (std::abs(det) < 1e-9) {
        continue;
      }
      int left = std::max(0, int(std::min({a.x(), b.x(), c.x()})));
      int last = std::min(width - 1, int(std::max({a.x(), b.x(), c.x()})));
      int first = std::max(0, int(std::min({a.y(), b.y(), c.y()})));
      int low = std::min(height - 1, int(std::max({a.y(), b.y(), c.y()})));
      for (int y = first; y <= low; ++y) {
        for (int x = left; x <= last; ++x) {
          double dx = x + .5 - a.x(), dy = y + .5 - a.y();
          double h = (dx * v.y() - dy * v.x()) / det,
                 t = (dy * u.x() - dx * u.y()) / det;
          double g = 1 - h - t;
          if (std::min({g, h, t}) < -1.e-9) {
            continue;
          }
          double z = g * a.z() + h * b.z() + t * c.z();
          V w{g, h, t};
          if constexpr (camera) {
            w = V{g * a.z(), h * b.z(), t * c.z()} / z;
          }
          const UV q = w[0] * uv[i] + w[1] * uv[j] + w[2] * uv[k];
          bool blue = i >= base;
          // The triangular lattice has a sawtooth selvage. Clip only the
          // outer fringe in material coordinates. Keep tabs at the pins.
          double w0 = blue ? .176 : .2925;
          double h0 = blue ? .1818653348 : .2987787643;
          double edge = w0 - std::abs(q.x());
          double end = h0 - std::abs(q.y());
          if (!blue && q.x() * q.y() > 0) {
            edge += .015 * smooth(1 - end / .032);
          }
          if (edge < -1e-8) {
            continue;
          }
          visit(y * width + x, z, f, w, blue, std::min(edge, end), q);
        }
      }
    }
  }
};

struct Pixel {
  int index;
  V pos, n, color;
  double direct = 0, occlusion = 0;
};

struct Renderer {
  const V eye, forward, right, up;
  const double cy;

  V screen(V p) const {
    V rel = p - eye;
    const double z = rel.dot(forward);
    return {W * .5 + focal * rel.dot(right) / z, cy - focal * rel.dot(up) / z,
            1 / z};
  }

  std::vector<double> z;
  std::vector<float> shadow;
  std::vector<int> indices;
  std::vector<unsigned char> background, rgb;
  std::vector<Pixel> hits;

  explicit Renderer(bool high)
      : eye(high ? V{-.27, -.93, 1.38} : V{.95, -1.15, .55}),
        forward((V{0, 0, high ? -.025 : -.05} - eye).normalized()),
        right(forward.cross(V::UnitZ()).normalized()), up(right.cross(forward)),
        cy((high ? 272. : 304.) * scale), z(W * H), shadow(N * N),
        indices(W * H), background(W * H * 3) {
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        const double rx = (x + .5 - .5 * W) / focal, ry = (cy - y - .5) / focal;
        const V ray = forward + rx * right + ry * up;
        const V p = eye + (-.68 - eye.z()) / ray.z() * ray;
        double grid = std::max(line(repeat(p.x(), .2), .0009, .002),
                               line(repeat(p.y(), .2), .0009, .002));
        double r = p.head<2>().squaredNorm();
        double fade = smooth((1.6 - r) * .93);
        V c = V{249, 249, 246} - V{1, 1, .75} * (6. * y / H + grid * 18 * fade +
                                                 25 * std::exp(-r * 6));
        put(background, y * W + x, c);
      }
    }
  }

  static void put(std::vector<unsigned char> &dst, int i, const V &color) {
    for (int k = 0; k < 3; ++k) {
      dst[3 * i + k] =
          static_cast<unsigned char>(std::clamp(color[k] + .5, 0., 255.));
    }
  }

  void lighting(const Frame &m) {
    // Soft overhead light. Recompute visibility for the folded mesh.
    constexpr int samples = 48;
    const V key = V{-.38, -.72, 1.25}.normalized();
    const V a = key.unitOrthogonal(), b = key.cross(a);
    Points p;
    for (int j = 0; j < samples; ++j) {
      double t = 2.399963 * j, radius = .64 * std::sqrt((j + .5) / samples);
      V L = (key + radius * (std::cos(t) * a + std::sin(t) * b)).normalized();
      V U = L.unitOrthogonal() * (N / .99), B = L.cross(U);
      auto project = [&](const V &x) -> V {
        return {U.dot(x) + N * .5, B.dot(x) + N * .5, x.dot(L)};
      };
      p.clear();
      for (auto &x : m.x) {
        p.push_back(project(x));
      }
      std::fill(shadow.begin(), shadow.end(), -1.f);
      m.raster<false>(p, N, N, [&](int i, double d, int, V, bool, double, UV) {
        shadow[i] = std::max(shadow[i], float(d));
      });
      for (auto &hit : hits) {
        double cos = hit.n.dot(L);
        V q = project(hit.pos);
        int x = int(q.x()), y = int(q.y());
        double depth = (x >= 0 && x < N && y >= 0 && y < N)
                           ? shadow[y * N + x] - q.z()
                           : 0;
        double visibility = 1 - smooth((depth - .00125) / .0015);
        hit.direct += std::max(0., cos) * visibility / samples;
        hit.occlusion += smooth((depth - .002) / .004) / samples;
      }
    }
  }

  void render(const Frame &m) {
    rgb = background;
    std::fill(z.begin(), z.end(), 0.f);
    Points p;
    for (auto &x : m.x) {
      p.push_back(screen(x));
    }
    hits.clear();
    std::fill(indices.begin(), indices.end(), -1);
    m.raster<true>(
        p, W, H,
        [&](int idx, double d, int f, V w, bool blue, double edge, UV q) {
          if (z[idx] >= d) {
            return;
          }
          z[idx] = d;
          auto [i, j, k] = m.tris[f];
          V pos = m.x[i] * w[0] + m.x[j] * w[1] + m.x[k] * w[2];
          V n = m.norm[i] * w[0] + m.norm[j] * w[1] + m.norm[k] * w[2];
          V flat = m.face[f];
          const bool front = flat.dot(eye - pos) > 0;
          n = (n + flat * .18).normalized();
          if (n.dot(flat) < .45) {
            n = flat;
          }
          if (!front) {
            n = -n;
          }
          V c = blue ? (front ? V{55, 119, 205} : V{143, 201, 235})
                     : V{213, 85, 61};
          double hem = 1 - smooth((edge - .007) / .002);
          double seam = line(edge - .008, .00065, .001);
          double stitch =
              line(edge - .004, .00058, .001) *
              smooth((.002 - std::abs(repeat(q.x() + q.y(), .005))) / .001);
          c *= 1. - .11 * hem - .17 * seam;
          c += (V{255, 241, 206} - c) * (.58 * stitch);
          int &id = indices[idx];
          if (id < 0) {
            id = static_cast<int>(hits.size());
            hits.push_back({});
          }
          hits[id] = {idx, pos, n, c};
        });
    lighting(m);
    for (auto &hit : hits) {
      double rim = 1 - sat(hit.n.dot((eye - hit.pos).normalized()));
      double tone =
          .57 + .095 * hit.n.z() + .42 * hit.direct - .125 * hit.occlusion;
      V c = hit.color * tone + V{17, 20, 25} * rim * rim;
      put(rgb, hit.index, c);
    }
    for (int i : m.pins) {
      V center = p[i];
      const double radius = .0105 * focal * center.z();
      for (int y = int(center.y() - radius); y <= center.y() + radius; ++y) {
        for (int x = int(center.x() - radius); x <= center.x() + radius; ++x) {
          if (x < 0 || y < 0 || x >= W || y >= H) {
            continue;
          }
          double u = (x + .5 - center.x()) / radius,
                 v = (center.y() - y - .5) / radius;
          if (u * u + v * v > 1) {
            continue;
          }
          double w = std::sqrt(1 - u * u - v * v);
          if (z[y * W + x] > 1 / (1 / center.z() - .0105 * w)) {
            continue;
          }
          V n{u, v, w};
          double s = sat(n.dot(V{-.48, .67, .56}.normalized()));
          put(rgb, y * W + x,
              V{30, 39, 53} * (.75 + .8 * s) +
                  V::Constant(94 * std::pow(s, 14)));
        }
      }
    }
    std::cout.write(reinterpret_cast<char *>(rgb.data()), rgb.size());
  }
};

int main(int argc, char **argv) {
  const bool high = argc == 6 && std::string_view(argv[5]) == "--high";
  if ((argc != 5 && !high) || std::stoi(argv[4]) < 1) {
    return 2;
  }
  Frame mesh(argv[1]);
  Renderer render(high);
  for (int i = std::stoi(argv[2]); i <= std::stoi(argv[3]);
       i += std::stoi(argv[4])) {
    mesh.read(i);
    render.render(mesh);
  }
}
