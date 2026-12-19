// Standalone Oxford drop experiment. Rapide shell forces, small explicit
// steps and a local sequential impulse solve for two-way rigid contact.
#include "rapide/deformable/contact.hpp"
#include "scene.hpp"
#include <Eigen/LU>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace rapide;
using namespace rapide::deformable;
using Matrix = Eigen::Matrix3Xd;

namespace {
using namespace oxford;

// Closest point to the sphere center (origin) on a triangle.
Vec3 weights(const Vec3 &a, const Vec3 &b, const Vec3 &c) {
  const Vec3 e = b - a, f = c - a;
  double d1 = -e.dot(a), d2 = -f.dot(a);
  if (d1 <= 0 && d2 <= 0) {
    return {1, 0, 0};
  }
  double d3 = -e.dot(b), d4 = -f.dot(b);
  if (d3 >= 0 && d4 <= d3) {
    return {0, 1, 0};
  }
  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    double t = d1 / (d1 - d3);
    return {1 - t, t, 0};
  }
  double d5 = -e.dot(c), d6 = -f.dot(c);
  if (d6 >= 0 && d5 <= d6) {
    return {0, 0, 1};
  }
  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    double t = d2 / (d2 - d6);
    return {1 - t, 0, t};
  }
  double va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 >= d3 && d5 >= d6) {
    double t = (d4 - d3) / (d4 - d3 + d5 - d6);
    return {0, 1 - t, t};
  }
  return Vec3(va, vb, vc) / (va + vb + vc);
}

struct Body {
  Vec3 center{0, 0, .343}, velocity = Vec3::Zero(), spin = Vec3::Zero();
};

struct Pair {
  bool sphere;
  int count;
  std::array<int, 4> ids;
  Eigen::Vector4d w;
  Vec3 normal;
  double target;
  Mat3 response;
  Vec3 impulse = Vec3::Zero();
};

struct Simulation {
  TriangleMesh rest;
  Shell sheet;
  Matrix x, v;
  std::vector<Mat3> mobility;
  SelfContact topology;
  std::vector<ContactPair> nearby;
  Matrix last;
  Body ball;
  std::vector<Pair> pairs;
  std::vector<std::array<int, 2>> edges;
  double ballGap, boardGap, rigidGap;
  int sweeps;
  double dt;

  Simulation(int n, int hz, int iterations)
      : rest(grid(n)), sheet(rest, material), x(rest.vertices),
        v(Matrix::Zero(3, x.cols())), mobility(x.cols()),
        topology(rest.triangles), sweeps(iterations), dt(1. / hz) {
    for (auto t : sheet.triangles()) {
      for (int a = 0; a < 3; ++a) {
        const int i = t[a], j = t[(a + 1) % 3];
        if (i < j) {
          edges.push_back({i, j});
        }
      }
    }
    pairs.reserve(x.cols() * 2);
  }

  // Constant normal during this substep, equal and opposite impulse on
  // the rigid body and the barycentric cloth sample.
  void add(bool sphere, int count, std::array<int, 3> ids, Vec3 w, Vec3 n,
           double gap) {
    addPair(sphere, count, {ids[0], ids[1], ids[2], 0}, {w[0], w[1], w[2], 0.},
            n, gap);
  }

  void addPair(bool sphere, int count, std::array<int, 4> ids,
               Eigen::Vector4d w, Vec3 n, double gap) {
    if (gap > .001) {
      return;
    }
    Mat3 k = Mat3::Zero();
    for (int j = 0; j < count; ++j) {
      k += w[j] * w[j] * mobility[ids[j]];
    }
    if (sphere) {
      k += Mat3::Identity() / mass +
           (radius * radius / inertia) * (Mat3::Identity() - n * n.transpose());
    }
    // Predict closure of positive gaps. Correct a small fraction of existing
    // overlap per step so a newly sampled lip cannot kick the sheet.
    pairs.push_back(
        {sphere, count, ids, w, n, -gap * (gap < 0 ? .08 : 1.) / dt, k});
  }

  // Rectangular slab with a circular bore. For a sample near a corner
  // use the nearest material point, including the top and bottom rims.
  double board(const Vec3 &p, Vec3 &n) const {
    double r = std::hypot(p.x(), p.y());
    double z = std::clamp(p.z(), top - .010, top);
    Vec3 q{std::clamp(p.x(), -half, half), std::clamp(p.y(), -half, half), z};
    if (r < hole) {
      if (r > 1e-12) {
        q.head<2>() = p.head<2>() * (hole / r);
      } else {
        q.head<2>() = Vec3(hole, 0, 0).head<2>();
      }
    }
    Vec3 diff = p - q;
    double dist = diff.norm();
    if (dist > 1e-12) {
      n = diff / dist;
      return dist;
    }
    double best = p.z() - top;
    n = Vec3::UnitZ();
    if (top - .010 - p.z() > best) {
      best = top - .010 - p.z();
      n = -Vec3::UnitZ();
    }
    if (hole - r > best) {
      best = hole - r;
      n = Vec3(-p.x() / r, -p.y() / r, 0);
    }
    for (int j = 0; j < 2; ++j) {
      if (std::abs(p[j]) - half > best) {
        best = std::abs(p[j]) - half;
        n = std::copysign(1., p[j]) * Vec3::Unit(j);
      }
    }
    return best;
  }

  void support(const Vec3 &pos, int a, int b, double t) {
    if (pos.z() > top + .002 || pos.z() < top - .012) {
      return;
    }
    Vec3 n;
    double gap = board(pos, n) - skin;
    boardGap = std::min(boardGap, gap);
    add(false, t == 0 ? 1 : 2, {a, b, 0}, {1 - t, t, 0}, n, gap);
  }

  void self_contact() {
    // A pair at distance > 6.4 mm cannot enter the active band before
    // at least one vertex moves 2.5 mm.
    if (!last.size() ||
        (x - last).colwise().squaredNorm().maxCoeff() >= .0025 * .0025) {
      nearby.clear();
      for (auto &pair : topology.candidates(x, x, .0032)) {
        if (squared_distance(pair.kind, SelfContact::gather(x, pair)) <
            .0064 * .0064) {
          nearby.push_back(pair);
        }
      }
      last = x;
    }
    for (const auto &pair : nearby) {
      const auto pts = SelfContact::gather(x, pair);
      Eigen::Vector4d w;
      if (pair.kind == PairKind::PointTriangle) {
        w[0] = 1;
        w.tail<3>() =
            -weights(pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0]);
      } else {
        const Vec3 u = pts[1] - pts[0], v = pts[3] - pts[2],
                   r = pts[0] - pts[2];
        const double a = u.dot(u), b = u.dot(v), c = u.dot(r), e = v.dot(v),
                     f = v.dot(r);
        const double det = a * e - b * b;
        double s = det > 1.e-12 * a * e
                       ? std::clamp((b * f - c * e) / det, 0., 1.)
                       : 0.;
        double t = std::clamp((b * s + f) / e, 0., 1.);
        s = std::clamp((t * b - c) / a, 0., 1.);
        w << 1 - s, s, -(1 - t), -t;
      }
      const Vec3 d =
          w[0] * pts[0] + w[1] * pts[1] + w[2] * pts[2] + w[3] * pts[3];
      if (d.squaredNorm() < .0014 * .0014) {
        addPair(false, 4, pair.vertices, w, d.normalized(),
                d.norm() - 2 * skin);
      }
    }
  }

  void contacts() {
    pairs.clear();
    ballGap = 1.;
    boardGap = 1.;
    self_contact();
    Vec3 n;
    rigidGap = board(ball.center, n) - radius;
    add(true, 0, {0, 0, 0}, Vec3::Zero(), n, rigidGap);
    for (int i = 0; i < x.cols(); ++i) {
      support(x.col(i), i, 0, 0);
    }
    // Extra quadrature where a mesh edge crosses a board lip.
    for (auto [i, j] : edges) {
      Vec3 p = x.col(i), q = x.col(j);
      if (std::min(p.z(), q.z()) > top + .002 ||
          std::max(p.z(), q.z()) < top - .012) {
        continue;
      }
      if (p.head<2>().squaredNorm() > .0121 &&
          q.head<2>().squaredNorm() > .0121 &&
          std::max(p.head<2>().cwiseAbs().maxCoeff(),
                   q.head<2>().cwiseAbs().maxCoeff()) < .295) {
        continue;
      }
      if (p.z() > top + skin && q.z() > top + skin) {
        continue;
      }
      // Also sample the transition from the top to the side of a lip.
      // Resolve this location even when it falls between quadrature points.
      auto side = [](Vec3 a) {
        return std::max(a.head<2>().cwiseAbs().maxCoeff() - half,
                        hole - a.head<2>().norm());
      };
      double dp = p.z() - top - side(p), dq = q.z() - top - side(q);
      if (dp * dq < 0) {
        double t = dp / (dp - dq);
        for (int k = 0; k < 2; ++k) {
          Vec3 a = (1 - t) * p + t * q;
          t = std::clamp(t + (a.z() - top - side(a)) / (dp - dq), 0., 1.);
        }
        support((1 - t) * p + t * q, i, j, t);
      }
      for (int l = 1; l < 8; ++l) {
        double t = l / 8.;
        Vec3 s = (1 - t) * p + t * q;
        if (std::abs(s.head<2>().squaredNorm() - hole * hole) < .00060 ||
            std::abs(s.head<2>().cwiseAbs().maxCoeff() - half) < .004) {
          support(s, i, j, t);
        }
      }
    }
    for (auto t : sheet.triangles()) {
      const Vec3 a = x.col(t[0]) - ball.center;
      if (a.squaredNorm() > .22 * .22) {
        continue;
      }
      const Vec3 b = x.col(t[1]) - ball.center, c = x.col(t[2]) - ball.center;
      const Vec3 w = weights(a, b, c);
      const Vec3 d = w.x() * a + w.y() * b + w.z() * c;
      double dist = d.norm(), gap = dist - radius - skin;
      ballGap = std::min(ballGap, gap);
      if (gap < .001) {
        add(true, 3, t, -w, -d / dist, gap);
      }
    }
  }

  void apply(Pair &c) {
    Vec3 u = Vec3::Zero();
    for (int j = 0; j < c.count; ++j) {
      u += c.w[j] * v.col(c.ids[j]);
    }
    Vec3 arm = -radius * c.normal;
    if (c.sphere) {
      u += ball.velocity + ball.spin.cross(arm);
    }
    const Vec3 &n = c.normal;
    double old = c.impulse.dot(n);
    if (old <= 0 && u.dot(n) >= c.target) {
      return;
    }
    const Vec3 kn = c.response * n;
    double next = std::max(0., old + (c.target - u.dot(n)) / kn.dot(n));
    Vec3 updated = Vec3::Zero();
    if (next > 0) {
      u += kn * (next - old);
      Vec3 tangent = u - n * u.dot(n);
      // Project tangential impulse onto the Coulomb disk.
      Vec3 f = c.impulse - old * n -
               tangent * (1.5 / (c.response.trace() - kn.dot(n)));
      if (f.squaredNorm() > mu * mu * next * next) {
        f *= mu * next / f.norm();
      }
      updated = n * next + f;
    }
    Vec3 impulse = updated - c.impulse;
    c.impulse = updated;
    for (int j = 0; j < c.count; ++j) {
      v.col(c.ids[j]) += c.w[j] * (mobility[c.ids[j]] * impulse);
    }
    if (c.sphere) {
      ball.velocity += impulse / mass;
      ball.spin += arm.cross(impulse) / inertia;
    }
  }

  void advance(bool release, double load) {
    Matrix f = -sheet.gradient(x);
    for (auto &a : mobility) {
      a.setZero();
    }
    // Explicit evaluation of the same face-normal inertia and drag as the
    // Oxford replay. Added inertia carries no gravitational load.
    int idx = 0;
    for (const auto &t : sheet.triangles()) {
      const Vec3 d =
          (x.col(t[1]) - x.col(t[0])).cross(x.col(t[2]) - x.col(t[0]));
      const double area2 = d.norm();
      Vec3 n = d / area2;
      const double m =
          material.area_density * sheet.triangle_rests()[idx++].area / 3.;
      Mat3 extra = (1.25 * m) * n * n.transpose();
      for (int i : t) {
        const double speed = n.dot(v.col(i));
        mobility[i] += extra;
        f.col(i) -=
            speed * (3. * m + 1.2 * 4.8 * area2 / 12. * std::abs(speed)) * n;
      }
    }
    for (int i = 0; i < x.cols(); ++i) {
      double m = sheet.masses()(i);
      mobility[i].diagonal().array() += m;
      mobility[i] = mobility[i].inverse().eval();
      v.col(i) += dt * (mobility[i] * (f.col(i) + m * gravity));
    }
    if (release) {
      // Optional ideal vertical support carries (1 - load) of the weight.
      ball.velocity += (dt * load) * gravity;
    } else {
      v *= std::exp(
          -16. * dt); // Relax the initially flat overhangs before release only.
    }
    contacts();
    for (int s = 0; s < sweeps; ++s) {
      if (s % 2) {
        for (auto i = pairs.rbegin(); i != pairs.rend(); ++i) {
          apply(*i);
        }
      } else {
        for (auto &c : pairs) {
          apply(c);
        }
      }
    }
    x += dt * v;
    ball.center += dt * ball.velocity;
    if (!x.allFinite() || !ball.center.allFinite() || ballGap < -.002 ||
        rigidGap < -.002 || boardGap < -.002) {
      throw std::runtime_error("Nonfinite state or excessive penetration");
    }
  }
};

} // namespace

int main(int argc, char **argv) {
  if (argc < 7 || argc > 9) {
    return 1;
  }
  int n = std::stoi(argv[1]), hz = std::stoi(argv[2]),
      iter = std::stoi(argv[3]);
  int warm = std::stoi(argv[4]), frames = std::stoi(argv[5]);
  if (n < 20 || n % 10 || hz < 6000 || hz % 120 || iter < 1 || warm < 0 ||
      frames < 1) {
    return 1;
  }
  const double ramp = argc == 9 ? std::stod(argv[8]) : 0.;
  if (!std::isfinite(ramp) || ramp < 0) {
    return 1;
  }
  const double gap = argc >= 8 ? std::stod(argv[7]) : 0.;
  if (!std::isfinite(gap) || gap < 0) {
    return 1;
  }
  Simulation sim(n, hz, iter);
  const std::string prefix = argv[6];
  std::ofstream out(prefix + ".bin", std::ios::binary), csv(prefix + ".csv");
  if (!out || !csv) {
    return 1;
  }
  csv << "time_s,x_m,y_m,z_m,vz_m_s,cloth_center_m,min_sphere_cloth_gap_m,min_"
         "sphere_board_gap_m,min_cloth_board_gap_m\n";
  csv << std::setprecision(10);
  for (int i = -warm; i <= frames; i++) {
    double bg = 1, rg = 1, cg = 1;
    for (int j = 0; j < hz / 120; ++j) {
      const double t = (i - 1) / 120. + (j + .5) / hz;
      double load = 1.;
      if (ramp > 0) {
        double u = std::clamp(t / ramp, 0., 1.);
        load = u * u * (3 - 2 * u);
      }
      sim.advance(i > 0, load);
      bg = std::min(sim.ballGap, bg);
      rg = std::min(sim.rigidGap, rg);
      cg = std::min(sim.boardGap, cg);
    }
    auto &p = sim.ball.center;
    if (i == 0 && argc >= 8) {
      // Keep the identical drape history. Place the stationary ball above
      // the relaxed center at release and report instantaneous gaps here.
      p.z() = sim.x(2, sim.x.cols() / 2) + radius + skin + gap;
      sim.contacts();
      bg = sim.ballGap;
      rg = sim.rigidGap;
      cg = sim.boardGap;
      if (bg < -1e-9 || rg < 0) {
        throw std::runtime_error("Initial overlap for selected release");
      }
    }
    csv << i / 120. << ',' << p.x() << ',' << p.y() << ',' << p.z() << ','
        << sim.ball.velocity.z() << ',' << sim.x(2, sim.x.cols() / 2) << ','
        << bg << ',' << rg << ',' << cg << '\n';
    out.write(reinterpret_cast<const char *>(p.data()), 3 * sizeof(double));
    out.write(reinterpret_cast<const char *>(sim.x.data()),
              sim.x.size() * sizeof(double));
    if (i % 12 == 0) {
      std::cerr << i << " z=" << p.z()
                << " cloth=" << sim.x(2, sim.x.cols() / 2)
                << " v=" << sim.v.colwise().norm().maxCoeff() << " gaps=" << bg
                << "," << cg << "\n";
      csv.flush();
    }
  }
  return (out && csv) ? 0 : 1;
}
