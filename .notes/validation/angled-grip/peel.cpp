// A prescribed translating and pitching wrist, two dynamic z sliders and a
// 3D sheet. Positions are expressed in the instantaneous wrist frame.
// The inertial predictor is formed in world coordinates first.
#include "../gripper/fixture.hpp"
#include <iomanip>

constexpr double pad = .015, active = .0001;
const Vec3 origin{center, 0, 0};

struct Edge {
  int a, b;
  double rest;
};

struct Hit {
  int a, b, j;
  double w, gap, k;
  Vec3 normal;

  Vec3 point(const Q &y) const { return (1 - w) * y.col(a) + w * y.col(b); }

  Vec3 relative(const Q &y) const { return point(y) - y.col(j); }
};

struct Reading {
  Q grad;
  std::array<BodyForce, 2> wrench{};
  std::array<double, 2> pressure{};
};

struct Pull {
  TriangleMesh mesh;
  Shell shell;
  int n, r, ndof = 0;
  bool springs;
  double dt, mu, scale, eps2;
  Q q, world, velocity, pred;
  Model model = sliders();
  maximal::MaximalBackend jaws;
  std::vector<Edge> edges;
  std::vector<Hit> lag;
  std::vector<int> dof;
  double residual = 0, guide = 0, torque = 0, balance = 0;
  int iterations = 0;

  static ShellMaterial law(const std::string &mode) {
    auto m = material(mode != "spring");
    if (mode.starts_with("membrane")) {
      m.bending_stiffness = 0;
    }
    if (mode == "soft") {
      m.bending_stiffness *= .25;
    }
    if (mode == "stiff") {
      m.bending_stiffness *= 4;
    }
    return m;
  }

  Pull(std::string mode, int hz, double friction, int refine)
      : mesh(grid(refine)), shell(mesh, law(mode), Vec3::UnitX()),
        n(shell.vertex_count()), r(refine), springs(mode == "spring"),
        dt(1. / hz), mu(friction), scale(2000. / (r * r)),
        eps2(mode.ends_with("-20um") ? 4.e-10 : 1.e-12), q(3, n + 2),
        velocity(Q::Zero(3, n + 2)) {
    jaws.setup(model, {});
    q.leftCols(n) = mesh.vertices;
    dof.assign(3 * (n + 2), -1);
    for (int i = 0; i < n; i++) {
      if (q(0, i) > 0) {
        for (int k = 0; k < 3; k++) {
          dof[3 * i + k] = ndof++;
        }
      }
    }
    for (int b = 0; b < 2; b++) {
      q.col(n + b) = jaws.state().bodies[b + 1].pose.position;
      dof[3 * (n + b) + 2] = ndof++;
    }
    world = q;
    std::set<std::pair<int, int>> seen;
    for (auto f : mesh.triangles) {
      for (int k = 0; k < 3; k++) {
        auto [a, b] = std::minmax(f[k], f[(k + 1) % 3]);
        if (seen.emplace(a, b).second) {
          edges.push_back({a, b, (q.col(a) - q.col(b)).norm()});
        }
      }
    }
  }

  // The sheet fits across the width of the jaws. In the xz section we
  // test vertices against the inner face segment and mesh edges against
  // each lip. These are separate potential terms, including at endpoints.
  template <class F> bool contacts(const Q &y, F visit) const {
    for (int j = n; j < n + 2; j++) {
      int sign = j == n ? 1 : -1;
      double face = y(2, j) - sign * half;
      for (int i = 0; i < n; i++) {
        double x = y(0, i) - center;
        if (std::abs(x) > pad + skin + active) {
          continue;
        }
        Vec3 d{x - std::clamp(x, -pad, pad), 0, y(2, i) - face};
        if (d.x() == 0 && sign * d.z() >= 0) {
          return false;
        }
        double len = d.norm();
        if (len <= skin) {
          return false;
        }
        if (len < skin + active) {
          visit(Hit{i, i, j, 0, len - skin, scale, d / len});
        }
      }
      for (double x : {center - pad, center + pad}) {
        for (auto e : edges) {
          double xa = y(0, e.a) - x, xb = y(0, e.b) - x;
          if (std::min(xa, xb) > skin + active ||
              std::max(xa, xb) < -skin - active) {
            continue;
          }
          Vec3 d{xa, 0, y(2, e.a) - face}, u{xb - xa, 0, y(2, e.b) - y(2, e.a)};
          // Smooth the clamped projection for edges almost parallel to y.

          double t = std::clamp(
              (.5 * eps2 - u.dot(d)) / (u.squaredNorm() + eps2), 0., 1.);
          d += t * u;
          double len = std::sqrt(d.squaredNorm() + eps2 * (t - .5) * (t - .5));
          if (len <= skin) {
            return false;
          }
          if (len < skin + active) {
            visit(Hit{e.a, e.b, j, t, len - skin, scale, d / len});
          }
        }
      }
    }
    return true;
  }

  double eval(const Q &y, Reading *data = nullptr,
              Triplets *h = nullptr) const {
    double E = 0;
    if (data) {
      *data = Reading{Q::Zero(3, n + 2)};
    }
    auto block = [&](int a, int b, const Mat3 &k) {
      for (int l = 0; l < 3; l++) {
        for (int m = 0; m < 3; m++) {
          int i = dof[3 * a + l], j = dof[3 * b + m];
          if (i >= 0 && j >= 0 && k(l, m) != 0) {
            h->emplace_back(i, j, k(l, m));
          }
        }
      }
    };
    for (int i = 0; i < n + 2; i++) {
      if (i < n && dof[3 * i] < 0) {
        continue;
      }
      double a = (i < n ? shell.masses()[i] : mass) / (dt * dt);
      Vec3 d = y.col(i) - pred.col(i);
      if (i >= n) {
        d.head<2>().setZero();
      }
      E += .5 * a * d.squaredNorm();
      if (data) {
        data->grad.col(i) = a * d;
      }
      if (h) {
        block(i, i, a * Mat3::Identity());
      }
    }
    if (springs) {
      for (auto [a, b, rest] : edges) {
        Vec3 d = y.col(a) - y.col(b);
        double l = d.norm(), stretch = l - rest;
        E += 150 * stretch * stretch;
        if (data) {
          Vec3 axis = d / l;
          data->grad.col(a) += 300 * stretch * axis;
          data->grad.col(b) -= 300 * stretch * axis;
          if (h) {
            Mat3 nn = axis * axis.transpose();
            Mat3 k = 300 *
                     (nn + std::max(0., stretch) / l * (Mat3::Identity() - nn));
            block(a, a, k);
            block(a, b, -k);
            block(b, a, -k);
            block(b, b, k);
          }
        }
      }
    } else {
      const Q x = y.leftCols(n);
      E += shell.energy(x);
      if (data) {
        data->grad.leftCols(n) += shell.gradient(x);
      }
      if (h) {
        Triplets local;
        shell.hessian_triplets(x, local, true);
        for (auto &t : local) {
          int i = dof[t.row()], j = dof[t.col()];
          if (i >= 0 && j >= 0) {
            h->emplace_back(i, j, t.value());
          }
        }
      }
    }
    auto scatter = [&](const Hit &s, const Vec3 &g, const Mat3 &k) {
      int ids[] = {s.a, s.b, s.j};
      double w[] = {1 - s.w, s.w, -1};
      for (int i = 0; i < 3; i++) {
        if (w[i] != 0) {
          data->grad.col(ids[i]) += w[i] * g;
          if (h) {
            for (int j = 0; j < 3; j++) {
              if (w[j] != 0) {
                block(ids[i], ids[j], (w[i] * w[j]) * k);
              }
            }
          }
        }
      }
      // Both contact forces act at the same sheet material point.
      auto &jaw = data->wrench[s.j - n];
      jaw.force += g;
      jaw.torque += s.relative(y).cross(g);
    };
    if (!contacts(y, [&](const Hit &s) {
          auto b = barrier(s.gap, active);
          E += s.k * b.value;
          if (data) {
            data->pressure[s.j - n] -= s.k * b.first;
            // Eliminating the closest-point coordinate adds positive
            // curvature for an interior edge projection. Retain it even
            // when discarding the negative curvature of radial distance.
            if (h && s.w > 0 && s.w < 1) {
              Vec3 u = y.col(s.b) - y.col(s.a);
              u.y() = 0;
              double length = s.gap + skin;
              Vec3 d = s.normal * length;
              Vec3 l[] = {(1 - s.w) * u - d, s.w * u + d, -u};
              int ids[] = {s.a, s.b, s.j};
              double weight =
                  -s.k * b.first / (length * (u.squaredNorm() + eps2));
              for (int a = 0; a < 3; a++) {
                for (int c = 0; c < 3; c++) {
                  block(ids[a], ids[c], weight * l[a] * l[c].transpose());
                }
              }
            }
            scatter(s, s.k * b.first * s.normal,
                    s.k * b.second * (s.normal * s.normal.transpose()));
          }
        })) {
      return INFINITY;
    }
    if (mu > 0) {
      for (const auto &s : lag) {
        Eigen::Matrix<double, 3, 2> T;
        T.col(0) = Vec3{s.normal.z(), 0, -s.normal.x()}.normalized();
        T.col(1) = Vec3::UnitY();
        double load = -s.k * barrier(s.gap, active).first;
        Friction f(T.transpose() * (s.relative(y) - s.relative(q)), mu * load,
                   .01 * dt);
        E += f.e;
        if (data) {
          scatter(s, T * f.g, T * f.h * T.transpose());
        }
      }
    }
    return E;
  }

  Reading solve(Q &y) {
    Reading result;
    for (int it = 0;; it++) {
      Triplets h;
      double E = eval(y, &result, &h);
      if (!std::isfinite(E) || !result.grad.allFinite()) {
        throw std::runtime_error("invalid trial");
      }
      Eigen::VectorXd rhs(ndof);
      for (int k = 0; k < y.size(); k++) {
        if (dof[k] >= 0) {
          rhs[dof[k]] = -result.grad.data()[k];
        }
      }
      double error = rhs.lpNorm<Eigen::Infinity>();
      if (error < 1e-7) {
        residual = std::max(residual, error);
        return result;
      }
      if (it >= 300) {
        throw std::runtime_error("iterations " + std::to_string(error));
      }
      Sparse a(ndof, ndof);
      a.setFromTriplets(h.begin(), h.end());
      Eigen::SimplicialLDLT<Sparse> factor(a);
      if (factor.info() != Eigen::Success || factor.vectorD().minCoeff() <= 0) {
        throw std::runtime_error("factor");
      }
      Eigen::VectorXd d = factor.solve(rhs);
      Q direction = Q::Zero(3, n + 2);
      for (int k = 0; k < y.size(); k++) {
        if (dof[k] >= 0) {
          direction.data()[k] = d[dof[k]];
        }
      }
      double step = 1;
      while (!(eval(y + step * direction) <=
               E - 1e-4 * step * rhs.dot(d) + 1e-15)) {
        step *= .5;
        if (step < 1e-11) {
          throw std::runtime_error("line search");
        }
      }
      y += step * direction;
      iterations++;
    }
  }

  std::vector<double> step(const Vec3 &p, double angle, double command) {
    Mat3 R = Eigen::AngleAxisd(angle, Vec3::UnitY()).toRotationMatrix();
    lag.clear();
    if (!contacts(q, [&](Hit h) { lag.push_back(h); })) {
      throw std::runtime_error("old gap");
    }
    pred = (R.transpose() * ((world + velocity * dt).colwise() - p)).colwise() +
           origin;
    Q y = q;
    for (int i = 0; i < n; i++) {
      if (dof[3 * i] < 0) {
        y.col(i) = origin + R.transpose() * (mesh.vertices.col(i) - p);
      }
    }
    auto forces = zero_forces(model);
    double mid = .5 * (q(2, n) + q(2, n + 1));
    for (int b = 0; b < 2; b++) {
      auto &jaw = jaws.state().bodies[b + 1];
      double free = jaw.pose.position.z() + dt * jaw.velocity.z();
      double drive =
          (b == 0 ? -command : command) - 8 * jaw.velocity.z() - 2000 * mid;
      pred(2, n + b) += drive * dt * dt / mass;
      forces[b + 1].force.z() = mass * (pred(2, n + b) - free) / (dt * dt);
    }
    Reading data = solve(y);
    Vec3 load = Vec3::Zero(), moment = Vec3::Zero(), anchor = Vec3::Zero();
    for (int b = 0; b < 2; b++) {
      const auto &w = data.wrench[b];
      forces[b + 1].force += w.force;
      forces[b + 1].torque = w.torque;
      load += w.force;
      moment += w.torque + (y.col(n + b) - origin).cross(w.force);
    }
    Vec3 error = load, angular = moment;
    for (int i = 0; i < n; i++) {
      Vec3 f;
      if (dof[3 * i] < 0) {
        anchor += data.grad.col(i);
        f = -data.grad.col(i);
      } else {
        f = shell.masses()[i] * (y.col(i) - pred.col(i)) / (dt * dt);
      }
      error += f;
      angular += (y.col(i) - origin).cross(f);
    }
    balance = std::max(balance, error.norm());
    torque = std::max(torque, angular.norm());
    if (balance > 5.e-5 || torque > 5.e-6) {
      throw std::runtime_error("balance");
    }
    if (y(2, n) - y(2, n + 1) < 2 * half) {
      throw std::runtime_error("crossed jaws");
    }
    if (y.row(1).head(n).cwiseAbs().maxCoeff() >= .025) {
      throw std::runtime_error("pad width");
    }
    auto report = jaws.advance(dt, forces, Vec3::Zero());
    if (report.rank != 10 || report.velocity_error > 1.e-9) {
      throw std::runtime_error("constraint rows");
    }
    for (int b = 0; b < 2; b++) {
      auto &state = jaws.state().bodies[b + 1];
      guide = std::max({guide, (state.pose.position - y.col(n + b)).norm(),
                        report.orientation_error, report.position_error});
      if (guide > 1.e-9 ||
          (report.constraint_impulses.segment<2>(5 * b) / dt +
           data.wrench[b].force.head<2>())
                  .norm() > 1.e-8 ||
          (report.constraint_impulses.segment<3>(5 * b + 2) / dt +
           data.wrench[b].torque)
                  .norm() > 1.e-9) {
        throw std::runtime_error("guide reactions");
      }
    }
    double bend = 0;
    if (!springs) {
      for (size_t k = 0; k < shell.hinges().size(); k++) {
        auto h = shell.hinges()[k];
        bend += hinge_energy(shell.hinge_rests()[k], y.col(h[0]), y.col(h[1]),
                             y.col(h[2]), y.col(h[3]));
      }
    }
    Q next = (R * (y.colwise() - origin)).colwise() + p;
    velocity = (next - world) / dt;
    q = y;
    world = next;
    return {load.x(),
            load.z(),
            moment.y(),
            anchor.x(),
            anchor.z(),
            bend,
            data.wrench[0].force.z(),
            -data.wrench[1].force.z(),
            data.pressure[0],
            data.pressure[1]};
  }
};

int main(int argc, char **argv) {
  int frame = 0;
  try {
    if (argc != 6) {
      throw std::invalid_argument("peel material hz mu refinement output");
    }
    Pull s(argv[1], std::stoi(argv[2]), std::stod(argv[3]), std::stoi(argv[4]));
    std::ofstream out(argv[5], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    auto write = [&](const double *a, int n) {
      out.write(reinterpret_cast<const char *>(a), n * sizeof(double));
    };
    Vec3 p;
    double angle, command;
    while (std::cin >> p.x() >> p.y() >> p.z() >> angle >> command) {
      ++frame;
      auto values = s.step(p, angle, command);
      for (int i : {1, 2}) {
        auto pose = s.jaws.state().bodies[i].pose;
        write(pose.position.data(), 3);
        write(pose.orientation.coeffs().data(), 4);
      }
      write(s.q.data(), 3 * s.n);
      write(values.data(), values.size());
    }
    std::cout << std::setprecision(10) << s.iterations << " " << s.residual
              << " " << s.balance << " " << s.torque << " " << s.guide << "\n";
  } catch (std::exception &e) {
    std::cerr << "step " << frame << " " << e.what() << "\n";
    return 1;
  }
}
