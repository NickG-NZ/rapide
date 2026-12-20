#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/joints.hpp"

// Velocity-level ABA for the same predicted COM velocities and Baumgarte
// targets as the maximal solver. All spatial quantities here are in world
// axes about each body's COM. No device arrays are sized by the row count.
#ifdef __CUDACC__
#define RAPIDE_ABA_HD __host__ __device__
#else
#define RAPIDE_ABA_HD
#endif

namespace rapide::gpu {
namespace detail::articulated {
enum class Kind { Static, Floating, Fixed, Hinge, Slider };

// Indexed by authored body ID. order is the body at this index in the
// parent-first traversal, independent of the remaining fields.
struct Node {
  int order = 0, parent = -1, depth = 0;
  Kind kind = Kind::Static;
  JointRow joint{};
};

struct Spatial {
  Vector angular, linear;

  RAPIDE_ABA_HD Spatial operator+(Spatial b) const {
    return {angular + b.angular, linear + b.linear};
  }

  RAPIDE_ABA_HD Spatial operator-(Spatial b) const {
    return {angular - b.angular, linear - b.linear};
  }

  RAPIDE_ABA_HD Spatial operator*(double k) const {
    return {angular * k, linear * k};
  }
};

RAPIDE_ABA_HD inline double inner(Spatial a, Spatial b) {
  return dot(a.angular, b.angular) + dot(a.linear, b.linear);
}

RAPIDE_ABA_HD inline Spatial motion(Spatial parent, Vector offset) {
  return {parent.angular, parent.linear + parent.angular.cross(offset)};
}

RAPIDE_ABA_HD inline Spatial transpose(Spatial f, Vector offset) {
  return {f.angular + offset.cross(f.linear), f.linear};
}

RAPIDE_ABA_HD inline Spatial unit(int i) { return {basis(i), basis(i - 3)}; }

struct Inertia {
  Spatial columns[6];

  RAPIDE_ABA_HD Spatial apply(Spatial v) const {
    return columns[0] * v.angular.x + columns[1] * v.angular.y +
           columns[2] * v.angular.z + columns[3] * v.linear.x +
           columns[4] * v.linear.y + columns[5] * v.linear.z;
  }

  // Only floating roots need a six-dimensional solve. Invert their SPD
  // articulated inertia once for all subsequent contact impulses.
  RAPIDE_ABA_HD bool invert() {
    Inertia result;
    for (int i = 0; i < 6; ++i) {
      result.columns[i] = unit(i);
    }
    for (int i = 0; i < 6; ++i) {
      const auto e = unit(i);
      const double pivot = inner(columns[i], e);
      if (!(pivot > 0) || !finite(pivot)) {
        return false;
      }
      columns[i] = columns[i] * (1 / pivot);
      result.columns[i] = result.columns[i] * (1 / pivot);
      for (int j = 0; j < 6; ++j) {
        if (i != j) {
          const double k = inner(columns[j], e);
          columns[j] = columns[j] - columns[i] * k;
          result.columns[j] = result.columns[j] - result.columns[i] * k;
        }
      }
    }
    *this = result;
    return true;
  }
};

struct Link {
  Vector offset;
  Spatial axis, bias;
  Spatial gain; // U / D, with U = IA S and D = S' U
  double inverse = 0, speed = 0;
};

struct BodyWork {
  Inertia inertia;
  Spatial momentum, velocity;
  Link link;
};

// Parameterize Jv = -beta phi/dt exactly even for off-manifold uploads.
// The hinge axis is the null direction of the two angular log rows.
// A slider's translating frame adds the gap to A's effective moment arm.
RAPIDE_ABA_HD inline Link geometry(const Node &node, int child,
                                   const JointGeometry &g, double beta_dt) {
  Link link{};
  const bool forward = child == node.joint.b;
  const auto arm_a = node.kind == Kind::Slider ? g.arm_a + g.gap : g.arm_a;
  const auto arm = forward ? g.arm_b : arm_a;
  link.offset = (forward ? arm_a : g.arm_b) - arm;
  const double k = forward ? -beta_dt : beta_dt;
  link.bias.angular = g.qa.rotate(g.error) * k;
  link.bias.linear = g.gap * k - link.bias.angular.cross(arm);
  if (node.kind == Kind::Hinge) {
    auto row = node.joint;
    row.angular = true;
    row.axis = 0;
    const auto x = assemble_row(row, g).angular_b;
    row.axis = 1;
    const auto y = assemble_row(row, g).angular_b;
    const auto z = g.b.to_world(x.cross(y));
    link.axis.angular = z * (1 / ::sqrt(z.squared_norm()));
    link.axis.linear = arm.cross(link.axis.angular);
  } else if (node.kind == Kind::Slider) {
    link.axis.linear = g.qa.rotate(basis(2));
  }
  return link;
}

struct ContactFrame {
  Vector n, t, u;
  double bias;
};

RAPIDE_ABA_HD inline ContactFrame frame(const DeviceContact &c, double dt,
                                        const ContactSolverOptions &options) {
  const auto n = c.normal * (1 / ::sqrt(c.normal.squared_norm()));
  auto t = basis(::fabs(n.z) < .9 ? 2 : 1).cross(n);
  t = t * (1 / ::sqrt(t.squared_norm()));
  const double bias =
      (options.contact_baumgarte * ::fmin(c.gap + options.position_slop, 0.) +
       ::fmax(c.gap - options.position_slop, 0.)) /
      dt;
  return {n, t, n.cross(t), bias};
}

struct Response {
  double velocity = 0, mobility = 0;
};

struct Step {
  const Node *nodes;
  const BodyProperties *properties;
  int bodies;
  std::size_t worlds, world;
  const double *current, *forces;
  double *candidate;
  BodyWork *work;
  double dt;
  Vector gravity;

  RAPIDE_ABA_HD std::size_t index(int i) const { return i * worlds + world; }

  RAPIDE_ABA_HD BodyWork &body(int i) const { return work[index(i)]; }

  RAPIDE_ABA_HD PackedBodyState state(int i) const {
    return load_state(current, bodies * worlds, index(i));
  }

  RAPIDE_ABA_HD bool factor(double beta_dt) const {
    for (int i = 0; i < bodies; ++i) {
      auto &b = body(i);
      b.velocity = {};
      const auto &p = properties[i];
      if (nodes[i].kind == Kind::Static) {
        continue;
      }
      const auto s =
          predict(p, state(i), load_force(forces, bodies * worlds, index(i)),
                  gravity, dt);
      const auto q = s.orientation;
      const double mass = 1 / p.inverse_mass;
      for (int j = 0; j < 3; ++j) {
        const auto e = basis(j);
        b.inertia.columns[j] = {q.rotate(p.inertia * q.conjugate().rotate(e)),
                                {}};
        b.inertia.columns[j + 3] = {{}, e * mass};
      }
      b.momentum = {q.rotate(p.inertia * s.omega), s.velocity * mass};
    }
    for (int k = bodies - 1; k >= 0; --k) {
      const int i = nodes[k].order;
      const auto &node = nodes[i];
      if (node.kind == Kind::Static) {
        continue;
      }
      auto &b = body(i);
      if (node.kind == Kind::Floating) {
        if (!b.inertia.invert()) {
          return false;
        }
        b.velocity = b.inertia.apply(b.momentum);
        continue;
      }
      const auto &j = node.joint;
      auto l = geometry(
          node, i, joint_geometry(j, state(j.a), state(j.b), true), beta_dt);
      const auto p = b.momentum - b.inertia.apply(l.bias);
      const auto u = b.inertia.apply(l.axis);
      if (node.kind != Kind::Fixed) {
        const double d = inner(l.axis, u);
        if (!(d > 0) || !finite(d)) {
          return false;
        }
        l.inverse = 1 / d;
        l.gain = u * l.inverse;
        l.speed = inner(l.axis, b.momentum) * l.inverse;
      }
      b.link = l;
      if (nodes[node.parent].kind != Kind::Static) {
        auto &parent = body(node.parent);
        parent.momentum = parent.momentum +
                          transpose(p - l.gain * inner(l.axis, p), l.offset);
        // IA_parent += X' (IA - U U' / D) X
        for (int col = 0; col < 6; ++col) {
          const auto x = motion(unit(col), l.offset);
          const auto f = b.inertia.apply(x) - u * inner(l.gain, x);
          auto &dst = parent.inertia.columns[col];
          dst = dst + transpose(f, l.offset);
        }
      }
    }
    return true;
  }

  // Transpose of the forward velocity recursion. Walk the deeper endpoint
  // first and combine wrenches at the common ancestor BEFORE computing
  // mobility. This includes the cross term for self-contact. In the ABA
  // basis the scalar speeds and floating roots have independent inertia.
  template <bool apply>
  RAPIDE_ABA_HD Response visit(const DeviceContact &c, Vector direction) const {
    int a = c.a, b = c.b;
    Spatial fa{(state(a).position - c.point).cross(direction), direction * -1};
    Spatial fb{(c.point - state(b).position).cross(direction), direction};
    Response result;
    while (a >= 0 || b >= 0) {
      if (a == b) {
        fa = fa + fb;
        b = -1;
      }
      const bool left = b < 0 || (a >= 0 && nodes[a].depth >= nodes[b].depth);
      int &i = left ? a : b;
      auto &f = left ? fa : fb;
      auto &w = body(i);
      const auto &node = nodes[i];
      if (node.kind == Kind::Floating) {
        const auto dv = w.inertia.apply(f);
        if constexpr (apply) {
          w.velocity = w.velocity + dv;
        } else {
          result.velocity += inner(f, w.velocity);
          result.mobility += inner(f, dv);
        }
      } else if (node.kind != Kind::Static) {
        auto &l = w.link;
        const double s = inner(f, l.axis);
        f = f - l.gain * s;
        if constexpr (apply) {
          l.speed += s * l.inverse;
        } else {
          result.velocity += s * l.speed + inner(f, l.bias);
          result.mobility += s * s * l.inverse;
        }
        f = transpose(f, l.offset);
      }
      i = node.parent;
    }
    return result;
  }

  RAPIDE_ABA_HD void recover() const {
    for (int k = 0; k < bodies; ++k) {
      const int i = nodes[k].order;
      const int parent = nodes[i].parent;
      if (parent >= 0) {
        auto &w = body(i);
        const auto &l = w.link;
        const auto x = motion(body(parent).velocity, l.offset) + l.bias;
        w.velocity = x + l.axis * (l.speed - inner(l.gain, x));
      }
    }
  }

  RAPIDE_ABA_HD bool project(const DeviceContact &c, const ContactFrame &f,
                             Vector &p) const {
    const auto normal = visit<false>(c, f.n);
    if (!finite(normal.velocity) || !finite(normal.mobility) ||
        !finite(f.bias)) {
      return false;
    }
    const double vn = normal.velocity + f.bias;
    Vector next{};
    if (normal.mobility > 0) {
      next.x = ::fmax(0., p.x - vn / normal.mobility);
    }
    if (c.friction > 0 && next.x > 0) {
      const auto t = visit<false>(c, f.t), u = visit<false>(c, f.u);
      const double trace = t.mobility + u.mobility;
      if (trace > 0) {
        // Polarization gives the three off-diagonals of the point's local
        // mobility. No global contact matrix or response columns are stored.
        const double nt = .5 * (visit<false>(c, f.n + f.t).mobility -
                                normal.mobility - t.mobility);
        const double nu = .5 * (visit<false>(c, f.n + f.u).mobility -
                                normal.mobility - u.mobility);
        const double tu = .5 * (visit<false>(c, f.t + f.u).mobility - trace);

        // Sliding or singular block: update the normal first, then take
        // a common tangent step bounded by the tangent block trace.
        const double dn = next.x - p.x;
        next.y = p.y - (t.velocity + nt * dn) / trace;
        next.z = p.z - (u.velocity + nu * dn) / trace;
        const double norm = ::hypot(next.y, next.z),
                     radius = c.friction * next.x;
        if (norm > radius) {
          next.y *= radius / norm;
          next.z *= radius / norm;
        }

        // Prefer a full block update when sticking is feasible. The
        // determinant test only gates the predictor, never acceptance.
        const Vector a{normal.mobility, nt, nu}, b{nt, t.mobility, tu},
            d{nu, tu, u.mobility};
        const double det = dot(a, b.cross(d));
        if (det > 1e-12 * a.x * b.y * d.z) {
          const auto stick = p - (b.cross(d) * vn + d.cross(a) * t.velocity +
                                  a.cross(b) * u.velocity) *
                                     (1 / det);
          if (finite(stick) &&
              ::hypot(stick.y, stick.z) <= c.friction * stick.x) {
            next = stick;
          }
        }
      }
    }
    if (!finite(next)) {
      return false;
    }
    const auto delta = next - p;
    if (delta.x != 0 || delta.y != 0 || delta.z != 0) {
      visit<true>(c, f.n * delta.x + f.t * delta.y + f.u * delta.z);
      p = next;
    }
    return true;
  }

  RAPIDE_ABA_HD Vector point_velocity(int i, Vector point) const {
    const auto v = body(i).velocity;
    return v.linear + v.angular.cross(point - state(i).position);
  }

  // Check the actual reconstructed velocities after a complete sweep.
  // Use the same shifted-cone residual as contact ADMM for Coulomb friction.
  RAPIDE_ABA_HD bool check_contact(const DeviceContact &c,
                                   const ContactFrame &f, Vector p,
                                   ArticulatedSolveReport &r) const {
    const auto dv = point_velocity(c.b, c.point) - point_velocity(c.a, c.point);
    Vector v{dot(dv, f.n) + f.bias, dot(dv, f.t), dot(dv, f.u)};
    if (!finite(v)) {
      return false;
    }
    r.feasibility_error = ::fmax(r.feasibility_error, -v.x);
    v.x += c.friction * ::hypot(v.y, v.z);
    const double complementarity = ::fabs(dot(p, v));
    if (!finite(complementarity)) {
      return false;
    }
    r.complementarity_error = ::fmax(r.complementarity_error, complementarity);
    if (c.friction > 0) {
      const auto e = p - cone(p - v, c.friction);
      if (!finite(e)) {
        return false;
      }
      r.friction_error =
          ::fmax(r.friction_error,
                 ::fmax(::fabs(e.x), ::fmax(::fabs(e.y), ::fabs(e.z))));
    }
    return true;
  }

  RAPIDE_ABA_HD bool integrate_checked(double beta_dt, double tolerance,
                                       ArticulatedSolveReport &report) const {
    for (int i = 0; i < bodies; ++i) {
      const auto &node = nodes[i];
      if (node.parent >= 0) {
        auto j = node.joint;
        const auto a = state(j.a), b = state(j.b);
        const auto g = joint_geometry(j, a, b, true);
        const auto va = body(j.a).velocity, vb = body(j.b).velocity;
        const auto wa = g.a.to_body(va.angular), wb = g.b.to_body(vb.angular);
        const int linear = j.prismatic ? 2 : 3;
        const int rows = node.kind == Kind::Fixed ? 6 : 5;
        for (int k = 0; k < rows; ++k) {
          j.angular = k >= linear;
          j.axis = j.angular ? k - linear : k;
          const auto row = assemble_row(j, g);
          const double error =
              ::fabs(dot(wa, row.angular_a) + dot(wb, row.angular_b) +
                     dot(va.linear, row.linear_a) +
                     dot(vb.linear, row.linear_b) + beta_dt * row.residual);
          if (!finite(error) || error > tolerance) {
            return false;
          }
          report.joint_error = ::fmax(report.joint_error, error);
        }
      }
      auto s = state(i);
      if (node.kind != Kind::Static) {
        s.omega = s.orientation.conjugate().rotate(body(i).velocity.angular);
        s.velocity = body(i).velocity.linear;
        s = retract(s, dt);
        if (!finite(s)) {
          return false;
        }
      }
      store_state(candidate, bodies * worlds, index(i), s);
    }
    return true;
  }

  RAPIDE_ABA_HD bool solve(DeviceContactBatch input,
                           ContactSolverOptions options, Vector *impulses,
                           ArticulatedSolveReport &r) const {
    r = {};
    if (input.counts) {
      r.contacts = input.counts[world];
      if (input.status[world] || r.contacts < 0 ||
          r.contacts > input.capacity) {
        return false;
      }
    }
    const auto contact = [&](int i) -> const DeviceContact & {
      return input.contacts[world * input.capacity + i];
    };
    for (int i = 0; i < r.contacts; ++i) {
      const auto &c = contact(i);
      if (c.a < 0 || c.b < 0 || c.a >= bodies || c.b >= bodies || c.a == c.b ||
          (properties[c.a].inverse_mass == 0 &&
           properties[c.b].inverse_mass == 0) ||
          !finite(c.normal) || ::fabs(c.normal.squared_norm() - 1) > 1e-5 ||
          !finite(c.point) || !finite(c.gap) || !finite(c.friction) ||
          c.friction < 0 || c.friction > 1e6) {
        return false;
      }
      impulses[index(i)] = {};
    }
    const double beta_dt = options.joint_baumgarte / dt;
    if (!factor(beta_dt)) {
      return false;
    }
    if (!r.contacts) {
      recover();
    } else {
      for (;;) {
        ++r.iterations;
        for (int i = 0; i < r.contacts; ++i) {
          const auto &c = contact(i);
          if (!project(c, frame(c, dt, options), impulses[index(i)])) {
            return false;
          }
        }
        recover();
        r.feasibility_error = r.complementarity_error = r.friction_error = 0;
        for (int i = 0; i < r.contacts; ++i) {
          const auto &c = contact(i);
          if (!check_contact(c, frame(c, dt, options), impulses[index(i)], r)) {
            return false;
          }
        }
        if (r.feasibility_error <= options.tolerance &&
            r.complementarity_error <= options.tolerance &&
            r.friction_error <= options.tolerance) {
          break;
        }
        if (r.iterations >= options.max_iterations) {
          return false;
        }
      }
    }
    return integrate_checked(beta_dt, options.tolerance, r);
  }
};
} // namespace detail::articulated
} // namespace rapide::gpu

#undef RAPIDE_ABA_HD
