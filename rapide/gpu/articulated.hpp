#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/joints.hpp"
#include <cmath>
#include <type_traits>

// Velocity-level ABA for the same predicted COM velocities and Baumgarte
// targets as the maximal solver. All spatial quantities here are in world
// axes about each body's COM. The matrix-free path has no fixed row limit.
#ifdef __CUDACC__
#define RAPIDE_ABA_HD __host__ __device__
#else
#define RAPIDE_ABA_HD
#endif

namespace rapide::gpu {
namespace detail::articulated {
enum class Kind { Static, Floating, Fixed, Hinge, Slider };

// Indexed by authored body ID. order is the body at this index in the
// parent-first traversal. chain indexes the separate branch schedule.
// Other fields describe the authored body at this index.
struct Node {
  int order = 0, parent = -1, depth = 0, dof = 0;
  int child = -1, sibling = -1, chain = -1;
  int chain_top = -1, chain_next = -1, tree = -1;
  bool chain_start = false;
  Kind kind = Kind::Static;

  int width() const {
    return kind == Kind::Floating
               ? 6
               : int(kind == Kind::Hinge || kind == Kind::Slider);
  }

  JointRow joint{};
};

template <class Real> struct SpatialT {
  BasicVector<Real> angular, linear;

  RAPIDE_ABA_HD SpatialT<Real> operator+(SpatialT<Real> b) const {
    return {angular + b.angular, linear + b.linear};
  }

  RAPIDE_ABA_HD SpatialT<Real> operator-(SpatialT<Real> b) const {
    return {angular - b.angular, linear - b.linear};
  }

  RAPIDE_ABA_HD SpatialT<Real> operator*(Real k) const {
    return {angular * k, linear * k};
  }
};

template <class Real>
RAPIDE_ABA_HD inline Real inner(SpatialT<Real> a, SpatialT<Real> b) {
  return dot(a.angular, b.angular) + dot(a.linear, b.linear);
}

template <class Real>
RAPIDE_ABA_HD inline SpatialT<Real> motion(SpatialT<Real> parent, BasicVector<Real> offset) {
  return {parent.angular, parent.linear + parent.angular.cross(offset)};
}

template <class Real>
RAPIDE_ABA_HD inline SpatialT<Real> transpose(SpatialT<Real> f, BasicVector<Real> offset) {
  return {f.angular + offset.cross(f.linear), f.linear};
}

template <class Real>
RAPIDE_ABA_HD inline SpatialT<Real> unit(int i) {
  return {basis(i).cast<Real>(), basis(i - 3).cast<Real>()};
}

template <class Real> struct InertiaT {
  SpatialT<Real> columns[6];

  RAPIDE_ABA_HD SpatialT<Real> apply(SpatialT<Real> v) const {
    return columns[0] * v.angular.x + columns[1] * v.angular.y +
           columns[2] * v.angular.z + columns[3] * v.linear.x +
           columns[4] * v.linear.y + columns[5] * v.linear.z;
  }

  // Block-diagonal apply for a 1-body free rigid body (I^-1_world, m^-1 I_3).
  RAPIDE_ABA_HD SpatialT<Real> apply_diag(SpatialT<Real> v) const {
    return {columns[0].angular * v.angular.x +
                columns[1].angular * v.angular.y +
                columns[2].angular * v.angular.z,
            v.linear * columns[3].linear.x};
  }

  // Only floating roots need a six-dimensional solve. Invert their SPD
  // articulated inertia once for all subsequent contact impulses.
  RAPIDE_ABA_HD bool invert() {
    // In-place Gauss-Jordan. Once a component has been eliminated,
    // store the corresponding inverse entries in the vacated slots.
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int i = 0; i < 6; ++i) {
      const auto e = unit<Real>(i);
      const Real pivot = inner(columns[i], e);
      if (!(pivot > 0) || !finite(pivot)) {
        return false;
      }
      columns[i] = (columns[i] - e * pivot + e) * (1 / pivot);
#ifdef __CUDACC__
#pragma unroll
#endif
      for (int j = 0; j < 6; ++j) {
        if (i != j) {
          const Real k = inner(columns[j], e);
          columns[j] = (columns[j] - e * k) - columns[i] * k;
        }
      }
    }
    return true;
  }
};

template <class Real> struct LinkT {
  BasicVector<Real> offset;
  SpatialT<Real> axis, bias;
  SpatialT<Real> gain; // U / D, including any implicit drive in D
  Real inverse = 0, speed = 0;
};

template <class Real> struct BodyWorkT {
  InertiaT<Real> inertia;
  SpatialT<Real> momentum, velocity;
  LinkT<Real> link;
};

using Link = LinkT<double>;
using BodyWork = BodyWorkT<double>;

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

template <class Real> struct ResponseT {
  Real velocity = 0, mobility = 0;
};

// Symmetric diagonal block of the contact mobility, in (n,t,u) order.
template <class Real> struct MobilityT {
  using Vector = BasicVector<Real>;
  static constexpr Real eps = std::is_same_v<Real, float> ? 1e-6f : 1e-12;
  Real nn, nt, nu, tt, tu, uu;

  // Solve one contact with all others held fixed. v includes the current
  // impulse p and normal bias. For sliding, the slip velocity is -shift*p_t
  // for a nonnegative scalar shift. Eliminate the normal row, then solve
  // (S + shift I) p_t = (y,z), with S the tangent Schur complement.
  RAPIDE_ABA_HD Vector update(Vector p, Vector v, Real mu) const {
    const Real normal = nn > 0 ? ::fmax(Real(0), p.x - v.x / nn) : 0;
    if (mu == 0 || !(nn > 0) || !(tt + uu > 0)) {
      return {normal, 0, 0};
    }
    const Vector a{nn, nt, nu}, b{nt, tt, tu}, d{nu, tu, uu};
    const Vector rhs = a * p.x + b * p.y + d * p.z - v;
    if (rhs.x <= 0) {
      return {};
    }
    const Real inv = 1 / nn;
    const Real A = tt - nt * nt * inv, B = tu - nt * nu * inv,
                 D = uu - nu * nu * inv;
    const Real det = A * D - B * B;
    if (A > 0 && D > 0 && det > eps * tt * uu) {
      const Real y = rhs.y - nt * inv * rhs.x, z = rhs.z - nu * inv * rhs.x;
      const Real y0 = D * y - B * z, z0 = A * z - B * y;
      // Multiply ||p_t|| = mu p_n by det(S + shift I). The left
      // side is the length of an affine vector, the right a quadratic.
      const Real alpha = mu * inv;
      const Real k = alpha * rhs.x,
                   l = alpha * (rhs.x * (A + D) - nt * y - nu * z);
      const Real m = alpha * (rhs.x * det - nt * y0 - nu * z0);
      const Real norm0 = ::hypot(y0, z0);
      if (norm0 <= m) {
        const Real t = y0 / det, u = z0 / det;
        return {(rhs.x - nt * t - nu * u) * inv, t, u};
      }
      // The triangle inequality gives an upper bound for the positive
      // root. Start Newton there, using the stable quadratic formula.
      const Real r = ::hypot(y, z) - l;
      const Real disc = ::sqrt(r * r + 4 * k * (norm0 - m));
      Real shift =
          r >= 0 ? (disc + r) / (2 * k) : 2 * (norm0 - m) / (disc - r);
      for (int j = 0; j < 8 && finite(shift) && shift >= 0; ++j) {
        const Real y1 = y0 + shift * y, z1 = z0 + shift * z,
                     norm = ::hypot(y1, z1);
        const Real error = (k * shift + l) * shift + m - norm;
        if (!(norm > 0)) {
          break;
        }
        if (::fabs(error) <= eps * norm) {
          const Real scale = 1 / ((A + shift) * (D + shift) - B * B);
          const Real n = (rhs.x - (nt * y1 + nu * z1) * scale) * inv;
          if (n > 0 && finite(n)) {
            const Real radius = mu * n / norm;
            return {n, y1 * radius, z1 * radius};
          }
          break;
        }
        const Real deriv = 2 * k * shift + l - (y * y1 + z * z1) / norm;
        if (!(deriv > 0)) {
          break;
        }
        shift -= error / deriv;
      }
    }
    // Rank-deficient blocks and ill-conditioned slides retain the bounded
    // projected tangent step. Only full-sweep residuals decide acceptance.
    const Real dn = normal - p.x;
    const Real t = p.y - (v.y + nt * dn) / (tt + uu);
    const Real u = p.z - (v.z + nu * dn) / (tt + uu);
    const Real norm = ::hypot(t, u);
    const Real scale = norm > mu * normal ? mu * normal / norm : Real(1);
    return {normal, t * scale, u * scale};
  }
};

// One entry per child body, with a contiguous target per world. A null
// target leaves the joint passive. Supports revolute and prismatic joints,
// optional target velocity, and optional effort limits via per-world clamps.
struct HingeDrive {
  const double *targets = nullptr;
  double stiffness = 0, damping = 0, armature = 0;
  double target_velocity = 0;
  double effort_limit = HUGE_VAL;
  signed char *clamps = nullptr;
};

// State and authored geometry use the public FP64 layout. Narrow only
// differences (e.g. contact lever arms), never absolute world positions.
template <class Real> struct StepT {
  using Spatial = SpatialT<Real>;
  using Inertia = InertiaT<Real>;
  using V = BasicVector<Real>;

  const Node *nodes;
  const BodyProperties *properties;
  int bodies;
  std::size_t worlds, world;
  const double *current, *forces;
  double *candidate;
  BodyWorkT<Real> *work;
  double dt;
  Vector gravity;
  const HingeDrive *drives = nullptr;

  RAPIDE_ABA_HD std::size_t index(int i) const { return i * worlds + world; }

  RAPIDE_ABA_HD BodyWorkT<Real> &body(int i) const { return work[index(i)]; }

  RAPIDE_ABA_HD PackedBodyState state(int i) const {
    return load_state(current, bodies * worlds, index(i));
  }

  // Express the authored drive row as Jv = a*qdot + b in the tree's
  // joint coordinate. This handles revolute and prismatic joints, reversed
  // edges, drift, nonzero target velocity, and clamped effort limits.
  RAPIDE_ABA_HD bool drive_terms(int child, const JointGeometry &g,
                                 const Link &link, Real &d,
                                 Real &load) const {
    const auto &drive = drives[child];
    const auto kind = nodes[child].kind;
    if ((kind != Kind::Hinge && kind != Kind::Slider) ||
        !(drive.stiffness >= 0) || !(drive.damping >= 0) ||
        !(drive.armature >= 0) || !finite(drive.target_velocity) ||
        !(drive.effort_limit > 0)) {
      return false;
    }
    auto j = nodes[child].joint;
    double a = 0, b = 0, rate = 0, angle = 0;
    const auto sa = state(j.a), sb = state(j.b);
    if (kind == Kind::Hinge) {
      j.angular = true;
      j.axis = 2;
      const auto row = assemble_row(j, g);
      const auto axis = g.b.to_world(row.angular_b) * (child == j.b ? 1. : -1.);
      a = dot(axis, link.axis.angular);
      b = dot(axis, link.bias.angular);
      rate = dot(row.angular_a, sa.omega) + dot(row.angular_b, sb.omega);
      angle = ::remainder(row.residual - drive.targets[world],
                          6.283185307179586);
    } else {
      j.angular = false;
      j.axis = 2;
      const auto row = assemble_row(j, g);
      const bool forward = child == j.b;
      const auto t = g.qa.rotate(basis(2));
      const auto ang_axis =
          forward ? g.arm_b.cross(t) : t.cross(g.arm_a + g.gap);
      const auto lin_axis = forward ? t : t * -1.;
      a = dot(ang_axis, link.axis.angular) + dot(lin_axis, link.axis.linear);
      b = dot(ang_axis, link.bias.angular) + dot(lin_axis, link.bias.linear);
      rate = dot(row.angular_a, sa.omega) + dot(row.linear_a, sa.velocity) +
             dot(row.angular_b, sb.omega) + dot(row.linear_b, sb.velocity);
      angle = row.residual - drive.targets[world];
    }
    const int clamp =
        (drive.clamps && finite(drive.effort_limit)) ? drive.clamps[world] : 0;
    if (clamp != 0) {
      const double k = drive.armature;
      d += a * a * k;
      load = a * (drive.armature * rate + clamp * dt * drive.effort_limit -
                  k * b);
      return finite(load) && finite(d);
    }
    const double k =
        dt * (dt * drive.stiffness + drive.damping) + drive.armature;
    d += a * a * k;
    load = a * (drive.armature * rate - dt * drive.stiffness * angle +
                dt * drive.damping * drive.target_velocity - k * b);
    return k > 0 && finite(load) && finite(d);
  }

  // Servo impulse requested at the candidate velocities stored in candidate.
  RAPIDE_ABA_HD double drive_requested_impulse(int child) const {
    const auto &drive = drives[child];
    const auto kind = nodes[child].kind;
    auto j = nodes[child].joint;
    const auto sa = state(j.a), sb = state(j.b);
    const auto na = load_state(candidate, bodies * worlds, index(j.a));
    const auto nb = load_state(candidate, bodies * worlds, index(j.b));
    double angle = 0, rate = 0;
    if (kind == Kind::Hinge) {
      j.angular = true;
      j.axis = 2;
      const auto row = assemble_row(j, joint_geometry(j, sa, sb, true));
      rate = dot(row.angular_a, na.omega) + dot(row.angular_b, nb.omega);
      angle = ::remainder(row.residual - drive.targets[world],
                          6.283185307179586);
    } else {
      j.angular = false;
      j.axis = 2;
      const auto row = assemble_row(j, joint_geometry(j, sa, sb, false));
      rate = dot(row.angular_a, na.omega) + dot(row.linear_a, na.velocity) +
             dot(row.angular_b, nb.omega) + dot(row.linear_b, nb.velocity);
      angle = row.residual - drive.targets[world];
    }
    return dt * (-drive.stiffness * angle +
                 drive.damping * drive.target_velocity -
                 (dt * drive.stiffness + drive.damping) * rate);
  }

  // A chain starts at a leaf or a branch point and ends immediately
  // below the next fork. Keep the running spatial inertia local along
  // the chain. Only forks need to retrieve child subtrees from memory.
  RAPIDE_ABA_HD bool factor_chain(int start, double beta_dt) const {
    if (nodes[start].kind == Kind::Static) {
      body(start).velocity = {};
      return true;
    }
    // O(1) analytical inverse for a 1-body free rigid body (no children):
    // skips 6x6 articulated inertia assembly and Gauss-Jordan inversion.
    if (nodes[start].kind == Kind::Floating && nodes[start].child < 0) {
      const auto &p = properties[start];
      if (!(p.inverse_mass > 0)) {
        return false;
      }
      const auto s =
          predict(p, state(start), load_force(forces, bodies * worlds, index(start)),
                  gravity, dt);
      const auto q = s.orientation;
      const auto qc = q.conjugate();
      Inertia inv{};
      for (int j = 0; j < 3; ++j) {
        inv.columns[j].angular =
            q.rotate(p.inverse_inertia * qc.rotate(basis(j))).template cast<Real>();
      }
      const Real inv_m = Real(p.inverse_mass);
      inv.columns[3].linear = {inv_m, Real(0), Real(0)};
      inv.columns[4].linear = {Real(0), inv_m, Real(0)};
      inv.columns[5].linear = {Real(0), Real(0), inv_m};
      auto &out = body(start);
      out.inertia = inv;
      out.velocity = {q.rotate(s.omega).template cast<Real>(),
                      s.velocity.template cast<Real>()};
      return finite(out.velocity.angular) && finite(out.velocity.linear);
    }
    Inertia inertia{};
    Spatial momentum{};
    for (int child = nodes[start].child; child >= 0;
         child = nodes[child].sibling) {
      const auto &sub = body(child);
      momentum = momentum + sub.momentum;
      for (int col = 0; col < 6; ++col) {
        inertia.columns[col] = inertia.columns[col] + sub.inertia.columns[col];
      }
    }
    for (int i = start;; i = nodes[i].parent) {
      const auto &node = nodes[i];
      const auto &p = properties[i];
      const auto s =
          predict(p, state(i), load_force(forces, bodies * worlds, index(i)),
                  gravity, dt);
      const auto q = s.orientation;
      const Real mass = Real(1 / p.inverse_mass);
      for (int j = 0; j < 3; ++j) {
        const auto e = basis(j);
        auto &angular = inertia.columns[j].angular;
        angular = angular + q.rotate(p.inertia * q.conjugate().rotate(e)).template cast<Real>();
        auto &linear = inertia.columns[j + 3].linear;
        linear = linear + e.template cast<Real>() * mass;
      }
      momentum =
          momentum + Spatial{q.rotate(p.inertia * s.omega).template cast<Real>(),
                               s.velocity.template cast<Real>() * mass};
      auto &out = body(i);
      if (node.kind == Kind::Floating) {
        if (!inertia.invert()) {
          return false;
        }
        out.inertia = inertia;
        out.velocity = inertia.apply(momentum);
        return true;
      }
      const auto &j = node.joint;
      const auto g = joint_geometry(j, state(j.a), state(j.b), true);
      auto joint = geometry(node, i, g, beta_dt);
      if constexpr (std::is_same_v<Real, float>) {
        // c + S*q is unchanged by translating c along S and shifting q.
        // Remove free hinge angle / slider travel from the particular
        // solution before rounding. Otherwise a bent joint can subtract
        // two O(beta * angle / dt) terms to recover a near-zero speed.
        // Shift the entire twist, including the hinge's moment arm. Drive
        // projection below must see the same shifted particular solution.
        const double shift = node.kind == Kind::Hinge
            ? dot(joint.axis.angular, joint.bias.angular)
            : dot(joint.axis.linear, joint.bias.linear);
        joint.bias = joint.bias - joint.axis * shift;
      }
      LinkT<Real> l{joint.offset.template cast<Real>(),
                    {joint.axis.angular.template cast<Real>(), joint.axis.linear.template cast<Real>()},
                    {joint.bias.angular.template cast<Real>(), joint.bias.linear.template cast<Real>()},
                    {}};
      const auto u = inertia.apply(l.axis);
      Real load = 0;
      Real d = inner(l.axis, u);
      if (drives && drives[i].targets && !drive_terms(i, g, joint, d, load)) {
        return false;
      }
      if (node.kind != Kind::Fixed) {
        if (!(d > 0) || !finite(d)) {
          return false;
        }
        l.inverse = 1 / d;
        l.gain = u * l.inverse;
        l.speed = (inner(l.axis, momentum) + load) * l.inverse;
      }
      out.link = l;
      const auto &parent = nodes[node.parent];
      if (parent.kind == Kind::Static) {
        return true;
      }
      const auto h = momentum - inertia.apply(l.bias);
      // The drive acts on both bodies. Carry its reaction into the parent.
      momentum = transpose(h - l.gain * (inner(l.axis, h) + load), l.offset);
      // X' (IA - U U' / D) X. First apply X' on the left, then
      // translate the three angular columns on the right.
      for (int col = 0; col < 6; ++col) {
        const auto f = inertia.columns[col] - u * inner(l.gain, unit<Real>(col));
        inertia.columns[col] = transpose(f, l.offset);
      }
      for (int col = 0; col < 3; ++col) {
        const auto arm = basis(col).template cast<Real>().cross(l.offset);
        inertia.columns[col] =
            inertia.columns[col] + inertia.columns[3] * arm.x +
            inertia.columns[4] * arm.y + inertia.columns[5] * arm.z;
      }
      if (nodes[parent.child].sibling >= 0) {
        out.inertia = inertia;
        out.momentum = momentum;
        return true;
      }
    }
  }

  RAPIDE_ABA_HD bool factor(double beta_dt) const {
    for (int k = bodies - 1; k >= 0; --k) {
      const int i = nodes[k].order;
      if (nodes[i].chain_start && !factor_chain(i, beta_dt)) {
        return false;
      }
    }
    return true;
  }

  // Transpose of the forward velocity recursion. Walk the deeper endpoint
  // first and combine wrenches at the common ancestor BEFORE computing
  // mobility. This includes the cross term for self-contact. In the ABA
  // basis the scalar speeds and floating roots have independent inertia.
  template <bool apply, class Columns = std::nullptr_t>
  RAPIDE_ABA_HD ResponseT<Real> visit(const DeviceContact &c, Vector direction,
                               Columns columns = nullptr) const {
    int a = c.a, b = c.b;
    const V fdir = direction.template cast<Real>();
    Spatial fa{(state(a).position - c.point).template cast<Real>().cross(fdir), fdir * -1};
    Spatial fb{(c.point - state(b).position).template cast<Real>().cross(fdir), fdir};
    ResponseT<Real> result;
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
        const auto dv =
            node.child < 0 ? w.inertia.apply_diag(f) : w.inertia.apply(f);
        if constexpr (apply) {
          w.velocity = w.velocity + dv;
        } else {
          result.velocity += inner(f, w.velocity);
          if constexpr (std::is_same_v<Columns, std::nullptr_t>) {
            result.mobility += inner(f, dv);
          } else {
            for (int j = 0; j < 6; ++j) {
              columns.set(node.dof + j, inner(f, unit<Real>(j)), inner(dv, unit<Real>(j)));
            }
          }
        }
      } else if (node.kind != Kind::Static) {
        auto &l = w.link;
        const Real s = inner(f, l.axis);
        f = f - l.gain * s;
        if constexpr (apply) {
          l.speed += s * l.inverse;
        } else {
          result.velocity += s * l.speed + inner(f, l.bias);
          if constexpr (std::is_same_v<Columns, std::nullptr_t>) {
            result.mobility += s * s * l.inverse;
          } else if (node.kind != Kind::Fixed) {
            columns.set(node.dof, s, s * l.inverse);
          }
        }
        f = transpose(f, l.offset);
      }
      i = node.parent;
    }
    return result;
  }

  // Compute the 3x3 diagonal mobility block W_ii in a single ancestor walk
  // (6x fewer walks than probing n, t, u, n+t, n+u, t+u separately).
  RAPIDE_ABA_HD MobilityT<Real> visit_diag_block(const DeviceContact &c,
                                                 const ContactFrame &f) const {
    int a = c.a, b = c.b;
    const V fn = f.n.template cast<Real>();
    const V ft = f.t.template cast<Real>();
    const V fu = f.u.template cast<Real>();
    const V ra = (state(a).position - c.point).template cast<Real>();
    const V rb = (c.point - state(b).position).template cast<Real>();
    Spatial fa_n{ra.cross(fn), fn * Real(-1)};
    Spatial fa_t{ra.cross(ft), ft * Real(-1)};
    Spatial fa_u{ra.cross(fu), fu * Real(-1)};
    Spatial fb_n{rb.cross(fn), fn};
    Spatial fb_t{rb.cross(ft), ft};
    Spatial fb_u{rb.cross(fu), fu};
    Real nn = 0, nt = 0, nu = 0, tt = 0, tu = 0, uu = 0;
    while (a >= 0 || b >= 0) {
      if (a == b) {
        fa_n = fa_n + fb_n;
        fa_t = fa_t + fb_t;
        fa_u = fa_u + fb_u;
        b = -1;
      }
      const bool left = b < 0 || (a >= 0 && nodes[a].depth >= nodes[b].depth);
      int &i = left ? a : b;
      Spatial &wn = left ? fa_n : fb_n;
      Spatial &wt = left ? fa_t : fb_t;
      Spatial &wu = left ? fa_u : fb_u;
      const auto &w = body(i);
      const auto &node = nodes[i];
      if (node.kind == Kind::Floating) {
        const bool diag = node.child < 0;
        const auto dvn = diag ? w.inertia.apply_diag(wn) : w.inertia.apply(wn);
        const auto dvt = diag ? w.inertia.apply_diag(wt) : w.inertia.apply(wt);
        const auto dvu = diag ? w.inertia.apply_diag(wu) : w.inertia.apply(wu);
        nn += inner(wn, dvn);
        nt += inner(wn, dvt);
        nu += inner(wn, dvu);
        tt += inner(wt, dvt);
        tu += inner(wt, dvu);
        uu += inner(wu, dvu);
      } else if (node.kind != Kind::Static) {
        const auto &l = w.link;
        const Real sn = inner(wn, l.axis);
        const Real st = inner(wt, l.axis);
        const Real su = inner(wu, l.axis);
        wn = transpose(wn - l.gain * sn, l.offset);
        wt = transpose(wt - l.gain * st, l.offset);
        wu = transpose(wu - l.gain * su, l.offset);
        if (node.kind != Kind::Fixed) {
          const Real inv = l.inverse;
          nn += sn * sn * inv;
          nt += sn * st * inv;
          nu += sn * su * inv;
          tt += st * st * inv;
          tu += st * su * inv;
          uu += su * su * inv;
        }
      }
      i = node.parent;
    }
    return {nn, nt, nu, tt, tu, uu};
  }

  // Compute the 3-axis contact velocity (vn + bias, vt, vu) in a single
  // ancestor walk without loading any articulated inertia matrices.
  RAPIDE_ABA_HD BasicVector<Real> visit_frame_vel(const DeviceContact &c,
                                                  const ContactFrame &f) const {
    int a = c.a, b = c.b;
    const V fn = f.n.template cast<Real>();
    const V ft = f.t.template cast<Real>();
    const V fu = f.u.template cast<Real>();
    const V ra = (state(a).position - c.point).template cast<Real>();
    const V rb = (c.point - state(b).position).template cast<Real>();
    Spatial fa_n{ra.cross(fn), fn * Real(-1)};
    Spatial fa_t{ra.cross(ft), ft * Real(-1)};
    Spatial fa_u{ra.cross(fu), fu * Real(-1)};
    Spatial fb_n{rb.cross(fn), fn};
    Spatial fb_t{rb.cross(ft), ft};
    Spatial fb_u{rb.cross(fu), fu};
    Real vn = Real(f.bias), vt = 0, vu = 0;
    while (a >= 0 || b >= 0) {
      if (a == b) {
        fa_n = fa_n + fb_n;
        fa_t = fa_t + fb_t;
        fa_u = fa_u + fb_u;
        b = -1;
      }
      const bool left = b < 0 || (a >= 0 && nodes[a].depth >= nodes[b].depth);
      int &i = left ? a : b;
      Spatial &wn = left ? fa_n : fb_n;
      Spatial &wt = left ? fa_t : fb_t;
      Spatial &wu = left ? fa_u : fb_u;
      const auto &w = body(i);
      const auto &node = nodes[i];
      if (node.kind == Kind::Floating) {
        vn += inner(wn, w.velocity);
        vt += inner(wt, w.velocity);
        vu += inner(wu, w.velocity);
      } else if (node.kind != Kind::Static) {
        const auto &l = w.link;
        const Real sn = inner(wn, l.axis);
        const Real st = inner(wt, l.axis);
        const Real su = inner(wu, l.axis);
        wn = wn - l.gain * sn;
        wt = wt - l.gain * st;
        wu = wu - l.gain * su;
        vn += sn * l.speed + inner(wn, l.bias);
        vt += st * l.speed + inner(wt, l.bias);
        vu += su * l.speed + inner(wu, l.bias);
        wn = transpose(wn, l.offset);
        wt = transpose(wt, l.offset);
        wu = transpose(wu, l.offset);
      }
      i = node.parent;
    }
    return {vn, vt, vu};
  }

  // Matrix-free Delassus matvec helpers for bucket 3 PADMM/PCG.
  // Reuse BodyWorkT::momentum (dead after factor_chain) to accumulate
  // delta velocities dv = M^-1 J' d without touching solved velocities.
  RAPIDE_ABA_HD void visit_apply_delta(const DeviceContact &c,
                                       Vector impulse) const {
    int a = c.a, b = c.b;
    const V fdir = impulse.template cast<Real>();
    Spatial fa{(state(a).position - c.point).template cast<Real>().cross(fdir),
               fdir * Real(-1)};
    Spatial fb{(c.point - state(b).position).template cast<Real>().cross(fdir),
               fdir};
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
        const auto dv =
            node.child < 0 ? w.inertia.apply_diag(f) : w.inertia.apply(f);
        w.momentum = w.momentum + dv;
      } else if (node.kind != Kind::Static) {
        const auto &l = w.link;
        const Real s = inner(f, l.axis);
        f = f - l.gain * s;
        if (node.kind != Kind::Fixed) {
          w.momentum.angular.x += s * l.inverse;
        }
        f = transpose(f, l.offset);
      }
      i = node.parent;
    }
  }

  RAPIDE_ABA_HD BasicVector<Real> visit_read_delta(const DeviceContact &c,
                                                   const ContactFrame &f) const {
    int a = c.a, b = c.b;
    const V fn = f.n.template cast<Real>();
    const V ft = f.t.template cast<Real>();
    const V fu = f.u.template cast<Real>();
    const V ra = (state(a).position - c.point).template cast<Real>();
    const V rb = (c.point - state(b).position).template cast<Real>();
    Spatial fa_n{ra.cross(fn), fn * Real(-1)};
    Spatial fa_t{ra.cross(ft), ft * Real(-1)};
    Spatial fa_u{ra.cross(fu), fu * Real(-1)};
    Spatial fb_n{rb.cross(fn), fn};
    Spatial fb_t{rb.cross(ft), ft};
    Spatial fb_u{rb.cross(fu), fu};
    Real vn = 0, vt = 0, vu = 0;
    while (a >= 0 || b >= 0) {
      if (a == b) {
        fa_n = fa_n + fb_n;
        fa_t = fa_t + fb_t;
        fa_u = fa_u + fb_u;
        b = -1;
      }
      const bool left = b < 0 || (a >= 0 && nodes[a].depth >= nodes[b].depth);
      int &i = left ? a : b;
      Spatial &wn = left ? fa_n : fb_n;
      Spatial &wt = left ? fa_t : fb_t;
      Spatial &wu = left ? fa_u : fb_u;
      const auto &w = body(i);
      const auto &node = nodes[i];
      if (node.kind == Kind::Floating) {
        vn += inner(wn, w.momentum);
        vt += inner(wt, w.momentum);
        vu += inner(wu, w.momentum);
      } else if (node.kind != Kind::Static) {
        const auto &l = w.link;
        const Real sn = inner(wn, l.axis);
        const Real st = inner(wt, l.axis);
        const Real su = inner(wu, l.axis);
        wn = transpose(wn - l.gain * sn, l.offset);
        wt = transpose(wt - l.gain * st, l.offset);
        wu = transpose(wu - l.gain * su, l.offset);
        if (node.kind != Kind::Fixed) {
          const Real dq = w.momentum.angular.x;
          vn += sn * dq;
          vt += st * dq;
          vu += su * dq;
        }
      }
      i = node.parent;
    }
    return {vn, vt, vu};
  }

  RAPIDE_ABA_HD void recover_chain(int start) const {
    int i = nodes[start].chain_top;
    if (i < 0) {
      return;
    }
    const int p0 = nodes[i].parent;
    Spatial v = p0 >= 0 ? body(p0).velocity : body(i).velocity;
    if (p0 < 0) {
      i = nodes[i].chain_next;
    }
    for (; i >= 0; i = nodes[i].chain_next) {
      auto &w = body(i);
      const auto &l = w.link;
      const auto x = motion(v, l.offset) + l.bias;
      v = x + l.axis * (l.speed - inner(l.gain, x));
      w.velocity = v;
    }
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
    const Real vn = normal.velocity + Real(f.bias);
    Vector next{};
    if (normal.mobility > 0 && (p.x > 0 || vn < 0)) {
      if (c.friction == 0) {
        next.x = ::fmax(0., p.x - vn / normal.mobility);
      } else {
        const auto t = visit<false>(c, f.t), u = visit<false>(c, f.u);
        const MobilityT<Real> block{normal.mobility,
                             Real(.5) * (visit<false>(c, f.n + f.t).mobility -
                                   normal.mobility - t.mobility),
                             Real(.5) * (visit<false>(c, f.n + f.u).mobility -
                                   normal.mobility - u.mobility),
                             t.mobility,
                             Real(.5) * (visit<false>(c, f.t + f.u).mobility -
                                   t.mobility - u.mobility),
                             u.mobility};
        next = block.update(p.template cast<Real>(), {vn, t.velocity, u.velocity},
                            Real(c.friction)).template cast<double>();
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
    return v.linear.template cast<double>() +
           v.angular.template cast<double>().cross(point - state(i).position);
  }

  // Check the actual reconstructed velocities after a complete sweep.
  // Use the same shifted-cone residual as contact ADMM for Coulomb friction.
  RAPIDE_ABA_HD bool check_contact(const DeviceContact &c,
                                   const ContactFrame &f, Vector p,
                                   ArticulatedSolveReport &r) const {
    const auto dv = point_velocity(c.b, c.point) - point_velocity(c.a, c.point);
    Vector v{dot(dv, f.n) + f.bias, dot(dv, f.t), dot(dv, f.u)};
    return residual(p, v, c.friction, r);
  }

  template <class T, class Report>
  RAPIDE_ABA_HD static bool residual(BasicVector<T> p, BasicVector<T> v, T mu,
                                     Report &r) {
    if (!finite(v)) {
      return false;
    }
    r.feasibility_error = ::fmax(r.feasibility_error, -v.x);
    v.x += mu * ::hypot(v.y, v.z);
    const T complementarity = ::fabs(dot(p, v));
    if (!finite(complementarity)) {
      return false;
    }
    r.complementarity_error = ::fmax(r.complementarity_error, complementarity);
    if (mu > 0) {
      const auto e = p - cone(p - v, mu);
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
      if (!integrate_body(i, beta_dt, tolerance, report.joint_error)) {
        return false;
      }
    }
    return true;
  }

  RAPIDE_ABA_HD bool integrate_body(int i, double beta_dt, double tolerance,
                                    double &joint_error) const {
    const auto &node = nodes[i];
    if (node.parent >= 0) {
      auto j = node.joint;
      const auto a = state(j.a), b = state(j.b);
      const auto g = joint_geometry(j, a, b, true);
      const auto va = body(j.a).velocity, vb = body(j.b).velocity;
      const auto wa = g.a.to_body(va.angular.template cast<double>());
      const auto wb = g.b.to_body(vb.angular.template cast<double>());
      const int linear = j.prismatic ? 2 : 3;
      const int rows = node.kind == Kind::Fixed ? 6 : 5;
      for (int k = 0; k < rows; ++k) {
        j.angular = k >= linear;
        j.axis = j.angular ? k - linear : k;
        const auto row = assemble_row(j, g);
        const double error =
            ::fabs(dot(wa, row.angular_a) + dot(wb, row.angular_b) +
                   dot(va.linear.template cast<double>(), row.linear_a) +
                   dot(vb.linear.template cast<double>(), row.linear_b) +
                   beta_dt * row.residual);
        if (!finite(error) || error > tolerance) {
          return false;
        }
        joint_error = ::fmax(joint_error, error);
      }
    }
    auto s = state(i);
    if (node.kind != Kind::Static) {
      s.omega = s.orientation.conjugate().rotate(
          body(i).velocity.angular.template cast<double>());
      s.velocity = body(i).velocity.linear.template cast<double>();
      s = retract(s, dt);
      if (!finite(s)) {
        return false;
      }
    }
    store_state(candidate, bodies * worlds, index(i), s);
    return true;
  }

  RAPIDE_ABA_HD bool validate(DeviceContactBatch input, Vector *impulses,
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
    return true;
  }

  RAPIDE_ABA_HD bool solve(DeviceContactBatch input,
                           ContactSolverOptions options, Vector *impulses,
                           ArticulatedSolveReport &r) const {
    const auto contact = [&](int i) -> const DeviceContact & {
      return input.contacts[world * input.capacity + i];
    };
    const double beta_dt = options.joint_baumgarte / dt;
    if (!validate(input, impulses, r) || !factor(beta_dt)) {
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
using Step = StepT<double>;
} // namespace detail::articulated
} // namespace rapide::gpu

#undef RAPIDE_ABA_HD
