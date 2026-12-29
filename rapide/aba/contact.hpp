#pragma once
#include "rapide/aba/configuration.hpp"
#include "rapide/aba/dynamics.hpp"
#include "rapide/aba/kinematics.hpp"
#include "rapide/gpu/articulated.hpp"
#include "rapide/maximal/contact_dispatch.hpp"

namespace rapide::aba {
namespace contact {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Factors = ArticulatedFactors<double>;

// Apply M^-1 to each generalized impulse using the factors from the free
// acceleration solve. No refactorization, velocity bias or gravity per row.
inline MatrixXd responses(const TreeData<double> &tree, const Factors &f,
                          MatrixXd impulses) {
  std::vector<Wrench<double>> load(tree.num_bodies());
  std::vector<Twist<double>> delta(tree.num_bodies(), Twist<double>::Zero());
  for (int k = 0; k < impulses.cols(); ++k) {
    auto p = impulses.col(k);
    std::fill(load.begin(), load.end(), Wrench<double>::Zero());
    for (int i = tree.num_joints() - 1; i >= 0; --i) {
      const int v = tree.v_idx[i], parent = tree.parent[i];
      const int n = joint_nv(tree.joints[i]);
      auto w = load[i + 1];
      if (n == 6) {
        p.segment<3>(v) += w.torque;
        p.segment<3>(v + 3) += w.force;
        continue;
      }
      if (n == 1) {
        const auto &axis = f.axis[i];
        p(v) += axis.angular.dot(w.torque) + axis.linear.dot(w.force);
        const double d = f.inverse[i](0, 0) * p(v);
        w.torque -= d * f.u[i].col(0).head<3>();
        w.force -= d * f.u[i].col(0).tail<3>();
      }
      if (parent) {
        load[parent] += f.up[i].act_on_force(w);
      }
    }
    for (int i = 0; i < tree.num_joints(); ++i) {
      const int v = tree.v_idx[i], n = joint_nv(tree.joints[i]);
      auto &dv = delta[i + 1];
      if (n == 6) {
        p.segment<6>(v) = (f.inverse[i] * p.segment<6>(v)).eval();
        dv = {p.segment<3>(v), p.segment<3>(v + 3)};
        continue;
      }
      dv = f.up[i].inv_act_on_motion(delta[tree.parent[i]]);
      if (n == 1) {
        p(v) = f.inverse[i](0, 0) *
               (p(v) - f.u[i].col(0).head<3>().dot(dv.angular) -
                f.u[i].col(0).tail<3>().dot(dv.linear));
        dv = dv + f.axis[i] * p(v);
      }
    }
  }
  return impulses;
}

// Accumulate both paths to the root. Shared ancestors cancel for internal
// contact, including the floating base. All moment arms are relative.
inline MatrixXd jacobian(const TreeData<double> &tree, const Factors &f,
                         const std::vector<int> &nodes,
                         const maximal::ContactConstraints &contacts,
                         int width) {
  MatrixXd j = MatrixXd::Zero(width * contacts.contacts.size(), tree.nv);
  for (int k = 0; k < int(contacts.contacts.size()); ++k) {
    const auto &c = contacts.contacts[k];
    for (int side : {0, 1}) {
      const double sign = side ? 1. : -1.;
      for (int node = nodes[side ? c.body_b : c.body_a]; node;
           node = tree.parent[node - 1]) {
        const int i = node - 1, v = tree.v_idx[i], n = joint_nv(tree.joints[i]);
        if (!n) {
          continue;
        }
        const auto &pose = f.world[node];
        const Vec3 r = c.point - pose.p;
        for (int a = 0; a < width; ++a) {
          const Vec3 force = sign * contacts.frames[k].col(a);
          const Vec3 torque = pose.R.transpose() * r.cross(force);
          const Vec3 local = pose.R.transpose() * force;
          const int row = k * width + a;
          if (n == 6) {
            j.block<1, 3>(row, v) += torque.transpose();
            j.block<1, 3>(row, v + 3) += local.transpose();
          } else {
            j(row, v) +=
                f.axis[i].angular.dot(torque) + f.axis[i].linear.dot(local);
          }
        }
      }
    }
  }
  return j;
}

// Use the same host/device 3x3 Coulomb block update as the CUDA solver.
// No CUDA runtime is needed. The two tangents are coupled to the normal.
inline Vec3 block_update(const Mat3 &a, const Vec3 &p, const Vec3 &v,
                         double mu) {
  const gpu::detail::articulated::MobilityT<double> block{
      a(0, 0), a(0, 1), a(0, 2), a(1, 1), a(1, 2), a(2, 2)};
  const auto next =
      block.update({p.x(), p.y(), p.z()}, {v.x(), v.y(), v.z()}, mu);
  return {next.x, next.y, next.z};
}

inline double normal_bias(double gap, double dt, const SolverOptions &o) {
  return (o.baumgarte_contact_factor *
              std::min(0., gap + o.position_tolerance) +
          std::max(0., gap - o.position_tolerance)) /
         dt;
}

inline maximal::ImpulseSolution
solve(const MatrixXd &w, const VectorXd &b, const VectorXd &mu,
      const SolverOptions &o, const maximal::contact_solver::Start &start) {
  namespace solver = maximal::contact_solver;
  const auto scale = solver::row_scale(w, 0, mu);
  const bool cones = mu.size() != 0;
  const int width = cones ? 3 : 1;
  maximal::ImpulseSolution result;
  auto &stats = result.solver;
  auto &p = result.impulses;
  const bool warm = start.impulses.size() == b.size();
  p = warm ? start.impulses : VectorXd::Zero(b.size());
  stats.warm_started = warm;
  if (cones && mu.size() > 1 && (!warm || mu.size() > 4) &&
      (mu.array() > 0).all()) {
    VectorXd guess = VectorXd::Zero(b.size());
    if (solver::predict_sticking(scale.asDiagonal() * w * scale.asDiagonal(),
                                 scale.cwiseProduct(b), mu, guess)) {
      p = scale.cwiseProduct(guess);
      if (solver::accepted(result, w * p - b, 0, mu, {}, scale, o)) {
        stats.sticking_prediction = true;
        return result;
      }
      p = warm ? start.impulses : VectorXd::Zero(b.size());
    }
  }
  // ConvexCone has a different sliding law. Route it directly to the
  // contact-space ADMM iteration. For Coulomb spend the first sweeps on
  // cheap local updates, then couple redundant supports within the same cap.
  const int first = cones && o.friction_model == FrictionModel::ConvexCone
                        ? 0
                        : (mu.size() > 4 ? 8 : 25);
  VectorXd v = w * p - b;
  const int limit = std::min(first, o.max_contact_iterations);
  for (int k = 0; k < limit; ++k) {
    for (int j = 0; j < b.size(); j += width) {
      if (cones) {
        const Vec3 next = block_update(w.block<3, 3>(j, j), p.segment<3>(j),
                                       v.segment<3>(j), mu(j / 3));
        v.noalias() += w.middleCols(j, 3) * (next - p.segment<3>(j));
        p.segment<3>(j) = next;
      } else {
        const double next =
            w(j, j) > 0 ? std::max(0., p(j) - v(j) / w(j, j)) : 0.;
        v.noalias() += w.col(j) * (next - p(j));
        p(j) = next;
      }
    }
    ++stats.pgs_sweeps;
    ++result.iterations;
    v.noalias() = w * p;
    v -= b;
    if (solver::accepted(result, v, 0, mu, {}, scale, o)) {
      return result;
    }
  }
  if (result.iterations == o.max_contact_iterations) {
    throw std::runtime_error("ABA contact iteration budget exhausted");
  }
  SolverOptions remaining = o;
  remaining.max_contact_iterations -= result.iterations;
  const solver::Start seed{p, 0., 0};
  solver::iterate(w, b, 0, remaining, mu, -1, {}, scale, &seed, result);
  // A seed from this step's PGS sweeps is not temporal history.
  stats.warm_started = warm;
  stats.coupled_iterations = result.iterations - stats.pgs_sweeps;
  return result;
}

// Solve at the current pose, then check the velocities reconstructed by
// forward kinematics. Only the final generalized velocity is integrated.
inline void resolve(const TreeData<double> &tree, const Factors &f,
                    const std::vector<int> &nodes,
                    const maximal::ContactConstraints &contacts,
                    const ContactReport *previous, const SolverOptions &options,
                    const JointState<double> &state, double dt,
                    VectorXd &velocity, StepReport &report) {
  const int count = static_cast<int>(contacts.contacts.size());
  if (!count) {
    return;
  }
  bool cones = false;
  for (const auto &c : contacts.contacts) {
    cones |= c.friction > 0;
  }
  const int width = cones ? 3 : 1;
  VectorXd mu(cones ? count : 0), bias = VectorXd::Zero(count * width);
  for (int i = 0; i < count; ++i) {
    if (cones) {
      mu(i) = contacts.contacts[i].friction;
    }
    bias(width * i) = normal_bias(contacts.gaps(i), dt, options);
  }
  const auto j = jacobian(tree, f, nodes, contacts, width);
  // A point on a moving linkage follows a curve during the retraction.
  // Estimate the nonlinear part of its normal displacement at the old
  // speed. Only compensate extra closing motion: a rolling sphere can
  // exchange its lowest material point even as the old witness lifts off.
  if (!state.v.isZero(0)) {
    const auto q = integrate_joint_configuration(tree, state.q, state.v, dt);
    const auto predicted =
        forward_kinematics(tree, JointState<double>{q, state.v});
    for (int i = 0; i < count; ++i) {
      const auto &c = contacts.contacts[i];
      auto displacement = [&](int id) -> Vec3 {
        const int node = nodes[id];
        const auto &from = f.world[node], &to = predicted.X_world[node];
        return (to.p - from.p) +
               (to.R - from.R) * (from.R.transpose() * (c.point - from.p));
      };
      const Vec3 change = displacement(c.body_b) - displacement(c.body_a);
      bias(i * width) += std::min(0., c.normal.dot(change) / dt -
                                          j.row(i * width).dot(state.v));
    }
  }
  const auto response = responses(tree, f, j.transpose());
  MatrixXd w = j * response;
  w = .5 * (w + w.transpose()).eval();
  const VectorXd rhs = -j * velocity - bias;
  if (!rhs.allFinite() || !w.allFinite()) {
    throw std::runtime_error("Nonfinite ABA contact response");
  }
  const auto start =
      maximal::contact_solver::previous_load(contacts, cones, previous);
  // Leave a little headroom for roundoff when checking the reconstructed
  // twists, particularly for redundant points carrying large impulses.
  auto target = options;
  target.velocity_tolerance *= .99;
  target.friction_tolerance *= .99;
  target.contact_tolerance *= .99;
  auto result = solve(w, rhs, mu, target, start);
  velocity.noalias() += response * result.impulses;
  const auto kin =
      forward_kinematics(tree, JointState<double>{state.q, velocity});
  auto point_speed = [&](int id, const Vec3 &point) -> Vec3 {
    const int node = nodes[id];
    const auto &pose = kin.X_world[node];
    const auto &v = kin.v_body[node];
    return pose.R * v.linear + (pose.R * v.angular).cross(point - pose.p);
  };
  VectorXd residual = bias;
  auto &r = report.contact;
  r.contacts = contacts.contacts;
  r.impulses.resize(count);
  r.tangent_impulses.setZero(3, count);
  for (int i = 0; i < count; ++i) {
    const auto &c = contacts.contacts[i];
    const Vec3 dv =
        point_speed(c.body_b, c.point) - point_speed(c.body_a, c.point);
    residual.segment(i * width, width) +=
        contacts.frames[i].leftCols(width).transpose() * dv;
    report.stabilization_error =
        std::max(report.stabilization_error, -residual(i * width));
    r.impulses(i) = result.impulses(i * width);
    if (cones) {
      r.tangent_impulses.col(i) = contacts.frames[i].rightCols<2>() *
                                  result.impulses.segment<2>(3 * i + 1);
    }
  }
  if (!maximal::contact_solver::accepted(result, residual, 0, mu, {}, {},
                                         options)) {
    throw std::runtime_error(
        "ABA recovered contact residual exceeds tolerance");
  }
  r.iterations = result.iterations;
  r.primal_error = result.primal_error;
  r.dual_error = result.dual_error;
  r.complementarity_error = result.complementarity_error;
  r.friction_error = result.friction_error;
  r.solver = result.solver;
}

} // namespace contact
} // namespace rapide::aba
