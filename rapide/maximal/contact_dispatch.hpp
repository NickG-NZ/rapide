#pragma once
#include "rapide/maximal/admm.hpp"
#include "rapide/maximal/contact.hpp"
#include <limits>

namespace rapide::maximal::contact_solver {

// A change of contact layout discards history. The current frames need not
// have the same tangent basis as the preceding frame.
inline Start previous_load(const ContactConstraints &contacts, bool cones,
                           const ContactReport *previous) {
  Start start;
  if (!previous || contacts.contacts.empty() ||
      previous->contacts.size() != contacts.contacts.size()) {
    return start;
  }
  const int n = static_cast<int>(contacts.contacts.size());
  start.impulses.resize(cones ? 3 * n : n);
  for (int i = 0; i < n; ++i) {
    const auto &a = previous->contacts[i], &b = contacts.contacts[i];
    if (a.body_a != b.body_a || a.body_b != b.body_b ||
        a.friction != b.friction || a.normal.dot(b.normal) <= 0) {
      return {};
    }
    const Vec3 p =
        a.normal * previous->impulses(i) + previous->tangent_impulses.col(i);
    if (cones) {
      start.impulses.segment<3>(3 * i) =
          project_friction_cone(contacts.frames[i].transpose() * p, b.friction);
    } else {
      start.impulses(i) = std::max(0., b.normal.dot(p));
    }
  }
  start.penalty = previous->solver.penalty;
  start.iterations = previous->iterations;
  return start;
}

// A fixed set of saturated servo impulses is moved to the right-hand side.
// Each armature has its own unbounded row and remains in the factorization.
inline bool reduced_solve(const MatrixXd &w, const VectorXd &rhs, int nb,
                          const VectorXd &mu, const VectorXd &limits,
                          const VectorXd &scale, const SolverOptions &options,
                          const Start &start, ImpulseSolution &out) {
  const int nc = static_cast<int>(rhs.size()) - nb;
  MatrixXd a = w.topLeftCorner(nb, nb);
  MatrixXd b = w.topRightCorner(nb, nc);
  VectorXd q = rhs.head(nb), c = rhs.tail(nc), d = scale.head(nb);
  for (int j = 0; j < out.held.size(); ++j) {
    if (!out.held(j)) {
      continue;
    }
    const double value = out.held(j) * limits(j);
    q -= a.col(j) * value;
    c -= b.row(j).transpose() * value;
    a.row(j).setZero();
    a.col(j).setZero();
    b.row(j).setZero();
    a(j, j) = d(j) = 1.;
    q(j) = value;
  }

  // Solve A against both the joint RHS and the contact response columns.
  // Keep the contact scales from the original operator. A fully constrained
  // normal can have a vanishing diagonal after condensation.
  MatrixXd response(nb, nc);
  if (nb) {
    a = d.asDiagonal() * a * d.asDiagonal();
    b = d.asDiagonal() * b;
    Eigen::LDLT<MatrixXd> factor(a);
    if (factor.info() != Eigen::Success || !factor.isPositive() ||
        factor.vectorD().minCoeff() <=
            options.rank_threshold * factor.vectorD().maxCoeff()) {
      return false;
    }
    q = factor.solve(d.cwiseProduct(q)).eval();
    if (!q.allFinite()) {
      return false;
    }
    if (nc) {
      response = factor.solve(b);
      c.noalias() -= b.transpose() * q;
    }
  }
  if (nc) {
    MatrixXd schur = w.bottomRightCorner(nc, nc);
    if (nb) {
      schur.noalias() -= b.transpose() * response;
      schur = .5 * (schur + schur.transpose()).eval();
    }
    if (!schur.allFinite() || !c.allFinite()) {
      return false;
    }
    const VectorXd contact_scale = scale.tail(nc);
    try {
      iterate(schur, c, 0, options, mu, -1, {}, contact_scale, &start, out);
    } catch (const std::runtime_error &) {
      // A tuned penalty cycle can stall on redundant supports. Give the
      // same contact problem one cold residual-balanced pass.
      ++out.solver.restarts;
      auto retry = options;
      retry.contact_admm_penalty = 1.;
      iterate(schur, c, 0, retry, mu, -1, {}, contact_scale, nullptr, out);
    }
    if (nb) {
      q.noalias() -= response * out.impulses;
    }
  }
  if (nb) {
    VectorXd p(rhs.size());
    p.head(nb) = d.cwiseProduct(q);
    if (nc) {
      p.tail(nc) = out.impulses;
    }
    out.impulses = std::move(p);
  }
  return out.impulses.allFinite();
}

// Returns false for rank loss, failed recovery or unsettled drive limits.
// The caller then uses coupled ADMM with all bounds intact.
inline bool automatic(const MatrixXd &w, const VectorXd &rhs, int nb,
                      const VectorXd &mu, const VectorXd &limits,
                      const SolverOptions &options, const Start &start,
                      const Eigen::VectorXi *held, ImpulseSolution &out) {
  const VectorXd scale = row_scale(w, nb, mu);
  const bool bounded =
      (limits.array() < std::numeric_limits<double>::infinity()).any();
  if (bounded) {
    out.held = held && held->size() == nb ? *held : Eigen::VectorXi::Zero(nb);
  }
  for (int pass = 0;; ++pass) {
    if (bounded) {
      ++out.solver.drive_solves;
    }
    try {
      if (!reduced_solve(w, rhs, nb, mu, limits, scale, options, start, out)) {
        return false;
      }
    } catch (const std::runtime_error &) {
      if (!nb) {
        throw;
      }
      return false;
    }
    const VectorXd residual = w * out.impulses - rhs;
    if (!residual.allFinite()) {
      return false;
    }
    bool changed = false;
    for (int i = 0; i < out.held.size(); ++i) {
      if (!std::isfinite(limits(i))) {
        continue;
      }
      // The residual of a held row must point out of its impulse box.
      int next = out.held(i);
      if (next) {
        if (next * residual(i) > 0) {
          next = 0;
        }
      } else if (std::abs(out.impulses(i)) > limits(i)) {
        next = out.impulses(i) > 0 ? 1 : -1;
      }
      changed |= next != out.held(i);
      out.held(i) = next;
    }
    if (changed) {
      if (pass >= options.drive_limit_passes) {
        return false;
      }
      continue;
    }
    if (!accepted(out, residual, nb, mu, limits, scale, options)) {
      return false;
    }
    out.solver.eliminated_joints = nb > 0 && rhs.size() > nb;
    out.solver.saturated_drives = static_cast<int>(out.held.count());
    return true;
  }
}
} // namespace rapide::maximal::contact_solver
