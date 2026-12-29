#pragma once
#include "rapide/backend.hpp"
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <utility>

namespace rapide::maximal {

/** Euclidean projection onto {n >= 0, norm(t) <= mu*n}, ordered n,t1,t2. */
inline Vec3 project_friction_cone(const Vec3 &value, double mu) {
  const double tangent = value.tail<2>().norm();
  if (mu == 0) {
    return {std::max(0., value.x()), 0, 0};
  }
  if (value.x() >= 0 && tangent <= mu * value.x()) {
    return value;
  }
  const double normal = (value.x() + mu * tangent) / (1 + mu * mu);
  if (normal <= 0) {
    return Vec3::Zero();
  }
  Vec3 result;
  result.x() = normal;
  result.tail<2>() = (mu * normal / tangent) * value.tail<2>();
  return result;
}

namespace contact_solver {
using Eigen::MatrixXd;
using Eigen::VectorXd;

// Only the accepted velocity solve from the previous step can seed a solve.
// Impulses are physical and already expressed in the current contact frames.
struct Start {
  VectorXd impulses;
  double penalty = 0;
  int iterations = 0;
};

inline VectorXd gradient(const MatrixXd &h, const VectorXd &b,
                         const VectorXd &p, const VectorXd &mu, bool coulomb) {
  VectorXd g = h * p - b;
  if (coulomb) {
    for (int i = 0; i < mu.size(); ++i) {
      g(3 * i) += mu(i) * g.segment<2>(3 * i + 1).norm();
    }
  }
  return g;
}

inline void project(VectorXd &p, const VectorXd &mu) {
  if (!mu.size()) {
    p = p.cwiseMax(0.);
    return;
  }
  for (int i = 0; i < mu.size(); ++i) {
    p.segment<3>(3 * i) = project_friction_cone(p.segment<3>(3 * i), mu(i));
  }
}

// Solve a sticking hypothesis on the previous support. Release one tensile
// point or all out-of-cone tangent pairs, as in the CUDA predictor.
inline bool predict_sticking(const MatrixXd &h, const VectorXd &b,
                             const VectorXd &mu, VectorXd &guess) {
  const int n = static_cast<int>(b.size());
  std::vector<bool> active(n);
  bool loaded = false, closing = false;
  for (int j = 0; j < n; j += 3) {
    active[j] = active[j + 1] = active[j + 2] = guess(j) > 0;
    loaded |= guess(j) > 0;
    closing |= b(j) > 0;
  }
  if (!loaded && closing) {
    std::fill(active.begin(), active.end(), true);
  }
  constexpr double shift = 1e-9;
  for (int attempt = 0; attempt < 8; ++attempt) {
    std::vector<int> rows;
    for (int j = 0; j < n; ++j) {
      if (active[j]) {
        rows.push_back(j);
      }
    }
    if (rows.empty()) {
      break;
    }
    MatrixXd m = h(rows, rows);
    m.diagonal().array() += shift;
    Eigen::LDLT<MatrixXd> ldlt(m);
    if (ldlt.info() != Eigen::Success || !ldlt.isPositive()) {
      break;
    }
    VectorXd y = ldlt.solve(b(rows));
    const VectorXd correction = ldlt.solve(shift * y);
    y += correction;
    if (!y.allFinite()) {
      break;
    }
    VectorXd p = VectorXd::Zero(n);
    p(rows) = y;
    int worst = -1;
    for (int j = 0; j < n; j += 3) {
      if (p(j) < 0 && (worst < 0 || p(j) < p(worst))) {
        worst = j;
      }
    }
    if (worst >= 0) {
      active[worst] = active[worst + 1] = active[worst + 2] = false;
      continue;
    }
    bool outside = false;
    for (int j = 0; j < n; j += 3) {
      if (p.segment<2>(j + 1).norm() > mu(j / 3) * p(j)) {
        active[j + 1] = active[j + 2] = false;
        outside = true;
      }
    }
    if (!outside) {
      guess = std::move(p);
      return true;
    }
  }
  return false;
}

// The stationarity dual lets the first projection skip a linear solve.
// This screen selects an initializer only. Physical checks still apply.
inline bool seed(const MatrixXd &h, const VectorXd &b, const VectorXd &mu,
                 const VectorXd &scale, bool coulomb, double tolerance,
                 const Start &start, double &rho, VectorXd &z, VectorXd &dual,
                 ContactSolveStats &stats) {
  if (start.impulses.size() != b.size()) {
    return false;
  }
  if (start.penalty > 0) {
    rho = std::min(rho, std::max(1e-4, start.penalty));
  }
  VectorXd guess = start.impulses.cwiseQuotient(scale);
  const bool unloaded = guess.isZero(0);
  const bool predicted = mu.size() && predict_sticking(h, b, mu, guess);
  VectorXd u = -gradient(h, b, guess, mu, coulomb) / rho;
  VectorXd trial = guess + u;
  if (!trial.allFinite() || !u.allFinite()) {
    return false;
  }
  project(trial, mu);
  const double limit = unloaded ? tolerance * std::min(1. / scale.maxCoeff(),
                                                       scale.minCoeff() / rho)
                                : .01 * guess.lpNorm<Eigen::Infinity>();
  if (!trial.allFinite() || (trial - guess).lpNorm<Eigen::Infinity>() > limit) {
    return false;
  }
  z = std::move(guess);
  dual = std::move(u);
  stats.warm_started = true;
  stats.sticking_prediction |= predicted;
  return true;
}

// Semismooth Newton on the scaled Coulomb equations. Keep the candidate
// private until all points pass. The shift changes only the search direction.
inline bool refine(const MatrixXd &h, const VectorXd &b, const VectorXd &mu,
                   double rho, double shift, VectorXd &x, VectorXd &z,
                   VectorXd &dual, ContactSolveStats &stats) {
  ++stats.newton_attempts;
  constexpr double sigma = .01;
  const int n = static_cast<int>(z.size());
  VectorXd p = z;
  for (int k = 0; k < (shift < 1e-7 ? 24 : 12); ++k) {
    VectorXd f = h * p - b;
    if (!f.allFinite() || !p.allFinite()) {
      return false;
    }
    MatrixXd jac = h;
    for (int j = 0; j < n; j += 3) {
      if (p(j) <= f(j) / sigma) {
        f.segment<3>(j) = p.segment<3>(j);
        jac.middleRows(j, 3).setZero();
        jac.block<3, 3>(j, j).setIdentity();
        continue;
      }
      const Eigen::Vector2d v =
          p.segment<2>(j + 1) - f.segment<2>(j + 1) / sigma;
      const double mag = v.norm(), friction = mu(j / 3);
      if (mag <= friction * p(j) || mag == 0) {
        continue;
      }
      const Eigen::Vector2d u = v / mag;
      f.segment<2>(j + 1) = p.segment<2>(j + 1) - friction * p(j) * u;
      const Eigen::Matrix2d du =
          (Eigen::Matrix2d::Identity() - u * u.transpose()) / mag;
      for (int col = 0; col < n; ++col) {
        Eigen::Vector2d id{double(col == j + 1), double(col == j + 2)};
        Eigen::Vector2d dv = id - h.block<2, 1>(j + 1, col) / sigma;
        jac.block<2, 1>(j + 1, col) =
            id - friction * (double(col == j) * u + p(j) * (du * dv));
      }
    }
    if (!f.allFinite()) {
      return false;
    }
    if (f.lpNorm<Eigen::Infinity>() < 1e-11) {
      VectorXd u = -gradient(h, b, p, mu, true) / rho;
      if (!u.allFinite()) {
        return false;
      }
      x = z = p;
      dual = std::move(u);
      ++stats.newton_corrections;
      return true;
    }
    jac.diagonal().array() += shift;
    if (!jac.allFinite()) {
      return false;
    }
    // Sliding makes this Jacobian nonsymmetric.
    p -= jac.partialPivLu().solve(f);
  }
  return false;
}

// Compare samples at the same point in successive grazing penalty cycles.
// A nearly constant drift is extrapolated to the first friction boundary.
struct Redistribution {
  VectorXd impulse, multiplier, dz, dy;

  bool update(int elapsed, VectorXd &x, VectorXd &z, VectorXd &dual, double rho,
              const VectorXd &mu) {
    VectorXd y = rho * dual;
    if (!elapsed) {
      impulse = z;
      multiplier = y;
      return false;
    }
    const VectorXd step_z = z - impulse, step_y = y - multiplier;
    impulse = z;
    multiplier = y;
    if (elapsed % 150 == 100) {
      const VectorXd a = step_z - dz, b = step_y - dy;
      const double num = step_z.dot(a) + step_y.dot(b);
      const double den = a.squaredNorm() + b.squaredNorm();
      const double drift = step_z.squaredNorm() + step_y.squaredNorm();
      double alpha = den > 0 ? std::clamp(-num / den, 0., 25.) : 0.;
      bool slip = false;
      if (elapsed >= 250 && den < 1e-12 * drift && std::isfinite(drift)) {
        const double margin = 1e-12 * std::hypot(z.norm(), y.norm());
        double limit = 1e6;
        for (int i = 0; i < mu.size(); ++i) {
          const int j = 3 * i;
          if (mu(i) * z(j) - z.segment<2>(j + 1).norm() <= margin) {
            continue;
          }
          double lo = 0, hi = limit;
          for (int k = 0; k < 48; ++k) {
            const double t = .5 * (lo + hi);
            const Vec3 p = z.segment<3>(j) + t * step_z.segment<3>(j);
            if (mu(i) * p.x() >= p.tail<2>().norm()) {
              lo = t;
            } else {
              hi = t;
            }
          }
          limit = hi;
        }
        if (limit < 1e6) {
          alpha = limit;
          slip = true;
        }
      }
      VectorXd guess = z + alpha * step_z, u = (y + alpha * step_y) / rho;
      if (guess.allFinite() && u.allFinite()) {
        if (slip) {
          x = guess;
        }
        project(guess, mu);
        z = std::move(guess);
        dual = std::move(u);
        if (slip) {
          return true;
        }
      }
    }
    dz = step_z;
    dy = step_y;
    return false;
  }
};

struct Schedule {
  bool grazing = false;
  Redistribution history;

  // Called only between iterations. A correction must survive an ordinary
  // ADMM iteration and all physical residual checks before it can be used.
  double next(int k, const MatrixXd &h, const VectorXd &b, const VectorXd &mu,
              const Start &start, const SolverOptions &options, double tol,
              double rho, double rp, double rd, VectorXd &x, VectorXd &z,
              VectorXd &dual, ContactSolveStats &stats) {
    const bool small = z.size() <= 32;
    const bool coulomb = options.friction_model == FrictionModel::Coulomb;
    if (small && coulomb && k == 200) {
      bool shallow = true;
      for (int i = 0; i < mu.size(); ++i) {
        shallow &= b(3 * i) > 0 &&
                   mu(i) * b.segment<2>(3 * i + 1).norm() > 10 * b(3 * i);
      }
      grazing = shallow || start.iterations >= 200;
    }
    const bool early = small && k == 25;
    const bool late = k >= (grazing ? 600 : 200) && k % 100 == 0;
    if (coulomb && options.contact_newton && (early || late)) {
      // Near-redundant supports can require a smaller direction shift
      // and more local iterations to resolve a slow transfer of load.
      for (double shift : {1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-8, 1e-10, 1e-11}) {
        if (shift == 1e-9 && !grazing && early) {
          continue;
        }
        if (early && shift >= 1e-5) {
          break;
        }
        if (refine(h, b, mu, rho, shift, x, z, dual, stats)) {
          return rho;
        }
      }
    }
    if (grazing) {
      if (k % 50 != 0) {
        return .1;
      }
      if (history.update(k - 200, x, z, dual, rho, mu)) {
        grazing = false;
      }
      return 1e-4;
    }
    const bool transfer = small && coulomb && !start.impulses.isZero(0);
    if ((transfer && k == 100) || (k >= 1200 && k % 100 == 0)) {
      return 1e-5;
    }
    if ((transfer && k == 125) || (k >= 1200 && k % 100 == 25)) {
      return .2;
    }
    if (rp > 10 * rd) {
      return std::min(2 * rho, 1e8);
    }
    if (k >= 200 && rp <= 10 * tol && rd <= 10 * tol) {
      return 1e-5;
    }
    if (rd > 10 * rp) {
      return std::max(rho / (k < 25 ? 4. : 2.), 1e-8);
    }
    return rho;
  }
};
} // namespace contact_solver
} // namespace rapide::maximal
