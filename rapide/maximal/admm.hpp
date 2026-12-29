#pragma once
#include "rapide/maximal/contact_iterations.hpp"
#include <sstream>

namespace rapide::maximal {

struct ImpulseSolution {
  Eigen::VectorXd impulses;
  int iterations = 0;
  double primal_error = 0, dual_error = 0, complementarity_error = 0;
  double friction_error = 0;
  ContactSolveStats solver{};
  Eigen::VectorXi held;
};

namespace contact_solver {

inline VectorXd row_scale(const MatrixXd &w, int bilateral_rows,
                          const VectorXd &friction) {
  const int rows = static_cast<int>(w.rows());
  Eigen::VectorXd scale(rows);
  for (int i = 0; i < rows; ++i) {
    scale(i) = w(i, i) > 0 ? 1. / std::sqrt(w(i, i)) : 1.;
  }
  const bool cones = friction.size() != 0;
  if (cones) {
    if (rows != bilateral_rows + 3 * friction.size()) {
      throw std::invalid_argument("Invalid friction block dimensions");
    }
    for (int i = 0; i < friction.size(); ++i) {
      const int o = bilateral_rows + 3 * i;
      const double diagonal = w.diagonal().segment<3>(o).maxCoeff();
      scale.segment<3>(o).setConstant(diagonal > 0 ? 1 / std::sqrt(diagonal)
                                                   : 1);
    }
  }
  return scale;
}

inline double threshold(const SolverOptions &options, bool cones) {
  return cones
             ? std::min(options.friction_tolerance, options.velocity_tolerance)
             : std::min(options.contact_tolerance,
                        .1 * std::min({options.position_tolerance,
                                       options.orientation_tolerance,
                                       options.velocity_tolerance}));
}

// Reuse the physical stopping tests on the original equations after
// back-substitution, including any active effort limits.
inline bool accepted(ImpulseSolution &result, const VectorXd &residual,
                     int bilateral_rows, const VectorXd &friction,
                     const VectorXd &limits, const VectorXd &scale,
                     const SolverOptions &options,
                     double multiplier_tolerance = -1) {
  if (!result.impulses.allFinite() || !residual.allFinite()) {
    return false;
  }
  const bool cones = friction.size() != 0;
  const bool coulomb =
      cones && options.friction_model == FrictionModel::Coulomb;
  const int rows = static_cast<int>(residual.size());
  const double tolerance = threshold(options, cones);
  result.complementarity_error = 0.;
  double feasibility = 0;
  for (int i = 0; i < bilateral_rows; ++i) {
    double error = std::abs(residual(i));
    if (i < limits.size() && std::isfinite(limits(i))) {
      // A saturated row may leave a residual that pushes into its bound.
      const double bound = limits(i) / scale(i);
      const double zi = result.impulses(i) / scale(i);
      const double step = zi - scale(i) * residual(i);
      error = std::abs(zi - std::clamp(step, -bound, bound)) / scale(i);
    }
    feasibility = std::max(feasibility, error);
  }
  result.friction_error = 0;
  if (cones) {
    for (int i = 0; i < friction.size(); ++i) {
      const int o = bilateral_rows + 3 * i;
      const Vec3 impulse = result.impulses.segment<3>(o);
      Vec3 velocity = residual.segment<3>(o);
      if (coulomb) {
        velocity.x() += friction(i) * velocity.tail<2>().norm();
      }
      feasibility = std::max(
          feasibility, friction(i) * velocity.tail<2>().norm() - velocity.x());
      result.complementarity_error = std::max(result.complementarity_error,
                                              std::abs(impulse.dot(velocity)));
      result.friction_error = std::max(
          result.friction_error,
          (impulse - project_friction_cone(impulse - velocity, friction(i)))
              .lpNorm<Eigen::Infinity>());
    }
  } else {
    for (int i = bilateral_rows; i < rows; ++i) {
      feasibility = std::max(feasibility, -residual(i));
      result.complementarity_error =
          std::max(result.complementarity_error,
                   std::abs(result.impulses(i) * residual(i)));
    }
  }
  return result.primal_error <=
             (multiplier_tolerance < 0 ? tolerance : multiplier_tolerance) &&
         result.dual_error <= tolerance && feasibility <= tolerance &&
         result.complementarity_error <= tolerance &&
         result.friction_error <= tolerance;
}

// A non-null start selects the contact-only schedule. A null start runs
// the original cold, residual-balanced iteration, including on retries.
inline void iterate(const MatrixXd &w, const VectorXd &rhs, int bilateral_rows,
                    const SolverOptions &options, const VectorXd &friction,
                    double multiplier_tolerance, const VectorXd &limits,
                    const VectorXd &scale, const Start *start,
                    ImpulseSolution &result) {
  const int rows = static_cast<int>(rhs.size());
  const bool cones = friction.size() != 0;
  const bool coulomb =
      cones && options.friction_model == FrictionModel::Coulomb;
  const double tolerance = threshold(options, cones);
  const double proximal = cones ? 1e-6 : 0;
  const Eigen::MatrixXd h = scale.asDiagonal() * w * scale.asDiagonal();
  const Eigen::VectorXd b = scale.asDiagonal() * rhs;
  double rho = options.contact_admm_penalty;
  VectorXd z = VectorXd::Zero(rows), dual = z;
  const bool seeded = start && seed(h, b, friction, scale, coulomb, tolerance,
                                    *start, rho, z, dual, result.solver);
  VectorXd x = z;
  Schedule schedule;
  Eigen::LDLT<MatrixXd> factor;
  bool need_factor = true;
  for (int iteration = 1; iteration <= options.max_contact_iterations;
       ++iteration) {
    const Eigen::VectorXd previous = z;
    Eigen::VectorXd correction = Eigen::VectorXd::Zero(rows);
    if (coulomb) {
      for (int i = 0; i < friction.size(); ++i) {
        const int o = bilateral_rows + 3 * i;
        correction(o) = friction(i) * rho * dual.segment<2>(o + 1).norm();
      }
    }
    if (!seeded || iteration != 1) {
      if (need_factor) {
        MatrixXd system = h;
        system.diagonal().array() += rho + proximal;
        factor.compute(system);
        if (factor.info() != Eigen::Success || !factor.isPositive()) {
          throw std::runtime_error("Hard-contact factorization failed");
        }
        need_factor = false;
      }
      x = factor.solve(b - correction + proximal * x + rho * (z - dual));
    }
    z = x + dual;
    for (int i = 0; i < limits.size(); ++i) {
      if (std::isfinite(limits(i))) {
        const double bound = limits(i) / scale(i);
        z(i) = std::clamp(z(i), -bound, bound);
      }
    }
    if (cones) {
      for (int i = 0; i < friction.size(); ++i) {
        const int o = bilateral_rows + 3 * i;
        z.segment<3>(o) = project_friction_cone(z.segment<3>(o), friction(i));
      }
    } else {
      z.tail(rows - bilateral_rows) =
          z.tail(rows - bilateral_rows).cwiseMax(0.).eval();
    }
    dual += x - z;
    result.impulses = scale.asDiagonal() * z;
    const Eigen::VectorXd residual = w * result.impulses - rhs;
    if (!result.impulses.allFinite() || !residual.allFinite()) {
      throw std::runtime_error("Nonfinite hard-contact solve");
    }
    ++result.iterations;
    result.primal_error =
        (scale.asDiagonal() * (x - z)).lpNorm<Eigen::Infinity>();
    result.dual_error =
        (rho * scale.cwiseInverse().asDiagonal() * (z - previous))
            .lpNorm<Eigen::Infinity>();
    if (accepted(result, residual, bilateral_rows, friction, limits, scale,
                 options, multiplier_tolerance)) {
      result.solver.penalty = rho;
      return;
    }
    const bool adaptive = start && cones;
    if (iteration < options.max_contact_iterations &&
        (iteration % 25 == 0 ||
         (adaptive && (iteration == 4 || iteration == 8)))) {
      const double primal = (x - z).lpNorm<Eigen::Infinity>();
      const double dual_residual =
          rho * (z - previous).lpNorm<Eigen::Infinity>();
      double next_rho = rho;
      if (adaptive) {
        next_rho = schedule.next(iteration, h, b, friction, *start, options,
                                 tolerance, rho, primal, dual_residual, x, z,
                                 dual, result.solver);
      } else if (primal > 10 * dual_residual) {
        next_rho = std::min(2 * rho, 1e8);
      } else if (dual_residual > 10 * primal) {
        next_rho = std::max(rho / 2, 1e-8);
      }
      if (next_rho != rho) {
        dual *= rho / next_rho;
        rho = next_rho;
        need_factor = true;
      }
    }
  }
  std::ostringstream message;
  message << "Hard-contact ADMM did not converge: primal="
          << result.primal_error << ", dual=" << result.dual_error
          << ", complementarity=" << result.complementarity_error
          << ", friction=" << result.friction_error;
  throw std::runtime_error(message.str());
}

} // namespace contact_solver

/** Solve the coupled impulse problem using proximal ADMM. Empty friction uses
 *  scalar normal rows; otherwise contact blocks are n,t1,t2. Coulomb updates
 *  the de Saxce correction from the dual iterate; ConvexCone omits it. Uniform
 *  scaling within each block preserves its circular cone. Proximal/penalty
 *  shifts are algorithmic and do not add physical compliance. An optional
 *  multiplier tolerance separates force/impulse splitting error from the
 *  geometric residual tolerance; negative preserves the original criterion.
 *  A finite entry of limits bounds the magnitude of that bilateral row's
 *  impulse. The row then holds only while its impulse is inside the bound. */
inline ImpulseSolution solve_contact_admm(
    const Eigen::MatrixXd &w, const Eigen::VectorXd &rhs, int bilateral_rows,
    const SolverOptions &options, const Eigen::VectorXd &friction = {},
    double multiplier_tolerance = -1, const Eigen::VectorXd &limits = {}) {
  ImpulseSolution result;
  contact_solver::iterate(
      w, rhs, bilateral_rows, options, friction, multiplier_tolerance, limits,
      contact_solver::row_scale(w, bilateral_rows, friction), nullptr, result);
  return result;
}

} // namespace rapide::maximal
