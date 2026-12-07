#pragma once
#include "rapide/deformable/shell.hpp"
#include <Eigen/SparseCholesky>
#include <limits>
#include <sstream>

namespace rapide::deformable {

/** Newton is the reference: sparse LDLT with a backtracking line search. It
 *  uses the exact membrane Hessian when the system (with inertia) is positive
 *  definite and falls back to per-element PSD projection otherwise; always
 *  projecting discards the negative curvature of compressed (wrinkling)
 *  triangles and degrades Newton to slow linear convergence. BlockDescent is the GPU-oriented solver:
 *  colored per-vertex 3x3 Newton updates on the same incremental potential
 *  (vertex block descent). Both stop on the same stationarity criterion. */
enum class ShellSolver { Newton, BlockDescent };

struct ShellOptions {
  ShellSolver solver = ShellSolver::Newton;
  /** Converged when the largest vertex update divided by dt is below this
   *  (m/s). Static solves use it as a displacement tolerance (m). */
  double velocity_tolerance = 1e-6;
  int max_newton_iterations = 100;
  int max_block_iterations = 20000;
  /** Throw when the iteration limit is reached; otherwise report it. */
  bool require_convergence = true;

  void validate() const {
    if (solver != ShellSolver::Newton && solver != ShellSolver::BlockDescent) {
      throw std::invalid_argument("Invalid shell solver");
    }
    if (!std::isfinite(velocity_tolerance) || velocity_tolerance <= 0 ||
        max_newton_iterations < 1 || max_block_iterations < 1) {
      throw std::invalid_argument("Invalid shell solver options");
    }
  }
};

struct ShellStepReport {
  int iterations = 0;
  /** Newton iterations that fell back to the PSD-projected Hessian. */
  int projected_iterations = 0;
  /** Final largest vertex update (divided by dt for dynamic steps). */
  double update_norm = 0;
  /** Largest free-vertex residual force (N) of the incremental potential. */
  double force_residual = 0;
  double elastic_energy = 0;
  bool converged = false;
};

/** Implicit-Euler shell dynamics: each step minimizes
 *    sum_i m_i/(2 dt^2) |x_i - xhat_i|^2 + E(x) - sum_i m_i g.x_i,
 *  with xhat = x + dt v, over the free vertices. Pinned vertices follow their
 *  targets kinematically. */
class ShellSimulator {
public:
  Vec3 gravity{0, 0, -9.81};

  ShellSimulator(Shell shell, Eigen::Matrix3Xd positions,
                 ShellOptions options = {})
      : shell_(std::move(shell)), x_(std::move(positions)),
        v_(Eigen::Matrix3Xd::Zero(3, x_.cols())), options_(options) {
    options_.validate();
    if (x_.cols() != shell_.vertex_count() || !x_.allFinite()) {
      throw std::invalid_argument("Invalid initial shell positions");
    }
    pinned_.assign(shell_.vertex_count(), 0);
    targets_ = x_;
  }

  const Shell &shell() const { return shell_; }
  const Eigen::Matrix3Xd &positions() const { return x_; }
  const Eigen::Matrix3Xd &velocities() const { return v_; }
  const ShellStepReport &report() const { return report_; }
  ShellOptions &options() { return options_; }
  bool pinned(int vertex) const { return pinned_.at(vertex); }

  void set_velocities(Eigen::Matrix3Xd velocities) {
    if (velocities.cols() != v_.cols() || !velocities.allFinite()) {
      throw std::invalid_argument("Invalid shell velocities");
    }
    v_ = std::move(velocities);
  }

  /** Pin a vertex at its current position. */
  void pin(int vertex) { pin(vertex, x_.col(check(vertex))); }

  /** Pin a vertex; it reaches `target` at the end of the next step. */
  void pin(int vertex, const Vec3 &target) {
    if (!target.allFinite()) {
      throw std::invalid_argument("Nonfinite pin target");
    }
    pinned_[check(vertex)] = 1;
    targets_.col(vertex) = target;
    pattern_ready_ = false;
  }

  void unpin(int vertex) {
    pinned_[check(vertex)] = 0;
    pattern_ready_ = false;
  }

  ShellStepReport step(double dt) {
    if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite()) {
      throw std::invalid_argument("Invalid timestep or gravity");
    }
    inertia_ = 1 / (dt * dt);
    xhat_ = x_ + dt * v_;
    Eigen::Matrix3Xd y = xhat_;
    for (int i = 0; i < x_.cols(); ++i) {
      if (pinned_[i]) {
        y.col(i) = targets_.col(i);
      }
    }
    solve(y, dt);
    v_ = (y - x_) / dt;
    x_ = std::move(y);
    return report_;
  }

  /** Static equilibrium under gravity and pins from the current positions.
   *  Velocities are set to zero. */
  ShellStepReport solve_static() {
    inertia_ = 0;
    Eigen::Matrix3Xd y = x_;
    for (int i = 0; i < x_.cols(); ++i) {
      if (pinned_[i]) {
        y.col(i) = targets_.col(i);
      }
    }
    solve(y, 1.);
    x_ = std::move(y);
    v_.setZero();
    return report_;
  }

  /** Incremental potential of the current step (or static potential). */
  double potential(const Eigen::Matrix3Xd &y) const {
    double value = shell_.energy(y);
    const auto &m = shell_.masses();
    for (int i = 0; i < y.cols(); ++i) {
      if (inertia_ > 0) {
        value += .5 * inertia_ * m(i) * (y.col(i) - xhat_.col(i)).squaredNorm();
      }
      value -= m(i) * gravity.dot(y.col(i));
    }
    return value;
  }

private:
  int check(int vertex) const {
    if (vertex < 0 || vertex >= x_.cols()) {
      throw std::out_of_range("Shell vertex index out of range");
    }
    return vertex;
  }

  Eigen::Matrix3Xd potential_gradient(const Eigen::Matrix3Xd &y) const {
    Eigen::Matrix3Xd g = shell_.gradient(y);
    const auto &m = shell_.masses();
    for (int i = 0; i < y.cols(); ++i) {
      if (pinned_[i]) {
        g.col(i).setZero();
        continue;
      }
      if (inertia_ > 0) {
        g.col(i) += inertia_ * m(i) * (y.col(i) - xhat_.col(i));
      }
      g.col(i) -= m(i) * gravity;
    }
    return g;
  }

  void solve(Eigen::Matrix3Xd &y, double scale) {
    report_ = {};
    if (options_.solver == ShellSolver::Newton) {
      newton(y, scale);
    } else {
      block_descent(y, scale);
    }
    report_.force_residual =
        potential_gradient(y).colwise().norm().maxCoeff();
    report_.elastic_energy = shell_.energy(y);
    if (!y.allFinite()) {
      throw std::runtime_error("Nonfinite shell solve");
    }
    if (!report_.converged && options_.require_convergence) {
      std::ostringstream message;
      message << "Shell solve did not converge: update="
              << report_.update_norm
              << ", force residual=" << report_.force_residual;
      throw std::runtime_error(message.str());
    }
  }

  void prepare_pattern() {
    if (pattern_ready_) {
      return;
    }
    dof_.assign(x_.cols(), -1);
    int free = 0;
    for (int i = 0; i < x_.cols(); ++i) {
      if (!pinned_[i]) {
        dof_[i] = free++;
      }
    }
    free_count_ = free;
    pattern_ready_ = true;
    ldlt_.analyzed = false;
  }

  void newton(Eigen::Matrix3Xd &y, double scale) {
    prepare_pattern();
    if (free_count_ == 0) {
      report_.converged = true;
      return;
    }
    const auto &m = shell_.masses();
    std::vector<Eigen::Triplet<double>> full, reduced;
    Eigen::SparseMatrix<double> hessian(3 * free_count_, 3 * free_count_);
    for (int iteration = 1; iteration <= options_.max_newton_iterations;
         ++iteration) {
      const Eigen::Matrix3Xd g = potential_gradient(y);
      Eigen::VectorXd rhs(3 * free_count_);
      for (int i = 0; i < x_.cols(); ++i) {
        if (dof_[i] >= 0) {
          rhs.segment<3>(3 * dof_[i]) = -g.col(i);
        }
      }
      for (bool project : {false, true}) {
        full.clear();
        shell_.hessian_triplets(y, full, project);
        reduced.clear();
        for (const auto &t : full) {
          const int a = dof_[t.row() / 3], b = dof_[t.col() / 3];
          if (a >= 0 && b >= 0) {
            reduced.emplace_back(3 * a + t.row() % 3, 3 * b + t.col() % 3,
                                 t.value());
          }
        }
        for (int i = 0; i < x_.cols(); ++i) {
          if (dof_[i] >= 0) {
            for (int k = 0; k < 3; ++k) {
              reduced.emplace_back(3 * dof_[i] + k, 3 * dof_[i] + k,
                                   inertia_ * m(i));
            }
          }
        }
        hessian.setFromTriplets(reduced.begin(), reduced.end());
        if (!ldlt_.analyzed) {
          ldlt_.analyzePattern(hessian);
          ldlt_.analyzed = true;
        }
        ldlt_.factorize(hessian);
        const bool positive = ldlt_.info() == Eigen::Success &&
                              (ldlt_.vectorD().array() > 0).all();
        if (positive) {
          break;
        }
        if (project) {
          throw std::runtime_error("Shell Hessian factorization failed");
        }
        ++report_.projected_iterations;
      }
      const Eigen::VectorXd direction = ldlt_.solve(rhs);
      Eigen::Matrix3Xd step = Eigen::Matrix3Xd::Zero(3, x_.cols());
      for (int i = 0; i < x_.cols(); ++i) {
        if (dof_[i] >= 0) {
          step.col(i) = direction.segment<3>(3 * dof_[i]);
        }
      }
      report_.iterations = iteration;
      report_.update_norm = step.colwise().norm().maxCoeff() / scale;
      if (report_.update_norm <= options_.velocity_tolerance) {
        y += step;
        report_.converged = true;
        return;
      }
      // Armijo backtracking on the incremental potential. When the predicted
      // decrease is below the potential's rounding error, the comparison is
      // meaningless and the full step is taken.
      const double slope = -direction.dot(rhs);
      const double current = potential(y);
      Eigen::Matrix3Xd trial = y + step;
      if (-slope > 1e3 * std::numeric_limits<double>::epsilon() *
                       (1 + std::abs(current))) {
        double alpha = 1;
        for (int k = 0;
             k < 40 && potential(trial) > current + 1e-4 * alpha * slope; ++k) {
          alpha *= .5;
          trial = y + alpha * step;
        }
      }
      y = std::move(trial);
    }
  }

  void block_descent(Eigen::Matrix3Xd &y, double scale) {
    const auto &m = shell_.masses();
    for (int iteration = 1; iteration <= options_.max_block_iterations;
         ++iteration) {
      double largest = 0;
      for (const auto &color : shell_.colors()) {
        // Vertices in one color share no element: this loop is parallel.
        for (int i : color) {
          if (pinned_[i]) {
            continue;
          }
          Vec3 g;
          Mat3 exact, projected;
          shell_.vertex_block(y, i, g, exact, projected);
          if (inertia_ > 0) {
            g += inertia_ * m(i) * (y.col(i) - xhat_.col(i));
          }
          g -= m(i) * gravity;
          exact.diagonal().array() += inertia_ * m(i);
          projected.diagonal().array() += inertia_ * m(i);
          // Exact block when positive definite, else the projected block.
          Eigen::LLT<Mat3> factor(exact);
          if (factor.info() != Eigen::Success) {
            factor.compute(projected);
            if (factor.info() != Eigen::Success) {
              continue;
            }
          }
          // Backtrack on the vertex's local potential so every block update
          // decreases the global incremental potential.
          const auto local = [&](const Vec3 &p) {
            const Vec3 saved = y.col(i);
            y.col(i) = p;
            double value = shell_.vertex_energy(y, i) - m(i) * gravity.dot(p);
            if (inertia_ > 0) {
              value += .5 * inertia_ * m(i) * (p - xhat_.col(i)).squaredNorm();
            }
            y.col(i) = saved;
            return value;
          };
          Vec3 delta = -factor.solve(g);
          const Vec3 start = y.col(i);
          const double current = local(start);
          const double slope = g.dot(delta);
          for (int k = 0;
               k < 20 && local(start + delta) > current + 1e-4 * slope; ++k) {
            delta *= .5;
          }
          y.col(i) += delta;
          largest = std::max(largest, delta.norm());
        }
      }
      report_.iterations = iteration;
      report_.update_norm = largest / scale;
      if (report_.update_norm <= options_.velocity_tolerance) {
        report_.converged = true;
        return;
      }
    }
  }

  Shell shell_;
  Eigen::Matrix3Xd x_, v_, xhat_, targets_;
  std::vector<char> pinned_;
  ShellOptions options_;
  ShellStepReport report_;
  double inertia_ = 0;
  std::vector<int> dof_;
  int free_count_ = 0;
  bool pattern_ready_ = false;

  /** Cached factorization; copies start without one. */
  struct Factorization : Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> {
    bool analyzed = false;
    Factorization() = default;
    Factorization(const Factorization &) {}
    Factorization &operator=(const Factorization &) {
      analyzed = false;
      return *this;
    }
  };

  Factorization ldlt_;
};

} // namespace rapide::deformable
