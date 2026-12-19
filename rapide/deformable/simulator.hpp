#pragma once
#include "rapide/deformable/assembly.hpp"
#include "rapide/deformable/contact.hpp"
#include "rapide/deformable/drag.hpp"
#include "rapide/deformable/multigrid.hpp"
#include "rapide/deformable/patches.hpp"
#include "rapide/deformable/shell.hpp"
#include <Eigen/SparseCholesky>
#include <limits>
#include <optional>
#include <sstream>

namespace rapide::deformable {

/** Newton is the reference: sparse LDLT with a backtracking line search. It
 *  uses the exact membrane Hessian when the system (with inertia) is positive
 *  definite and falls back to per-element PSD projection otherwise; always
 *  projecting discards the negative curvature of compressed (wrinkling)
 *  triangles and degrades Newton to slow linear convergence.
 *  BlockDescent is the GPU-oriented solver: colored per-vertex 3x3 Newton
 *  updates on the same incremental potential (vertex block descent), with
 *  optional Chebyshev acceleration across sweeps. Both stop on the same
 *  stationarity criterion. */
/** Newton: sparse direct LDL^T solve per iteration (reference).
 *  NewtonCG: the same Newton iteration with the linear system solved by
 *  block-Jacobi preconditioned conjugate gradients on the exact Hessian,
 *  stopped early on negative curvature (truncated Newton). Factorization-free:
 *  every operation is a sparse product, a dot product or a 3x3 block solve.
 *  BlockDescent: per-vertex 3x3 Newton updates in parallel color groups. */
enum class ShellSolver { Newton, BlockDescent, NewtonCG };

/** Starting point of each timestep's solve. With an exact solve the result
 *  does not depend on it; with a truncated solve (a fixed block-descent
 *  sweep budget) the leftover error does:
 *  - Inertial: x_n + h v_n. Leftover error behaves like explicit Euler and
 *    can inject energy.
 *  - Previous: x_n. Leftover error lags the motion and dissipates.
 *  - Adaptive: x_n + h v_n + h^2 a, with a the part of the previous step's
 *    acceleration along gravity, clamped to [0, |g|] (Vertex Block Descent,
 *    Chen et al. 2024). */
enum class InitialGuess { Inertial, Previous, Adaptive };

struct ShellOptions {
  ShellSolver solver = ShellSolver::Newton;
  InitialGuess initial_guess = InitialGuess::Inertial;
  /** Converged when the largest vertex update divided by dt is below this
   *  (m/s). Static solves use it as a displacement tolerance (m). */
  double velocity_tolerance = 1e-6;
  int max_newton_iterations = 100;
  int max_block_iterations = 20000;
  /** NewtonCG: CG stops when the preconditioned residual norm falls below
   *  this fraction of its initial value, or after max_cg_iterations. */
  double cg_relative_tolerance = 1e-3;
  int max_cg_iterations = 2000;
  /** NewtonCG: precondition CG with a smoothed-aggregation multigrid V-cycle
   *  built from the PSD-projected Hessian, instead of block Jacobi. With
   *  `multigrid_options.patch_smoother`, the fine level smooths with the
   *  patches given by patch_radius and patch_overlap. */
  bool multigrid = false;
  MultigridOptions multigrid_options;
  /** Estimated spectral radius of one block-descent sweep for Chebyshev
   *  acceleration (Wang 2015); 0 disables it. Accelerated sweeps that raise
   *  the potential are discarded and the recurrence restarts. */
  double chebyshev_rho = 0;
  /** Plain sweeps before Chebyshev acceleration starts. */
  int chebyshev_delay = 10;
  /** Block descent over patches instead of single vertices: aggregates of
   *  this graph radius (hops), grown by `patch_overlap` rings, each solved by
   *  `patch_newton_iterations` dense Newton steps with line search per sweep.
   *  0 keeps per-vertex blocks. */
  int patch_radius = 0;
  int patch_overlap = 0;
  int patch_newton_iterations = 1;
  /** Block descent also stops once the largest residual force (N) is below
   *  this; 0 disables the check (it costs one gradient evaluation a sweep). */
  double force_tolerance = 0;
  /** Self-contact activation distance (m); 0 disables self-contact. With
   *  self-contact the Newton solver keeps the mesh intersection-free: an IPC
   *  log barrier acts on point-triangle and edge-edge pairs closer than this,
   *  and every step is limited by continuous collision detection. */
  double contact_distance = 0;
  /** Barrier scale (N/m): the barrier energy is
   *  contact_stiffness / contact_distance^2 * b(d^2), with b the IPC
   *  barrier on squared distance. */
  double contact_stiffness = 100;
  /** Throw when the iteration limit is reached; otherwise report it. */
  bool require_convergence = true;
  /** Optional two-sided aerodynamic forces and inertia during dynamics. */
  AirDrag air_drag;

  void validate() const {
    air_drag.validate();
    if (solver != ShellSolver::Newton && solver != ShellSolver::BlockDescent &&
        solver != ShellSolver::NewtonCG) {
      throw std::invalid_argument("Invalid shell solver");
    }
    if (initial_guess != InitialGuess::Inertial &&
        initial_guess != InitialGuess::Previous &&
        initial_guess != InitialGuess::Adaptive) {
      throw std::invalid_argument("Invalid initial guess");
    }
    if (!std::isfinite(velocity_tolerance) || velocity_tolerance <= 0 ||
        max_newton_iterations < 1 || max_block_iterations < 1 ||
        !(cg_relative_tolerance > 0 && cg_relative_tolerance < 1) ||
        max_cg_iterations < 1 ||
        !(chebyshev_rho >= 0 && chebyshev_rho < 1) || chebyshev_delay < 1 ||
        patch_radius < 0 || patch_overlap < 0 || patch_newton_iterations < 1 ||
        !(force_tolerance >= 0) ||
        multigrid_options.aggregate_radius < 1 ||
        multigrid_options.coarse_size < 1 ||
        multigrid_options.smoothing_steps < 1 ||
        !(multigrid_options.jacobi_weight > 0) ||
        multigrid_options.rebuild_cg_iterations < 0 ||
        !std::isfinite(contact_distance) || contact_distance < 0 ||
        !std::isfinite(contact_stiffness) || contact_stiffness <= 0) {
      throw std::invalid_argument("Invalid shell solver options");
    }
  }
};

struct ShellStepReport {
  int iterations = 0;
  /** Newton iterations that fell back to the PSD-projected Hessian. */
  int projected_iterations = 0;
  /** Block-descent Chebyshev restarts after a rejected accelerated sweep. */
  int chebyshev_restarts = 0;
  /** NewtonCG: conjugate-gradient iterations summed over Newton iterations,
   *  and Newton iterations whose CG stopped on negative curvature. */
  int cg_iterations = 0;
  int negative_curvature = 0;
  /** NewtonCG with multigrid: full hierarchy setups (aggregation and
   *  prolongator smoothing); other Newton iterations only refresh it. */
  int multigrid_builds = 0;
  /** Final largest vertex update (divided by dt for dynamic steps). */
  double update_norm = 0;
  /** Largest free-vertex residual force (N) of the incremental potential. */
  double force_residual = 0;
  double elastic_energy = 0;
  /** Self-contact pairs inside the barrier at the solution, and the
   *  smallest distance among broad-phase candidate pairs (infinite without
   *  self-contact or candidates). */
  int contact_pairs = 0;
  double min_distance = std::numeric_limits<double>::infinity();
  bool converged = false;
};

/** Implicit-Euler shell dynamics: each step minimizes
 *    sum_i m_i/(2 dt^2) |x_i - xhat_i|^2 + E(x) - sum_i m_i g.x_i,
 *  with xhat = x + dt v, over the free vertices. Pinned vertices follow their
 *  targets kinematically. The potential can also include membrane strain
 *  damping and the normal air response in drag.hpp. */
class ShellSimulator {
public:
  Vec3 gravity{0, 0, -9.81};

  ShellSimulator(Shell shell, Eigen::Matrix3Xd positions,
                 ShellOptions options = {})
      : shell_(std::move(shell)), x_(std::move(positions)),
        v_(Eigen::Matrix3Xd::Zero(3, x_.cols())),
        a_(Eigen::Matrix3Xd::Zero(3, x_.cols())), options_(options) {
    options_.validate();
    if (x_.cols() != shell_.vertex_count() || !x_.allFinite()) {
      throw std::invalid_argument("Invalid initial shell positions");
    }
    pinned_.assign(shell_.vertex_count(), 0);
    targets_ = x_;
    if ((options_.solver == ShellSolver::BlockDescent ||
         (options_.multigrid && options_.multigrid_options.patch_smoother)) &&
        options_.patch_radius > 0) {
      patches_ = make_patches(shell_, options_.patch_radius,
                              options_.patch_overlap);
      local_.assign(x_.cols(), -1);
    }
    if (options_.contact_distance > 0) {
      if (options_.solver == ShellSolver::BlockDescent) {
        throw std::invalid_argument(
            "Self-contact currently requires the Newton solver");
      }
      contact_.emplace(shell_.triangles());
      if (count_self_intersections(x_, shell_.triangles()) != 0) {
        throw std::invalid_argument("Initial shell intersects itself");
      }
    }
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
    a_.setZero();
  }

  /** Pin a vertex at its current position. */
  void pin(int vertex) { pin(vertex, x_.col(check(vertex))); }

  /** Pin a vertex; it reaches `target` at the end of the next step. */
  void pin(int vertex, const Vec3 &target) {
    if (!target.allFinite()) {
      throw std::invalid_argument("Nonfinite pin target");
    }
    // A moving attachment changes positions but preserves the free DOFs.
    if (!pinned_[check(vertex)]) {
      pinned_[vertex] = 1;
      pattern_ready_ = false;
    }
    targets_.col(vertex) = target;
  }

  void unpin(int vertex) {
    pinned_[check(vertex)] = 0;
    pattern_ready_ = false;
  }

  ShellStepReport step(double dt) {
    if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite()) {
      throw std::invalid_argument("Invalid timestep or gravity");
    }
    const auto &air = options_.air_drag;
    air.validate();
    shell_.prepare_membranes(x_, dt, membranes_);
    xhat_ = x_ + dt * v_;
    if (air.enabled()) {
      if (!drag_) {
        drag_.emplace();
      }
      drag_->prepare(shell_, x_, dt, air, xhat_);
    } else {
      drag_.reset();
    }
    inertia_ = 1 / (dt * dt);
    Eigen::Matrix3Xd y = initial_guess(dt);
    for (int i = 0; i < x_.cols(); ++i) {
      if (pinned_[i]) {
        y.col(i) = targets_.col(i);
      }
    }
    if (contact_) {
      // Start from an intersection-free point: move pins first, then advance
      // free vertices toward the inertial prediction as far as CCD allows.
      Eigen::Matrix3Xd start = x_;
      for (int i = 0; i < x_.cols(); ++i) {
        if (pinned_[i]) {
          start.col(i) = targets_.col(i);
        }
      }
      if (max_step(x_, start - x_) < 1) {
        throw std::runtime_error("Pin motion would cause self-intersection");
      }
      y = start + max_step(start, y - start) * (y - start);
    }
    solve(y, dt);
    a_ = ((y - x_) / dt - v_) / dt;
    v_ = (y - x_) / dt;
    x_ = std::move(y);
    return report_;
  }

  /** Static equilibrium under gravity and pins from the current positions.
   *  Velocities are set to zero. */
  ShellStepReport solve_static() {
    membranes_.clear();
    drag_.reset();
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
    a_.setZero();
    return report_;
  }

  /** Incremental potential of the current step (or static potential),
   *  including the self-contact barrier. */
  double potential(const Eigen::Matrix3Xd &y) const {
    double value = shell_.energy(y, membranes_) + contact_energy(y);
    const auto &m = shell_.masses();
    for (int i = 0; i < y.cols(); ++i) {
      if (inertia_ > 0) {
        value += .5 * inertia_ * m(i) * (y.col(i) - xhat_.col(i)).squaredNorm();
      }
      if (drag_) {
        value += drag_->energy(shell_, i, y.col(i));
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

  Eigen::Matrix3Xd initial_guess(double dt) const {
    switch (options_.initial_guess) {
    case InitialGuess::Previous:
      return x_;
    case InitialGuess::Adaptive: {
      const double g = gravity.norm();
      if (g == 0) {
        return xhat_;
      }
      const Vec3 down = gravity / g;
      Eigen::Matrix3Xd y = xhat_;
      for (int i = 0; i < y.cols(); ++i) {
        const double along = std::clamp(a_.col(i).dot(down), 0., g);
        y.col(i) += dt * dt * along * down;
      }
      return y;
    }
    default:
      return xhat_;
    }
  }

  /** Squared activation distance and energy scale of the barrier. */
  double contact_scale() const {
    return options_.contact_stiffness /
           (options_.contact_distance * options_.contact_distance);
  }

  std::vector<ContactPair> active_pairs(const Eigen::Matrix3Xd &y) const {
    return contact_->candidates(y, y, options_.contact_distance);
  }

  double contact_energy(const Eigen::Matrix3Xd &y) const {
    if (!contact_) {
      return 0;
    }
    const double s_hat = options_.contact_distance * options_.contact_distance;
    double sum = 0;
    for (const auto &pair : active_pairs(y)) {
      sum += barrier(squared_distance(pair.kind, SelfContact::gather(y, pair)),
                     s_hat)
                 .value;
    }
    return contact_scale() * sum;
  }

  /** Add barrier gradient (and optionally PSD Hessian triplets). */
  void add_contact(const Eigen::Matrix3Xd &y, Eigen::Matrix3Xd &gradient,
                   std::vector<Eigen::Triplet<double>> *hessian) const {
    if (!contact_) {
      return;
    }
    const double s_hat = options_.contact_distance * options_.contact_distance;
    const double scale = contact_scale();
    for (const auto &pair : active_pairs(y)) {
      const auto x = SelfContact::gather(y, pair);
      const double s = squared_distance(pair.kind, x);
      if (s >= s_hat) {
        continue;
      }
      const Jet d = squared_distance_jet(pair.kind, x);
      const Barrier b = barrier(d.v, s_hat);
      const Vec12 g = scale * b.first * d.g;
      for (int k = 0; k < 4; ++k) {
        gradient.col(pair.vertices[k]) += g.segment<3>(3 * k);
      }
      if (hessian) {
        const Mat12 h = project_psd<12>(
            scale * (b.second * d.g * d.g.transpose() + b.first * d.h));
        for (int a = 0; a < 4; ++a) {
          for (int c = 0; c < 4; ++c) {
            for (int i = 0; i < 3; ++i) {
              for (int j = 0; j < 3; ++j) {
                hessian->emplace_back(3 * pair.vertices[a] + i,
                                      3 * pair.vertices[c] + j,
                                      h(3 * a + i, 3 * c + j));
              }
            }
          }
        }
      }
    }
  }

  /** Largest step fraction in [0, 1] along dx that CCD proves
   *  intersection-free (1 without self-contact). */
  double max_step(const Eigen::Matrix3Xd &y, const Eigen::Matrix3Xd &dx) const {
    if (!contact_) {
      return 1;
    }
    double alpha = 1;
    const Eigen::Matrix3Xd end = y + dx;
    for (const auto &pair : contact_->candidates(y, end, 0)) {
      std::array<Vec3, 4> d;
      for (int k = 0; k < 4; ++k) {
        d[k] = dx.col(pair.vertices[k]);
      }
      alpha = std::min(alpha, additive_ccd(pair.kind,
                                           SelfContact::gather(y, pair), d,
                                           alpha));
    }
    return alpha;
  }

  Eigen::Matrix3Xd potential_gradient(const Eigen::Matrix3Xd &y) const {
    Eigen::Matrix3Xd g = shell_.gradient(y, membranes_);
    add_contact(y, g, nullptr);
    const auto &m = shell_.masses();
    for (int i = 0; i < y.cols(); ++i) {
      if (pinned_[i]) {
        g.col(i).setZero();
        continue;
      }
      if (inertia_ > 0) {
        g.col(i) += inertia_ * m(i) * (y.col(i) - xhat_.col(i));
      }
      if (drag_) {
        g.col(i) += drag_->gradient(shell_, i, y.col(i));
      }
      g.col(i) -= m(i) * gravity;
    }
    return g;
  }

  void solve(Eigen::Matrix3Xd &y, double scale) {
    report_ = {};
    if (options_.solver != ShellSolver::BlockDescent) {
      newton(y, scale);
    } else {
      block_descent(y, scale);
    }
    report_.force_residual =
        potential_gradient(y).colwise().norm().maxCoeff();
    report_.elastic_energy = shell_.energy(y);
    if (contact_) {
      for (const auto &pair : active_pairs(y)) {
        const double d =
            std::sqrt(squared_distance(pair.kind, SelfContact::gather(y, pair)));
        report_.min_distance = std::min(report_.min_distance, d);
        report_.contact_pairs += d < options_.contact_distance;
      }
    }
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
    free_graph_.clear();
    assembler_.reset();
    multigrid_stale_ = true;
    ldlt_.analyzed = false;
  }

  void assemble_hessian(const Eigen::Matrix3Xd &y, bool exact, bool projected,
                        bool clamp_compression = false) {
    assembler_->assemble(shell_, y, inertia_, exact, projected,
                         clamp_compression, membranes_);
    if (drag_) {
      for (int i = 0; i < y.cols(); ++i) {
        if (dof_[i] >= 0) {
          assembler_->add_vertex_block(
              dof_[i], drag_->hessian(shell_, i, y.col(i)), exact, projected);
        }
      }
    }
  }

  void newton(Eigen::Matrix3Xd &y, double scale) {
    prepare_pattern();
    if (free_count_ == 0) {
      report_.converged = true;
      return;
    }
    using Sparse = Eigen::SparseMatrix<double>;
    if (!assembler_) {
      assembler_.emplace(shell_, dof_, free_count_);
    }
    std::vector<Eigen::Triplet<double>> full, reduced;
    Sparse contact, exact_sum, projected_sum;
    for (int iteration = 1; iteration <= options_.max_newton_iterations;
         ++iteration) {
      const Eigen::Matrix3Xd g = potential_gradient(y);
      Eigen::VectorXd rhs(3 * free_count_);
      for (int i = 0; i < x_.cols(); ++i) {
        if (dof_[i] >= 0) {
          rhs.segment<3>(3 * dof_[i]) = -g.col(i);
        }
      }
      // Contact pairs vary between iterations: their Hessian is a separate
      // matrix added to the preallocated elastic one.
      bool contacts = false;
      if (contact_) {
        full.clear();
        Eigen::Matrix3Xd unused = Eigen::Matrix3Xd::Zero(3, y.cols());
        add_contact(y, unused, &full);
        reduced.clear();
        for (const auto &t : full) {
          const int a = dof_[t.row() / 3], b = dof_[t.col() / 3];
          if (a >= 0 && b >= 0) {
            reduced.emplace_back(3 * a + t.row() % 3, 3 * b + t.col() % 3,
                                 t.value());
          }
        }
        contacts = !reduced.empty();
        if (contacts) {
          contact.resize(3 * free_count_, 3 * free_count_);
          contact.setFromTriplets(reduced.begin(), reduced.end());
        }
      }
      const auto with_contact = [&](const Sparse &elastic,
                                    Sparse &sum) -> const Sparse & {
        if (!contacts) {
          return elastic;
        }
        sum = elastic + contact;
        return sum;
      };
      const Sparse *exact = nullptr, *projected = nullptr;
      if (options_.solver == ShellSolver::NewtonCG) {
        // CG uses the exact Hessian and handles indefiniteness; multigrid
        // needs a PSD one, filled in the same pass with the cheap
        // compression-clamped membrane (only the preconditioner uses it).
        assemble_hessian(y, true, options_.multigrid, true);
        exact = &with_contact(assembler_->exact(), exact_sum);
        if (options_.multigrid) {
          projected = &with_contact(assembler_->projected(), projected_sum);
        }
      } else {
        for (bool project : {false, true}) {
          assemble_hessian(y, !project, project);
          const Sparse &hessian =
              project ? with_contact(assembler_->projected(), projected_sum)
                      : with_contact(assembler_->exact(), exact_sum);
          // Contact pairs change the sparsity pattern between iterations.
          if (!ldlt_.analyzed || contacts || ldlt_.contact_pattern) {
            ldlt_.analyzePattern(hessian);
            ldlt_.analyzed = true;
            ldlt_.contact_pattern = contacts;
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
      }
      Eigen::VectorXd direction;
      if (options_.solver != ShellSolver::NewtonCG) {
        direction = ldlt_.solve(rhs);
      } else if (options_.multigrid) {
        const auto &mg = options_.multigrid_options;
        if (multigrid_stale_ || !mg.reuse_prolongators) {
          build_multigrid(y, *projected);
          multigrid_stale_ = false;
          ++report_.multigrid_builds;
        } else {
          multigrid_.update(*projected);
        }
        const int before = report_.cg_iterations;
        direction = conjugate_gradient(*exact, rhs, &multigrid_);
        // A slow solve means the kept prolongators no longer fit the
        // Hessian: rebuild them for the next iteration.
        multigrid_stale_ =
            report_.cg_iterations - before > mg.rebuild_cg_iterations;
      } else {
        direction = conjugate_gradient(*exact, rhs);
      }
      Eigen::Matrix3Xd step = Eigen::Matrix3Xd::Zero(3, x_.cols());
      for (int i = 0; i < x_.cols(); ++i) {
        if (dof_[i] >= 0) {
          step.col(i) = direction.segment<3>(3 * dof_[i]);
        }
      }
      report_.iterations = iteration;
      report_.update_norm = step.colwise().norm().maxCoeff() / scale;
      if (report_.update_norm <= options_.velocity_tolerance) {
        y += max_step(y, step) * step;
        report_.converged = true;
        return;
      }
      // Armijo backtracking on the incremental potential. When the predicted
      // decrease is below the potential's rounding error, the comparison is
      // meaningless and the full step is taken.
      const double slope = -direction.dot(rhs);
      const double current = potential(y);
      // Never step past a proven-safe fraction of the Newton step.
      const double safe = max_step(y, step);
      Eigen::Matrix3Xd trial = y + safe * step;
      if (-slope > 1e3 * std::numeric_limits<double>::epsilon() *
                       (1 + std::abs(current))) {
        double alpha = safe;
        for (int k = 0;
             k < 40 && potential(trial) > current + 1e-4 * alpha * slope; ++k) {
          alpha *= .5;
          trial = y + alpha * step;
        }
      }
      y = std::move(trial);
    }
  }

  /** Block-Jacobi preconditioned CG for H d = b from d = 0. Stops at the
   *  relative tolerance, the iteration limit, or on a direction of
   *  nonpositive curvature (Steihaug): then it returns the iterate so far,
   *  which is a descent direction, or the preconditioned gradient if no
   *  iteration completed. */
  /** Multigrid preconditioner over the free vertices at positions y. */
  void build_multigrid(const Eigen::Matrix3Xd &y,
                       const Eigen::SparseMatrix<double> &projected) {
    if (free_graph_.empty()) {
      const auto neighbors = vertex_neighbors(shell_.triangles(), x_.cols());
      free_graph_.assign(free_count_, {});
      for (int i = 0; i < x_.cols(); ++i) {
        if (dof_[i] < 0) {
          continue;
        }
        for (int j : neighbors[i]) {
          if (dof_[j] >= 0) {
            free_graph_[dof_[i]].push_back(dof_[j]);
          }
        }
      }
      if (patches_) {
        free_patches_.clear();
        for (const auto &patch : patches_->patches) {
          std::vector<int> local;
          for (int v : patch.vertices) {
            if (dof_[v] >= 0) {
              local.push_back(dof_[v]);
            }
          }
          free_patches_.push_back(std::move(local));
        }
      }
    }
    Eigen::Matrix3Xd positions(3, free_count_);
    for (int i = 0; i < x_.cols(); ++i) {
      if (dof_[i] >= 0) {
        positions.col(dof_[i]) = y.col(i);
      }
    }
    const bool patches = options_.multigrid_options.patch_smoother;
    if (patches && !patches_) {
      throw std::invalid_argument("Patch smoother needs patch_radius > 0");
    }
    multigrid_.build(projected, positions, free_graph_,
                     options_.multigrid_options,
                     patches ? &free_patches_ : nullptr,
                     patches ? &patches_->colors : nullptr);
  }

  Eigen::VectorXd conjugate_gradient(const Eigen::SparseMatrix<double> &h,
                                     const Eigen::VectorXd &b,
                                     const Multigrid *multigrid = nullptr) {
    const int blocks = static_cast<int>(b.size() / 3);
    // Inverse of each 3x3 diagonal block with eigenvalues replaced by their
    // magnitudes, so the preconditioner is positive definite.
    std::vector<Mat3> inverse(multigrid ? 0 : blocks);
    for (int i = 0; i < blocks && !multigrid; ++i) {
      Mat3 block;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          block(r, c) = h.coeff(3 * i + r, 3 * i + c);
        }
      }
      Eigen::SelfAdjointEigenSolver<Mat3> eigen(block);
      Vec3 values = eigen.eigenvalues().cwiseAbs();
      values = values.cwiseMax(1e-12 * std::max(1e-300, values.maxCoeff()));
      inverse[i] = eigen.eigenvectors() * values.cwiseInverse().asDiagonal() *
                   eigen.eigenvectors().transpose();
    }
    const auto precondition = [&](const Eigen::VectorXd &r) {
      if (multigrid) {
        return multigrid->apply(r);
      }
      Eigen::VectorXd z(r.size());
      for (int i = 0; i < blocks; ++i) {
        z.segment<3>(3 * i) = inverse[i] * r.segment<3>(3 * i);
      }
      return z;
    };
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size()), r = b;
    Eigen::VectorXd z = precondition(r), p = z;
    double rz = r.dot(z);
    const double stop =
        options_.cg_relative_tolerance * options_.cg_relative_tolerance * rz;
    for (int k = 0; k < options_.max_cg_iterations && rz > stop; ++k) {
      const Eigen::VectorXd hp = h * p;
      const double curvature = p.dot(hp);
      ++report_.cg_iterations;
      if (!(curvature > 0)) {
        ++report_.negative_curvature;
        return k == 0 ? z : x;
      }
      const double alpha = rz / curvature;
      x += alpha * p;
      r -= alpha * hp;
      z = precondition(r);
      const double next = r.dot(z);
      p = z + (next / rz) * p;
      rz = next;
    }
    return x;
  }

  /** Newton steps on one patch's free vertices with everything else held
   *  fixed: dense exact Hessian, or the per-element projected one when the
   *  exact one is not positive definite, and backtracking on the patch's
   *  part of the potential. Returns the largest vertex displacement. */
  double solve_patch(Eigen::Matrix3Xd &y, const Patch &patch) {
    const auto &m = shell_.masses();
    std::vector<int> free;
    for (int v : patch.vertices) {
      if (!pinned_[v]) {
        local_[v] = static_cast<int>(free.size());
        free.push_back(v);
      }
    }
    const int k = static_cast<int>(free.size());
    double largest = 0;
    const auto local_potential = [&](const Eigen::Matrix3Xd &z) {
      double value =
          shell_.element_energy(z, patch.triangles, patch.hinges, membranes_);
      for (int v : free) {
        if (drag_) {
          value += drag_->energy(shell_, v, z.col(v));
        }
        value -= m(v) * gravity.dot(z.col(v));
        if (inertia_ > 0) {
          value += .5 * inertia_ * m(v) * (z.col(v) - xhat_.col(v)).squaredNorm();
        }
      }
      return value;
    };
    for (int iteration = 0; k > 0 && iteration < options_.patch_newton_iterations;
         ++iteration) {
      Eigen::VectorXd g = Eigen::VectorXd::Zero(3 * k);
      Eigen::MatrixXd h = Eigen::MatrixXd::Zero(3 * k, 3 * k);
      Eigen::MatrixXd projected = h;
      shell_.element_system(y, patch.triangles, patch.hinges, local_, g, h,
                            projected, membranes_);
      for (int a = 0; a < k; ++a) {
        const int v = free[a];
        if (inertia_ > 0) {
          g.segment<3>(3 * a) += inertia_ * m(v) * (y.col(v) - xhat_.col(v));
        }
        if (drag_) {
          g.segment<3>(3 * a) += drag_->gradient(shell_, v, y.col(v));
          const Mat3 block = drag_->hessian(shell_, v, y.col(v));
          h.block<3, 3>(3 * a, 3 * a) += block;
          projected.block<3, 3>(3 * a, 3 * a) += block;
        }
        g.segment<3>(3 * a) -= m(v) * gravity;
        h.diagonal().segment<3>(3 * a).array() += inertia_ * m(v);
        projected.diagonal().segment<3>(3 * a).array() += inertia_ * m(v);
      }
      Eigen::LLT<Eigen::MatrixXd> factor(h);
      if (factor.info() != Eigen::Success) {
        factor.compute(projected);
        if (factor.info() != Eigen::Success) {
          break;
        }
      }
      Eigen::VectorXd delta = -factor.solve(g);
      const double current = local_potential(y);
      const double slope = g.dot(delta);
      Eigen::Matrix3Xd start(3, k);
      for (int a = 0; a < k; ++a) {
        start.col(a) = y.col(free[a]);
      }
      double alpha = 1;
      for (int tries = 0; tries < 20; ++tries) {
        for (int a = 0; a < k; ++a) {
          y.col(free[a]) = start.col(a) + alpha * delta.segment<3>(3 * a);
        }
        if (local_potential(y) <= current + 1e-4 * alpha * slope) {
          break;
        }
        alpha *= .5;
      }
      largest = std::max(largest, alpha * delta.reshaped(3, k)
                                              .colwise()
                                              .norm()
                                              .maxCoeff());
    }
    for (int v : free) {
      local_[v] = -1;
    }
    return largest;
  }

  void block_descent(Eigen::Matrix3Xd &y, double scale) {
    const auto &m = shell_.masses();
    const double rho = options_.chebyshev_rho;
    // Chebyshev state: iterates k-1 and k, the recurrence weight, and the
    // number of plain sweeps since the last (re)start.
    Eigen::Matrix3Xd previous = y, older = y;
    double omega = 1, accepted = rho > 0 ? potential(y) : 0;
    int plain = 0;
    for (int iteration = 1; iteration <= options_.max_block_iterations;
         ++iteration) {
      if (rho > 0) {
        older = previous;
        previous = y;
      }
      double largest = 0;
      if (patches_) {
        // Patches of one color share no element: this loop is parallel.
        for (const auto &color : patches_->colors) {
          for (int p : color) {
            largest = std::max(largest, solve_patch(y, patches_->patches[p]));
          }
        }
      } else
      for (const auto &color : shell_.colors()) {
        // Vertices in one color share no element: this loop is parallel.
        for (int i : color) {
          if (pinned_[i]) {
            continue;
          }
          Vec3 g;
          Mat3 exact, projected;
          shell_.vertex_block(y, i, g, exact, projected, membranes_);
          if (inertia_ > 0) {
            g += inertia_ * m(i) * (y.col(i) - xhat_.col(i));
          }
          if (drag_) {
            g += drag_->gradient(shell_, i, y.col(i));
            const Mat3 block = drag_->hessian(shell_, i, y.col(i));
            exact += block;
            projected += block;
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
            double value =
                shell_.vertex_energy(y, i, membranes_) - m(i) * gravity.dot(p);
            if (inertia_ > 0) {
              value += .5 * inertia_ * m(i) * (p - xhat_.col(i)).squaredNorm();
            }
            if (drag_) {
              value += drag_->energy(shell_, i, p);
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
      if (report_.update_norm <= options_.velocity_tolerance ||
          (options_.force_tolerance > 0 &&
           potential_gradient(y).colwise().norm().maxCoeff() <=
               options_.force_tolerance)) {
        report_.converged = true;
        return;
      }
      if (rho > 0) {
        if (++plain < options_.chebyshev_delay) {
          accepted = potential(y);
          continue;
        }
        omega = plain == options_.chebyshev_delay
                    ? 2 / (2 - rho * rho)
                    : 4 / (4 - rho * rho * omega);
        // Pinned columns are equal in all iterates, so they stay fixed.
        const Eigen::Matrix3Xd swept = y;
        y = omega * (swept - older) + older;
        const double value = potential(y);
        if (value > accepted) {
          y = swept;
          accepted = potential(y);
          plain = 0;
          omega = 1;
          ++report_.chebyshev_restarts;
        } else {
          accepted = value;
        }
      }
    }
  }

  Shell shell_;
  std::optional<SelfContact> contact_;
  std::vector<StVKMembrane> membranes_;
  std::optional<DragPotential> drag_;
  std::optional<PatchSet> patches_;
  std::vector<int> local_; // patch-local vertex index scratch (-1 outside)
  Multigrid multigrid_;
  std::optional<HessianAssembler> assembler_;
  bool multigrid_stale_ = true;
  std::vector<std::vector<int>> free_graph_, free_patches_;
  Eigen::Matrix3Xd x_, v_, a_, xhat_, targets_;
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
    /** The analyzed pattern included contact pairs. */
    bool contact_pattern = false;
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
