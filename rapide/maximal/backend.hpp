#pragma once
#include "rapide/backend.hpp"
#include "rapide/maximal/contact_dispatch.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/maximal/hinge_tree.hpp"
#include <Eigen/QR>
#include <functional>
#include <limits>
#include <numbers>
#include <utility>

namespace rapide::maximal {

/** Dense joint solver with hard contacts and optional Coulomb friction and
 * mass-weighted projection or velocity-level Baumgarte stabilization.
 * Joint-only solves use rank-revealing decomposition; mixed contact/joint
 * solves use ADMM. State commits only after convergence. */
class MaximalBackend final : public SimulationBackend {
public:
  void setup(const Model &model, const SolverOptions &options) override {
    contact_callback_ = {};
    drives_.clear();
    held_.resize(0);
    model_ = model;
    state_ = model.initial_state;
    options_ = options;
    options_.validate();
    model_.validate_state(state_);
    report_ = assemble(state_);
    hinges_.clear();
    if (options_.hinge_integration != HingeIntegration::Standard &&
        options_.stabilization == ConstraintStabilization::Baumgarte) {
      hinges_ = grounded_hinges(model_);
    }
  }

  const State &state() const override { return state_; }

  const StepReport &report() const override { return report_; }

  /** Locally project supplied poses and velocities onto the bilateral joints.
   *  Throws if assembly fails; the previously accepted state is preserved.
   *  This enforces joint compatibility, not spring/contact equilibrium. */
  void set_state(State state) override {
    model_.validate_state(state);
    auto report = assemble(state, contact_callback_);
    state_ = std::move(state);
    report_ = std::move(report);
    held_.resize(0);
  }

  void set_contact_callback(ContactCallback callback) override {
    State next = state_;
    auto report = assemble(next, callback);
    model_.validate_state(next);
    contact_callback_ = std::move(callback);
    state_ = std::move(next);
    report_ = std::move(report);
    held_.resize(0);
  }

  void set_joint_drives(std::vector<JointDrive> drives) override {
    for (const auto &drive : drives) {
      validate_drive(model_, drive);
    }
    // Retargeting the same servos may reuse the last active set. A changed
    // layout invalidates the mapping from impulse rows to effort bounds.
    if (drives.size() != drives_.size() ||
        !std::equal(drives.begin(), drives.end(), drives_.begin(),
                    [](const JointDrive &a, const JointDrive &b) {
                      return a.joint == b.joint &&
                             std::isfinite(a.effort_limit) ==
                                 std::isfinite(b.effort_limit) &&
                             (a.armature > 0) == (b.armature > 0);
                    })) {
      held_.resize(0);
    }
    drives_ = std::move(drives);
  }

  /** Predict velocities from world forces/COM torques and gyroscopic bias,
   *  then enforce joint/contact velocity conditions. Integrate poses using those
   *  velocities. Projection mode assembles the integrated state; Baumgarte mode
   *  instead adds drift bias to this solve and skips post-step assembly.
   *  Loads stay constant over dt. Post-integration impulses are reported
   *  separately and can include impacts first detected at the updated poses. */
  StepReport advance(double dt, const Forces &forces,
                     const Vec3 &gravity) override {
    if (!std::isfinite(dt) || dt <= 0 || !gravity.allFinite()) {
      throw std::invalid_argument("Invalid timestep or gravity");
    }
    if (forces.size() != model_.bodies.size()) {
      throw std::invalid_argument("Force count does not match model");
    }
    for (const auto &force : forces) {
      if (!force.force.allFinite() || !force.torque.allFinite()) {
        throw std::invalid_argument("Nonfinite force");
      }
    }
    State next = state_;
    Eigen::VectorXd v = velocities(model_, next);
    for (size_t i = 0; i < model_.bodies.size(); ++i) {
      const auto &body = model_.bodies[i];
      if (!body.dynamic()) {
        continue;
      }
      const auto &s = next.bodies[i];
      const Vec3 angular_acceleration =
          body.inverse_inertia *
          (s.pose.orientation.conjugate() * forces[i].torque -
           s.omega.cross(body.inertia * s.omega));
      const Vec3 linear_acceleration = gravity + forces[i].force / body.mass;
      v.segment<3>(body.velocity_offset) =
          integration::advance_linear(s.omega, angular_acceleration, dt);
      v.segment<3>(body.velocity_offset + 3) =
          integration::advance_linear(s.velocity, linear_acceleration, dt);
    }
    auto constraints = system(next, contact_callback_);
    add_drives(constraints, next, dt);
    const bool baumgarte =
        options_.stabilization == ConstraintStabilization::Baumgarte;
    const bool close_hinges = !hinges_.empty() && !contact_callback_;
    if (close_hinges) {
      constraints.hinge_bias = hinge_curvature_bias(model_, state_, dt);
    }
    auto impulse = velocity_solve(constraints, v, dt, baumgarte, true);
    v += impulse.delta;
    double stabilization_error = 0;
    if (baumgarte) {
      const Eigen::VectorXd residual = velocity_rhs(constraints, v, dt, true);
      if (constraints.joint_rows()) {
        stabilization_error =
            residual.head(constraints.joint_rows()).lpNorm<Eigen::Infinity>();
      }
      if (constraints.contacts.gaps.size()) {
        stabilization_error = std::max(
            stabilization_error,
            residual.tail(constraints.contacts.gaps.size()).maxCoeff());
      }
      if (!std::isfinite(stabilization_error) ||
          stabilization_error > options_.velocity_tolerance) {
        throw std::runtime_error("Baumgarte velocity solve did not converge");
      }
    }
    set_velocities(model_, next, v);
    retract(model_, next, dt * v);
    if (close_hinges && options_.hinge_integration == HingeIntegration::Projected) {
      project_hinges(model_, next, hinges_);
    }
    StepReport report;
    if (baumgarte) {
      const auto final = system(next, contact_callback_);
      const Eigen::VectorXd final_v = velocities(model_, next);
      const Eigen::VectorXd joint_velocity = final.joints.jacobian * final_v;
      const Eigen::VectorXd contact_rhs = velocity_rhs(final, final_v, dt);
      report.constraint_rows = final.joint_rows();
      report.rank = impulse.rank - int(constraints.compliance.size());
      report.position_error = final.joints.position_error();
      report.orientation_error = final.joints.orientation_error();
      report.penetration_error = final.contacts.penetration();
      report.velocity_error =
          joint_velocity.size() ? joint_velocity.lpNorm<Eigen::Infinity>() : 0.;
      report.contact_velocity_error =
          final.contacts.gaps.size()
              ? std::max(
                    0., contact_rhs.tail(final.contacts.gaps.size()).maxCoeff())
              : 0.;
      report.stabilization_error = stabilization_error;
    } else {
      report = assemble(next, contact_callback_, dt);
    }
    report.constraint_impulses =
        impulse.impulses.head(constraints.joint_rows());
    report.drive_impulses.setZero(drives_.size());
    for (std::size_t i = 0; i < constraints.drive_of_row.size(); ++i) {
      report.drive_impulses(constraints.drive_of_row[i]) +=
          impulse.impulses(constraints.joint_rows() + i);
    }
    report.contact = contact_report(constraints, impulse);
    model_.validate_state(next);
    state_ = std::move(next);
    held_ = std::move(impulse.contact.held);
    report_ = std::move(report);
    return report_;
  }

private:
  struct Solution {
    Eigen::VectorXd delta, impulses;
    int rank;
    ImpulseSolution contact;
    Eigen::Matrix<double, 3, Eigen::Dynamic> tangent_impulses = {};
  };

  struct System {
    Constraints joints;
    ContactConstraints contacts;
    Eigen::MatrixXd jacobian;
    Eigen::VectorXd residual, hinge_bias;
    // Drive rows follow the joints: J v + compliance * impulse = drive_target.
    // A finite drive_limit bounds the magnitude of that row's impulse.
    Eigen::VectorXd compliance, drive_target, drive_limit;
    std::vector<int> drive_of_row;

    int joint_rows() const { return static_cast<int>(joints.residual.size()); }

    // Rows without sign or cone conditions: hard joints, then drives.
    int bilateral_rows() const {
      return joint_rows() + static_cast<int>(compliance.size());
    }

    Eigen::VectorXd softness(int rows) const {
      Eigen::VectorXd out = Eigen::VectorXd::Zero(rows);
      out.segment(joint_rows(), compliance.size()) = compliance;
      return out;
    }

    Eigen::VectorXd limits() const {
      Eigen::VectorXd out = Eigen::VectorXd::Constant(
          bilateral_rows(), std::numeric_limits<double>::infinity());
      out.tail(drive_limit.size()) = drive_limit;
      return out;
    }
  };

  /** A servo torque evaluated at the new velocity is a compliant velocity row.
   *  With k = dt * stiffness + damping the impulse is dt * (stiffness *
   *  (target - q) + damping * target_velocity - k * qdot_next). Armature
   *  adds the impulse -armature * (qdot_next - qdot) to the same row. A
   *  limited servo with armature uses two rows on the same axis, so that
   *  only the servo's impulse is bounded. */
  void add_drives(System &out, const State &state, double dt) const {
    if (drives_.empty()) {
      return;
    }
    int nd = 0;
    for (const auto &drive : drives_) {
      nd += std::isfinite(drive.effort_limit) && drive.armature > 0 ? 2 : 1;
    }
    const int nb = out.joint_rows();
    const int nc = static_cast<int>(out.contacts.gaps.size());
    out.jacobian.resize(nb + nd + nc, model_.nv);
    out.jacobian.setZero();
    out.jacobian.topRows(nb) = out.joints.jacobian;
    out.jacobian.bottomRows(nc) = out.contacts.jacobian;
    out.residual.setZero(nb + nd + nc);
    out.residual.head(nb) = out.joints.residual;
    out.residual.tail(nc) = out.contacts.gaps;
    out.compliance.resize(nd);
    out.drive_target.resize(nd);
    out.drive_limit.setConstant(nd, std::numeric_limits<double>::infinity());
    out.drive_of_row.resize(nd);
    int row = nb;
    for (std::size_t i = 0; i < drives_.size(); ++i) {
      const auto &drive = drives_[i];
      const auto &joint = model_.joints[drive.joint];
      const auto &a = state.bodies[joint.a];
      const auto &b = state.bodies[joint.b];
      const Vec3 axis =
          a.pose.orientation * joint.frame_a.orientation * Vec3::UnitZ();
      Vec3 angular_a = -axis, angular_b = axis;
      Vec3 linear_a = Vec3::Zero(), linear_b = Vec3::Zero();
      double error = joint_position(model_, state, drive.joint) - drive.target;
      if (joint.type == JointType::Revolute) {
        error = std::remainder(error, 2 * std::numbers::pi);
      } else {
        const Vec3 arm_a = a.pose.orientation *
                           (joint.frame_a.position - model_.bodies[joint.a].com);
        const Vec3 arm_b = b.pose.orientation *
                           (joint.frame_b.position - model_.bodies[joint.b].com);
        const Vec3 d = b.pose.position + arm_b - a.pose.position - arm_a;
        angular_a = axis.cross(d) - arm_a.cross(axis);
        angular_b = arm_b.cross(axis);
        linear_a = -axis;
        linear_b = axis;
      }
      const double rate =
          angular_a.dot(a.pose.orientation * a.omega) + linear_a.dot(a.velocity) +
          angular_b.dot(b.pose.orientation * b.omega) + linear_b.dot(b.velocity);
      const double servo = dt * (dt * drive.stiffness + drive.damping);
      const double push =
          dt * (drive.damping * drive.target_velocity - drive.stiffness * error);
      const bool limited = std::isfinite(drive.effort_limit);
      const auto add = [&](double k, double momentum, double limit) {
        const int oa = model_.bodies[joint.a].velocity_offset;
        const int ob = model_.bodies[joint.b].velocity_offset;
        if (oa >= 0) {
          out.jacobian.block<1, 3>(row, oa) =
              (a.pose.orientation.conjugate() * angular_a).transpose();
          out.jacobian.block<1, 3>(row, oa + 3) = linear_a.transpose();
        }
        if (ob >= 0) {
          out.jacobian.block<1, 3>(row, ob) =
              (b.pose.orientation.conjugate() * angular_b).transpose();
          out.jacobian.block<1, 3>(row, ob + 3) = linear_b.transpose();
        }
        out.compliance(row - nb) = 1 / k;
        out.drive_target(row - nb) = momentum / k;
        out.drive_limit(row - nb) = limit;
        out.drive_of_row[row - nb] = static_cast<int>(i);
        ++row;
      };
      if (limited && drive.armature > 0) {
        add(drive.armature, drive.armature * rate,
            std::numeric_limits<double>::infinity());
        add(servo, push, dt * drive.effort_limit);
      } else {
        add(servo + drive.armature, push + drive.armature * rate,
            limited ? dt * drive.effort_limit
                    : std::numeric_limits<double>::infinity());
      }
    }
  }

  System system(const State &state, const ContactCallback &callback,
                bool touching_only = false) const {
    System out;
    out.joints = assemble_constraints(model_, state);
    out.contacts =
        assemble_contacts(model_, state, callback,
                          touching_only ? std::min(options_.contact_margin,
                                                   options_.position_tolerance)
                                        : options_.contact_margin);
    const int nb = out.joint_rows();
    const int nc = static_cast<int>(out.contacts.gaps.size());
    out.jacobian.resize(nb + nc, model_.nv);
    out.jacobian.topRows(nb) = out.joints.jacobian;
    out.jacobian.bottomRows(nc) = out.contacts.jacobian;
    out.residual.resize(nb + nc);
    out.residual.head(nb) = out.joints.residual;
    out.residual.tail(nc) = out.contacts.gaps;
    return out;
  }

  Eigen::VectorXd velocity_rhs(const System &constraints,
                               const Eigen::VectorXd &v, double dt,
                               bool baumgarte = false) const {
    Eigen::VectorXd rhs = -constraints.jacobian * v;
    rhs.segment(constraints.joint_rows(), constraints.compliance.size()) +=
        constraints.drive_target;
    if (dt > 0) {
      if (baumgarte) {
        rhs.head(constraints.joint_rows()) -=
            (options_.baumgarte_joint_factor / dt) *
            constraints.joints.residual;
        if (constraints.hinge_bias.size()) {
          rhs.head(constraints.joint_rows()) -= constraints.hinge_bias;
        }
        // Kamino's hard-row law: recover negative gaps gradually, retain the
        // full speculative closing allowance for positive gaps. A symmetric
        // dead zone avoids correcting contact noise inside position_tolerance.
        rhs.tail(constraints.contacts.gaps.size()) -=
            (options_.baumgarte_contact_factor / dt) *
            (constraints.contacts.gaps.array() + options_.position_tolerance)
                .min(0.)
                .matrix();
      }
      rhs.tail(constraints.contacts.gaps.size()) -=
          (constraints.contacts.gaps.array() - options_.position_tolerance)
              .max(0.)
              .matrix() /
          dt;
    }
    return rhs;
  }

  Solution velocity_solve(const System &constraints, const Eigen::VectorXd &v,
                          double dt, bool baumgarte = false,
                          bool advancing = false) const {
    const auto &contacts = constraints.contacts;
    const int nb = constraints.bilateral_rows();
    const int nc = static_cast<int>(contacts.contacts.size());
    bool frictional = false;
    for (const auto &contact : contacts.contacts) {
      frictional |= contact.friction > 0;
    }
    const bool reuse =
        advancing && options_.contact_warm_start &&
        options_.contact_solver == MaximalContactSolver::Automatic;
    const auto start = contact_solver::previous_load(
        contacts, frictional, reuse ? &report_.contact : nullptr);
    if (!frictional) {
      return solve(constraints.jacobian,
                   velocity_rhs(constraints, v, dt, baumgarte), nb, {},
                   constraints.softness(nb + nc), constraints.limits(), start,
                   reuse);
    }
    Eigen::MatrixXd jacobian(nb + 3 * nc, model_.nv);
    jacobian.topRows(nb) = constraints.jacobian.topRows(nb);
    Eigen::VectorXd rhs(nb + 3 * nc), friction(nc);
    const Eigen::VectorXd normal_rhs =
        velocity_rhs(constraints, v, dt, baumgarte);
    rhs.head(nb) = normal_rhs.head(nb);
    for (int i = 0; i < nc; ++i) {
      const int o = nb + 3 * i;
      jacobian.row(o) = contacts.jacobian.row(i);
      jacobian.middleRows(o + 1, 2) =
          contacts.tangent_jacobian.middleRows(2 * i, 2);
      rhs(o) = normal_rhs(nb + i);
      rhs.segment<2>(o + 1) = -jacobian.middleRows(o + 1, 2) * v;
      friction(i) = contacts.contacts[i].friction;
    }
    auto result =
        solve(jacobian, rhs, nb, friction, constraints.softness(nb + 3 * nc),
              constraints.limits(), start, reuse);
    const Eigen::VectorXd full = result.impulses;
    result.impulses.resize(nb + nc);
    result.impulses.head(nb) = full.head(nb);
    result.tangent_impulses.resize(3, nc);
    for (int i = 0; i < nc; ++i) {
      result.impulses(nb + i) = full(nb + 3 * i);
      result.tangent_impulses.col(i) =
          contacts.frames[i].rightCols<2>() * full.segment<2>(nb + 3 * i + 1);
    }
    return result;
  }

  static ContactReport contact_report(const System &constraints,
                                      const Solution &solution) {
    const auto &c = solution.contact;
    return {constraints.contacts.contacts,
            solution.impulses.tail(constraints.contacts.gaps.size()),
            c.iterations,
            c.primal_error,
            c.dual_error,
            c.complementarity_error,
            solution.tangent_impulses.cols()
                ? solution.tangent_impulses
                : Eigen::Matrix<double, 3, Eigen::Dynamic>::Zero(
                      3, constraints.contacts.gaps.size()),
            c.friction_error,
            c.solver};
  }

  Eigen::MatrixXd inverse_mass_times(const Eigen::MatrixXd &rhs) const {
    Eigen::MatrixXd out(rhs.rows(), rhs.cols());
    for (const auto &body : model_.bodies) {
      if (!body.dynamic()) {
        continue;
      }
      const int o = body.velocity_offset;
      out.middleRows(o, 3) = body.inverse_inertia * rhs.middleRows(o, 3);
      out.middleRows(o + 3, 3) = rhs.middleRows(o + 3, 3) / body.mass;
    }
    return out;
  }

  /** Solve (J*M^-1*J^T)*p = rhs and return delta = M^-1*J^T*p.
   *  For consistent rows, delta minimizes 0.5*delta^T*M*delta subject to
   *  J*delta = rhs. M uses body-frame inertia and world-frame COM mass blocks.
   *  Diagonal scaling and rank-revealing decomposition handle redundant rows;
   *  incompatible rows produce a least-squares result checked by assembly.
   *  Normal-only rows use a nonnegative QP. Friction blocks use circular-cone
   *  ADMM with the selected Coulomb or convex law. Bilateral rank remains a
   *  separate diagnostic. A nonempty softness adds a compliance to each
   *  row's diagonal, so that row solves J*delta + softness*p = rhs. A
   *  finite limit bounds the magnitude of a bilateral row's impulse. */
  Solution solve(const Eigen::MatrixXd &j, const Eigen::VectorXd &rhs,
                 int bilateral_rows, const Eigen::VectorXd &friction = {},
                 const Eigen::VectorXd &softness = {},
                 const Eigen::VectorXd &limits = {},
                 const contact_solver::Start &start = {},
                 bool reuse = false) const {
    if (j.rows() == 0) {
      return {Eigen::VectorXd::Zero(model_.nv), Eigen::VectorXd{}, 0, {}};
    }
    const Eigen::MatrixXd response = inverse_mass_times(j.transpose());
    Eigen::MatrixXd w = j * response;
    if (softness.size()) {
      w.diagonal() += softness;
    }
    const bool bounded =
        (limits.array() < std::numeric_limits<double>::infinity()).any();
    const bool projected = bilateral_rows < j.rows() || bounded;
    ImpulseSolution contact;
    Eigen::VectorXd p;
    int rank = bilateral_rows;
    const bool automatic =
        projected && options_.contact_solver == MaximalContactSolver::Automatic;
    if (automatic && contact_solver::automatic(
                         w, rhs, bilateral_rows, friction, limits, options_,
                         start, reuse ? &held_ : nullptr, contact)) {
      p = contact.impulses;
    } else {
      // Keep rank-revealing joint solves and the coupled ADMM reference for
      // redundant constraints, unsafe recovery and unsettled effort limits.
      const auto scale = contact_solver::row_scale(w, bilateral_rows, friction);
      Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> decomposition;
      decomposition.setThreshold(options_.rank_threshold);
      if (bilateral_rows) {
        const auto d = scale.head(bilateral_rows).asDiagonal();
        decomposition.compute(
            d * w.topLeftCorner(bilateral_rows, bilateral_rows) * d);
        rank = static_cast<int>(decomposition.rank());
      }
      if (projected) {
        auto config = options_;
        contact.solver.dense_fallback = automatic;
        contact.held.resize(0);
        if (automatic && bounded) {
          config.contact_admm_penalty = options_.drive_limit_penalty;
          ++contact.solver.drive_solves;
        }
        contact_solver::iterate(w, rhs, bilateral_rows, config, friction, -1,
                                limits, scale, nullptr, contact);
        p = contact.impulses;
        for (int i = 0; i < limits.size(); ++i) {
          if (std::isfinite(limits(i)) && std::abs(p(i)) >= limits(i)) {
            ++contact.solver.saturated_drives;
          }
        }
      } else {
        p = scale.asDiagonal() * decomposition.solve(scale.asDiagonal() * rhs);
      }
    }
    const Eigen::VectorXd delta = response * p;
    if (!delta.allFinite() || !p.allFinite()) {
      throw std::runtime_error("Nonfinite constraint solve");
    }
    return {delta, std::move(p), rank, std::move(contact)};
  }

  double error(const System &c) const {
    return std::max(
        {c.joints.position_error() / options_.position_tolerance,
         c.joints.orientation_error() / options_.orientation_tolerance,
         c.contacts.penetration() / options_.position_tolerance});
  }

  /** Assemble joint equalities and contact gap inequalities with repeated
   *  mass-weighted corrections, quaternion retraction, and backtracking.
   *  Resolve penetrating impact velocities before pose correction can move
   *  contacts outside the query margin. Re-query geometry at trial poses,
   *  then project velocities jointly at the final configuration.
   *  This is a local feasibility solve, not a globally nearest-pose optimizer;
   *  inconsistent geometry or a poor initial guess can prevent convergence. */
  StepReport assemble(State &state, const ContactCallback &callback = {},
                      double dt = 0) const {
    StepReport report;
    auto constraints = system(state, callback);
    if (constraints.contacts.penetration() > options_.position_tolerance) {
      Eigen::VectorXd incoming = velocities(model_, state);
      const auto impact = velocity_solve(constraints, incoming, dt);
      incoming += impact.delta;
      set_velocities(model_, state, incoming);
      report.impact_impulses = impact.impulses.head(constraints.joint_rows());
      report.contact_impact = contact_report(constraints, impact);
    }
    for (; error(constraints) > 1; ++report.projection_iterations) {
      if (report.projection_iterations >= options_.max_projection_iterations) {
        throw std::runtime_error("Position projection did not converge; "
                                 "inspect linkage geometry and singularities");
      }
      const auto correction = solve(constraints.jacobian, -constraints.residual,
                                    constraints.joint_rows());
      double alpha = 1;
      for (const auto &body : model_.bodies) {
        if (!body.dynamic()) {
          continue;
        }
        const int o = body.velocity_offset;
        const double rotation = correction.delta.segment<3>(o).norm();
        const double translation = correction.delta.segment<3>(o + 3).norm();
        if (rotation > 0) {
          alpha = std::min(alpha, options_.max_rotation_correction / rotation);
        }
        if (translation > 0) {
          alpha = std::min(alpha,
                           options_.max_translation_correction / translation);
        }
      }
      bool accepted = false;
      for (int attempt = 0; attempt < 16; ++attempt, alpha *= .5) {
        State candidate = state;
        correct_poses(model_, candidate, alpha * correction.delta);
        auto trial = system(candidate, callback);
        if (error(trial) < error(constraints)) {
          state = std::move(candidate);
          constraints = std::move(trial);
          accepted = true;
          break;
        }
      }
      if (!accepted) {
        throw std::runtime_error(
            "Position projection stalled; constraints may be inconsistent");
      }
    }
    constraints = system(state, callback, dt == 0);
    Eigen::VectorXd v = velocities(model_, state);
    const auto correction = velocity_solve(constraints, v, dt);
    v += correction.delta;
    const Eigen::VectorXd residual = constraints.joints.jacobian * v;
    const Eigen::VectorXd contact_residual =
        -velocity_rhs(constraints, v, dt)
             .tail(constraints.contacts.gaps.size());
    report.contact_velocity_error =
        contact_residual.size() ? std::max(0., -contact_residual.minCoeff())
                                : 0.;
    if (report.contact_velocity_error > options_.velocity_tolerance) {
      throw std::runtime_error("Contact velocity projection did not converge");
    }
    report.velocity_error =
        residual.size() ? residual.lpNorm<Eigen::Infinity>() : 0;
    if (report.velocity_error > options_.velocity_tolerance) {
      throw std::runtime_error("Velocity projection did not converge");
    }
    set_velocities(model_, state, v);
    report.rank = correction.rank;
    report.constraint_rows = constraints.joint_rows();
    report.position_error = constraints.joints.position_error();
    report.orientation_error = constraints.joints.orientation_error();
    report.projection_impulses =
        correction.impulses.head(constraints.joint_rows());
    report.penetration_error = constraints.contacts.penetration();
    report.contact_projection = contact_report(constraints, correction);
    return report;
  }

  Eigen::VectorXi held_;
  std::vector<HingeEdge> hinges_;
  std::vector<JointDrive> drives_;
  ContactCallback contact_callback_;
  Model model_;
  State state_;
  SolverOptions options_;
  StepReport report_;
};

} // namespace rapide::maximal
