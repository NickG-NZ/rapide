#include "rapide/gpu/backend.hpp"
#include "rapide/maximal/backend.hpp"

namespace rapide::gpu {
void CudaBackend::setup(const Model &model, const SolverOptions &options) {
  options.validate();
  if (!model.joints.empty() &&
      options.stabilization != ConstraintStabilization::Baumgarte) {
    throw std::invalid_argument("CUDA joints require Baumgarte stabilization");
  }
  JointSolverOptions joints{options.baumgarte_joint_factor, options.rank_threshold,
                            options.velocity_tolerance};
  joints.hinge_integration = options.hinge_integration;
  auto batch = std::make_unique<BatchSimulator>(model, 1, device_, joints);
  State state = model.initial_state;
  StepReport report;
  if (!model.joints.empty()) {
    maximal::MaximalBackend initializer;
    initializer.setup(model, options);
    state = initializer.state();
    report = initializer.report();
    batch->set_states(std::span<const State>(&state, 1));
  }
  model_ = model;
  options_ = options;
  state_ = std::move(state);
  report_ = std::move(report);
  batch_ = std::move(batch);
}

void CudaBackend::set_state(State state) {
  if (!batch_) {
    throw std::logic_error("CUDA backend is not initialized");
  }
  StepReport report;
  if (!model_.joints.empty()) {
    maximal::MaximalBackend initializer;
    initializer.setup(model_, options_);
    initializer.set_state(std::move(state));
    state = initializer.state();
    report = initializer.report();
  }
  batch_->set_states(std::span<const State>(&state, 1));
  state_ = std::move(state);
  report_ = std::move(report);
}

StepReport CudaBackend::advance(double dt, const Forces &forces,
                                const Vec3 &gravity) {
  if (!batch_) {
    throw std::logic_error("CUDA backend is not initialized");
  }
  batch_->set_forces(std::span<const Forces>(&forces, 1));
  batch_->step(dt, gravity);
  state_ = std::move(batch_->states().front());
  report_ = {};
  if (!model_.joints.empty()) {
    const auto constraints = maximal::assemble_constraints(model_, state_);
    const auto solve = batch_->joint_reports().front();
    report_.constraint_rows = static_cast<int>(constraints.residual.size());
    report_.rank = solve.rank;
    report_.position_error = constraints.position_error();
    report_.orientation_error = constraints.orientation_error();
    report_.velocity_error =
        (constraints.jacobian * maximal::velocities(model_, state_))
            .lpNorm<Eigen::Infinity>();
    report_.stabilization_error = solve.stabilization_error;
    report_.constraint_impulses = Eigen::Map<const Eigen::VectorXd>(
        solve.impulses, report_.constraint_rows);
  }
  return report_;
}
} // namespace rapide::gpu
