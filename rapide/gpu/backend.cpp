#include "rapide/gpu/backend.hpp"

namespace rapide::gpu {
void CudaBackend::setup(const Model &model, const SolverOptions &options) {
  options.validate();
  auto batch = std::make_unique<BatchSimulator>(model, 1, device_);
  state_ = model.initial_state;
  report_ = {};
  batch_ = std::move(batch);
}

void CudaBackend::set_state(State state) {
  if (!batch_) {
    throw std::logic_error("CUDA backend is not initialized");
  }
  batch_->set_states(std::span<const State>(&state, 1));
  state_ = std::move(state);
  report_ = {};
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
  return report_;
}
} // namespace rapide::gpu
