#pragma once
#include "rapide/backend.hpp"
#include "rapide/gpu/batch.hpp"

namespace rapide::gpu {
/** Single-world adapter for Simulator's existing backend interface.
 *  Use BatchSimulator directly for throughput: this adapter downloads each
 * step. Construct with Simulator(model, std::make_unique<gpu::CudaBackend>()).
 */
class CudaBackend final : public SimulationBackend {
public:
  explicit CudaBackend(int device = 0) : device_(device) {}

  void setup(const Model &model, const SolverOptions &options) override;

  const State &state() const override { return state_; }

  const StepReport &report() const override { return report_; }

  void set_state(State state) override;
  StepReport advance(double dt, const Forces &forces,
                     const Vec3 &gravity) override;

private:
  int device_;
  std::unique_ptr<BatchSimulator> batch_;
  Model model_;
  SolverOptions options_;
  State state_;
  StepReport report_;
};
} // namespace rapide::gpu
