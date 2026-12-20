#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include <fstream>
using namespace rapide;
int main() {
  const auto model = examples::robot_model("fr3");
  std::vector<State> states;
  for (int w = 0; w < 4096; ++w) {
    states.push_back(examples::robot_start(model, "fr3", w));
  }
  for (auto mode : {HingeIntegration::Curvature, HingeIntegration::Projected}) {
    const bool project = mode == HingeIntegration::Projected;
    std::ofstream out(project ? "projected.bin" : "rapide.bin", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    gpu::JointSolverOptions cfg;
    cfg.solver = project ? gpu::JointSolver::Auto : gpu::JointSolver::MixedDirect;
    cfg.hinge_integration = mode;
    cfg.baumgarte_factor = project ? .2 : 1.;
    gpu::BatchSimulator batch(model, states.size(), 0, cfg);
    batch.set_states(states);
    for (int i = 0; i < 10; ++i) batch.step(.001);
    batch.set_states(states);
    for (int i = 0; i <= 1000; ++i) {
      if (i) batch.step(.001);
      const auto current = batch.states();
      for (int w = 0; w < 8; ++w) {
        for (int j = 1; j <= 7; ++j) {
          const Vec3 p = world_point(model, current[w], j, Vec3::Zero());
          const auto &q = current[w].bodies[j].pose.orientation;
          const double x[] = {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()};
          out.write(reinterpret_cast<const char *>(x), sizeof(x));
        }
      }
    }
  }
}
