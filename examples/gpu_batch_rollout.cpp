#include "rapide/gpu/batch.hpp"
#include <iostream>

int main() {
  if (!rapide::gpu::cuda_available()) {
    std::cerr << "A CUDA-capable NVIDIA GPU and driver are required.\n";
    return 1;
  }
  rapide::ModelBuilder builder;
  const auto body =
      builder.add_body("body", 1, rapide::Mat3::Identity(), {{0, 0, 10}});
  const auto model = builder.build();
  constexpr std::size_t worlds = 1024;
  rapide::gpu::BatchSimulator batch(model, worlds);
  std::vector<rapide::State> states(worlds, model.initial_state);
  for (std::size_t w = 0; w < worlds; ++w) {
    states[w].bodies[body].velocity.x() = .001 * w;
  }
  batch.set_states(states);
  for (int step = 0; step < 1000; ++step) {
    batch.step(.001);
  }
  const auto result = batch.states();
  std::cout << "world,x,z\n";
  for (std::size_t w = 0; w < worlds; ++w) {
    const auto p = result[w].bodies[body].pose.position;
    std::cout << w << ',' << p.x() << ',' << p.z() << '\n';
  }
}
