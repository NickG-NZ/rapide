#include "rapide/collision/coal.hpp"
#include "rapide/simulator.hpp"
#include "rapide/visualization/recording.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) try {
  using namespace rapide;
  std::string path;
  if (argc == 3 && std::string(argv[1]) == "--record") {
    path = argv[2];
  } else if (argc != 1) {
    std::cerr << "Usage: hard_contact_rollout [--record recording.json]\n";
    return 1;
  }
  ModelBuilder builder;
  const auto box =
      builder.add_body("box", 1, Mat3::Identity() / 150., {{0, 0, .6}});
  auto model = builder.build();
  model.initial_state.bodies[box].velocity.x() = .5;
  Simulator sim(model);
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(box, std::make_shared<coal::Box>(.2, .2, .2));
  sim.set_contact_callback(
      [&](const Model &, const State &state, double margin) {
        return world.hard_contacts(state, margin);
      });
  std::unique_ptr<visualization::Recording> recording;
  if (!path.empty()) {
    const std::vector<visualization::BoxVisual> visuals{
        {0, {4, 2, .04}, {{1, 0, -.02}}, 0x718096},
        {box, {.2, .2, .2}, {}, 0x3388CC}};
    recording =
        std::make_unique<visualization::Recording>(path, model, visuals, 50);
    recording->frame(0, sim.state());
  }
  std::cout << "time,x,z,vx,vz,penetration,normal_impulse,admm_iterations\n";
  for (int i = 1; i <= 2000; ++i) {
    const auto report = sim.step(.001);
    if (i % 20 == 0) {
      const auto &s = sim.state().bodies[box];
      std::cout << std::setprecision(12) << sim.time() << ','
                << s.pose.position.x() << ',' << s.pose.position.z() << ','
                << s.velocity.x() << ',' << s.velocity.z() << ','
                << report.penetration_error << ','
                << report.contact.impulses.sum() +
                       report.contact_impact.impulses.sum() +
                       report.contact_projection.impulses.sum()
                << ','
                << report.contact.iterations +
                       report.contact_impact.iterations +
                       report.contact_projection.iterations
                << '\n';
      if (recording) {
        recording->frame(sim.time(), sim.state());
      }
    }
  }
  if (recording) {
    recording->finish();
  }
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
