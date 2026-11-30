#include "rapide/collision/coal.hpp"
#include "rapide/simulator.hpp"
#include "rapide/visualization/recording.hpp"
#include <iostream>

int main(int argc, char **argv) try {
  using namespace rapide;
  bool push = false, offset_push = false;
  double friction = 0;
  SolverOptions options;
  if (argc < 3 || std::string(argv[1]) != "--record") {
    std::cerr << "Usage: t_drop_rollout --record recording.json "
                 "[--push | --push-offset] [--friction mu] [--convex] "
                 "[--contact-iterations n]\n";
    return 1;
  }
  for (int i = 3; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--push" || arg == "--push-offset") {
      push = true;
      offset_push = arg == "--push-offset";
    } else if (arg == "--friction" && i + 1 < argc) {
      friction = std::stod(argv[++i]);
    } else if (arg == "--contact-iterations" && i + 1 < argc) {
      options.max_contact_iterations = std::stoi(argv[++i]);
    } else if (arg == "--convex") {
      options.friction_model = FrictionModel::ConvexCone;
    } else {
      throw std::invalid_argument("Unknown or incomplete option: " + arg);
    }
  }
  const std::vector<Vec3> centers{{0, .2, 0}, {0, -.1, 0}};
  const std::vector<Vec3> sizes{{.6, .2, .2}, {.2, .4, .2}};
  const Vec3 com{0, .08, 0};
  Mat3 inertia = Mat3::Zero();
  for (size_t i = 0; i < centers.size(); ++i) {
    const double mass = 125 * sizes[i].prod();
    const Vec3 squared = sizes[i].array().square().matrix();
    const Vec3 offset = centers[i] - com;
    inertia += mass / 12 *
                   (Vec3::Constant(squared.sum()) - squared)
                       .asDiagonal()
                       .toDenseMatrix() +
               mass * (offset.squaredNorm() * Mat3::Identity() -
                       offset * offset.transpose());
  }
  ModelBuilder builder;
  const auto body = builder.add_body(
      "T", 5, inertia,
      {{0, 0, push ? .1 : .6},
       rotation_increment(push ? Vec3::Zero() : Vec3{.15, -.12, .2})},
      com);
  Simulator sim(builder.build(), options);
  sim.gravity = {0, 0, -10};
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  std::vector<visualization::BoxVisual> visuals{
      {0, {4, 2, .04}, {{.5, 0, -.02}}, 0xDCE4EE}};
  for (size_t i = 0; i < centers.size(); ++i) {
    world.add(body, std::make_shared<coal::Box>(sizes[i]), {centers[i]});
    visuals.push_back(
        {body, sizes[i], {centers[i]}, i == 0 ? 0x36B6C5u : 0xF0AA54u});
  }
  sim.set_contact_callback(
      [&](const Model &, const State &state, double margin) {
        return world.hard_contacts(state, margin, friction);
      });
  visualization::Recording recording(argv[2], sim.model(), visuals, 100);
  recording.frame(0, sim.state());
  auto forces = zero_forces(sim.model());
  for (int i = 1; i <= 2000; ++i) {
    forces[body] = {};
    if (push && i > 200 && i <= 700) {
      add_force_at_point(sim.model(), sim.state(), forces, body,
                         offset_push ? Vec3{0, -.3, 0} : com, Vec3{5, 0, 0});
    }
    try {
      sim.step(.001, forces);
    } catch (const std::exception &error) {
      throw std::runtime_error("At t=" + std::to_string(sim.time()) + ": " +
                               error.what());
    }
    if (i % 10 == 0) {
      recording.frame(sim.time(), sim.state());
    }
  }
  recording.finish();
  std::cout << "Final COM position: "
            << sim.state().bodies[body].pose.position.transpose()
            << "\nFinal linear velocity: "
            << sim.state().bodies[body].velocity.transpose()
            << "\nFinal world angular velocity: "
            << (sim.state().bodies[body].pose.orientation *
                sim.state().bodies[body].omega)
                   .transpose()
            << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
