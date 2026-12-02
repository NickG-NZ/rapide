#include "examples/models/suspension_bike.hpp"
#include "rapide/collision/loop_terrain.hpp"
#include "rapide/simulator.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) try {
  using namespace rapide;
  const int hz = argc > 1 ? std::stoi(argv[1]) : 2000;
  const double duration = argc > 2 ? std::stod(argv[2]) : 6;
  if (argc > 3 || hz < 500 || hz % 50 || duration <= 0 ||
      !std::isfinite(duration)) {
    throw std::invalid_argument(
        "Usage: suspension_stairs [hz=2000, multiple of 50] [seconds=6]");
  }
  const double dt = 1. / hz;
  auto bike = examples::build_suspension_bike();
  Simulator sim(bike.model);
  LoopTire tire;
  collision::LoopTerrain terrain;

  struct Box {
    Vec3 center, size;
  };

  std::vector<Box> boxes{{{-2, 0, -.5}, {6, 2, 1}}};
  for (int i = 0; i < 6; ++i) {
    boxes.push_back(
        {{1 + .45 * i + .225, 0, -.08 * (i + 1) - .5}, {.45, 2, 1}});
  }
  boxes.push_back({{9.7, 0, -.98}, {12, 2, 1}});
  for (const auto &box : boxes) {
    terrain.add(
        std::make_shared<coal::Box>(box.size.x(), box.size.y(), box.size.z()),
        {{box.center}});
  }
  const std::array<BodyId, 2> wheels{bike.rear, bike.front};
  std::array<LoopTireState, 2> history;
  const auto vector = [](const Vec3 &v) {
    std::cout << '[' << v.x() << ',' << v.y() << ',' << v.z() << ']';
  };
  std::cout << std::setprecision(10) << "{\"fps\":50,\"hz\":" << hz
            << ",\"boxes\":[";
  for (size_t i = 0; i < boxes.size(); ++i) {
    if (i) {
      std::cout << ',';
    }
    std::cout << "{\"center\":";
    vector(boxes[i].center);
    std::cout << ",\"size\":";
    vector(boxes[i].size);
    std::cout << '}';
  }
  std::cout << "],\"body_names\":[";
  for (size_t i = 0; i < sim.model().bodies.size(); ++i) {
    if (i) {
      std::cout << ',';
    }
    std::cout << '"' << sim.model().bodies[i].name << '"';
  }
  std::cout << "],\"triangles\":[";
  const auto triangles = tire.triangles();
  for (size_t i = 0; i < triangles.size(); ++i) {
    if (i) {
      std::cout << ',';
    }
    auto f = triangles[i];
    std::cout << '[' << f[0] << ',' << f[1] << ',' << f[2] << ']';
  }
  std::cout << "],\"frames\":[";
  double max_joint = 0, max_penetration = 0, max_lean = 0, max_compression = 0,
         max_controller = 0;
  bool first = true;
  for (int step = 0; step < int(duration * hz); ++step) {
    auto forces = zero_forces(sim.model());
    std::array<collision::LoopTerrainResult, 2> results;
    for (int i = 0; i < 2; ++i) {
      try {
        results[i] = terrain.compute(tire, sim.state().bodies[wheels[i]],
                                     history[i], dt);
      } catch (const std::exception &e) {
        std::cerr << "time=" << sim.time() << " wheel=" << i << " center="
                  << sim.state().bodies[wheels[i]].pose.position.transpose()
                  << " ";
        throw;
      }
      forces[wheels[i]] = results[i].tire.wrench;
      max_penetration = std::max(max_penetration, results[i].penetration);
      max_compression = std::max(max_compression,
                                 results[i].tire.state.compression.maxCoeff());
    }
    add_spring(sim.model(), sim.state(), forces, bike.shock);
    add_joint_spring(sim.model(), sim.state(), forces, bike.fork_slide, 9000,
                     250, -.017);
    // Speed-regulating axle torque supplies propulsion/braking through contact.
    const double spin =
        joint_velocity(sim.model(), sim.state(), bike.rear_axle);
    add_joint_effort(sim.model(), sim.state(), forces, bike.rear_axle,
                     std::clamp(5 * (1.2 / .35 - spin), -8., 8.));
    const double fy = examples::stabilize_bicycle(sim.model(), sim.state(),
                                                  forces, bike.chassis);
    max_controller = std::max(max_controller, std::abs(fy));
    const auto &frame = sim.state().bodies[bike.chassis];
    const double lean = std::asin(
        std::clamp((frame.pose.orientation * Vec3::UnitY()).z(), -1., 1.));
    max_lean = std::max(max_lean, std::abs(lean));
    if (std::abs(lean) > .5) {
      throw std::runtime_error("Excessive bicycle lean");
    }
    if (step % (hz / 50) == 0) {
      if (!first) {
        std::cout << ',';
      }
      first = false;
      std::cout << "{\"time\":" << sim.time() << ",\"controller\":" << fy
                << ",\"lean\":" << lean << ",\"fork\":"
                << joint_position(sim.model(), sim.state(), bike.fork_slide)
                << ",\"shock_length\":"
                << (world_point(sim.model(), sim.state(), bike.shock.a,
                                bike.shock.point_a) -
                    world_point(sim.model(), sim.state(), bike.shock.b,
                                bike.shock.point_b))
                       .norm()
                << ",\"bodies\":[";
      for (size_t i = 0; i < sim.state().bodies.size(); ++i) {
        if (i) {
          std::cout << ',';
        }
        const auto &s = sim.state().bodies[i];
        std::cout << "{\"p\":";
        vector(s.pose.position);
        std::cout << ",\"q\":[" << s.pose.orientation.w() << ','
                  << s.pose.orientation.x() << ',' << s.pose.orientation.y()
                  << ',' << s.pose.orientation.z() << "]}";
      }
      std::cout << "],\"wheels\":[";
      for (int i = 0; i < 2; ++i) {
        if (i) {
          std::cout << ',';
        }
        std::cout << "{\"vertices\":[";
        const auto points =
            tire.vertices(sim.state().bodies[wheels[i]], results[i].tire.state);
        for (size_t j = 0; j < points.size(); ++j) {
          if (j) {
            std::cout << ',';
          }
          vector(points[j]);
        }
        std::cout << "],\"compression\":[";
        for (int j = 0; j < tire.node_count(); ++j) {
          if (j) {
            std::cout << ',';
          }
          std::cout << results[i].tire.state.compression[j];
        }
        std::cout << "]}";
      }
      std::cout << "]}";
    }
    const auto report = sim.step(dt, forces);
    max_joint = std::max(max_joint, report.position_error);
    for (int i = 0; i < 2; ++i) {
      history[i] = std::move(results[i].tire.state);
    }
    if (step % hz == 0) {
      std::cerr << "t=" << sim.time()
                << " x=" << sim.state().bodies[bike.chassis].pose.position.x()
                << " lean=" << lean << "\n";
    }
  }
  std::cout << "],\"metrics\":{\"joint_error\":" << max_joint
            << ",\"penetration\":" << max_penetration
            << ",\"max_lean\":" << max_lean
            << ",\"max_compression\":" << max_compression
            << ",\"max_controller\":" << max_controller << "}}\n";
  std::cerr << "Complete: x="
            << sim.state().bodies[bike.chassis].pose.position.x()
            << " max_lean=" << max_lean << " joint_error=" << max_joint
            << " penetration=" << max_penetration << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
