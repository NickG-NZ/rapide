#include "rapide/collision/loop_terrain.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) try {
  using namespace rapide;
  const std::string scene = argc > 1 ? argv[1] : "edge";
  const int hz = argc > 2 ? std::stoi(argv[2]) : 25;
  if (argc > 3 || hz < 1 || hz > 10000 || (scene != "edge" && scene != "ridge")) {
    std::cerr << "Usage: loop_tire_demo [edge|ridge] [hz=25] > recording.json\n";
    return 1;
  }
  const double dt = 1. / hz;
  LoopTire tire;
  tire.friction = 0;
  collision::LoopTerrain terrain;
  const Vec3 size = scene == "edge" ? Vec3{1, .5, .1} : Vec3{1, .025, .1};
  const Vec3 position =
      scene == "edge" ? Vec3{-.5, 0, -.05} : Vec3{0, .04, -.05};
  terrain.add(std::make_shared<coal::Box>(size.x(), size.y(), size.z()),
              {{position}});
  BodyState wheel;
  wheel.pose.position = {scene == "edge" ? .025 : 0, 0, .365};
  LoopTireState history;
  const auto vector = [](const Vec3 &p) {
    std::cout << '[' << p.x() << ',' << p.y() << ',' << p.z() << ']';
  };
  std::cout << std::setprecision(12)
            << "{\"version\":1,\"model\":\"LoopTire\",\"scene\":\"" << scene
            << "\",\"fps\":" << hz << ",\"circumference_nodes\":"
            << tire.circumference_nodes
            << ",\"section_nodes\":" << tire.section_nodes
            << ",\"radius\":" << tire.radius
            << ",\"rim_radius\":" << tire.rim_radius
            << ",\"width\":" << tire.width << ",\"obstacle\":{\"size\":";
  vector(size);
  std::cout << ",\"position\":";
  vector(position);
  std::cout << "},\"triangles\":[";
  const auto triangles = tire.triangles();
  for (size_t i = 0; i < triangles.size(); ++i) {
    if (i) {
      std::cout << ',';
    }
    std::cout << '[' << triangles[i][0] << ',' << triangles[i][1] << ','
              << triangles[i][2] << ']';
  }
  std::cout << "],\"frames\":[";
  double previous_height = .365, peak = 0, worst_penetration = 0;
  for (int frame = 0; frame < 4 * hz; ++frame) {
    const double time = frame * dt;
    double amount = 0;
    if (time >= .4 && time < 1.4) {
      amount = .5 - .5 * std::cos(std::numbers::pi * (time - .4));
    } else if (time >= 1.4 && time <= 2.2) {
      amount = 1;
    } else if (time > 2.2 && time < 3.2) {
      amount = .5 + .5 * std::cos(std::numbers::pi * (time - 2.2));
    }
    wheel.pose.position.z() = .365 - .028 * amount;
    wheel.velocity.z() = (wheel.pose.position.z() - previous_height) / dt;
    previous_height = wheel.pose.position.z();
    const auto result = terrain.compute(tire, wheel, history, dt);
    history = result.tire.state;
    peak = std::max(peak, history.compression.maxCoeff());
    worst_penetration = std::max(worst_penetration, result.penetration);
    const auto points = tire.vertices(wheel, history);
    if (frame) {
      std::cout << ',';
    }
    std::cout << "{\"time\":" << time << ",\"center\":";
    vector(wheel.pose.position);
    std::cout << ",\"force\":";
    vector(result.tire.wrench.force);
    std::cout << ",\"penetration\":" << result.penetration
              << ",\"iterations\":" << result.iterations;
    std::cout << ",\"compression\":[";
    for (int i = 0; i < tire.node_count(); ++i) {
      if (i) {
        std::cout << ',';
      }
      std::cout << history.compression[i];
    }
    std::cout << "],\"vertices\":[";
    for (size_t i = 0; i < points.size(); ++i) {
      if (i) {
        std::cout << ',';
      }
      vector(points[i]);
    }
    std::cout << "]}";
  }
  std::cout << "]}\n";
  std::cerr << scene << ": peak indentation " << peak
            << " m; residual penetration " << worst_penetration << " m\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
