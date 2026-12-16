#include "examples/models/bike.hpp"
#include "examples/models/planar_wheel.hpp"
#include "rapide/collision/ring_terrain.hpp"
#include "rapide/simulator.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) try {
  using namespace rapide;
  const std::string scenario = argc > 1 ? argv[1] : "drop";
  if (argc > 2 ||
      (scenario != "drop" && scenario != "step" && scenario != "stairs")) {
    std::cerr << "Usage: ring_tire_rollout [drop|step|stairs] > rollout.csv\n";
    return 1;
  }
  const bool bike_scene = scenario == "stairs";
  auto bike = examples::build_bike(1.5, 0, .02);
  auto single = examples::build_planar_wheel(scenario == "drop" ? .42 : .345,
                                             scenario == "drop" ? 0 : 1.5);
  const std::vector<BodyId> wheels =
      bike_scene ? std::vector<BodyId>{bike.rear, bike.front}
                 : std::vector<BodyId>{single.wheel};
  auto model = bike_scene ? bike.model : single.model;
  if (!bike_scene) {
    model.initial_state.bodies[single.wheel].omega.y() =
        scenario == "drop" ? 0 : 1.5 / .345;
  }
  Simulator sim(model);
  RingTire tire;
  collision::RingTerrain terrain;
  if (scenario == "drop") {
    terrain.add(std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  } else if (scenario == "step") {
    terrain.add(std::make_shared<coal::Box>(6, 2, 1),
                {{-2, 0, -.5}}); // ends x=1
    terrain.add(std::make_shared<coal::Box>(10, 2, 1), {{6, 0, -.6}});
  } else {
    terrain.add(std::make_shared<coal::Box>(6, 2, 1), {{-2, 0, -.5}});
    for (int stair = 0; stair < 6; ++stair) {
      const double x = 1 + .45 * stair;
      const double z = -.08 * (stair + 1);
      terrain.add(std::make_shared<coal::Box>(.45, 2, 1),
                  {{x + .225, 0, z - .5}});
    }
    terrain.add(std::make_shared<coal::Box>(12, 2, 1), {{9.7, 0, -.98}});
  }
  std::vector<RingTireState> history(wheels.size());
  const double dt = .0005;
  std::cout << std::setprecision(12)
            << "time,wheel,x,z,vx,vz,force_x,force_z,max_compression,energy,"
               "iterations,penetration,frame_x,frame_z,frame_angle,rocker_x,"
               "rocker_z,rocker_angle";
  for (int i = 0; i < tire.nodes; ++i) {
    std::cout << ",px" << i << ",pz" << i;
  }
  std::cout << '\n';
  const int steps = scenario == "drop" ? 4000 : (bike_scene ? 8000 : 5000);
  for (int step = 0; step < steps; ++step) {
    auto forces = zero_forces(sim.model());
    std::vector<collision::RingTerrainResult> results;
    for (size_t i = 0; i < wheels.size(); ++i) {
      results.push_back(
          terrain.compute(tire, sim.state().bodies[wheels[i]], history[i], dt));
      forces[wheels[i]] = results.back().tire.wrench;
    }
    if (bike_scene) {
      add_spring(sim.model(), sim.state(), forces, bike.spring);
    }
    if (step % 40 == 0) {
      for (size_t i = 0; i < wheels.size(); ++i) {
        const auto &wheel = sim.state().bodies[wheels[i]];
        const auto &r = results[i];
        const auto &frame =
            sim.state().bodies[bike_scene ? bike.chassis : single.wheel];
        const auto &rocker =
            sim.state().bodies[bike_scene ? bike.swingarm : single.wheel];
        const auto angle = [](const BodyState &b) {
          const Vec3 x = b.pose.orientation * Vec3::UnitX();
          return std::atan2(x.z(), x.x());
        };
        std::cout << sim.time() << ',' << i << ',' << wheel.pose.position.x()
                  << ',' << wheel.pose.position.z() << ',' << wheel.velocity.x()
                  << ',' << wheel.velocity.z() << ',' << r.tire.wrench.force.x()
                  << ',' << r.tire.wrench.force.z() << ','
                  << r.tire.state.compression.maxCoeff() << ','
                  << r.tire.elastic_energy << ',' << r.iterations << ','
                  << r.penetration << ',' << frame.pose.position.x() << ','
                  << frame.pose.position.z() << ',' << angle(frame) << ','
                  << rocker.pose.position.x() << ',' << rocker.pose.position.z()
                  << ',' << angle(rocker);
        for (const auto &point : tire.vertices(wheel, r.tire.state)) {
          std::cout << ',' << point.x() << ',' << point.z();
        }
        std::cout << '\n';
      }
    }
    sim.step(dt, forces);
    for (size_t i = 0; i < wheels.size(); ++i) {
      history[i] = std::move(results[i].tire.state);
    }
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
