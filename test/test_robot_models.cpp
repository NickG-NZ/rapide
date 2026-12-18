#include "examples/models/robots.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/maximal/backend.hpp"
#include <catch2/catch_test_macros.hpp>

using namespace rapide;

TEST_CASE("Robot fixtures start assembled and advance under load") {
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = .2;
  for (const auto &robot : examples::robot_cases) {
    DYNAMIC_SECTION(robot.name) {
      const auto model = examples::robot_model(robot.name);
      model.validate();
      REQUIRE(model.nv == robot.bodies * 6);
      REQUIRE(int(gpu::detail::pack_joints(model).size()) == robot.rows);
      const auto start = examples::robot_start(model, robot.name, 3);
      const auto c = maximal::assemble_constraints(model, start);
      REQUIRE(c.position_error() < 1e-12);
      REQUIRE(c.orientation_error() < 1e-12);
      const auto velocity = maximal::velocities(model, start);
      REQUIRE((c.jacobian * velocity).norm() < 1e-12);
      maximal::MaximalBackend cpu;
      cpu.setup(model, options);
      cpu.set_state(start);
      const auto load = examples::robot_forces(model, robot.name, 3);
      for (int i = 0; i < 50; ++i) {
        cpu.advance(.001, load, {0, 0, -9.81});
      }
      REQUIRE(cpu.report().rank == robot.rank);
      const auto end = maximal::assemble_constraints(model, cpu.state());
      REQUIRE(end.position_error() < 1e-4);
      REQUIRE(end.orientation_error() < 1e-4);
      double motion = 0;
      for (int i = 1; i <= robot.bodies; ++i) {
        motion = std::max(motion, cpu.state().bodies[i].pose.orientation.angularDistance(
                                      start.bodies[i].pose.orientation));
      }
      REQUIRE(motion > .001);
    }
  }
}
