#include "examples/models/feet.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/gpu/sparse_plan.hpp"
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

TEST_CASE("Sparse waves cover every pivot and respect shared rows") {
  using namespace gpu::detail;
  struct Case {
    const char *name;
    int parallelism, waves;
  };
  for (const auto &robot : {Case{"fr3", 1, 35}, Case{"anymal_c", 4, 30},
                            Case{"g1_arms", 2, 35}, Case{"h1", 4, 45},
                            Case{"g1", 4, 50}}) {
    DYNAMIC_SECTION(robot.name) {
      const auto rows = pack_joints(examples::robot_model(robot.name));
      const int n = static_cast<int>(rows.size());
      std::vector<int> pairs;
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
          const auto shares = [&](int b) {
            return b != 0 && (b == rows[j].a || b == rows[j].b);
          };
          if (shares(rows[i].a) || shares(rows[i].b)) {
            pairs.push_back(i + n * j);
          }
        }
      }
      auto plan = plan_sparse(n, pairs);
      REQUIRE(mark_response_panels(n, plan));
      REQUIRE(int(plan.waves.size()) == robot.waves);
      std::vector<int> eliminated(n);
      int parallelism = 0;
      for (int k = 0; k < robot.waves; ++k) {
        std::vector<int> touched(n);
        int active = 0;
        for (int j = 0; j < max_branches; ++j) {
          const auto col = plan.columns.at(k * max_branches + j);
          if (!col.end) {
            continue;
          }
          ++active;
          REQUIRE(plan.pairs.at(col.first) == (n + 1) * col.row);
          for (int i = col.first; i < col.end; ++i) {
            const int row = plan.pairs.at(i) % n;
            REQUIRE(touched.at(row) == 0);
            REQUIRE(eliminated.at(row) == 0);
            ++touched[row];
          }
          ++eliminated.at(col.row);
        }
        parallelism = std::max(parallelism, active);
        const auto wave = plan.waves.at(k);
        std::vector<int> writes(plan.pairs.size() + n);
        for (int i = wave.begin; i < wave.end; ++i) {
          const auto u = plan.updates.at(i);
          REQUIRE(writes.at(u.target) == 0);
          ++writes[u.target];
        }
        for (int i = wave.begin; i < wave.end; ++i) {
          const auto u = plan.updates.at(i);
          REQUIRE((writes.at(u.left) | writes.at(u.right) |
                   writes.at(u.inverse)) == 0);
        }
      }
      REQUIRE(parallelism == robot.parallelism);
      REQUIRE(std::count(eliminated.begin(), eliminated.end(), 1) == n);
    }
  }
}

TEST_CASE("Foot fixtures start level in support and clear of the floor in flight") {
  for (std::string name : {"anymal_c", "g1", "h1"}) {
    DYNAMIC_SECTION(name) {
      const auto model = examples::robot_model(name);
      const auto feet = examples::robot_feet(name);
      REQUIRE(feet.spheres.size() == (name == "anymal_c" ? 4 : 8));
      for (int i = -1; i < 8; ++i) {
        const auto state = examples::foot_start(model, feet, i >= 0, i);
        const double clearance = i < 0 ? 0. : .003 + .0002 * i;
        for (const auto &s : feet.spheres) {
          const Vec3 center = world_point(model, state, s.body, s.center);
          REQUIRE(std::abs(center.z() - s.radius - clearance) < 1e-10);
        }
        const auto c = maximal::assemble_constraints(model, state);
        REQUIRE(c.position_error() < 1e-12);
        REQUIRE((c.jacobian * maximal::velocities(model, state)).norm() < 1e-12);
      }
    }
  }
}
