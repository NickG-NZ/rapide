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

TEST_CASE("Grounded hinges use chord velocity without a second impulse solve") {
  ModelBuilder builder;
  const auto link = builder.add_body("link", 2, Mat3::Identity(), {{1, 0, 0}});
  builder.add_joint(JointType::Revolute, link, 0, {{-1, 0, 0}});
  auto model = builder.build();
  model.initial_state.bodies[link].velocity = {0, 4, 0};
  model.initial_state.bodies[link].omega = {0, 0, 4};
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = 0;
  constexpr double dt = .01;
  for (auto mode : {HingeIntegration::Standard, HingeIntegration::Curvature,
                    HingeIntegration::Projected}) {
    options.hinge_integration = mode;
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    const auto r = cpu.advance(dt, zero_forces(model), Vec3::Zero());
    const auto &s = cpu.state().bodies[link];
    const double radial = mode == HingeIntegration::Standard ? 0. : -8 * dt;
    REQUIRE((s.velocity - Vec3(radial, 4, 0)).norm() < 1e-12);
    REQUIRE((s.pose.orientation * s.omega - Vec3(0, 0, 4)).norm() < 1e-12);
    REQUIRE(std::abs(r.constraint_impulses[0] + 2 * radial) < 1e-12);
    REQUIRE(r.projection_impulses.size() == 0);
    REQUIRE(r.stabilization_error < 1e-12);
    if (mode == HingeIntegration::Projected) {
      REQUIRE(r.position_error < 1e-14);
    } else {
      REQUIRE(r.position_error > 1e-6);
    }
  }
}

TEST_CASE("Grounded hinge integration checks topology and long rollout closure") {
  for (const auto &name : {"anymal_c", "g1", "payload", "inline_four"}) {
    REQUIRE(maximal::grounded_hinges(examples::robot_model(name)).empty());
  }
  auto model = examples::robot_model("g1_arms");
  const auto start = examples::robot_start(model, "g1_arms", 3);
  std::reverse(model.joints.begin(), model.joints.end());
  auto &edge = model.joints[2];
  std::swap(edge.a, edge.b);
  std::swap(edge.frame_a, edge.frame_b);
  REQUIRE(maximal::grounded_hinges(model).size() == model.joints.size());
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  for (auto mode : {HingeIntegration::Curvature, HingeIntegration::Projected}) {
    options.hinge_integration = mode;
    options.baumgarte_joint_factor = mode == HingeIntegration::Curvature ? 1. : .2;
    maximal::MaximalBackend cpu;
    cpu.setup(model, options);
    cpu.set_state(start);
    const auto load = zero_forces(model);
    const double tolerance = mode == HingeIntegration::Projected ? 1e-12 : 1e-4;
    for (int i = 0; i < 1000; ++i) {
      const auto report = cpu.advance(.001, load, {0, 0, -9.81});
      REQUIRE(report.rank == 70);
      REQUIRE(report.position_error < tolerance);
      REQUIRE(report.orientation_error < tolerance);
      REQUIRE(report.stabilization_error <= options.velocity_tolerance);
    }
  }
  model.joints.push_back(model.joints.front());
  REQUIRE(maximal::grounded_hinges(model).empty());
  options.hinge_integration = static_cast<HingeIntegration>(-1);
  REQUIRE_THROWS_AS(options.validate(), std::invalid_argument);
}

TEST_CASE("Hinge pose correction preserves the incoming twist and solved velocities") {
  const auto model = examples::robot_model("fr3");
  const auto initial = examples::robot_start(model, "fr3", 4);
  SolverOptions opts;
  opts.stabilization = ConstraintStabilization::Baumgarte;
  opts.hinge_integration = HingeIntegration::Curvature;
  maximal::MaximalBackend curved, projected;
  curved.setup(model, opts);
  opts.hinge_integration = HingeIntegration::Projected;
  projected.setup(model, opts);
  for (auto *backend : {&curved, &projected}) {
    backend->set_state(initial);
    backend->advance(.005, zero_forces(model), {0, 0, -9.81});
  }
  REQUIRE(curved.report().position_error > 1e-9);
  REQUIRE(projected.report().position_error < 1e-12);
  REQUIRE(projected.report().orientation_error < 1e-12);
  REQUIRE((projected.report().constraint_impulses -
           curved.report().constraint_impulses).norm() < 1e-12);
  for (const auto &joint : model.joints) {
    const auto &a = curved.state().bodies[joint.b];
    const auto &b = projected.state().bodies[joint.b];
    REQUIRE((a.velocity - b.velocity).norm() < 1e-12);
    REQUIRE((a.pose.orientation * a.omega -
             b.pose.orientation * b.omega).norm() < 1e-12);
    const auto twist = [&](const State &s) {
      const auto qa = s.bodies[joint.a].pose.orientation * joint.frame_a.orientation;
      const auto qb = s.bodies[joint.b].pose.orientation * joint.frame_b.orientation;
      const auto q = qa.conjugate() * qb;
      return Eigen::Quaterniond(q.w(), 0, 0, q.z()).normalized();
    };
    REQUIRE(twist(curved.state()).angularDistance(twist(projected.state())) < 1e-12);
  }
}
