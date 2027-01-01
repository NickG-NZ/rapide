#include "examples/models/robots.hpp"
#include "rapide/gpu/articulated_plan.hpp"
#include "rapide/maximal/backend.hpp"
#include "test/gpu_fixture.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace rapide;
namespace packed = rapide::gpu::detail;
namespace tree = packed::articulated;

namespace {
// Run exactly the single-world routine used by the CUDA kernel.
struct Trial {
  std::vector<tree::Node> nodes;
  std::vector<packed::BodyProperties> properties;
  std::vector<tree::BodyWork> work;
  std::vector<double> input, output, loads;
  std::vector<packed::Vector> impulses;
  gpu::ArticulatedSolveReport report;
  static constexpr double dt = .002;
  packed::Vector gravity{.2, -.3, -9.81};

  Trial(const Model &m, const State &s, const Forces &f)
      : nodes(tree::plan(m)), properties(packed::pack_model(m)),
        work(nodes.size()), input(packed::pack_states(m, {&s, 1})),
        output(input.size()), loads(packed::pack_forces(m, {&f, 1})) {}

  bool run(const std::vector<gpu::DeviceContact> &contacts = {},
           gpu::ContactSolverOptions options = {},
           const tree::HingeDrive *drives = nullptr) {
    int count = static_cast<int>(contacts.size()), status = 0;
    impulses.resize(count);
    tree::Step step{
        nodes.data(), properties.data(), int(nodes.size()), 1,           0,
        input.data(), loads.data(),      output.data(),     work.data(), dt,
        gravity, drives};
    return step.solve({contacts.data(), &count, &status, count}, options,
                      impulses.data(), report);
  }
};

Eigen::VectorXd predict_free(const Model &m, const State &s, const Trial &trial,
                             Eigen::MatrixXd &inv) {
  auto prediction = s;
  inv = Eigen::MatrixXd::Zero(m.nv, m.nv);
  for (std::size_t i = 1; i < m.bodies.size(); ++i) {
    const auto &body = m.bodies[i];
    const int o = body.velocity_offset;
    inv.block<3, 3>(o, o) = body.inverse_inertia;
    inv.block<3, 3>(o + 3, o + 3) = Mat3::Identity() / body.mass;
    prediction.bodies[i] = packed::unpack_body(packed::predict(
        trial.properties[i], packed::pack_body(s.bodies[i]),
        packed::load_force(trial.loads.data(), m.bodies.size(), i),
        trial.gravity, Trial::dt));
  }
  return maximal::velocities(m, prediction);
}

Model mechanism(bool grounded) {
  ModelBuilder b;
  const Mat3 inertia = Vec3{.7, 1.1, 1.3}.asDiagonal();
  const auto a = b.add_body("base", 2, inertia, {}, {.2, -.1, .1});
  const auto c = b.add_body("tip", 1, inertia, {{.3, 0, .4}});
  const auto d = b.add_body("slider", 3, inertia, {{.3, 0, .2}});
  const auto e = b.add_body("branch", 1, inertia, {{-.1, 0, 0}});
  const auto q = rotation_increment(Vec3{.1, .2, .3});
  b.add_joint(JointType::Fixed, e, a, {}, {{-.1, 0, 0}});
  b.add_joint(JointType::Prismatic, c, d);
  b.add_joint(JointType::Revolute, d, a, {Vec3::Zero(), q}, {{.3, 0, .2}, q});
  if (grounded) {
    b.add_joint(JointType::Revolute, 0, a);
  }
  return b.build();
}
} // namespace

TEST_CASE("Velocity ABA agrees with dense constrained projection") {
  const bool grounded = GENERATE(false, true);
  const auto m = mechanism(grounded);
  const auto state = test_gpu::states(m, 4).back();
  const auto forces = test_gpu::forces(m, 4).back();
  Trial trial(m, state, forces);
  REQUIRE(trial.run());
  auto prediction = state;
  Eigen::MatrixXd inv;
  auto v = predict_free(m, state, trial, inv);
  const auto constraints = maximal::assemble_constraints(m, state);
  const auto &j = constraints.jacobian;
  const Eigen::VectorXd impulse =
      (j * inv * j.transpose())
          .ldlt()
          .solve(-j * v - .01 / Trial::dt * constraints.residual);
  v += inv * j.transpose() * impulse;
  maximal::set_velocities(m, prediction, v);
  maximal::retract(m, prediction, Trial::dt * v);
  const auto actual = packed::unpack_states(m, 1, trial.output).front();
  REQUIRE((maximal::velocities(m, actual) - maximal::velocities(m, prediction))
              .norm() < 1e-11);
  REQUIRE(trial.report.joint_error < 1e-11);
}

TEST_CASE("Implicit ABA drives match an explicit compliant sixth row") {
  const std::string name = GENERATE("fr3", "anymal_c", "h1", "g1");
  const bool contact = name != "fr3";
  const auto m = examples::robot_model(name);
  auto s = test_gpu::states(m, 4).back();
  if (contact) {
    for (std::size_t i = 1; i < s.bodies.size(); ++i) {
      s.bodies[i].velocity.z() -= 4; // force an active normal impulse
    }
  }
  auto model = m;
  // Exercise both orientations of the tree edge with the same physical
  // attachments. The sign of the drive target follows the authored axis.
  for (std::size_t i = 1; i < model.joints.size(); i += 2) {
    auto &j = model.joints[i];
    std::swap(j.a, j.b);
    std::swap(j.frame_a, j.frame_b);
  }
  Trial trial(model, s, test_gpu::forces(model, 4).back());
  std::vector<tree::HingeDrive> drives(m.bodies.size());
  std::vector<double> targets(m.joints.size());
  auto six = model;
  for (std::size_t i = 0; i < m.joints.size(); ++i) {
    targets[i] = .03 * std::sin(double(i)) + (i == 0 ? 2 * std::numbers::pi : 0.);
    drives[m.joints[i].b] = {&targets[i], 200. + i, 4., i % 3 ? .005 : 0.};
    // The fixed-joint Jacobian includes the third angular row. Only
    // this row gets the PD right-hand side and diagonal compliance.
    six.joints[i].type = JointType::Fixed;
  }

  constexpr double dt = Trial::dt;
  Eigen::MatrixXd inv;
  auto v = predict_free(m, s, trial, inv);
  auto rows = maximal::assemble_constraints(six, s);
  auto &j = rows.jacobian;
  const Eigen::VectorXd before = maximal::velocities(m, s);
  Eigen::VectorXd rhs = -.01 / dt * rows.residual;
  Eigen::VectorXd compliance = Eigen::VectorXd::Zero(j.rows() + int(contact));
  for (std::size_t i = 0; i < m.joints.size(); ++i) {
    const auto &d = drives[m.joints[i].b];
    const int r = 6 * i + 5;
    const double err = std::remainder(rows.residual[r] - targets[i],
                                      2 * std::numbers::pi);
    compliance[r] = 1 / (dt * (dt * d.stiffness + d.damping) + d.armature);
    rhs[r] = (d.armature * j.row(r).dot(before) - dt * d.stiffness * err) *
             compliance[r];
  }
  std::vector<gpu::DeviceContact> points;
  if (contact) {
    const int tip = int(m.bodies.size()) - 1;
    const auto point = packed::pack_body(s.bodies[tip]).position;
    points.push_back({0, tip, point, {0, 0, 1}, 0, 0});
    const int r = int(j.rows());
    j.conservativeResize(r + 1, Eigen::NoChange);
    j.row(r).setZero();
    j(r, m.bodies[tip].velocity_offset + 5) = 1.;
    rhs.conservativeResize(r + 1);
    rhs[r] = 0;
  }
  Eigen::MatrixXd w = j * inv * j.transpose();
  w.diagonal() += compliance;
  const Eigen::VectorXd impulse = w.ldlt().solve(rhs - j * v);
  v += inv * j.transpose() * impulse;
  CAPTURE(name);
  REQUIRE(trial.run(points, {}, drives.data()));
  if (contact) {
    const double normal = impulse[impulse.size() - 1];
    REQUIRE(normal > 0);
    REQUIRE(std::abs(trial.impulses[0].x - normal) < 1e-9);
  }
  auto predicted = s;
  maximal::set_velocities(m, predicted, v);
  maximal::retract(m, predicted, dt * v);
  const auto actual = packed::unpack_states(m, 1, trial.output).front();
  REQUIRE((maximal::velocities(m, actual) - maximal::velocities(m, predicted))
              .lpNorm<Eigen::Infinity>() < 1e-9);
  REQUIRE(trial.report.joint_error < 1e-10);
}

TEST_CASE("Self-contact impulse uses the shared ancestor response") {
  const auto m = mechanism(false);
  Trial trial(m, m.initial_state, zero_forces(m));
  const gpu::DeviceContact c{4, 2, {.4, .2, .1}, {0, 0, 1}, -.01, 0};
  REQUIRE(trial.run({c}));
  REQUIRE(trial.impulses[0].x > 0);
  REQUIRE(trial.report.iterations == 1);
  REQUIRE(trial.report.complementarity_error < 1e-12);
  REQUIRE(trial.report.joint_error < 1e-12);
  const auto after = packed::unpack_states(m, 1, trial.output).front();
  Vec3 momentum = Vec3::Zero();
  for (int i = 1; i <= 4; ++i) {
    momentum +=
        m.bodies[i].mass * (after.bodies[i].velocity -
                            Trial::dt * packed::unpack_vector(trial.gravity));
  }
  REQUIRE(momentum.norm() < 1e-12);
}

TEST_CASE("ABA drives support effort limits, target velocity, and prismatic joints") {
  // Single prismatic slider (forward & reversed edge) with target_velocity and effort_limit.
  for (const bool reversed : {false, true}) {
    ModelBuilder b;
    const auto a = b.add_body("slider", 2.0, Mat3::Identity());
    if (!reversed) {
      b.add_joint(JointType::Prismatic, 0, a);
    } else {
      b.add_joint(JointType::Prismatic, a, 0);
    }
    const auto m = b.build();
    auto s = m.initial_state;
    s.bodies[a].velocity = {0, 0, 0.2};
    Trial trial(m, s, zero_forces(m));
    trial.gravity = {0, 0, 0};
    double target = 0.5;
    signed char clamp = 0;
    std::vector<tree::HingeDrive> drives(m.bodies.size());
    // Unclamped PD with nonzero target_velocity and armature.
    // Authored axis: +z if !reversed (0 -> a), -z if reversed (a -> 0).
    // For !reversed: q=0, rate=+0.2, error=-0.5, target_v=1.5 -> positive force on a.
    drives[a] = {&target, 400.0, 20.0, 0.5, 1.5, 50.0, &clamp};
    REQUIRE(trial.run({}, {}, drives.data()));
    const double sign = reversed ? -1.0 : 1.0;
    const double dt = Trial::dt;
    const double rate0 = sign * 0.2;
    const double k = dt * (dt * 400.0 + 20.0) + 0.5;
    const double expected_v_unclamped =
        sign * (2.0 * rate0 + 0.5 * rate0 - dt * 400.0 * (0.0 - target) +
                dt * 20.0 * 1.5) /
        (2.0 + k);
    const auto after_free = packed::unpack_states(m, 1, trial.output).front();
    REQUIRE(std::abs(after_free.bodies[a].velocity.z() - expected_v_unclamped) <
            1e-12);

    // Now check drive_requested_impulse: 400*(0.5 - dt*v) + 20*(1.5 - v) >> 50!
    tree::Step step{trial.nodes.data(), trial.properties.data(),
                    int(trial.nodes.size()), 1, 0, trial.input.data(),
                    trial.loads.data(), trial.output.data(), trial.work.data(),
                    dt, trial.gravity, drives.data()};
    const double req = step.drive_requested_impulse(a);
    REQUIRE(req > dt * 50.0);

    // Clamp to +1 (positive effort limit along authored axis) and re-solve.
    clamp = 1;
    REQUIRE(trial.run({}, {}, drives.data()));
    const double expected_v_clamped =
        sign * (2.0 * rate0 + 0.5 * rate0 + dt * 50.0) / (2.0 + 0.5);
    const auto after_clamped = packed::unpack_states(m, 1, trial.output).front();
    REQUIRE(std::abs(after_clamped.bodies[a].velocity.z() - expected_v_clamped) <
            1e-12);

    // Also test effort_limit with zero armature.
    drives[a].armature = 0.0;
    REQUIRE(trial.run({}, {}, drives.data()));
    const double expected_v_noarm = sign * (rate0 + dt * 50.0 / 2.0);
    const auto after_noarm = packed::unpack_states(m, 1, trial.output).front();
    REQUIRE(std::abs(after_noarm.bodies[a].velocity.z() - expected_v_noarm) <
            1e-12);
  }
}

TEST_CASE("Articulated PGS handles sliding and sticking Coulomb contacts") {
  const double speed = GENERATE(.001, 2.);
  ModelBuilder b;
  b.add_body("box", 2, Mat3::Identity());
  auto m = b.build();
  m.initial_state.bodies[1].velocity = {speed, 0, 0};
  Trial trial(m, m.initial_state, zero_forces(m));
  trial.gravity = {0, 0, -10};
  REQUIRE(trial.run({{0, 1, {}, {0, 0, 1}, 0, .5}}));
  const auto p = trial.impulses[0];
  REQUIRE(std::abs(p.x - .04) < 1e-12);
  REQUIRE(std::abs(p.y + std::min(2 * speed, .02)) < 3e-8);
  REQUIRE(p.z == 0);
  REQUIRE(trial.report.friction_error <= 1e-8);
}

TEST_CASE("ABA and PGS need no per-world row ceiling") {
  ModelBuilder b;
  std::vector<gpu::DeviceContact> contacts;
  for (int i = 0; i < 345; ++i) {
    const auto id = b.add_body("piston", 1, Mat3::Identity());
    b.add_joint(JointType::Prismatic, 0, id);
    contacts.push_back({0, id, {}, {0, 0, 1}, 0, .5});
  }
  const auto m = b.build();
  Trial trial(m, m.initial_state, zero_forces(m));
  REQUIRE(trial.run(contacts));
  REQUIRE(trial.report.contacts == 345);
  REQUIRE(trial.report.iterations == 1);
  for (const auto &p : trial.impulses) {
    REQUIRE(std::abs(p.x - 9.81 * Trial::dt) < 1e-12);
  }
}

TEST_CASE("ABA rejects loops, multiple mounts, and unsupported joints") {
  ModelBuilder b;
  const auto a = b.add_body("a", 1, Mat3::Identity());
  const auto d = b.add_body("d", 1, Mat3::Identity());
  b.add_joint(JointType::Fixed, a, d);
  b.add_joint(JointType::Fixed, 0, a);
  b.add_joint(JointType::Revolute, d, b.add_static("mount"));
  auto m = b.build();
  REQUIRE_THROWS_AS(tree::plan(m), std::invalid_argument);
  m.joints.back().b = a;
  REQUIRE_THROWS_AS(tree::plan(m), std::invalid_argument);
  m.joints.pop_back();
  m.joints[0].type = JointType::Ball;
  REQUIRE_THROWS_AS(tree::plan(m), std::invalid_argument);
}

TEST_CASE("ABA carries a tip impulse through a long floating tree") {
  ModelBuilder b;
  int parent = b.add_body("base", 1, Mat3::Identity());
  for (int i = 0; i < 210; ++i) {
    const int child = b.add_body("link", 1, Mat3::Identity(), {{0, 0, i + 1.}});
    b.add_joint(JointType::Revolute, parent, child, {{0, 0, 1}});
    parent = child;
  }
  const auto m = b.build();
  Trial trial(m, m.initial_state, zero_forces(m));
  REQUIRE(trial.run({{0, parent, {0, 0, 210}, {0, 0, 1}, 0, 0}}));
  REQUIRE(std::abs(trial.impulses.front().x - 211 * 9.81 * Trial::dt) < 1e-11);
  REQUIRE(trial.report.joint_error < 1e-11);
}

TEST_CASE("PGS checks all contacts after each sweep and rejects exhaustion") {
  ModelBuilder b;
  b.add_body("block", 1, Mat3::Identity());
  const auto m = b.build();
  Trial trial(m, m.initial_state, zero_forces(m));
  const std::vector<gpu::DeviceContact> contacts{
      {0, 1, {-.5, 0, 0}, {0, 0, 1}, 0, 0},
      {0, 1, {.5, 0, 0}, {0, 0, 1}, 0, 0}};
  gpu::ContactSolverOptions options;
  options.max_iterations = 1;
  REQUIRE_FALSE(trial.run(contacts, options));
  REQUIRE(trial.run(contacts));
  REQUIRE(trial.report.iterations > 1);
  auto bad = contacts;
  bad[1].normal = {};
  REQUIRE_FALSE(trial.run(bad));
}

TEST_CASE("A moving G1 follows the maximal Baumgarte trajectory") {
  const auto m = examples::robot_model("g1");
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = .01;
  maximal::MaximalBackend reference;
  reference.setup(m, options);
  reference.set_state(examples::robot_start(m, "g1", 3));
  auto state = reference.state();
  auto forces = zero_forces(m);
  forces.back().torque = {.01, -.02, .03};
  for (int k = 0; k < 50; ++k) {
    Trial trial(m, state, forces);
    REQUIRE(trial.run());
    state = packed::unpack_states(m, 1, trial.output).front();
    reference.advance(Trial::dt, forces, packed::unpack_vector(trial.gravity));
    REQUIRE((maximal::velocities(m, state) -
             maximal::velocities(m, reference.state()))
                .norm() < 1e-8);
    for (std::size_t i = 1; i < m.bodies.size(); ++i) {
      const auto &expected = reference.state().bodies[i].pose;
      const auto &actual = state.bodies[i].pose;
      REQUIRE((actual.position - expected.position).norm() < 1e-10);
      REQUIRE(actual.orientation.angularDistance(expected.orientation) < 1e-10);
    }
  }
}

TEST_CASE("Off-center sliding solves the coupled point in one sweep") {
  ModelBuilder b;
  b.add_body("box", 2, Vec3{.3, .7, 1.}.asDiagonal());
  auto m = b.build();
  m.initial_state.bodies[1].velocity = {2, -1, -.25};
  Trial trial(m, m.initial_state, zero_forces(m));
  gpu::ContactSolverOptions options;
  options.max_iterations = 1;
  REQUIRE(trial.run({{0, 1, {.3, .1, -.2}, {0, 0, 1}, 0, .5}}, options));
  const auto p = trial.impulses[0];
  REQUIRE(p.x > 0);
  REQUIRE(std::abs(std::hypot(p.y, p.z) - .5 * p.x) < 1e-12);
  REQUIRE(trial.report.friction_error < 1e-11);
  REQUIRE(trial.report.complementarity_error < 1e-11);
}

TEST_CASE("ABA forest layout and chain-level recovery match serial recovery") {
  ModelBuilder b;
  const Mat3 inertia = Vec3{.5, .8, 1.1}.asDiagonal();
  // Tree 0: floating forked tree with fixed branch
  const auto r0 = b.add_body("r0", 2, inertia, {{0, 0, 1}});
  const auto r0a = b.add_body("r0a", 1, inertia, {{.3, 0, 1}});
  const auto r0b = b.add_body("r0b", 1, inertia, {{-.3, 0, 1}});
  const auto r0f = b.add_body("r0f", 1, inertia, {{-.5, 0, 1}});
  b.add_joint(JointType::Revolute, r0, r0a, {{.15, 0, 0}}, {{-.15, 0, 0}});
  b.add_joint(JointType::Revolute, r0, r0b, {{-.15, 0, 0}}, {{.15, 0, 0}});
  b.add_joint(JointType::Fixed, r0b, r0f, {{-.1, 0, 0}}, {{.1, 0, 0}});
  // Tree 1: floating single-child chain (root is NOT a fork)
  const auto r1 = b.add_body("r1", 2, inertia, {{0, 2, 1}});
  const auto r1a = b.add_body("r1a", 1, inertia, {{.2, 2, 1}});
  const auto r1b = b.add_body("r1b", 1, inertia, {{.4, 2, 1}});
  b.add_joint(JointType::Revolute, r1, r1a, {{.1, 0, 0}}, {{-.1, 0, 0}});
  b.add_joint(JointType::Prismatic, r1a, r1b, {{.1, 0, 0}}, {{-.1, 0, 0}});
  // Tree 2: static-mounted chain
  const auto s0 = b.add_body("s0", 1, inertia, {{2, 0, 1}});
  const auto s1 = b.add_body("s1", 1, inertia, {{2.2, 0, 1}});
  b.add_joint(JointType::Revolute, 0, s0, {{2, 0, 1}}, {});
  b.add_joint(JointType::Revolute, s0, s1, {{.1, 0, 0}}, {{-.1, 0, 0}});
  const auto m = b.build();

  auto nodes = tree::plan(m);
  const auto levels = tree::chain_levels(nodes);
  const auto layout = tree::forest_layout(nodes);
  REQUIRE(layout.num_trees == 3);
  REQUIRE(layout.dofs == (6 + 2) + (6 + 2) + 2);
  REQUIRE(nodes[0].tree == -1);
  // Static-mounted subtrees are discovered before floating roots.
  REQUIRE(nodes[s0].tree == 0);
  REQUIRE(nodes[s1].tree == 0);
  REQUIRE(nodes[r0].tree == 1);
  REQUIRE(nodes[r0f].tree == 1);
  REQUIRE(nodes[r1].tree == 2);
  REQUIRE(nodes[r1b].tree == 2);
  REQUIRE(layout.tree_dof_offset[0] == 0);
  REQUIRE(layout.tree_dof_offset[1] == 2);
  REQUIRE(layout.tree_dof_offset[2] == 10);
  REQUIRE(layout.dof_node[0] == s0);
  REQUIRE(layout.dof_node[2] == r0);
  REQUIRE(layout.dof_node[10] == r1);

  const auto state = test_gpu::states(m, 3).back();
  const auto forces = test_gpu::forces(m, 3).back();
  const auto properties = packed::pack_model(m);
  const auto input = packed::pack_states(m, {&state, 1});
  const auto loads = packed::pack_forces(m, {&forces, 1});
  std::vector<double> out_a(input.size()), out_b(input.size());
  std::vector<tree::BodyWork> work_a(nodes.size()), work_b(nodes.size());
  const double beta_dt = .01 / Trial::dt;
  tree::Step sa{nodes.data(), properties.data(), int(nodes.size()), 1, 0,
                input.data(), loads.data(), out_a.data(), work_a.data(),
                Trial::dt, {.1, -.2, -9.81}, nullptr};
  tree::Step sb{nodes.data(), properties.data(), int(nodes.size()), 1, 0,
                input.data(), loads.data(), out_b.data(), work_b.data(),
                Trial::dt, {.1, -.2, -9.81}, nullptr};
  REQUIRE(sa.factor(beta_dt));
  sa.recover();
  for (int lvl = int(levels.size()) - 2; lvl >= 0; --lvl) {
    for (int k = levels[lvl]; k < levels[lvl + 1]; ++k) {
      REQUIRE(sb.factor_chain(nodes[k].chain, beta_dt));
    }
  }
  for (int lvl = 0; lvl < int(levels.size()) - 1; ++lvl) {
    for (int k = levels[lvl]; k < levels[lvl + 1]; ++k) {
      sb.recover_chain(nodes[k].chain);
    }
  }
  for (int i = 0; i < int(nodes.size()); ++i) {
    const auto va = work_a[i].velocity, vb = work_b[i].velocity;
    REQUIRE((va.angular - vb.angular).squared_norm() < 1e-28);
    REQUIRE((va.linear - vb.linear).squared_norm() < 1e-28);
  }
}
