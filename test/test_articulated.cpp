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
           gpu::ContactSolverOptions options = {}) {
    int count = static_cast<int>(contacts.size()), status = 0;
    impulses.resize(count);
    tree::Step step{
        nodes.data(), properties.data(), int(nodes.size()), 1,           0,
        input.data(), loads.data(),      output.data(),     work.data(), dt,
        gravity};
    return step.solve({contacts.data(), &count, &status, count}, options,
                      impulses.data(), report);
  }
};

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
  Eigen::MatrixXd inv = Eigen::MatrixXd::Zero(m.nv, m.nv);
  for (std::size_t i = 1; i < m.bodies.size(); ++i) {
    const auto &body = m.bodies[i];
    const int o = body.velocity_offset;
    inv.block<3, 3>(o, o) = body.inverse_inertia;
    inv.block<3, 3>(o + 3, o + 3) = Mat3::Identity() / body.mass;
    prediction.bodies[i] = packed::unpack_body(packed::predict(
        trial.properties[i], packed::pack_body(state.bodies[i]),
        packed::load_force(trial.loads.data(), m.bodies.size(), i),
        trial.gravity, Trial::dt));
  }
  auto v = maximal::velocities(m, prediction);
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
