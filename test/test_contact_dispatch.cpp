#include "examples/models/feet.hpp"
#include "rapide/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace rapide;
using Catch::Approx;

namespace {
SolverOptions options() {
  SolverOptions o;
  o.stabilization = ConstraintStabilization::Baumgarte;
  o.max_contact_iterations = 2000;
  return o;
}

Model pair_model(bool redundant = false) {
  ModelBuilder b;
  auto a = b.add_body("lower", 1, Mat3::Identity());
  auto c = b.add_body("upper", 3, Mat3::Identity(), {{0, 0, 1}});
  b.add_joint(JointType::Fixed, a, c, {{0, 0, 1}}, {});
  if (redundant) {
    b.add_joint(JointType::Fixed, a, c, {{0, 0, 1}}, {});
  }
  return b.build();
}

ContactCallback floor_contact(double mu) {
  return [=](const Model &, const State &s, double) {
    auto p = s.bodies[1].pose.position;
    return std::vector<HardContact>{{0, 1, p, Vec3::UnitZ(), p.z(), mu}};
  };
}
} // namespace

TEST_CASE("Elimination recovers the original joint and contact impulses") {
  const double mu = GENERATE(0., .6);
  auto config = options();
  config.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  Simulator reduced(pair_model(), config);
  config.contact_solver = MaximalContactSolver::DenseADMM;
  Simulator dense(pair_model(), config);
  reduced.set_contact_callback(floor_contact(mu));
  dense.set_contact_callback(floor_contact(mu));
  for (int k = 0; k < 3; ++k) {
    auto a = reduced.step(.001), b = dense.step(.001);
    REQUIRE(a.rank == 6);
    REQUIRE(a.contact.solver.eliminated_joints);
    REQUIRE_FALSE(a.contact.solver.dense_fallback);
    REQUIRE_FALSE(b.contact.solver.eliminated_joints);
    REQUIRE_FALSE(b.contact.solver.warm_started);
    REQUIRE(b.contact.solver.newton_attempts == 0);
    REQUIRE(a.contact.impulses(0) ==
            Approx(b.contact.impulses(0)).margin(1e-7));
    REQUIRE((a.constraint_impulses - b.constraint_impulses).norm() < 1e-7);
    REQUIRE(a.stabilization_error <= config.velocity_tolerance);
    REQUIRE(a.contact.solver.warm_started == (k > 0));
    if (k && mu) {
      REQUIRE(a.contact.iterations == 1);
      REQUIRE(a.contact.solver.sticking_prediction);
    }
  }
  reduced.set_state(reduced.state());
  REQUIRE_FALSE(reduced.step(.001).contact.solver.warm_started);
  reduced.set_contact_callback(floor_contact(mu));
  REQUIRE_FALSE(reduced.step(.001).contact.solver.warm_started);
}

TEST_CASE("Dependent joint rows select the coupled fallback") {
  Simulator sim(pair_model(true), options());
  sim.set_contact_callback(floor_contact(.6));
  auto result = sim.step(.001);
  REQUIRE(result.contact.solver.dense_fallback);
  REQUIRE_FALSE(result.contact.solver.eliminated_joints);
  REQUIRE(result.constraint_rows == 12);
  REQUIRE(result.rank == 6);
  REQUIRE(result.contact.impulses(0) == Approx(.03924).margin(1e-7));
}

TEST_CASE("A cold restart restores convergence after the first pass stalls") {
  auto config = options();
  config.contact_admm_penalty = 1e6;
  config.max_contact_iterations = 80;
  config.contact_warm_start = false;
  Simulator sim(pair_model(), config);
  sim.set_contact_callback(floor_contact(0));
  for (int i = 0; i < 2; ++i) {
    auto c = sim.step(.001).contact;
    REQUIRE_FALSE(c.solver.warm_started);
    REQUIRE(c.solver.restarts == 1);
    REQUIRE_FALSE(c.solver.dense_fallback);
    REQUIRE(c.iterations > config.max_contact_iterations);
    REQUIRE(c.impulses(0) == Approx(.03924).margin(1e-8));
  }
}

TEST_CASE("A sliding Newton correction is verified and limited to Coulomb") {
  auto config = options();
  config.contact_admm_penalty = 1000.;
  config.friction_model =
      GENERATE(FrictionModel::Coulomb, FrictionModel::ConvexCone);
  Simulator sim(pair_model(), config);
  sim.set_contact_callback(floor_contact(.5));
  auto forces = zero_forces(sim.model());
  forces[1].force.x() = 80;
  auto r = sim.step(.001, forces);
  const auto &c = r.contact;
  REQUIRE(c.solver.eliminated_joints);
  if (config.friction_model == FrictionModel::Coulomb) {
    REQUIRE(c.solver.newton_corrections == 1);
    REQUIRE(c.iterations == 26);
    REQUIRE(c.impulses(0) == Approx(.03924).margin(1e-7));
  } else {
    REQUIRE(c.solver.newton_attempts == 0);
  }
  REQUIRE(c.friction_error <= config.friction_tolerance);
  REQUIRE(r.stabilization_error <= config.velocity_tolerance);
}

TEST_CASE(
    "Effort bounds hold, release and fall back with a separate armature") {
  ModelBuilder b;
  auto id = b.add_body("slider", 1, Mat3::Identity());
  auto rail = b.add_joint(JointType::Prismatic, 0, id);
  auto config = options();
  config.drive_limit_passes = GENERATE(0, 4);
  Simulator sim(b.build(), config);
  sim.gravity.z() = -10;
  sim.set_contact_callback(floor_contact(.6));
  sim.set_joint_drive(rail, 100, 5, -1, 0, .05, 2);
  const auto a = sim.step(.01);
  REQUIRE(a.contact.solver.dense_fallback == (config.drive_limit_passes == 0));
  REQUIRE(a.contact.solver.drive_solves == 2);
  REQUIRE(a.drive_impulses(0) == Approx(-.02).margin(1e-7));
  REQUIRE(a.contact.impulses(0) == Approx(.12).margin(1e-7));
  const auto next = sim.step(.01);
  if (config.drive_limit_passes) {
    REQUIRE(next.contact.solver.drive_solves == 1);
    REQUIRE(next.contact.solver.saturated_drives == 1);
  }
  sim.set_joint_drive(rail, 100, 5, 0, 0, .05, 2);
  const auto released = sim.step(.01);
  REQUIRE(released.contact.solver.saturated_drives == 0);
  REQUIRE(released.drive_impulses(0) == Approx(0.).margin(1e-7));
  REQUIRE(released.contact.impulses(0) == Approx(.1).margin(1e-7));
}

TEST_CASE("The historical H1 grazing impact fits a single ADMM budget") {
  auto model = examples::robot_model("h1");
  const auto feet = examples::robot_feet("h1");
  constexpr int world = 5768;
  model.initial_state = examples::foot_start(model, feet, true, world);
  for (size_t j = 1; j < model.bodies.size(); ++j) {
    model.initial_state.bodies[j].pose.position.z() +=
        .0002 * (world / 8) / 4096;
  }
  auto config = options();
  config.contact_margin = .001;
  config.contact_admm_penalty = .03;
  config.position_tolerance = 1e-8;
  config.baumgarte_joint_factor = .2;
  Simulator sim(model, config);
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> contacts;
    for (const auto &sphere : feet.spheres) {
      Vec3 p = world_point(m, s, sphere.body, sphere.center);
      p.z() -= sphere.radius;
      if (p.z() <= margin) {
        contacts.push_back({0, sphere.body, p, Vec3::UnitZ(), p.z(), .6});
      }
    }
    return contacts;
  });
  for (int i = 0; i < 9; ++i) {
    sim.step(.001);
  }
  auto c = sim.step(.001).contact;
  REQUIRE(c.solver.eliminated_joints);
  REQUIRE(c.iterations <= config.max_contact_iterations);
  REQUIRE(c.solver.newton_corrections > 0);
  REQUIRE(c.solver.restarts == 0);
  REQUIRE_FALSE(c.solver.dense_fallback);
  REQUIRE(c.friction_error <= config.friction_tolerance);
}

TEST_CASE("Rejection after the velocity solve preserves the last held set") {
  ModelBuilder b;
  auto id = b.add_body("slider", 1, Mat3::Identity());
  auto rail = b.add_joint(JointType::Prismatic, 0, id);
  Simulator sim(b.build(), options());
  int queries = 0;
  bool reject = false;
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    if (reject && ++queries == 2) {
      throw std::runtime_error("late geometry failure");
    }
    return floor_contact(.6)(m, s, margin);
  });
  sim.set_joint_drive(rail, 100, 5, -1, 0, .05, 2);
  auto first = sim.step(.01);
  REQUIRE(first.contact.solver.saturated_drives == 1);
  sim.set_joint_drive(rail, 100, 5, 0, 0, .05, 2);
  reject = true;
  REQUIRE_THROWS_AS(sim.step(.01), std::runtime_error);
  REQUIRE(queries == 2);
  REQUIRE(sim.time() == .01);
  REQUIRE(sim.report().contact.solver.saturated_drives == 1);
  reject = false;
  sim.set_joint_drive(rail, 100, 5, -1, 0, .05, 2);
  auto resumed = sim.step(.01);
  REQUIRE(resumed.contact.solver.drive_solves == 1);
  REQUIRE(resumed.contact.solver.warm_started);
}

TEST_CASE("Wide sliding sets can use a late Newton correction") {
  auto config = options();
  config.contact_admm_penalty = 1e8;
  Simulator sim(pair_model(), config);
  sim.set_contact_callback([](const Model &, const State &s, double) {
    const Vec3 p = s.bodies[1].pose.position;
    return std::vector<HardContact>(12, {0, 1, p, Vec3::UnitZ(), p.z(), .5});
  });
  auto f = zero_forces(sim.model());
  f[1].force.x() = 80;
  auto c = sim.step(.001, f).contact;
  REQUIRE(c.solver.eliminated_joints);
  REQUIRE(c.solver.newton_corrections > 0);
  REQUIRE(c.iterations >= 201);
  REQUIRE(c.impulses.sum() == Approx(.03924).margin(1e-7));
  REQUIRE(c.friction_error <= config.friction_tolerance);
}

TEST_CASE("Contact dispatch rejects invalid options") {
  auto config = options();
  config.drive_limit_passes = -1;
  REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
  config = options();
  config.drive_limit_penalty = 0;
  REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
  config = options();
  config.contact_solver = static_cast<MaximalContactSolver>(-1);
  REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
}
