#include "examples/foot_ground.hpp"
#include "examples/models/feet.hpp"
#include "examples/models/four_bar.hpp"
#include "examples/models/policy.hpp"
#include "rapide/maximal/backend.hpp"
#include <chrono>
#include <iostream>
#include "rapide/gpu/articulated_plan.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/admm.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/maximal/state.hpp"
#include <algorithm>
#include <array>
#include <span>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cuda_runtime_api.h>
#include <limits>
#include <utility>

using namespace rapide;

namespace {
void checked(cudaError_t code) {
  if (code != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(code));
  }
}

template <class T> struct Device {
  T *data = nullptr;

  explicit Device(std::size_t n) {
    checked(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)));
  }

  ~Device() { cudaFree(data); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  void upload(const std::vector<T> &values) {
    checked(cudaMemcpy(data, values.data(), values.size() * sizeof(T),
                       cudaMemcpyHostToDevice));
  }
};

struct Contacts {
  int worlds, capacity;
  std::vector<gpu::DeviceContact> host;
  std::vector<int> counts, status;
  Device<gpu::DeviceContact> data;
  Device<int> d_counts, d_status;

  Contacts(int w, int c)
      : worlds(w), capacity(c), host(w * c), counts(w), status(w), data(w * c),
        d_counts(w), d_status(w) {}

  gpu::DeviceContactBatch upload() {
    data.upload(host);
    d_counts.upload(counts);
    d_status.upload(status);
    return {data.data, d_counts.data, d_status.data, capacity};
  }

  void set(int world, int index, const HardContact &c) {
    host[world * capacity + index] = {
        c.body_a,
        c.body_b,
        {c.point.x(), c.point.y(), c.point.z()},
        {c.normal.x(), c.normal.y(), c.normal.z()},
        c.gap,
        c.friction};
  }
};

State reference(const Model &model, State state, const Forces &forces,
                const std::vector<HardContact> &contacts, double dt,
                gpu::ContactSolverOptions config,
                Vec3 gravity = {0, 0, -9.81}) {
  const auto joints = maximal::assemble_constraints(model, state);
  const auto cs = maximal::assemble_contacts(
      model, state,
      [&](const Model &, const State &, double) { return contacts; }, 1e6);
  bool cones = false;
  for (const auto &c : contacts) {
    cones |= c.friction > 0;
  }
  const int nb = joints.jacobian.rows(), nc = contacts.size(),
            n = nb + (cones ? 3 : 1) * nc;
  Eigen::MatrixXd j(n, model.nv),
      inverse = Eigen::MatrixXd::Zero(model.nv, model.nv);
  Eigen::VectorXd velocity = maximal::velocities(model, state), rhs(n),
                  mu(cones ? nc : 0);
  for (std::size_t i = 0; i < model.bodies.size(); ++i) {
    const auto &body = model.bodies[i];
    if (!body.dynamic()) {
      continue;
    }
    const auto &s = state.bodies[i];
    const int o = body.velocity_offset;
    velocity.segment<3>(o) +=
        dt * body.inverse_inertia *
        (s.pose.orientation.conjugate() * forces[i].torque -
         s.omega.cross(body.inertia * s.omega));
    velocity.segment<3>(o + 3) += dt * (gravity + forces[i].force / body.mass);
    inverse.block<3, 3>(o, o) = body.inverse_inertia;
    inverse.block<3, 3>(o + 3, o + 3) = Mat3::Identity() / body.mass;
  }
  j.topRows(nb) = joints.jacobian;
  rhs.head(nb) = -joints.jacobian * velocity -
                 config.joint_baumgarte / dt * joints.residual;
  for (int i = 0; i < nc; ++i) {
    const int o = nb + (cones ? 3 : 1) * i;
    j.row(o) = cs.jacobian.row(i);
    const double gap = contacts[i].gap;
    rhs(o) =
        -(j.row(o) * velocity)(0) -
        (config.contact_baumgarte * std::min(gap + config.position_slop, 0.) +
         std::max(gap - config.position_slop, 0.)) /
            dt;
    if (cones) {
      j.middleRows(o + 1, 2) = cs.tangent_jacobian.middleRows(2 * i, 2);
      rhs.segment<2>(o + 1) = -j.middleRows(o + 1, 2) * velocity;
      mu(i) = contacts[i].friction;
    }
  }
  if (n) {
    SolverOptions options;
    options.position_tolerance = options.orientation_tolerance =
        options.velocity_tolerance = 10 * config.tolerance;
    options.contact_tolerance = options.friction_tolerance = config.tolerance;
    options.contact_admm_penalty = config.penalty;
    options.max_contact_iterations = config.max_iterations;
    options.friction_model =
        config.friction_model == gpu::ContactFrictionModel::Coulomb
            ? FrictionModel::Coulomb
            : FrictionModel::ConvexCone;
    const auto solution =
        maximal::solve_contact_admm(j * inverse * j.transpose(), rhs, nb,
                                    options, mu, config.impulse_tolerance);
    velocity += inverse * j.transpose() * solution.impulses;
  }
  maximal::set_velocities(model, state, velocity);
  maximal::retract(model, state, dt * velocity);
  return state;
}

// Check a frictional step against the equations of motion alone, for cases
// where a reference solver would stall. Bodies start without spin and all
// gaps are zero. Impulses come from the report, velocities from the state.
void check_step(const Model &model, const State &before, const State &after,
                const std::vector<HardContact> &contacts,
                const gpu::ContactSolveReport &report, double dt,
                double joint_baumgarte, double tolerance) {
  const auto joints = maximal::assemble_constraints(model, before);
  const auto cs = maximal::assemble_contacts(
      model, before,
      [&](const Model &, const State &, double) { return contacts; }, 1e6);
  const int nb = joints.jacobian.rows(), nc = contacts.size();
  REQUIRE(report.rows == nb + 3 * nc);
  const Eigen::VectorXd velocity = maximal::velocities(model, after);
  Eigen::VectorXd momentum = velocity - maximal::velocities(model, before);
  for (const auto &body : model.bodies) {
    if (body.dynamic()) {
      const int o = body.velocity_offset;
      momentum(o + 5) += 9.81 * dt;
      momentum.segment<3>(o) = body.inertia * momentum.segment<3>(o);
      momentum.segment<3>(o + 3) *= body.mass;
    }
  }
  const Eigen::Map<const Eigen::VectorXd> impulses(report.impulses, report.rows);
  momentum -= joints.jacobian.transpose() * impulses.head(nb);
  REQUIRE((joints.jacobian * velocity + joint_baumgarte / dt * joints.residual)
              .lpNorm<Eigen::Infinity>() < tolerance);
  for (int i = 0; i < nc; ++i) {
    // The GPU and CPU choose different tangents for the same normal.
    const Vec3 n = contacts[i].normal;
    Mat3 frame;
    frame.col(0) = n;
    frame.col(1) = (std::abs(n.z()) < .9 ? Vec3{0, 0, 1} : Vec3{0, 1, 0})
                       .cross(n)
                       .normalized();
    frame.col(2) = n.cross(frame.col(1));
    const Vec3 p =
        cs.frames[i].transpose() * frame * impulses.segment<3>(nb + 3 * i);
    momentum -= cs.jacobian.row(i).transpose() * p.x() +
                cs.tangent_jacobian.middleRows(2 * i, 2).transpose() * p.tail<2>();
    const double normal = cs.jacobian.row(i) * velocity;
    const Eigen::Vector2d slip = cs.tangent_jacobian.middleRows(2 * i, 2) * velocity;
    const double limit = contacts[i].friction * p.x();
    REQUIRE(normal > -tolerance);
    REQUIRE(p.x() > -tolerance);
    REQUIRE(std::abs(normal * p.x()) < tolerance);
    REQUIRE(p.tail<2>().norm() < limit + tolerance);
    // Friction dissipates at the full Coulomb rate wherever the point slips.
    REQUIRE(std::abs(p.tail<2>().dot(slip) + limit * slip.norm()) < tolerance);
  }
  REQUIRE(momentum.lpNorm<Eigen::Infinity>() < tolerance);
}

void compare(const State &a, const State &b, double tolerance = 3e-7) {
  REQUIRE(a.bodies.size() == b.bodies.size());
  for (std::size_t i = 0; i < a.bodies.size(); ++i) {
    REQUIRE((a.bodies[i].pose.position - b.bodies[i].pose.position).norm() <
            tolerance);
    REQUIRE(a.bodies[i].pose.orientation.angularDistance(
                b.bodies[i].pose.orientation) < tolerance);
    REQUIRE((a.bodies[i].omega - b.bodies[i].omega).norm() < tolerance);
    REQUIRE((a.bodies[i].velocity - b.bodies[i].velocity).norm() < tolerance);
  }
}

void valid(const gpu::ContactSolveReport &r, gpu::ContactSolverOptions o) {
  REQUIRE(r.iterations > 0);
  REQUIRE(r.primal_error <= o.impulse_tolerance);
  REQUIRE(r.dual_error <= o.tolerance);
  REQUIRE(r.feasibility_error <= o.tolerance);
  REQUIRE(r.complementarity_error <= o.tolerance);
  REQUIRE(r.friction_error <= o.tolerance);
}
} // namespace

TEST_CASE(
    "GPU ADMM Baumgarte is one-sided with a speculative gap and dead zone") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 2, Mat3::Identity());
  const auto model = builder.build();
  constexpr int worlds = 129;
  for (double beta : {0., .2, 1.}) {
    gpu::BatchSimulator batch(model, worlds);
    auto states = std::vector<State>(worlds, model.initial_state);
    Contacts contacts(worlds, 1);
    gpu::ContactSolverOptions options;
    options.contact_baumgarte = beta;
    options.tolerance = options.impulse_tolerance = 1e-9;
    options.position_slop = 1e-6;
    for (int w = 0; w < worlds; ++w) {
      const double gap = std::array{-.02, -.5e-6, .5e-6, .02}[w % 4];
      states[w].bodies[body].pose.position.z() = gap;
      states[w].bodies[body].velocity.z() = w % 5 == 0 ? 2 : -.5;
      contacts.counts[w] = w % 7 == 0 ? 0 : 1;
      contacts.set(w, 0, {0, body, {0, 0, gap}, Vec3::UnitZ(), gap, 0});
    }
    batch.set_states(states);
    batch.step_with_contacts(.01, contacts.upload(), options, Vec3::Zero());
    const auto actual = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      const double gap = states[w].bodies[body].pose.position.z();
      const double bias = (beta * std::min(gap + options.position_slop, 0.) +
                           std::max(gap - options.position_slop, 0.)) /
                          .01;
      const double initial = states[w].bodies[body].velocity.z();
      const double v = contacts.counts[w] ? std::max(initial, -bias) : initial;
      REQUIRE(std::abs(actual[w].bodies[body].velocity.z() - v) < 1e-8);
      REQUIRE(std::abs(actual[w].bodies[body].pose.position.z() - gap -
                       .01 * v) < 1e-10);
      valid(reports[w], options);
      REQUIRE(reports[w].impulses[0] >= 0);
    }
  }
}

TEST_CASE(
    "GPU ADMM couples redundant joints and contact cones beyond 32 rows") {
  ModelBuilder builder;
  const auto mount = builder.add_body("mount", 2, Mat3::Identity());
  const auto box =
      builder.add_body("box", 1.5, Vec3{.3, .4, .5}.asDiagonal(), {{0, 0, .5}});
  builder.add_joint(JointType::Fixed, 0, mount);
  builder.add_joint(JointType::Fixed, 0, mount);
  const auto model = builder.build();
  constexpr int worlds = 17, capacity = 8;
  for (auto mode : {gpu::ContactFrictionModel::Coulomb,
                    gpu::ContactFrictionModel::ConvexCone}) {
    gpu::BatchSimulator batch(model, worlds);
    Contacts contacts(worlds, capacity);
    auto initial = std::vector<State>(worlds, model.initial_state);
    auto forces = std::vector<Forces>(worlds, zero_forces(model));
    std::vector<State> expected;
    gpu::ContactSolverOptions options;
    options.friction_model = mode;
    options.contact_baumgarte = .2;
    options.max_iterations = 10000;
    for (int w = 0; w < worlds; ++w) {
      initial[w].bodies[box].velocity = {w % 2 ? 2. : .001, .01, -.3};
      forces[w][mount].force = {.1, .2, -1};
      forces[w][box].torque = {.01, -.02, .03};
      std::vector<HardContact> cs;
      for (int i = 0; i < capacity; ++i) {
        const double mu = w % 3 == 0 ? 0. : .4;
        cs.push_back({mount,
                      box,
                      {i % 2 ? .25 : -.25, i % 4 < 2 ? .25 : -.25, 0},
                      Vec3::UnitZ(),
                      -.01,
                      mu});
        contacts.set(w, i, cs.back());
      }
      contacts.counts[w] = capacity;
      expected.push_back(
          reference(model, initial[w], forces[w], cs, .005, options));
    }
    batch.set_states(initial);
    batch.set_forces(forces);
    batch.step_with_contacts(.005, contacts.upload(), options);
    const auto actual = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      compare(actual[w], expected[w]);
      valid(reports[w], options);
      REQUIRE(reports[w].rows == (w % 3 == 0 ? 20 : 36));
      REQUIRE(batch.joint_reports()[w].rank == -1);
    }
  }
}

TEST_CASE("GPU Coulomb sliding and resting trajectories match CPU ADMM") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("body", 2, Mat3::Identity(), {{0, 0, .02}});
  const auto model = builder.build();
  constexpr int worlds = 9;
  gpu::BatchSimulator batch(model, worlds);
  std::vector<State> expected(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    expected[w].bodies[body].velocity = {.5 + .1 * w, 0, -.2};
  }
  batch.set_states(expected);
  Contacts contacts(worlds, 1);
  gpu::ContactSolverOptions options;
  options.contact_baumgarte = .2;
  for (int step = 0; step < 120; ++step) {
    for (int w = 0; w < worlds; ++w) {
      const auto point = expected[w].bodies[body].pose.position;
      HardContact c{
          0, body, point, Vec3::UnitZ(), point.z(), w % 3 == 0 ? 0. : .4};
      contacts.counts[w] = 1;
      contacts.set(w, 0, c);
      expected[w] =
          reference(model, expected[w], zero_forces(model), {c}, .005, options);
    }
    batch.step_with_contacts(.005, contacts.upload(), options);
  }
  const auto actual = batch.states();
  const auto reports = batch.contact_reports();
  for (int w = 0; w < worlds; ++w) {
    compare(actual[w], expected[w], 1e-6);
    valid(reports[w], options);
    REQUIRE(actual[w].bodies[body].pose.position.z() > -2e-8);
    REQUIRE(std::abs(actual[w].bodies[body].velocity.z()) < 1e-7);
    if (w % 3) {
      REQUIRE(std::abs(actual[w].bodies[body].velocity.x()) < 1e-7);
    }
  }
}

TEST_CASE(
    "GPU contact failures roll back the whole batch and its diagnostics") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 3);
  Contacts contacts(3, 1);
  for (int w = 0; w < 3; ++w) {
    contacts.counts[w] = 1;
    contacts.set(w, 0, {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, 0});
  }
  batch.step_with_contacts(.01, contacts.upload());
  const auto before = batch.states();
  const auto reports = batch.contact_reports();
  const double time = batch.time();
  for (int kind = 0; kind < 5; ++kind) {
    auto saved = contacts.host[2];
    contacts.status[2] = kind == 0 ? 1 : 0;
    contacts.counts[2] = kind == 1 ? 2 : 1;
    if (kind == 2) {
      contacts.host[2].normal.z = std::numeric_limits<double>::quiet_NaN();
    }
    if (kind == 3) {
      contacts.host[2].b = 99;
    }
    gpu::ContactSolverOptions options;
    if (kind == 4) {
      options.max_iterations = 1;
      options.fallback_tolerance = 0;
      contacts.host[2].gap = -.1;
    }
    REQUIRE_THROWS_AS(batch.step_with_contacts(.01, contacts.upload(), options),
                      std::runtime_error);
    REQUIRE(batch.time() == time);
    const auto actual = batch.states();
    const auto after = batch.contact_reports();
    for (int w = 0; w < 3; ++w) {
      compare(actual[w], before[w], 1e-15);
      REQUIRE(after[w].iterations == reports[w].iterations);
      REQUIRE(after[w].impulses[0] == reports[w].impulses[0]);
    }
    contacts.host[2] = saved;
    contacts.status[2] = 0;
    contacts.counts[2] = 1;
  }
  batch.step_with_contacts(.01, contacts.upload());
  REQUIRE(batch.time() > time);
}

TEST_CASE("GPU ADMM routes changing active rows across the warp boundary") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  const auto model = builder.build();
  constexpr std::array rows{0, 1, 8, 9, 16, 17, 24, 25, 31, 32, 33,
                            gpu::max_constraint_rows};
  constexpr int worlds = rows.size();
  gpu::BatchSimulator batch(model, worlds);
  Contacts contacts(worlds, rows.back() + 1);
  gpu::ContactSolverOptions options;
  for (int step = 0; step < worlds; ++step) {
    const auto before = batch.states();
    for (int w = 0; w < worlds; ++w) {
      contacts.counts[w] = rows[(w + step) % worlds];
      for (int i = 0; i < contacts.counts[w]; ++i) {
        contacts.set(w, i, {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, 0});
      }
    }
    constexpr double dt = .005;
    batch.step_with_contacts(dt, contacts.upload(), options);
    const auto after = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      const auto &r = reports[w];
      valid(r, options);
      REQUIRE(r.status == 0);
      REQUIRE(r.rows == contacts.counts[w]);
      const double free_speed = before[w].bodies[body].velocity.z() - 9.81 * dt;
      const double expected = r.rows ? 0. : free_speed;
      REQUIRE(std::abs(after[w].bodies[body].velocity.z() - expected) < 1e-7);
      double impulse = 0;
      for (int i = 0; i < gpu::max_constraint_rows; ++i) {
        if (i < r.rows) {
          REQUIRE(r.impulses[i] >= 0);
          impulse += r.impulses[i];
        } else {
          REQUIRE(r.impulses[i] == 0);
        }
      }
      REQUIRE(std::abs(impulse - (expected - free_speed)) < 1e-7);
    }
  }
  const double time = batch.time();
  contacts.counts[0] = rows.back() + 1;
  contacts.set(0, rows.back(), {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, 0});
  REQUIRE_THROWS_WITH(batch.step_with_contacts(.005, contacts.upload(), options),
                      Catch::Matchers::ContainsSubstring("world=0, status=1"));
  REQUIRE(batch.time() == time);
}

TEST_CASE("GPU sticking predictor seeds only admissible solutions") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 3);
  Contacts contacts(3, 1);
  auto initial = std::vector<State>(3, model.initial_state);
  // Sticking, sliding, and separating respectively.
  initial[0].bodies[body].velocity = {.1, 0, -1};
  initial[1].bodies[body].velocity = {2, 0, -1};
  initial[2].bodies[body].velocity = {0, 0, 1};
  for (int w = 0; w < 3; ++w) {
    contacts.counts[w] = 1;
    contacts.set(w, 0, {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, .5});
  }
  batch.set_states(initial);
  gpu::ContactSolverOptions options;
  options.sticking_predictor = true;
  batch.step_with_contacts(.01, contacts.upload(), options, Vec3::Zero());
  const auto states = batch.states();
  const auto reports = batch.contact_reports();
  for (const auto &r : reports) {
    valid(r, options);
  }
  REQUIRE(reports[0].iterations == 1);
  REQUIRE(states[0].bodies[body].velocity.norm() < 1e-7);
  const Vec3 sliding{1.5, 0, 0};
  REQUIRE((states[1].bodies[body].velocity - sliding).norm() < 1e-7);
  REQUIRE((states[2].bodies[body].velocity - Vec3::UnitZ()).norm() < 1e-7);
}

TEST_CASE("GPU contact warm starts recheck contacts and honor rollback") {
  ModelBuilder builder;
  const auto body = builder.add_body("body", 1, Mat3::Identity());
  const auto model = builder.build();
  for (int scenario : {0, 1, 2}) {
    const double mu = scenario == 0 ? 0. : .6;
    const double speed = scenario == 2 ? .2 : 0.;
    Contacts contacts(1, 1);
    contacts.counts[0] = 1;
    contacts.set(0, 0, {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, mu});
    gpu::BatchSimulator batch(model, 1);
    auto initial = model.initial_state;
    initial.bodies[body].velocity.x() = speed;
    batch.set_states(std::vector<State>{initial});
    gpu::ContactSolverOptions options;
    REQUIRE(options.warm_start);
    options.tolerance = options.impulse_tolerance = 1e-11;
    batch.step_with_contacts(.005, contacts.upload(), options);
    const auto cold = batch.contact_reports()[0];
    valid(cold, options);
    REQUIRE(cold.iterations > 1);

    // Keep the contact through the center of mass as the body slides.
    const auto center = batch.states()[0].bodies[body].pose.position;
    contacts.set(0, 0, {0, body, center, Vec3::UnitZ(), 0, mu});
    options.max_iterations = 1;
    options.tolerance = options.impulse_tolerance = 1e-8;
    options.fallback_tolerance = 0;
    REQUIRE_THROWS_AS(batch.step_with_contacts(.005, contacts.upload(), options,
                                               Vec3{0, 0, -20}),
                      std::runtime_error);
    REQUIRE(batch.contact_reports()[0].impulses[0] == cold.impulses[0]);
    options.warm_start = false;
    REQUIRE_THROWS_AS(batch.step_with_contacts(.005, contacts.upload(), options),
                      std::runtime_error);
    options.warm_start = true;
    batch.step_with_contacts(.005, contacts.upload(), options);
    const auto warm = batch.contact_reports()[0];
    valid(warm, options);
    REQUIRE(warm.iterations == 1);
    REQUIRE(std::abs(warm.impulses[0] - .005 * 9.81) < 1e-8);

    const double expected = std::max(0., speed - 2 * mu * .005 * 9.81);
    REQUIRE(std::abs(batch.states()[0].bodies[body].velocity.x() - expected) <
            1e-8);

    // A small load change passes the warm-start screen but still requires
    // a factorization and further iterations to satisfy the current problem.
    const auto next_center = batch.states()[0].bodies[body].pose.position;
    contacts.set(0, 0, {0, body, next_center, Vec3::UnitZ(), 0, mu});
    options.max_iterations = 2000;
    batch.step_with_contacts(.005, contacts.upload(), options, {0, 0, -9.82});
    const auto changed = batch.contact_reports()[0];
    valid(changed, options);
    REQUIRE(changed.iterations > 1);
    REQUIRE(std::abs(changed.impulses[0] - .005 * 9.82) < 3e-8);

    // Same layout, but the surface is now separating.
    const auto moved = batch.states()[0].bodies[body].pose.position;
    contacts.set(0, 0, {0, body, moved, Vec3::UnitZ(), .05, mu});
    batch.step_with_contacts(.005, contacts.upload(), options);
    const auto separated = batch.contact_reports()[0];
    valid(separated, options);
    REQUIRE(separated.impulses[0] == 0);
    REQUIRE(std::abs(batch.states()[0].bodies[body].velocity.z() +
                     .005 * 9.81) < 1e-8);
  }
}

TEST_CASE(
    "GPU joint elimination matches CPU for sticking, sliding and flight") {
  ModelBuilder builder;
  for (int i = 0; i < 7; ++i) {
    const int a =
        builder.add_body("a" + std::to_string(i), 2, Mat3::Identity());
    const int b =
        builder.add_body("b" + std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Fixed, a, b);
  }
  const auto model = builder.build();
  constexpr int worlds = 4;
  Contacts contacts(worlds, 2);
  auto states = std::vector<State>(worlds, model.initial_state);
  std::vector<State> expected;
  gpu::ContactSolverOptions options;
  for (int w = 0; w < worlds; ++w) {
    states[w].bodies[1].velocity = {w == 2 ? 2. : .01, 0, -.3};
    std::vector<HardContact> cs;
    for (int j = 0; j < std::min(w, 2); ++j) {
      cs.push_back(
          {0, 2, {.1, j ? .2 : -.2, 0}, Vec3::UnitZ(), 0, w == 3 ? 0. : .6});
      contacts.set(w, j, cs.back());
    }
    contacts.counts[w] = cs.size();
    expected.push_back(
        reference(model, states[w], zero_forces(model), cs, .001, options));
  }
  const auto input = contacts.upload();
  gpu::JointSolverOptions config;
  config.profile = true;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  for (bool reduce : {true, false}) {
    options.eliminate_joints = reduce;
    batch.set_states(states);
    batch.step_with_contacts(.001, input, options);
    const auto actual = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].eliminated_joints == reduce);
      valid(reports[w], options);
      compare(actual[w], expected[w]);
    }
    const double time = batch.time();
    const auto timing = batch.timings();
    auto reject = options;
    reject.max_iterations = 1;
    reject.tolerance = reject.impulse_tolerance = 1e-14;
    reject.fallback_tolerance = 0;
    REQUIRE_THROWS_AS(batch.step_with_contacts(.001, input, reject),
                      std::runtime_error);
    REQUIRE(batch.time() == time);
    REQUIRE(batch.timings().matrix_ms == timing.matrix_ms);
    REQUIRE(batch.contact_reports()[1].iterations == reports[1].iterations);
    compare(batch.states()[1], actual[1]);
  }
}

TEST_CASE("GPU joint elimination handles a dense wave and its empty tail") {
  // All rows share a moving body. The first pivot exceeds the prefetched
  // group and the last has no updates. The two packed triangles have 630
  // and 1,275 coefficients, exercising both sides of the recovery cache.
  const int links = GENERATE(7, 10);
  ModelBuilder builder;
  const auto hub = builder.add_body("hub", 2, Mat3::Identity());
  for (int i = 0; i < links; ++i) {
    const auto link = builder.add_body("link" + std::to_string(i), 1 + .1 * i,
                                       Mat3::Identity());
    const Pose frame{{.1 * i, .2, -.1},
                     rotation_increment(Vec3{.1, .02 * i, .3})};
    builder.add_joint(JointType::Revolute, hub, link, frame, frame);
  }
  const auto model = builder.build();
  auto state = model.initial_state;
  state.bodies[hub].velocity = {.01, -.02, -.15};
  state.bodies.back().omega = {.02, -.03, .04};
  const HardContact point{0, hub, {.1, -.1, 0.}, Vec3::UnitZ(), 0., .6};
  const auto expected =
      reference(model, state, zero_forces(model), {point}, .001, {});
  Contacts contacts(1, 1);
  contacts.set(0, 0, point);
  contacts.counts[0] = 1;
  gpu::BatchSimulator batch(model, 1);
  batch.set_states(std::array{state});
  batch.step_with_contacts(.001, contacts.upload());
  const auto report = batch.contact_reports()[0];
  REQUIRE(report.eliminated_joints);
  valid(report, {});
  compare(batch.states()[0], expected);
}

TEST_CASE("GPU grouped joint steps alternate with contact steps") {
  const bool chain = GENERATE(false, true);
  ModelBuilder builder;
  const auto hub = builder.add_body("hub", 2, Mat3::Identity());
  // Eight hinges in a chain exceed the 256-entry threshold. Exercise
  // switching the same Jacobian buffer between both layouts.
  auto parent = hub;
  for (int i = 0; i < (chain ? 8 : 7); ++i) {
    const auto link = builder.add_body(std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Revolute, parent, link);
    if (chain) {
      parent = link;
    }
  }
  const auto model = builder.build();
  constexpr int worlds = 4099;
  gpu::JointSolverOptions options;
  options.solver = gpu::JointSolver::MixedDirect;
  gpu::BatchSimulator batch(model, worlds, 0, options);
  Contacts contacts(worlds, 1);
  const HardContact point{0, hub, Vec3::Zero(), Vec3::UnitZ(), 0., .6};
  contacts.set(worlds - 1, 0, point);
  contacts.counts.back() = 1;
  auto states = std::vector<State>(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    states[w].bodies[hub].velocity = {.001 * w, 0., -.15};
    if (chain) {
      states[w].bodies[parent].omega = {.2, -.3, .001 * w};
    }
  }
  batch.set_states(states);
  const auto forces = zero_forces(model);
  for (int k = 0; k < 3; ++k) {
    if (k == 1) {
      batch.step_with_contacts(.001, contacts.upload());
      REQUIRE(batch.contact_reports().back().eliminated_joints);
    } else {
      batch.step(.001);
    }
    const auto actual = batch.states();
    for (int w : {0, 1023, 1024, 2047, 2048, 4095, 4096, worlds - 1}) {
      CAPTURE(k, w);
      std::vector<HardContact> active;
      if (k == 1 && w == worlds - 1) {
        active.push_back(point);
      }
      states[w] = reference(model, states[w], forces, active, .001, {});
      compare(actual[w], states[w]);
    }
  }
}

TEST_CASE("GPU contact groups preserve warm starts and roll back a reused slot") {
  // A partial group after two rounds of stream-local scratch reuse. Exercise
  // both the reduced solver and full ADMM on the same allocation.
  constexpr int worlds = 8195;
  ModelBuilder builder;
  const auto hub = builder.add_body("hub", 2, Mat3::Identity());
  auto parent = hub;
  for (int i = 0; i < 7; ++i) {
    const auto link = builder.add_body(std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Revolute, parent, link);
    parent = link;
  }
  const auto model = builder.build();
  gpu::JointSolverOptions config;
  config.profile = true;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  Contacts contacts(worlds, 1);
  const HardContact point{0, hub, Vec3::Zero(), Vec3::UnitZ(), 0., .6};
  const int active[] = {1, 513, 1025, 2049, 4097, 8194};
  for (int w : active) {
    contacts.counts[w] = 1;
    contacts.set(w, 0, point);
  }
  batch.step_with_contacts(.001, contacts.upload());
  const auto before = batch.states();
  const auto reports = batch.contact_reports();
  const auto joints = batch.joint_reports();
  REQUIRE(batch.timings().matrix_ms > 0);
  for (int w : active) {
    CAPTURE(w);
    valid(reports[w], {});
    REQUIRE(reports[w].eliminated_joints);
    REQUIRE(reports[w].impulses[35] > 0);
    REQUIRE(reports[w - 1].contacts == 0);
    REQUIRE(joints[w].iterations == reports[w].iterations);
    REQUIRE(joints[w].stabilization_error == reports[w].feasibility_error);
    for (int j = 0; j < gpu::max_joint_rows; ++j) {
      REQUIRE(joints[w].impulses[j] == (j < 35 ? reports[w].impulses[j] : 0.));
    }
  }
  // A later, valid group on the same stream must not clear this failure.
  contacts.status[1537] = 1;
  REQUIRE_THROWS_WITH(batch.step_with_contacts(.001, contacts.upload()),
                      Catch::Matchers::ContainsSubstring("world=1537, status=1"));
  REQUIRE(batch.time() == .001);
  const auto after = batch.states();
  const auto retained = batch.contact_reports();
  for (int w : active) {
    compare(after[w], before[w], 1e-14);
    REQUIRE(retained[w].impulses[35] == reports[w].impulses[35]);
  }
  contacts.status[1537] = 0;
  batch.step_with_contacts(.001, contacts.upload());
  const auto warm = batch.contact_reports();
  for (int w : active) {
    valid(warm[w], {});
    REQUIRE(warm[w].impulses[35] > 0);
  }
  gpu::ContactSolverOptions full;
  full.eliminate_joints = false;
  batch.step_with_contacts(.001, contacts.upload(), full);
  const auto dense = batch.contact_reports();
  for (int w : active) {
    valid(dense[w], full);
    REQUIRE_FALSE(dense[w].eliminated_joints);
    REQUIRE(dense[w].impulses[35] > 0);
  }
}

TEST_CASE("GPU joint elimination switches between scaled and physical blocks") {
  const auto solver = GENERATE(gpu::JointSolver::Auto, gpu::JointSolver::MixedDirect);
  for (auto first : {JointType::Revolute, JointType::Fixed,
                     JointType::Prismatic, JointType::Ball}) {
    ModelBuilder builder;
    for (int i = 0; i < 7; ++i) {
      const auto a =
          builder.add_body("a" + std::to_string(i), 3., Mat3::Identity());
      const auto b = builder.add_body("b" + std::to_string(i), 2.,
                                      Vec3{.2, .3, .4}.asDiagonal());
      const Pose anchor{{.07, -.02, .01},
                        rotation_increment(Vec3{.3, -.4, .2})};
      builder.add_joint(i == 0 ? first : JointType::Revolute, a, b,
                        anchor, anchor);
    }
    const auto model = builder.build();
    gpu::JointSolverOptions joints;
    gpu::ContactSolverOptions options;
    joints.solver = solver;
    joints.baumgarte_factor = options.joint_baumgarte;
    gpu::BatchSimulator batch(model, 1, 0, joints);
    Contacts contacts(1, 1);
    const HardContact point{0, 2, {.04, -.03, 0}, Vec3::UnitZ(), 0., .6};
    contacts.set(0, 0, point);
    contacts.counts[0] = 1;
    auto state = model.initial_state;
    state.bodies[1].velocity = {.04, 0., -.15};
    batch.set_states(std::vector<State>{state});
    auto forces = zero_forces(model);
    forces[1].force = {2., 0., -5.};
    batch.set_forces(std::vector<Forces>{forces});
    // Reuse the same buffers through reduced, joint-only and full ADMM
    // steps. The joint-only solver scales its own copy of the matrix.
    for (int step = 0; step < 5; ++step) {
      CAPTURE(first, step);
      std::vector<HardContact> active;
      if (step % 2 == 0) {
        active.push_back(point);
        options.eliminate_joints = step != 2;
        batch.step_with_contacts(.001, contacts.upload(), options);
        const auto report = batch.contact_reports()[0];
        REQUIRE(report.eliminated_joints == options.eliminate_joints);
        valid(report, options);
      } else {
        batch.step(.001);
      }
      const auto expected =
          reference(model, state, forces, active, .001, options);
      state = batch.states()[0];
      compare(state, expected);
    }
  }
}

TEST_CASE("GPU joint elimination rejects a nonfinite scaled coefficient") {
  // The reciprocal mass rounds to 2^-1024. Each individual row scale
  // is finite, but multiplying two translation scales overflows.
  ModelBuilder builder;
  for (int i = 0; i < 7; ++i) {
    const auto body = builder.add_body(
        std::to_string(i), i ? 1. : std::numeric_limits<double>::max(),
        Mat3::Identity());
    builder.add_joint(JointType::Revolute, 0, body);
  }
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 1);
  Contacts contacts(1, 33);
  for (int i = 0; i < 33; ++i) {
    contacts.set(0, i, {0, 2, Vec3::Zero(), Vec3::UnitZ(), .001, 0.});
  }
  for (const int count : {1, 33}) {
    CAPTURE(count);
    contacts.counts[0] = count;
    REQUIRE_THROWS_WITH(
        batch.step_with_contacts(.001, contacts.upload()),
        Catch::Matchers::ContainsSubstring("world=0, status=2, iterations=0"));
    REQUIRE(batch.time() == 0.);
    compare(batch.states()[0], model.initial_state);
  }
}

TEST_CASE("GPU joint elimination declines a rank-deficient joint block") {
  ModelBuilder builder;
  for (int i = 0; i < 6; ++i) {
    const auto b = builder.add_body(std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Fixed, 0, b);
  }
  builder.add_joint(JointType::Fixed, 0, 1);
  gpu::BatchSimulator batch(builder.build(), 1);
  Contacts contacts(1, 1);
  batch.step_with_contacts(.001, contacts.upload());
  const auto report = batch.contact_reports()[0];
  REQUIRE_FALSE(report.eliminated_joints);
  valid(report, {});
}

TEST_CASE("GPU small and wide workspaces agree on branched contact loads") {
  // On SM120 these plans exercise the 20-row and overlapping 25-row
  // tails. Increasing the reserved capacity selects the full response
  // solve, without changing the contacts or the initial state.
  const auto name = GENERATE("anymal_c", "g1");
  const auto model = examples::robot_model(name);
  const auto feet = examples::robot_feet(name);
  const auto state = examples::foot_start(model, feet, false, 0);
  constexpr int worlds = 4096;
  gpu::BatchSimulator batch(model, worlds);
  std::vector<State> initial(worlds, state);
  for (auto &s : initial) {
    for (std::size_t i = 1; i < s.bodies.size(); ++i) {
      s.bodies[i].velocity = {.035, -.02, -.1};
    }
  }
  const auto run = [&](int slots) {
    batch.set_states(initial);
    Contacts contacts(worlds, slots);
    for (int w = 0; w < worlds; ++w) {
      // Each group contains unloaded, partially and fully loaded worlds.
      const int points = w % (feet.spheres.size() + 1);
      for (int i = 0; i < points; ++i) {
        const auto &sphere = feet.spheres[i];
        Vec3 point = world_point(model, state, sphere.body, sphere.center);
        point.z() -= sphere.radius;
        contacts.set(w, i, {0, sphere.body, point, Vec3::UnitZ(), 0., .6});
      }
      contacts.counts[w] = points;
    }
    gpu::ContactSolverOptions options;
    options.penalty = .03;
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].eliminated_joints);
      REQUIRE(reports[w].contacts == contacts.counts[w]);
      valid(reports[w], options);
    }
    return batch.states();
  };
  const auto small = run(int(feet.spheres.size()));
  const auto wide = run(11);
  for (int w = 0; w < worlds; ++w) {
    CAPTURE(name, w);
    compare(small[w], wide[w]);
  }
}

TEST_CASE("GPU mixed elimination retries an impact within a warm contact batch") {
  if (gpu::wide_joints) SKIP("Builds with more joint rows use FP64 here");
  constexpr int worlds = 4097;
  const auto name = GENERATE("anymal_c", "g1", "h1");
  CAPTURE(name);
  const auto model = examples::robot_model(name);
  const auto feet = examples::robot_feet(name);
  const auto state = examples::foot_start(model, feet, false, 0);
  const std::vector<State> initial(worlds, state);
  gpu::BatchSimulator batch(model, worlds);
  const int points = int(feet.spheres.size());
  Contacts contacts(worlds, points);
  for (int w = 0; w < worlds; ++w) {
    for (const auto &sphere : feet.spheres) {
      Vec3 p = world_point(model, state, sphere.body, sphere.center);
      p.z() -= sphere.radius;
      contacts.set(w, contacts.counts[w]++,
                   {0, sphere.body, p, Vec3::UnitZ(), p.z(), .6});
    }
  }
  // Exercise the general contact border too. This row couples two
  // moving links and must read both sides of the world-major Jacobian.
  contacts.counts[2] = 1;
  const auto &a = feet.spheres.front(), &b = feet.spheres.back();
  const Vec3 mid = (world_point(model, state, a.body, a.center) +
                    world_point(model, state, b.body, b.center)) * .5;
  contacts.set(2, 0, {a.body, b.body, mid, Vec3::UnitZ(), -.0001, .6});
  // Flight has no response columns. A single loaded foot uses only
  // one half of the compact basis on the 25-row plans.
  contacts.counts[3] = 0;
  contacts.counts[4] = points / 2;

  int device, fp32_to_fp64 = 2;
  checked(cudaGetDevice(&device));
  checked(cudaDeviceGetAttribute(&fp32_to_fp64,
                                 cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                 device));
  const bool low_fp64 = fp32_to_fp64 >= 8;
  const double gap = contacts.host[points].gap;
  const auto run = [&](bool mixed) {
    batch.set_states(initial);
    gpu::ContactSolverOptions options;
    options.penalty = .03;
    options.mixed_elimination = mixed;
    contacts.counts[1] = points;
    contacts.counts.back() = points;
    contacts.host[points].gap = gap;
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto cold = batch.contact_reports()[0];
    const bool eligible = mixed && low_fp64;
    valid(cold, options);
    if (!eligible) {
      REQUIRE_FALSE(cold.used_mixed_precision);
      REQUIRE_FALSE(cold.used_fallback);
    }

    // Only world 1 gets a sudden impact. The last, partial group changes
    // its contact count. All worlds must meet exact 1e-8 tolerances.
    contacts.host[points].gap = -.01;
    --contacts.counts.back();
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    for (int w : {0, 1, 2, 3, 4, worlds - 1}) {
      REQUIRE(reports[w].status == 0);
      REQUIRE(reports[w].contacts == contacts.counts[w]);
      valid(reports[w], options);
    }
    REQUIRE(reports[0].used_mixed_precision == eligible);
    REQUIRE_FALSE(reports[0].used_fallback);
    if (points == 8) {
      // The two-body contact cannot use the compact hinge projection.
      REQUIRE_FALSE(reports[2].used_mixed_precision);
      REQUIRE_FALSE(reports[2].used_fallback);
    }
    REQUIRE(reports[3].used_mixed_precision == eligible);
    if (!eligible) {
      REQUIRE_FALSE(reports[1].used_mixed_precision);
      REQUIRE_FALSE(reports.back().used_mixed_precision);
    }
    // Bad input still vetoes the whole step, preserving the last valid
    // report even for a different world with a successful prediction.
    const double time = batch.time();
    contacts.status.back() = 1;
    REQUIRE_THROWS_AS(batch.step_with_contacts(.001, contacts.upload(), options),
                      std::runtime_error);
    contacts.status.back() = 0;
    REQUIRE(batch.time() == time);
    REQUIRE(batch.contact_reports()[0].used_mixed_precision == eligible);
    auto after_impact = batch.states();
    // Discard the failed scratch reports, then exercise a pair of valid
    // histories in the compact projection, including a partial group.
    contacts.counts[1] = 0;
    for (int k = 0; k < 2; ++k) {
      batch.step_with_contacts(.001, contacts.upload(), options);
      const auto warm = batch.contact_reports();
      for (int w : {0, 1, 2, 3, 4, worlds - 1}) {
        valid(warm[w], options);
      }
      REQUIRE(warm[0].used_mixed_precision == eligible);
    }
    return std::array{std::move(after_impact), batch.states()};
  };
  const auto reference = run(false);
  const auto mixed = run(true);
  for (int step : {0, 1}) {
    for (int w : {0, 1, 2, 3, 4, worlds - 1}) {
      compare(mixed[step][w], reference[step][w], 1e-6);
    }
  }
}

TEST_CASE("GPU first-contact prediction agrees with unseeded H1 support") {
  const auto model = examples::robot_model("h1");
  const auto feet = examples::robot_feet("h1");
  const auto state = examples::foot_start(model, feet, false, 0);
  constexpr int worlds = 4097;
  gpu::BatchSimulator batch(model, worlds);
  const std::vector<State> initial(worlds, state);
  Contacts contacts(worlds, int(feet.spheres.size()));
  for (int w = 0; w < worlds; ++w) {
    for (const auto &sphere : feet.spheres) {
      Vec3 p = world_point(model, state, sphere.body, sphere.center);
      p.z() -= sphere.radius;
      contacts.set(w, contacts.counts[w]++,
                   {0, sphere.body, p, Vec3::UnitZ(), p.z(), .6});
    }
  }
  gpu::ContactSolverOptions options;
  options.penalty = .03;
  const auto run = [&](bool warm) {
    batch.set_states(initial);
    options.warm_start = warm;
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    for (int w : {0, worlds - 1}) {
      REQUIRE(reports[w].contacts == int(feet.spheres.size()));
      valid(reports[w], options);
    }
    return batch.states().back();
  };
  const auto reference = run(false);
  const auto predicted = run(true);
  compare(reference, predicted, 2e-6);
}

TEST_CASE("GPU friction transfers load between redundant H1 sole points") {
  const auto model = examples::robot_model("h1");
  const auto feet = examples::robot_feet("h1");
  const int left = feet.spheres.front().body, right = feet.spheres.back().body;
  examples::FootLayout layout{};
  for (const auto &s : feet.spheres) {
    REQUIRE((s.body == left || s.body == right));
    const Vec3 d = s.center - model.bodies[s.body].com;
    layout.spheres[layout.count++] = {
        s.body, int(s.body == right), {d.x(), d.y(), d.z()}, s.radius};
  }
  constexpr int worlds = 4096;
  gpu::BatchSimulator batch(model, worlds);
  Device<double> poses(14 * worlds);
  Device<gpu::DeviceContact> contacts(worlds * layout.count);
  Device<int> counts(worlds), status(worlds);
  const std::vector<State> initial(
      worlds, examples::foot_start(model, feet, true, 0));
  const auto run = [&](bool mixed) {
    batch.set_states(initial);
    gpu::ContactSolverOptions options;
    options.penalty = .03;
    options.joint_baumgarte = .2;
    options.mixed_elimination = mixed;
    // This landing includes unloaded speculative contacts, impact, then a
    // change of support around step 120 that used to need 428 iterations.
    options.max_iterations = 256;
    for (int k = 0; k < 128; ++k) {
      batch.copy_pair_poses_to_device(left, right, poses.data, 14 * worlds);
      examples::detect_feet(layout, poses.data, worlds, contacts.data,
                            counts.data, status.data);
      batch.step_with_contacts(
          .001, {contacts.data, counts.data, status.data, layout.count}, options);
    }
    const auto report = batch.contact_reports().front();
    valid(report, options);
    REQUIRE(report.contacts == layout.count);
    int loaded = 0;
    for (int j = report.rows - 3 * report.contacts; j < report.rows; j += 3) {
      loaded += report.impulses[j] > 0.;
    }
    REQUIRE(loaded > 0);
    REQUIRE(loaded < layout.count);
    return batch.states().front();
  };
  const auto reference = run(false);
  const auto mixed = run(true);
  // Bound accumulated drift over 128 steps in each quantity's own units.
  for (std::size_t i = 1; i < reference.bodies.size(); ++i) {
    CAPTURE(i);
    const auto &a = reference.bodies[i], &b = mixed.bodies[i];
    REQUIRE((a.pose.position - b.pose.position).norm() < 1e-7);
    REQUIRE(a.pose.orientation.angularDistance(b.pose.orientation) < 1e-6);
    REQUIRE((a.velocity - b.velocity).norm() < 5e-6);
    REQUIRE((a.omega - b.omega).norm() < 5e-5);
  }
}

TEST_CASE("GPU joint elimination preserves every G1 foot impulse") {
  const int points = GENERATE(8, 11, 16, 22, 32);
  const auto model = examples::robot_model("g1");
  const auto feet = examples::robot_feet("g1");
  const auto state = examples::foot_start(model, feet, false, 0);
  gpu::BatchSimulator batch(model, 2);
  batch.set_states(std::array{state, state});
  // Reserve more collision slots than fit in a solve. Only active rows
  // count, including when a tangent pair straddles a tile boundary.
  // One more contact than fits beside the 115 joint rows: 37 by default.
  const int overflow = (gpu::max_constraint_rows - 115) / 3 + 1;
  Contacts contacts(2, std::max(64, overflow));
  for (int i = 0; i < points; ++i) {
    const auto &s = feet.spheres[i % 8];
    Vec3 p = world_point(model, state, s.body, s.center);
    p.z() -= s.radius;
    contacts.set(0, contacts.counts[0]++,
                 {0, s.body, p, Vec3::UnitZ(), p.z(), .6});
  }
  gpu::ContactSolverOptions options;
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto reports = batch.contact_reports();
  const auto states = batch.states();
  REQUIRE(reports[0].rows == 115 + 3 * points);
  REQUIRE(reports[1].rows == 115);
  for (int w = 0; w < 2; ++w) {
    const auto &r = reports[w];
    valid(r, options);
    REQUIRE(r.eliminated_joints);
    Vec3 impulse = Vec3::Zero();
    for (int j = 115; j < r.rows; j += 3) {
      REQUIRE(r.impulses[j] >= 0);
      REQUIRE(std::hypot(r.impulses[j + 1], r.impulses[j + 2]) <=
              .6 * r.impulses[j] + 1e-12);
      impulse += Vec3{r.impulses[j + 1], r.impulses[j + 2], r.impulses[j]};
    }
    if (w == 0) {
      REQUIRE(impulse.z() > .3);
    }
    Vec3 change = Vec3::Zero();
    for (int i = 1; i < model.bodies.size(); ++i) {
      change += model.bodies[i].mass *
                (states[w].bodies[i].velocity + Vec3{0, 0, .00981});
    }
    REQUIRE((change - impulse).norm() < 1e-10);
    const auto c = maximal::assemble_constraints(model, state);
    REQUIRE((c.jacobian * maximal::velocities(model, states[w]))
                .lpNorm<Eigen::Infinity>() < 1e-8);
  }
  // One overflowing world rolls back the whole batch, including history.
  for (int i = 0; i < overflow; ++i) {
    contacts.host[contacts.capacity + i] = contacts.host[i % points];
  }
  contacts.counts[1] = overflow;
  REQUIRE_THROWS_WITH(batch.step_with_contacts(.001, contacts.upload()),
                      Catch::Matchers::ContainsSubstring("world=1, status=1"));
  REQUIRE(batch.time() == .001);
  const auto after = batch.states();
  const auto committed = batch.contact_reports();
  for (int w = 0; w < 2; ++w) {
    compare(after[w], states[w], 1e-15);
    REQUIRE(committed[w].rows == reports[w].rows);
    REQUIRE(std::equal(std::begin(reports[w].impulses),
                       std::end(reports[w].impulses),
                       std::begin(committed[w].impulses)));
  }
}

TEST_CASE("GPU joint elimination routes contact counts per world") {
  ModelBuilder builder;
  for (int i = 0; i < 6; ++i) {
    const auto b = builder.add_body(std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Fixed, 0, b);
  }
  const auto body = builder.add_body("free", 1, Mat3::Identity());
  gpu::BatchSimulator batch(builder.build(), 2);
  Contacts contacts(2, 33);
  constexpr int sizes[] = {10, 11, 32, 33, 10};
  for (int step = 0; step < 4; ++step) {
    for (int w = 0; w < 2; ++w) {
      contacts.counts[w] = sizes[step + w];
      for (int j = 0; j < contacts.counts[w]; ++j) {
        contacts.set(w, j, {0, body, Vec3::Zero(), Vec3::UnitZ(), 0, .6});
      }
    }
    batch.step_with_contacts(.001, contacts.upload());
    const auto reports = batch.contact_reports();
    const auto states = batch.states();
    for (int w = 0; w < 2; ++w) {
      valid(reports[w], {});
      REQUIRE(reports[w].eliminated_joints);
      REQUIRE(states[w].bodies[body].velocity.norm() < 1e-8);
      REQUIRE(states[w].bodies[1].velocity.norm() < 1e-8);
    }
  }
}

TEST_CASE("GPU contact endpoint masks handle aliases and a second warp") {
  ModelBuilder builder;
  for (int i = 1; i <= 39; ++i) {
    const auto body = builder.add_body(std::to_string(i), 1, Mat3::Identity());
    if (i <= 6) {
      builder.add_joint(JointType::Fixed, 0, body);
    }
  }
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 1);
  // Body 7 shares bit 7 with body 39. Test both endpoints, including
  // the sign bit and body 32, which shares a bit with the ground.
  Contacts few(1, 4);
  for (int id : {39, 31, 32, 17}) {
    few.set(0, few.counts[0]++, {0, id, Vec3::Zero(), Vec3::UnitZ(), 0, .6});
  }
  batch.step_with_contacts(.001, few.upload());
  const auto first = batch.states().front();
  for (int id : {39, 31, 32, 17}) {
    REQUIRE(first.bodies[id].velocity.norm() < 1e-8);
  }
  REQUIRE(std::abs(first.bodies[7].velocity.z() + .00981) < 1e-12);

  // Grow the workspace. Only the 33rd point touches bit 6 (body 38).
  batch.set_states(std::vector<State>{model.initial_state});
  Contacts many(1, 33);
  for (int i = 0; i < 33; ++i) {
    const int id = i < 31 ? 7 + i : (i == 31 ? 39 : 38);
    many.set(0, i, {0, id, Vec3::Zero(), Vec3::UnitZ(), 0, 0});
  }
  many.counts[0] = 33;
  batch.step_with_contacts(.001, many.upload());
  const auto report = batch.contact_reports().front();
  valid(report, {});
  REQUIRE(report.eliminated_joints);
  REQUIRE(report.contacts == 33);
  const auto second = batch.states().front();
  for (int id = 7; id <= 39; ++id) {
    CAPTURE(id);
    REQUIRE(second.bodies[id].velocity.norm() < 1e-8);
  }
}

TEST_CASE("GPU joint elimination tracks changing contacts on both endpoints") {
  ModelBuilder builder;
  // The first link has two hinges separated by six unrelated hinges in
  // model order. The moving pair below touches joints at both ends.
  std::array<BodyId, 8> a{}, b{};
  for (int i = 0; i < 8; ++i) {
    a[i] = i == 7
               ? a[0]
               : builder.add_body("a" + std::to_string(i), 2, Mat3::Identity());
    b[i] = builder.add_body("b" + std::to_string(i), 1,
                            Vec3{.25, .35, .45}.asDiagonal());
    builder.add_joint(JointType::Revolute, a[i], b[i]);
  }
  const auto free = builder.add_body("free", 1, Mat3::Identity());
  const auto model = builder.build();
  constexpr int worlds = 4;
  gpu::BatchSimulator batch(model, worlds);
  const bool wide = GENERATE(false, true);
  Contacts contacts(worlds, wide ? 22 : 2);
  gpu::ContactSolverOptions options;
  options.tolerance = options.impulse_tolerance = 1e-9;
  for (int step = 0; step < 3; ++step) {
    auto states = std::vector<State>(worlds, model.initial_state);
    std::vector<State> expected;
    for (int w = 0; w < worlds; ++w) {
      const auto link = b[(w + step) % 6 + 1];
      const double mu = w % 2 ? 0. : .5;
      states[w].bodies[link].velocity = {.15, .04, -.35};
      states[w].bodies[a[0]].velocity = {0, -.02, -.05};
      states[w].bodies[free].velocity = {0, 0, -.2};
      std::vector<HardContact> cs;
      switch ((w + step) % 3) {
      case 0:
        cs.push_back({a[0], link, {.13, .07, 0}, Vec3::UnitZ(), 0, mu});
        cs.push_back({0, a[0], {-.12, .04, 0}, Vec3::UnitZ(), 0, mu});
        break;
      case 1:
        cs.push_back({link, 0, {.04, -.15, 0}, -Vec3::UnitZ(), 0, mu});
        break;
      default:
        cs.push_back({0, free, Vec3::Zero(), Vec3::UnitZ(), 0, mu});
        break;
      }
      expected.push_back(
          reference(model, states[w], zero_forces(model), cs, .001, options));
      // Separate the two moving contacts across tiles with unloaded rows.
      // The free body's closing speed is below the 1 m/s gap bias.
      if (wide) {
        cs.insert(cs.begin() + 1, 22 - cs.size(),
                  HardContact{0, free, Vec3::Zero(), Vec3::UnitZ(), .001, 0.});
      }
      contacts.counts[w] = cs.size();
      for (int j = 0; j < contacts.counts[w]; ++j) {
        contacts.set(w, j, cs[j]);
      }
    }
    batch.set_states(states);
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto actual = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].eliminated_joints);
      valid(reports[w], options);
      compare(actual[w], expected[w]);
    }
  }
}

TEST_CASE("GPU joint elimination retains the last column of each tile") {
  // Six fixed joints take the scalar path. Seven independent hinges
  // take the panel path and cannot use the compact two-hinge basis.
  // Extra free bodies push the mechanism past 32 degrees of freedom, where
  // more than 96 contact rows still need the full system.
  for (const auto &[panels, spare] :
       {std::pair{false, 0}, {true, 0}, {false, 5}, {true, 5}}) {
    CAPTURE(panels, spare);
    const int joints = panels ? 7 : 6;
    const auto kind = panels ? JointType::Revolute : JointType::Fixed;
    ModelBuilder builder;
    for (int i = 0; i < joints - 1; ++i) {
      const int body =
          builder.add_body("link" + std::to_string(i), 2, Mat3::Identity());
      builder.add_joint(kind, 0, body);
    }
    const int a = builder.add_body("a", 2, Mat3::Identity());
    const int b = builder.add_body("b", 1, Mat3::Identity());
    builder.add_joint(kind, a, b);
    for (int i = 0; i < spare; ++i) {
      builder.add_body("spare" + std::to_string(i), 1, Mat3::Identity());
    }
    const auto model = builder.build();
    gpu::BatchSimulator batch(model, 2);
    Contacts contacts(2, 97);
    const auto forces = zero_forces(model);
    gpu::ContactSolverOptions options;
    constexpr int sizes[] = {32, 33, 64, 65, 96, 97, 32};
    for (int step = 0; step < 6; ++step) {
      auto states = std::vector<State>(2, model.initial_state);
      std::vector<State> expected;
      for (int w = 0; w < 2; ++w) {
        states[w].bodies[a].velocity.z() = -.1;
        // Frictionless contacts use one row each. A change from 96 to 97
        // switches solvers. Move the endpoint too, so stale coupling
        // coefficients from the other pair must be cleared in the fallback.
        contacts.counts[w] = sizes[w + step];
        const int loaded = contacts.counts[w] - 1;
        std::vector<HardContact> cs;
        for (int i = 0; i < contacts.counts[w]; ++i) {
          // Distribute unloaded contacts over the other links. Keep a
          // few on b until the switch to the full system at 97 rows.
          const int body = i == loaded || (loaded < 96 && i % 8 == 0)
                               ? b
                               : 1 + i % (joints - 1);
          const double gap = i == loaded ? 0. : .001;
          cs.push_back({0, body, {.05, .03, 0}, Vec3::UnitZ(), gap, 0.});
          contacts.set(w, i, cs.back());
        }
        expected.push_back(
            reference(model, states[w], forces, cs, .001, options));
      }
      batch.set_states(states);
      batch.step_with_contacts(.001, contacts.upload(), options);
      const auto solves = batch.contact_reports();
      const auto actual = batch.states();
      for (int w = 0; w < 2; ++w) {
        valid(solves[w], options);
        REQUIRE(solves[w].eliminated_joints ==
                (contacts.counts[w] <= 96 || !spare));
        REQUIRE(solves[w].impulses[solves[w].rows - 1] > .2);
        for (int j = solves[w].rows - contacts.counts[w];
             j < solves[w].rows - 1; ++j) {
          REQUIRE(solves[w].impulses[j] == 0.);
        }
        compare(actual[w], expected[w]);
      }
    }
  }
}

TEST_CASE("GPU joint elimination follows changing shared hinge responses") {
  ModelBuilder builder;
  std::array<BodyId, 10> links{};
  for (int i = 0; i < int(links.size()); ++i) {
    const auto a =
        builder.add_body("a" + std::to_string(i), 2, Mat3::Identity());
    links[i] = builder.add_body("b" + std::to_string(i), 1,
                                Vec3{.22, .33, .44}.asDiagonal());
    builder.add_joint(JointType::Revolute, a, links[i]);
  }
  const auto model = builder.build();
  constexpr int worlds = 3;
  gpu::BatchSimulator batch(model, worlds);
  Contacts contacts(worlds, 4);
  const auto forces = zero_forces(model);
  gpu::ContactSolverOptions options;
  options.warm_start = true;
  options.penalty = .03;
  // Resolve the full CPU system more tightly than the reduced GPU solve
  // so reference error stays small when a contact drops out.
  auto reference_options = options;
  reference_options.tolerance = reference_options.impulse_tolerance = 1e-9;
  auto states = std::vector<State>(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    for (const auto link : links) {
      states[w].bodies[link].velocity = {w == 1 ? .7 : .02, .01, -.2};
    }
  }
  batch.set_states(states);
  for (int step = 0; step < 6; ++step) {
    std::vector<State> expected;
    for (int w = 0; w < worlds; ++w) {
      // Switch among one, two and three hinges at fixed contact count,
      // then alternate nine and twelve rows within the same allocation.
      // Nine rows and three distinct hinges each require the general path.
      const int hinges = 1 + (w + step) % 3;
      const int points = step < 3 ? 4 : 3 + (w + step) % 2;
      std::vector<HardContact> cs;
      for (int j = 0; j < points; ++j) {
        const auto link = links[8 - 3 * ((j + step) % hinges)];
        const Vec3 p{j % 2 ? .13 : -.09, j < 2 ? -.07 : .07, -.03};
        // Alternate which endpoint moves, even on a single manifold.
        if (j % 2) {
          cs.push_back({link, 0, p, -Vec3::UnitZ(), 0., .6});
        } else {
          cs.push_back({0, link, p, Vec3::UnitZ(), 0., .6});
        }
        contacts.set(w, j, cs.back());
      }
      contacts.counts[w] = cs.size();
      expected.push_back(
          reference(model, states[w], forces, cs, .001, reference_options));
    }
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    states = batch.states();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].eliminated_joints);
      REQUIRE(reports[w].rows == 50 + 3 * contacts.counts[w]);
      valid(reports[w], options);
      compare(states[w], expected[w]);
    }
  }
}

TEST_CASE("GPU joint elimination rechecks unloaded points in a warm start") {
  ModelBuilder builder;
  std::array<BodyId, 10> links{};
  for (int i = 0; i < int(links.size()); ++i) {
    const auto a =
        builder.add_body("a" + std::to_string(i), 2, Mat3::Identity());
    links[i] = builder.add_body("b" + std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Revolute, a, links[i]);
  }
  const auto model = builder.build();
  constexpr int worlds = 2;
  gpu::BatchSimulator batch(model, worlds);
  Contacts contacts(worlds, links.size());
  gpu::ContactSolverOptions options;
  options.warm_start = true;
  options.penalty = .03;
  auto states = std::vector<State>(worlds, model.initial_state);
  batch.set_states(states);
  for (int step = 0; step < 4; ++step) {
    // Keep all 30 contact rows. Change the loads on odd steps and swap
    // which half of the points carries weight halfway through the test.
    std::vector<State> expected;
    for (int w = 0; w < worlds; ++w) {
      std::vector<HardContact> cs;
      for (int j = 0; j < int(links.size()); ++j) {
        const bool loaded = (w + j + step / 2) % 2 == 0;
        const double gap = loaded ? -.002 * (step % 2) : .001;
        cs.push_back({0, links[j], Vec3::Zero(), Vec3::UnitZ(), gap, .6});
        contacts.set(w, j, cs.back());
      }
      contacts.counts[w] = cs.size();
      expected.push_back(
          reference(model, states[w], zero_forces(model), cs, .001, options));
    }
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    states = batch.states();
    for (int w = 0; w < worlds; ++w) {
      const auto &r = reports[w];
      REQUIRE(r.eliminated_joints);
      REQUIRE(r.rows == 80);
      valid(r, options);
      compare(states[w], expected[w]);
      if (step % 2) {
        REQUIRE(r.iterations == 1);
      }
      for (int j = 0; j < int(links.size()); ++j) {
        REQUIRE((r.impulses[50 + 3 * j] > options.impulse_tolerance) ==
                ((w + j + step / 2) % 2 == 0));
      }
    }
  }
}

TEST_CASE("GPU joint elimination predicts load transfer between two points") {
  ModelBuilder builder;
  BodyId link{};
  for (int i = 0; i < 7; ++i) {
    const auto a =
        builder.add_body("a" + std::to_string(i), 2, Mat3::Identity());
    link = builder.add_body("b" + std::to_string(i), 1, Mat3::Identity());
    builder.add_joint(JointType::Revolute, a, link);
  }
  const auto model = builder.build();
  auto state = model.initial_state;
  gpu::BatchSimulator batch(model, 1);
  gpu::ContactSolverOptions options;
  options.warm_start = true;
  options.penalty = .03;
  Contacts contacts(1, 2);
  const std::vector<HardContact> points{
      {0, link, {-.5, 0., 0.}, Vec3::UnitZ(), 0., .6},
      {0, link, {.5, 0., 0.}, Vec3::UnitZ(), 0., .6}};
  for (int i = 0; i < 2; ++i) {
    contacts.set(0, i, points[i]);
  }
  contacts.counts[0] = 2;
  // A 13 Nm pitch torque leaves the first point supporting 1.715 N.
  // It cannot carry half the 6 N tangential load, but the other point
  // can carry all of it. At 20 Nm the first point lifts off entirely.
  for (double torque : {0., 13., 20., 0.}) {
    CAPTURE(torque);
    auto forces = zero_forces(model);
    forces[link].torque.y() = torque;
    forces[link].force.x() = 6.;
    batch.set_forces(std::vector<Forces>{forces});
    const auto expected =
        reference(model, state, forces, points, .001, options);
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto report = batch.contact_reports()[0];
    REQUIRE(report.eliminated_joints);
    valid(report, options);
    state = batch.states()[0];
    compare(state, expected);
    const int first = report.rows - 6;
    REQUIRE((report.impulses[first] > options.impulse_tolerance) ==
            (torque < 20.));
    if (torque > 0.) {
      REQUIRE(report.iterations == 1);
    }
  }
}

TEST_CASE(
    "GPU ADMM sustains oblique H1 landings with redundant foot contacts") {
  // The toe and heel impulses can keep redistributing after the consensus
  // error has become small. This used to exhaust 2,000 iterations near 134 ms.
  // These grazing impacts exceeded 2,000 iterations on the 32,768-height
  // grid at penalty 0.03. Preserve the grid's exact height arithmetic.
  constexpr std::array grazing{5768, 5776, 31641, 31649, 26355, 26363, 20599};
  constexpr int worlds = 13 + grazing.size();
  const auto model = examples::robot_model("h1");
  const auto feet = examples::robot_feet("h1");
  gpu::BatchSimulator batch(model, worlds);
  Contacts contacts(worlds, feet.spheres.size());
  std::vector<State> states;
  const auto add_landing = [&](int w, double offset, double angle = 0.) {
    auto &state = states.emplace_back(examples::foot_start(model, feet, true, w));
    for (std::size_t i = 1; i < state.bodies.size(); ++i) {
      auto &body = state.bodies[i];
      body.pose.position.z() += offset;
      body.velocity.x() = .12 * std::cos(angle);
      body.velocity.y() = .12 * std::sin(angle);
    }
  };
  for (int w = 0; w < 8; ++w) {
    add_landing(w, 0.);
  }
  // At 4.525 mm the first impact leaves one foot sticking while the other
  // slides. The normal loads used to stall on step 14 at the iteration cap.
  add_landing(7, .000125);
  // A shallower grazing impact also needs extrapolation across cycles.
  add_landing(0, .0002 * 90 / 512);
  // No previous load at the sideways impact. Premature redistribution
  // can prevent convergence. The next case stalls on the follow-up step.
  add_landing(0, 0., -.4);
  add_landing(7, .000125, -20.5 * .01);
  for (int w : grazing) {
    add_landing(w, .0002 * (w / 8) / 4096);
  }
  // World 4001 of the distinct-height sweep used to take over 1,300
  // iterations while transferring load well after the initial impact.
  add_landing(1, .0002 * 500 / 512);
  REQUIRE(states.size() == worlds);
  batch.set_states(states);
  gpu::ContactSolverOptions options;
  options.penalty = GENERATE(1., .03);
  options.joint_baumgarte = .2;
  for (int step = 0; step < 200; ++step) {
    for (int w = 0; w < worlds; ++w) {
      contacts.counts[w] = 0;
      for (const auto &s : feet.spheres) {
        Vec3 p = world_point(model, states[w], s.body, s.center);
        p.z() -= s.radius;
        if (p.z() <= .001) {
          contacts.set(w, contacts.counts[w]++,
                       {0, s.body, p, Vec3::UnitZ(), p.z(), .6});
        }
      }
    }
    batch.step_with_contacts(.001, contacts.upload(), options);
    states = batch.states();
    const auto reports = batch.contact_reports();
    for (const auto &report : reports) {
      REQUIRE(report.eliminated_joints);
      valid(report, options);
    }
    if (step >= 14 && step < 70) {
      REQUIRE(reports.back().iterations < 1000);
    }
  }
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(contacts.counts[w] == 8);
    const auto joints = maximal::assemble_constraints(model, states[w]);
    REQUIRE(joints.position_error() < 1e-4);
  }
}

TEST_CASE("GPU joint drives match the implicit servo update of one hinge") {
  // A servo outside its limit is held at the limit and the step is
  // solved again. The world still reports one drive row.
  const double armature = GENERATE(0., .06);
  const double limit = GENERATE(std::numeric_limits<double>::infinity(), 3.);
  constexpr int worlds = 4;
  constexpr double mass = 2, moment = .03, offset = .4;
  ModelBuilder b;
  const auto bar = b.add_body("bar", mass, Vec3{moment, moment, moment}.asDiagonal(),
                              {}, Vec3{offset, 0, 0});
  const auto hinge = b.add_joint(JointType::Revolute, 0, bar);
  const auto model = b.build();
  const double link = moment + mass * offset * offset, inertia = link + armature;
  const double ke = 70, kd = 12, dt = .002;
  gpu::BatchSimulator batch(model, worlds);
  const JointDrive drive{hinge, ke, kd, 0, 0, armature, limit};
  batch.set_joint_drives(std::span(&drive, 1));
  std::vector<double> targets;
  for (int w = 0; w < worlds; ++w) {
    targets.push_back(.1 + .1 * w);
  }
  batch.set_joint_targets(targets);
  REQUIRE_THROWS_AS(batch.step(dt), std::logic_error);
  Contacts contacts(worlds, 1);
  const auto input = contacts.upload();
  constexpr int rows = 6;
  int saturated = 0;
  // Keep the anchor gap small: it shifts the bar's lever arm.
  gpu::ContactSolverOptions options;
  options.joint_baumgarte = .2;
  for (int step = 0; step < 1500; ++step) {
    const auto before = batch.states();
    batch.step_with_contacts(dt, input, options, Vec3::Zero());
    const auto reports = batch.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      const double q = joint_position(model, before[w], hinge);
      const double rate = joint_velocity(model, before[w], hinge);
      const double wanted = (inertia * rate + dt * ke * (targets[w] - q)) /
                            (inertia + dt * dt * ke + dt * kd);
      const double torque = inertia * (wanted - rate) / dt;
      const double next = rate + dt * std::clamp(torque, -limit, limit) / inertia;
      saturated += std::abs(torque) > limit;
      REQUIRE(reports[w].rows == rows);
      if (std::abs(std::abs(torque) - limit) > .01 * limit) {
        REQUIRE(reports[w].saturated_drives == (std::abs(torque) > limit));
      }
      double impulse = 0;
      for (int r = 5; r < rows; ++r) {
        impulse += reports[w].impulses[r];
      }
      const double expected = link * (next - rate);
      REQUIRE(std::abs(impulse - expected) < 1e-6 + 1e-3 * std::abs(expected));
    }
  }
  REQUIRE((saturated > 50) == std::isfinite(limit));
  // The 3 N m limit binds while the error exceeds about 0.04 rad.
  const auto after = batch.states();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(std::abs(joint_position(model, after[w], hinge) - targets[w]) < 1e-3);
  }
}

TEST_CASE("CUDA controller snapshots and targets follow authored order") {
  ModelBuilder builder;
  const auto add = [&]() {
    return builder.add_body("link", 1, Mat3::Identity(), {}, {.1, .2, .3});
  };
  const auto a = add(), b = add(), c = add(), d = add();
  builder.add_joint(JointType::Revolute, b, a);
  builder.add_joint(JointType::Fixed, c, d);
  builder.add_joint(JointType::Revolute, 0, a);
  builder.add_joint(JointType::Prismatic, b, c);
  const auto model = builder.build();
  constexpr int n = 65;
  gpu::JointSolverOptions options;
  options.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator cpu_targets(model, n, 0, options), sim(model, n, 0, options);
  std::vector<State> states(n, model.initial_state);
  std::vector<float> targets(n * 2);
  for (int i = 0; i < n; ++i) {
    states[i].bodies[a].pose.orientation = Eigen::AngleAxisd(.01 * i, Vec3::UnitZ());
    states[i].bodies[a].omega = {.1, .2, -.3};
    states[i].bodies[b].omega = {.3, .4, .5};
    states[i].bodies[c].pose.position += Vec3(.2, .3, .4);
    states[i].bodies[c].velocity.z() = .1 * i;
    targets[i * 2] = .002f * i;
    targets[i * 2 + 1] = -.003f * i;
  }
  const std::vector<JointDrive> drives{{2, 50, 5}, {0, 60, 4}};
  for (auto *batch : {&cpu_targets, &sim}) {
    batch->set_states(states);
    batch->set_joint_drives(drives);
  }
  cudaStream_t stream;
  checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::vector<float> bodies(13 * 5 * n), joints(2 * 4 * n);
  Device<float> db(bodies.size()), dj(joints.size()), dt(targets.size());
  REQUIRE_THROWS(sim.observe_device(bodies, {}));
  REQUIRE_THROWS(sim.observe_device({}, {dj.data, 1}));
  sim.observe_device({db.data, bodies.size()}, {dj.data, joints.size()}, stream);
  checked(cudaMemcpy(bodies.data(), db.data, bodies.size() * sizeof(float), cudaMemcpyDeviceToHost));
  checked(cudaMemcpy(joints.data(), dj.data, joints.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < 5; ++j) {
      auto *p = bodies.data() + 13 * (5 * i + j);
      const auto &s = states[i].bodies[j];
      const auto vec = [](float *v) { return Vec3(v[0], v[1], v[2]); };
      CHECK((vec(p) - world_point(model, states[i], j, Vec3::Zero())).norm() < 1e-6);
      CHECK((vec(p + 3) - s.pose.orientation.vec()).norm() < 1e-6);
      CHECK(std::abs(p[6] - s.pose.orientation.w()) < 1e-6);
      CHECK((vec(p + 7) - point_velocity(model, states[i], j, Vec3::Zero())).norm() < 1e-6);
      CHECK((vec(p + 10) - s.pose.orientation * s.omega).norm() < 1e-6);
    }
    for (int j = 0; j < 4; ++j) {
      const auto *p = joints.data() + 2 * (4 * i + j);
      CHECK(std::abs(p[0] - (j == 1 ? 0 : joint_position(model, states[i], j))) < 1e-6);
      CHECK(std::abs(p[1] - (j == 1 ? 0 : joint_velocity(model, states[i], j))) < 1e-6);
    }
  }
  cpu_targets.set_joint_targets(std::vector<double>(targets.begin(), targets.end()));
  REQUIRE_THROWS(sim.set_joint_targets_device(targets));
  REQUIRE_THROWS(sim.set_joint_targets_device({dt.data, 1}));
  dt.upload(targets);
  sim.set_joint_targets_device({dt.data, targets.size()}, stream);
  targets[0] = -4;
  targets.back() = std::numeric_limits<float>::quiet_NaN();
  dt.upload(targets);
  REQUIRE_THROWS(sim.set_joint_targets_device({dt.data, targets.size()}, stream));
  checked(cudaStreamDestroy(stream));
  for (auto *batch : {&cpu_targets, &sim}) batch->step(.001);
  const auto expected = cpu_targets.states(), actual = sim.states();
  for (int i = 0; i < n; ++i) {
    for (int j = 1; j < 5; ++j) {
      CHECK((expected[i].bodies[j].omega - actual[i].bodies[j].omega).norm() < 1e-11);
    }
  }
}

TEST_CASE("CUDA driven G1 agrees with host ABA for distinct world targets") {
  namespace packed = gpu::detail;
  namespace tree = packed::articulated;
  constexpr int worlds = 65;
  const int capacity = GENERATE(1, 4, 8); // matrix-free, compact and warp
  const auto m = examples::robot_model("g1");
  const int bodies = int(m.bodies.size());
  auto nodes = tree::plan(m);
  const auto properties = packed::pack_model(m);
  std::vector<State> states(worlds, m.initial_state);
  std::vector<double> targets(m.joints.size() * worlds);
  Contacts contacts(worlds, capacity);
  for (int w = 0; w < worlds; ++w) {
    for (int i = 1; i < bodies; ++i) {
      states[w].bodies[i].velocity = {.2, .1, -1};
    }
    for (std::size_t j = 0; j < m.joints.size(); ++j) {
      targets[j * worlds + w] = .02 * std::sin(.13 * w + j);
    }
    contacts.counts[w] = w % 3 != 0;
    contacts.set(w, 0, {0, bodies - 1, states[w].bodies.back().pose.position,
                        Vec3::UnitZ(), 0, .4});
  }
  const auto input = packed::pack_states(m, states);
  const auto loads = packed::pack_forces(
      m, std::vector<Forces>(worlds, zero_forces(m)));
  std::vector<tree::HingeDrive> drives(bodies);
  std::vector<JointDrive> commands;
  for (int j = 0; j < int(m.joints.size()); ++j) {
    drives[m.joints[j].b] = {targets.data() + j * worlds, 200., 4., .005};
    commands.push_back({j, 200., 4., 0, 0, .005});
  }
  gpu::ContactSolverOptions options;
  options.warm_start = false;
  std::vector<tree::BodyWork> work(bodies * worlds);
  std::vector<packed::Vector> impulses(capacity * worlds);
  std::vector<double> expected = input;
  tree::Step step{nodes.data(), properties.data(), bodies, worlds, 0,
                  input.data(), loads.data(), expected.data(), work.data(),
                  .001, {0, 0, -9.81}, drives.data()};
  for (int w = 0; w < worlds; ++w) {
    step.world = w;
    gpu::ArticulatedSolveReport report;
    REQUIRE(step.solve({contacts.host.data(), contacts.counts.data(),
                        contacts.status.data(), capacity},
                       options, impulses.data(), report));
    if (contacts.counts[w]) {
      REQUIRE(impulses[w].x > 0);
    }
  }

  gpu::JointSolverOptions config;
  const bool fp32 = GENERATE(false, true);
  config.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                       : gpu::JointSolver::Articulated;
  if (fp32) options.tolerance = 1e-5;
  gpu::BatchSimulator batch(m, worlds, 0, config);
  batch.set_states(states);
  const auto base_bytes = batch.workspace_bytes();
  batch.set_joint_drives(commands);
  const auto driven_bytes = batch.workspace_bytes();
  REQUIRE(driven_bytes > base_bytes);
  batch.set_joint_drives({});
  REQUIRE(batch.workspace_bytes() == base_bytes);
  batch.set_joint_drives(commands);
  REQUIRE(batch.workspace_bytes() == driven_bytes);
  std::vector<double> angles(targets.size());
  for (int w = 0; w < worlds; ++w) {
    for (std::size_t j = 0; j < commands.size(); ++j) {
      angles[w * commands.size() + j] = targets[j * worlds + w];
    }
  }
  batch.set_joint_targets(angles);
  // Bad replacements must leave the previously uploaded drives intact.
  REQUIRE_THROWS_AS(batch.set_joint_targets({}), std::invalid_argument);
  angles.back() = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(batch.set_joint_targets(angles), std::invalid_argument);
  commands.back().effort_limit = -1;
  REQUIRE_THROWS_AS(batch.set_joint_drives(commands), std::invalid_argument);
  commands.back() = commands.front();
  REQUIRE_THROWS_AS(batch.set_joint_drives(commands), std::invalid_argument);
  REQUIRE(batch.workspace_bytes() == driven_bytes);
  batch.step_with_contacts(step.dt, contacts.upload(), options);
  REQUIRE(batch.workspace_bytes() > driven_bytes);
  const auto actual = packed::pack_states(m, batch.states());
  const auto n = static_cast<Eigen::Index>(actual.size());
  REQUIRE((Eigen::Map<const Eigen::VectorXd>(actual.data(), n) -
           Eigen::Map<Eigen::VectorXd>(expected.data(), n))
              .lpNorm<Eigen::Infinity>() < (fp32 ? 2e-4 : 1e-9));
  for (const auto &report : batch.articulated_reports()) {
    CHECK(report.solve.joint_error <= options.tolerance);
    CHECK(report.solve.feasibility_error <= options.tolerance);
    CHECK(report.solve.complementarity_error <= options.tolerance);
    CHECK(report.solve.friction_error <= options.tolerance);
  }
}

TEST_CASE("CUDA ABA matches maximal on a floating robot with contact") {
  const auto m = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  constexpr int worlds = 65;
  gpu::JointSolverOptions options;
  options.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(m, worlds, 0, options);
  gpu::BatchSimulator maximal_batch(m, worlds);
  std::vector<State> initial(worlds, examples::foot_start(m, feet, false, 0));
  Contacts contacts(worlds, 1);
  for (int w = 0; w < worlds; ++w) {
    const auto &foot = feet.spheres[w % feet.spheres.size()];
    Vec3 point = world_point(m, initial[w], foot.body, foot.center);
    point.z() -= foot.radius;
    contacts.counts[w] = w % 3 != 1;
    contacts.set(w, 0, {0, foot.body, point, Vec3::UnitZ(), point.z(), .6});
  }
  const auto input = contacts.upload();
  batch.set_states(initial);
  maximal_batch.set_states(initial);
  batch.step_with_contacts(.001, input);
  maximal_batch.step_with_contacts(.001, input);
  const auto reports = batch.articulated_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(int(reports[w].impulses.size()) == contacts.counts[w]);
    REQUIRE(reports[w].solve.joint_error <= 1e-8);
    REQUIRE(reports[w].solve.friction_error <= 1e-8);
  }
  batch.step(.001);
  maximal_batch.step(.001);
  const auto actual = batch.states(), expected = maximal_batch.states();
  for (int w = 0; w < worlds; ++w) {
    compare(actual[w], expected[w], 2e-6);
  }
  REQUIRE(batch.articulated_reports()[0].impulses.empty());
}

TEST_CASE("CUDA ABA/PGS passes 1024 rows and rolls back failed batches") {
  ModelBuilder b;
  constexpr int n = 345, worlds = 3;
  Contacts contacts(worlds, n);
  for (int i = 0; i < n; ++i) {
    const int id = b.add_body("slider", 1, Mat3::Identity());
    b.add_joint(JointType::Prismatic, id, 0);
    for (int w = 0; w < worlds; ++w) {
      contacts.set(w, i, {0, id, Vec3::Zero(), Vec3::UnitZ(), 0, .5});
      contacts.counts[w] = n - w;
    }
  }
  gpu::JointSolverOptions options;
  options.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(b.build(), worlds, 0, options);
  batch.step_with_contacts(.001, contacts.upload());
  const auto before = batch.states();
  const auto reports = batch.articulated_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].solve.contacts == n - w);
    REQUIRE(reports[w].solve.iterations == 1);
    REQUIRE(std::abs(reports[w].impulses.back().x() - .00981) < 1e-12);
  }
  contacts.status[1] = 1;
  REQUIRE_THROWS_AS(batch.step_with_contacts(.001, contacts.upload()),
                    std::runtime_error);
  contacts.status[1] = 0;
  contacts.counts[2] = n + 1;
  REQUIRE_THROWS_AS(batch.step_with_contacts(.001, contacts.upload()),
                    std::runtime_error);
  REQUIRE(batch.time() == .001);
  const auto after = batch.states();
  for (int w = 0; w < worlds; ++w) {
    compare(before[w], after[w], 1e-15);
  }
  REQUIRE(batch.articulated_reports()[1].impulses == reports[1].impulses);
  batch.set_states(before);
  REQUIRE(batch.articulated_reports()[1].impulses.empty());
}

TEST_CASE("CUDA ABA/PGS rejects unconverged contact without partial updates") {
  ModelBuilder builder;
  builder.add_body("block", 1, Mat3::Identity());
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(builder.build(), 2, 0, config);
  Contacts contacts(2, 2);
  contacts.counts[1] = 2;
  contacts.set(1, 0, {0, 1, {-.5, 0, 0}, Vec3::UnitZ(), 0, 0});
  contacts.set(1, 1, {0, 1, {.5, 0, 0}, Vec3::UnitZ(), 0, 0});
  const auto input = contacts.upload();
  gpu::ContactSolverOptions options;
  options.max_iterations = 1;
  options.fallback_tolerance = 0;
  REQUIRE_THROWS_WITH(batch.step_with_contacts(.001, input, options),
                      Catch::Matchers::ContainsSubstring("world=1"));
  REQUIRE(batch.time() == 0);
  REQUIRE(batch.states()[0].bodies[1].velocity.norm() == 0);
  REQUIRE(batch.articulated_reports()[1].impulses.empty());
  // Re-enabling fallback_tolerance accepts world 1 as a bounded fallback.
  options.fallback_tolerance = 1e-3;
  batch.step_with_contacts(.001, input, options);
  {
    const auto rep = batch.articulated_reports();
    REQUIRE_FALSE(rep[0].solve.accepted_fallback);
    REQUIRE(rep[1].solve.accepted_fallback);
    REQUIRE(rep[1].solve.feasibility_error <= options.fallback_tolerance);
    REQUIRE(rep[1].solve.complementarity_error <= options.fallback_tolerance);
    REQUIRE(rep[1].solve.friction_error <= options.fallback_tolerance);
  }
  batch.set_states(std::vector<State>(2, batch.model().initial_state));
  batch.step_with_contacts(.001, input);
  REQUIRE(batch.articulated_reports()[1].solve.iterations > 1);
  REQUIRE_FALSE(batch.articulated_reports()[1].solve.accepted_fallback);
}

TEST_CASE("CUDA ABA solves redundant foot support with a sticking predictor") {
  const std::string name = GENERATE("g1", "h1");
  const auto m = examples::robot_model(name);
  const auto feet = examples::robot_feet(name);
  const auto state = examples::foot_start(m, feet, false, 0);
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(m, 1, 0, config);
  batch.set_states(std::vector<State>{state});
  Contacts contacts(1, 8);
  for (const auto &s : feet.spheres) {
    Vec3 p = world_point(m, state, s.body, s.center);
    p.z() -= s.radius;
    contacts.set(0, contacts.counts[0]++,
                 {0, s.body, p, Vec3::UnitZ(), p.z(), .6});
  }
  batch.step_with_contacts(.001, contacts.upload());
  const auto r = batch.articulated_reports().front();
  REQUIRE(r.solve.contacts == 8);
  REQUIRE(r.solve.sticking_iterations > 0);
  REQUIRE(r.solve.iterations == 0);
  REQUIRE(r.solve.feasibility_error <= 1e-8);
  REQUIRE(r.solve.complementarity_error <= 1e-8);
  REQUIRE(r.solve.friction_error <= 1e-8);
  for (auto impulse : r.impulses) {
    REQUIRE(impulse.tail<2>().norm() <= .6 * impulse.x());
  }
}

TEST_CASE("CUDA ABA cached sweeps agree with matrix-free impulses after "
          "contact changes") {
  ModelBuilder builder;
  builder.add_body("left", 1, Mat3::Identity());
  builder.add_body("right", 2, Mat3::Identity());
  auto model = builder.build();
  model.initial_state.bodies[1].velocity = {.2, .1, -.25};
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(model, 3, 0, config), direct(model, 3, 0, config);
  Contacts small(3, 4), large(3, 9);
  gpu::ContactSolverOptions options;
  options.warm_start = GENERATE(false, true);
  for (int k = 0; k < 4; ++k) {
    for (auto *input : {&small, &large}) {
      for (int w = 0; w < 3; ++w) {
        input->counts[w] = w;
        input->set(w, k % 2, {0, 1, {-.3, 0, -.2}, Vec3::UnitZ(), 0, .5});
        input->set(w, 1 - k % 2, {1, 2, {.3, 0, -.2}, Vec3::UnitZ(), 0, 0});
      }
    }
    batch.step_with_contacts(.001, small.upload(), options);
    direct.step_with_contacts(.001, large.upload(), options);
    const auto a = batch.states(), b = direct.states();
    for (int w = 0; w < 3; ++w) {
      compare(a[w], b[w], 2e-6);
    }
  }
  const auto before = batch.articulated_reports();
  small.host[8].normal = {};
  REQUIRE_THROWS_AS(batch.step_with_contacts(.001, small.upload()),
                    std::runtime_error);
  REQUIRE(batch.articulated_reports()[2].impulses == before[2].impulses);
}

TEST_CASE("CUDA ABA scales across >32 bodies/DOFs, multi-robot islands, and "
          "wide coupled contact manifolds") {
  namespace packed = gpu::detail;
  namespace tree = packed::articulated;
  // Build a two-G1 world (47 bodies, 58 DOFs, 2 independent trees).
  const auto single = examples::robot_model("g1");
  const auto feet = examples::robot_feet("g1");
  const auto single_state = examples::foot_start(single, feet, false, 0);
  ModelBuilder b;
  const int n_dyn = int(single.bodies.size()) - 1;
  std::vector<int> map_a(single.bodies.size(), 0),
      map_b(single.bodies.size(), 0);
  for (int copy = 0; copy < 2; ++copy) {
    const Vec3 shift{0., copy * 1.2, 0.};
    auto &map = copy == 0 ? map_a : map_b;
    for (int i = 1; i < int(single.bodies.size()); ++i) {
      const auto &src = single.bodies[i];
      auto pose = single_state.bodies[i].pose;
      pose.position += shift;
      map[i] = b.add_body(src.name + (copy ? "_b" : "_a"), src.mass,
                          src.inertia, pose, src.com);
    }
    for (const auto &j : single.joints) {
      b.add_joint(j.type, map[j.a], map[j.b], j.frame_a, j.frame_b);
    }
  }
  const auto model = b.build();
  REQUIRE(model.bodies.size() == 1 + 2 * n_dyn);
  const auto nodes = tree::plan(model);
  const auto layout = tree::forest_layout(nodes);
  REQUIRE(layout.num_trees == 2);
  REQUIRE(layout.dofs == 58);

  constexpr int worlds = 8;
  std::vector<State> states(worlds, model.initial_state);
  std::vector<JointDrive> drives;
  std::vector<double> targets(worlds * model.joints.size(), 0.);
  for (int j = 0; j < int(model.joints.size()); ++j) {
    drives.push_back({j, 200., 4., 0., 0., .005});
  }
  for (int w = 0; w < worlds; ++w) {
    for (int i = 1; i < int(model.bodies.size()); ++i) {
      states[w].bodies[i].velocity = {.05 * (w % 3), -.03, -.2};
    }
    for (std::size_t j = 0; j < model.joints.size(); ++j) {
      targets[w * model.joints.size() + j] = .01 * std::sin(.2 * w + j);
    }
  }

  // Mix of island sizes across worlds in a single batch (capacity = 24):
  // - Even worlds: 2 decoupled 8-contact islands (16 total -> bucket 0 warp)
  // - World 1, 5: 12 coupled contacts (8 on A + 3 on B + 1 A-B bridge -> bucket 1 block48)
  // - World 3, 7: 17 coupled contacts (8 on A + 8 on B + 1 A-B bridge -> bucket 2 block96)
  Contacts contacts(worlds, 24);
  for (int w = 0; w < worlds; ++w) {
    int c = 0;
    for (const auto &s : feet.spheres) {
      Vec3 p = world_point(model, states[w], map_a[s.body], s.center);
      p.z() -= s.radius;
      contacts.set(w, c++, {0, map_a[s.body], p, Vec3::UnitZ(), p.z(), .6});
    }
    const int b_feet = (w % 4 == 1) ? 3 : int(feet.spheres.size());
    for (int k = 0; k < b_feet; ++k) {
      const auto &s = feet.spheres[k];
      Vec3 p = world_point(model, states[w], map_b[s.body], s.center);
      p.z() -= s.radius;
      contacts.set(w, c++, {0, map_b[s.body], p, Vec3::UnitZ(), p.z(), .6});
    }
    if (w % 2 == 1) {
      // Inter-robot bridge contact between pelvis A and pelvis B.
      const int pa = map_a[1], pb = map_b[1];
      const Vec3 mid = .5 * (states[w].bodies[pa].pose.position +
                             states[w].bodies[pb].pose.position);
      contacts.set(w, c++, {pa, pb, mid, Vec3::UnitY(), -.001, .5});
    }
    contacts.counts[w] = c;
  }

  const bool fp32 = GENERATE(false, true);
  gpu::JointSolverOptions config;
  config.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                       : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions opts;
  opts.tolerance = fp32 ? 1e-4 : 1e-8;
  opts.warm_start = false;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_states(states);
  batch.set_joint_drives(drives);
  batch.set_joint_targets(targets);
  batch.step_with_contacts(.001, contacts.upload(), opts);

  const auto reports = batch.articulated_reports();
  const auto actual_states = batch.states();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].solve.contacts == contacts.counts[w]);
    CHECK(reports[w].solve.joint_error <= opts.tolerance);
    CHECK(reports[w].solve.feasibility_error <= opts.tolerance);
    CHECK(reports[w].solve.complementarity_error <= opts.tolerance);
    CHECK(reports[w].solve.friction_error <= opts.tolerance);
  }

  // Cross-check world 0 (decoupled 8+8) and world 3 (coupled 17) against host Step::solve.
  const auto properties = packed::pack_model(model);
  const auto input = packed::pack_states(model, states);
  const auto loads =
      packed::pack_forces(model, std::vector<Forces>(worlds, zero_forces(model)));
  std::vector<double> host_targets(model.joints.size() * worlds);
  for (int w = 0; w < worlds; ++w) {
    for (std::size_t j = 0; j < model.joints.size(); ++j) {
      host_targets[j * worlds + w] = targets[w * model.joints.size() + j];
    }
  }
  std::vector<tree::HingeDrive> host_drives(model.bodies.size());
  for (int j = 0; j < int(model.joints.size()); ++j) {
    const int child = nodes[model.joints[j].a].parent == model.joints[j].b
                          ? model.joints[j].a
                          : model.joints[j].b;
    host_drives[child] = {host_targets.data() + j * worlds, 200., 4., .005};
  }
  std::vector<tree::BodyWork> work(model.bodies.size() * worlds);
  std::vector<packed::Vector> impulses(24 * worlds);
  std::vector<double> expected = input;
  tree::Step host_step{nodes.data(),  properties.data(), int(model.bodies.size()),
                       worlds,        0,                 input.data(),
                       loads.data(),  expected.data(),   work.data(),
                       .001,          {0, 0, -9.81},     host_drives.data()};
  for (int w : {0, 1, 3}) {
    host_step.world = w;
    gpu::ArticulatedSolveReport hr;
    REQUIRE(host_step.solve({contacts.host.data(), contacts.counts.data(),
                             contacts.status.data(), 24},
                            opts, impulses.data(), hr));
    const auto expected_world =
        packed::unpack_states(model, worlds, expected)[w];
    compare(actual_states[w], expected_world, fp32 ? 1e-3 : 1e-6);
  }
}

TEST_CASE("CUDA ABA active-count dispatch handles mixed capacities and >32 "
          "coupled contacts") {
  // Single floating box with up to 36 contacts (exercises buckets 0, 1, 2, 3
  // in one batch on a single-tree model with capacity = 40).
  ModelBuilder b;
  const auto box = b.add_body("box", 4., Mat3::Identity());
  const auto model = b.build();
  constexpr int worlds = 5;
  std::vector<State> states(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    states[w].bodies[box].velocity = {0., 0., -.2};
  }
  Contacts contacts(worlds, 40);
  const int counts[worlds] = {0, 4, 12, 20, 36};
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = counts[w];
    for (int i = 0; i < counts[w]; ++i) {
      const double angle = 2. * std::numbers::pi * i / std::max(counts[w], 1);
      contacts.set(w, i,
                   {0, box, {.2 * std::cos(angle), .2 * std::sin(angle), 0.},
                    Vec3::UnitZ(), 0., .5});
    }
  }
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload());
  const auto reports = batch.articulated_reports();
  const auto out = batch.states();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].solve.contacts == counts[w]);
    CHECK(reports[w].solve.feasibility_error <= 1e-8);
    CHECK(reports[w].solve.complementarity_error <= 1e-8);
    CHECK(reports[w].solve.friction_error <= 1e-8);
    if (counts[w] > 0) {
      CHECK(std::abs(out[w].bodies[box].velocity.z()) < 1e-7);
    }
  }
}

TEST_CASE("CUDA ABA solves mixed-inertia opposing pinches and coupled "
          "dexterous grasps") {
  // Mixed-inertia bimanual manipulation system:
  // - Heavy floating base (30 kg) with 4-point ground foot support
  // - Two 2-DOF lightweight finger chains (0.012 kg distal tips, I ~ 1e-6,
  //   matching Allegro fingertip mass/inertia) pinching a free 0.15 kg cube
  //   from opposite (+Y / -Y) sides and lifting it purely via Coulomb friction.
  // Exercises equilibrated ADMM + coupled semismooth Newton in both the warp
  // path (world 0: 6 coupled contacts) and block48 path (world 1: 12 coupled
  // contacts = 8 foot points + 4 opposing tiny-inertia fingertip pinches).
  ModelBuilder b;
  const int base = b.add_body(
      "base", 30., Vec3{1.0, 1.0, 1.0}.asDiagonal(), {{0., 0., .5}});
  const Mat3 link_I = Vec3{2e-5, 2e-5, 2e-5}.asDiagonal();
  const Mat3 tip_I = Vec3{1.5e-6, 1.5e-6, 1.5e-6}.asDiagonal();
  // Four 2-link fingers hanging down on opposite (+Y / -Y) sides, rotating
  // around world +X so positive/negative angle sweeps directly along +-Y.
  const auto axis_x = rotation_increment(Vec3{0., std::numbers::pi / 2., 0.});
  int tips[4]{};
  for (int side = 0; side < 2; ++side) {
    const double sy = side == 0 ? 1. : -1.;
    for (int f = 0; f < 2; ++f) {
      const double fx = f == 0 ? -.02 : .02;
      const int prox = b.add_body("prox_" + std::to_string(side * 2 + f), .04,
                                  link_I, {{fx, sy * .032, .45}});
      const int dist = b.add_body("tip_" + std::to_string(side * 2 + f), .012,
                                  tip_I, {{fx, sy * .032, .40}});
      b.add_joint(JointType::Revolute, base, prox, {{fx, sy * .032, -.02}, axis_x},
                  {{0., 0., .03}, axis_x});
      b.add_joint(JointType::Revolute, prox, dist, {{0., 0., -.025}, axis_x},
                  {{0., 0., .025}, axis_x});
      tips[side * 2 + f] = dist;
    }
  }
  constexpr double half = .03;
  const double cube_m = .15;
  const double cube_I = cube_m * (2. * half) * (2. * half) / 6.;
  const int cube = b.add_body(
      "cube", cube_m, Vec3{cube_I, cube_I, cube_I}.asDiagonal(),
      {{0., 0., .40}});
  const auto model = b.build();

  constexpr int worlds = 2;
  std::vector<State> states(worlds, model.initial_state);
  // Base lands and slides slightly on ground feet (keeping all ground contacts
  // active) while the 150 g cube drops downward at -0.5 m/s between the 4
  // opposing 12 g fingertips -> pure Coulomb friction must catch/arrest it!
  for (int w = 0; w < worlds; ++w) {
    states[w].bodies[base].velocity = {.08, 0., -.05};
    for (int i = 2; i < cube; ++i) {
      states[w].bodies[i].velocity = {.08, 0., -.05};
    }
    states[w].bodies[cube].velocity = {0., 0., -.5};
  }
  std::vector<JointDrive> drives;
  std::vector<double> targets(worlds * model.joints.size(), 0.);
  for (int j = 0; j < int(model.joints.size()); ++j) {
    drives.push_back({j, 12.0, .2, 0., 0., 2e-4});
  }
  // Drive fingers inward toward y = 0 (+Y side needs -X rotation, -Y needs +X).
  for (int w = 0; w < worlds; ++w) {
    for (int j = 0; j < int(model.joints.size()); ++j) {
      const int finger = j / 2;
      const double sign = finger < 2 ? -1. : 1.;
      targets[w * model.joints.size() + j] = sign * .35;
    }
  }

  // World 0: 6 contacts (4 opposing fingertip pinches + 2 base ground slides) -> warp
  // World 1: 12 contacts (8 redundant base ground points + 4 opposing pinches) -> block48
  Contacts contacts(worlds, 16);
  for (int w = 0; w < worlds; ++w) {
    int c = 0;
    for (int k = 0; k < 4; ++k) {
      const double sy = k < 2 ? 1. : -1.;
      const double fx = (k % 2 == 0) ? -.02 : .02;
      contacts.set(w, c++,
                   {tips[k], cube, {fx, sy * half, .40}, {0., -sy, 0.}, -1e-4, .9});
    }
    const int n_feet = w == 0 ? 2 : 8;
    for (int k = 0; k < n_feet; ++k) {
      const double ang = 2. * std::numbers::pi * k / n_feet;
      contacts.set(w, c++,
                   {0, base, {.25 * std::cos(ang), .25 * std::sin(ang), 0.},
                    Vec3::UnitZ(), 0., .6});
    }
    contacts.counts[w] = c;
  }

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions copt;
  copt.tolerance = fp32 ? 1e-4 : 1e-8;
  copt.warm_start = false;

  gpu::BatchSimulator batch(model, worlds, 0, jopt);
  batch.set_states(states);
  batch.set_joint_drives(drives);
  batch.set_joint_targets(targets);
  batch.step_with_contacts(.001, contacts.upload(), copt);

  const auto reports = batch.articulated_reports();
  const auto out = batch.states();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(reports[w].solve.contacts == contacts.counts[w]);
    CHECK(reports[w].solve.joint_error <= copt.tolerance);
    CHECK(reports[w].solve.feasibility_error <= copt.tolerance);
    CHECK(reports[w].solve.complementarity_error <= copt.tolerance);
    CHECK(reports[w].solve.friction_error <= copt.tolerance);
    // Pure Coulomb friction from the 4 opposing 12 g fingertips must arrest
    // the falling cube significantly vs free-fall (-0.50981 m/s).
    CHECK(out[w].bodies[cube].velocity.z() > -0.45);
    // Heavy base must be supported by ground contacts (not falling through).
    CHECK(out[w].bodies[base].velocity.z() > -1e-3);
  }
}

TEST_CASE("GPU per-world contact fallback accepts bounded stalls") {
  ModelBuilder builder;
  const Mat3 inertia = Vec3{2. * (.04 + .01) / 12., 2. * (.09 + .01) / 12.,
                            2. * (.09 + .04) / 12.}
                           .asDiagonal();
  const auto body = builder.add_body("brick", 2., inertia);
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 2);
  Contacts contacts(2, 4);
  auto states = std::vector<State>(2, model.initial_state);
  // World 0: clean 1-point contact. World 1: 4-corner sliding brick with
  // slight spin (rank-6 redundant patch, 12 rows).
  states[0].bodies[body].pose.position = {0, 0, .05};
  states[0].bodies[body].velocity = {0, 0, -1e-3};
  states[1].bodies[body].pose.position = {0, 0, .05};
  states[1].bodies[body].velocity = {.2, .05, -.15};
  states[1].bodies[body].omega = {0, 0, .3};
  contacts.counts[0] = 1;
  contacts.set(0, 0, {0, body, {0, 0, 0}, Vec3::UnitZ(), 0, 0.});
  contacts.counts[1] = 4;
  constexpr double dx = .15, dy = .1;
  contacts.set(1, 0, {0, body, {-dx, -dy, 0}, Vec3::UnitZ(), 0, .5});
  contacts.set(1, 1, {0, body, {dx, -dy, 0}, Vec3::UnitZ(), 0, .5});
  contacts.set(1, 2, {0, body, {dx, dy, 0}, Vec3::UnitZ(), 0, .5});
  contacts.set(1, 3, {0, body, {-dx, dy, 0}, Vec3::UnitZ(), 0, .5});

  gpu::ContactSolverOptions options;
  REQUIRE(options.fallback_tolerance == 1e-3);

  // With normal budget, free-body semismooth Newton converges the redundant
  // sliding patch strictly to 1e-8 with zero fallback.
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto strict_reports = batch.contact_reports();
  for (int w = 0; w < 2; ++w) {
    REQUIRE_FALSE(strict_reports[w].accepted_fallback);
    valid(strict_reports[w], options);
  }

  // Cap iterations at 24 (before the iter-25 Newton step) so world 1 lands in
  // (1e-8, 1e-3] while world 0 still converges strictly.
  auto capped = options;
  capped.max_iterations = 24;
  capped.warm_start = false;
  capped.fallback_tolerance = 0;
  batch.set_states(states);
  REQUIRE_THROWS_AS(batch.step_with_contacts(.001, contacts.upload(), capped),
                    std::runtime_error);

  // Re-enabling default fallback_tolerance = 1e-3 accepts only world 1 via
  // fallback and keeps world 0 strict.
  capped.fallback_tolerance = 1e-3;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), capped);
  const auto fb_reports = batch.contact_reports();
  REQUIRE_FALSE(fb_reports[0].accepted_fallback);
  valid(fb_reports[0], capped);
  REQUIRE(fb_reports[1].accepted_fallback);
  REQUIRE(std::max({fb_reports[1].feasibility_error,
                    fb_reports[1].complementarity_error,
                    fb_reports[1].friction_error}) <=
          capped.fallback_tolerance);

  // Tightening fallback_tolerance below world 1's error still rejects.
  capped.fallback_tolerance = 1e-12;
  batch.set_states(states);
  REQUIRE_THROWS_AS(batch.step_with_contacts(.001, contacts.upload(), capped),
                    std::runtime_error);
}

TEST_CASE("GPU free-body wide contacts route to reduced_rows and lanes") {
  ModelBuilder builder;
  const Mat3 inertia = Vec3{2. * (.04 + .01) / 12., 2. * (.09 + .01) / 12.,
                            2. * (.09 + .04) / 12.}
                           .asDiagonal();
  const auto body = builder.add_body("brick", 2., inertia);
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 3);
  // Capacity 34 reserves 102 rows so world 0 exercises warp_rows (12 rows),
  // world 1 exercises reduced_rows + refine_sliding (48 rows, 16 sliding
  // contacts), and world 2 exceeds reduced_rows and routes to lanes (102 rows).
  Contacts contacts(3, 34);
  auto states = std::vector<State>(3, model.initial_state);
  for (int w = 0; w < 3; ++w) {
    states[w].bodies[body].pose.position = {0, 0, .05};
  }
  states[0].bodies[body].velocity = {.2, .05, -.15};
  states[0].bodies[body].omega = {0, 0, .3};
  states[1].bodies[body].velocity = {.25, .08, -.15};
  states[1].bodies[body].omega = {0, 0, .35};
  states[2].bodies[body].velocity = {0, 0, -.05};

  auto fill_ring = [&](int world, int count, double friction) {
    contacts.counts[world] = count;
    for (int i = 0; i < count; ++i) {
      const double angle = 6.283185307179586 * i / count;
      contacts.set(world, i,
                   {0, body, {.15 * std::cos(angle), .1 * std::sin(angle), 0},
                    Vec3::UnitZ(), 0, friction});
    }
  };
  fill_ring(0, 4, .5);
  fill_ring(1, 16, .5);
  fill_ring(2, 34, .5);

  gpu::ContactSolverOptions options;
  options.fallback_tolerance = 0;
  options.warm_start = true;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto first = batch.contact_reports();
  REQUIRE(first[0].rows == 12);
  REQUIRE(first[1].rows == 48);
  REQUIRE(first[2].rows == 102);
  for (int w = 0; w < 3; ++w) {
    REQUIRE_FALSE(first[w].accepted_fallback);
    valid(first[w], options);
  }

  // Second step exercises wide warm-start reuse for joint_rows == 0.
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto second = batch.contact_reports();
  for (int w = 0; w < 3; ++w) {
    REQUIRE_FALSE(second[w].accepted_fallback);
    valid(second[w], options);
  }
}

TEST_CASE("GPU joint elimination supports small <=32-row arms with wide contacts") {
  // 4-hinge (20 rows, serial_short) and 6-hinge (30 rows) serial arms both sit
  // at or below warp_joint_rows. Under Auto (Direct for joint-only steps),
  // contact steps still eliminate joints via a lazy sparse plan so both small
  // and wide (16-contact / 48-row) sliding manifolds converge strictly and
  // match CPU reference, while interleaved joint-only steps stay intact.
  const int links = GENERATE(4, 6);
  CAPTURE(links);
  ModelBuilder builder;
  int parent = 0;
  std::vector<int> bodies;
  for (int i = 0; i < links; ++i) {
    const auto link = builder.add_body(
        "link" + std::to_string(i), 1.5,
        Vec3{.02, .03, .04}.asDiagonal(),
        {{.2 * (i + .5), 0., .3}, Eigen::Quaterniond::Identity()});
    // Pitch/roll/yaw hinge axes so the arm has full 3D mobility at the ground.
    const Vec3 axis_rot = (i % 3 == 0) ? Vec3{1.5707963267948966, 0., 0.}
                        : (i % 3 == 1) ? Vec3{0., 1.5707963267948966, 0.}
                                       : Vec3{.3, -.4, .2};
    const Pose a{{i == 0 ? 0. : .1, 0., i == 0 ? .3 : 0.},
                 rotation_increment(axis_rot)};
    const Pose b{{-.1, 0., 0.}, a.orientation};
    builder.add_joint(JointType::Revolute, parent, link, a, b);
    bodies.push_back(link);
    parent = link;
  }
  const auto model = builder.build();
  gpu::JointSolverOptions jopts;
  jopts.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, 2, 0, jopts);
  Contacts contacts(2, 16);
  auto states = std::vector<State>(2, model.initial_state);
  states[0].bodies[parent].velocity = {.1, .05, -.2};
  states[1].bodies[parent].velocity = {.2, .06, -.15};
  states[1].bodies[bodies[links - 2]].velocity = {.1, -.04, -.1};

  const Vec3 tip = states[0].bodies[parent].pose.position;
  const Vec3 prev = states[0].bodies[bodies[links - 2]].pose.position;
  contacts.counts[0] = 2;
  contacts.set(0, 0, {0, parent, tip + Vec3{-.05, 0., -.02}, Vec3::UnitZ(), 0., 0.});
  contacts.set(0, 1, {0, parent, tip + Vec3{.05, 0., -.02}, Vec3::UnitZ(), 0., 0.});
  contacts.counts[1] = 16;
  for (int i = 0; i < 8; ++i) {
    const double angle = 6.283185307179586 * i / 8;
    const Vec3 off{.06 * std::cos(angle), .05 * std::sin(angle), -.02};
    contacts.set(1, i, {0, parent, tip + off, Vec3::UnitZ(), 0., .5});
    contacts.set(1, 8 + i, {0, bodies[links - 2], prev + off, Vec3::UnitZ(), 0., .5});
  }

  gpu::ContactSolverOptions options;
  options.joint_baumgarte = .2;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto reports = batch.contact_reports();
  REQUIRE(reports[0].rows == 5 * links + 2);
  REQUIRE(reports[1].rows == 5 * links + 48);
  for (int w = 0; w < 2; ++w) {
    REQUIRE(reports[w].eliminated_joints);
    REQUIRE_FALSE(reports[w].accepted_fallback);
    valid(reports[w], options);
  }
  const auto after_contact = batch.states();
  std::vector<HardContact> w0_contacts{
      {0, parent, tip + Vec3{-.05, 0., -.02}, Vec3::UnitZ(), 0., 0.},
      {0, parent, tip + Vec3{.05, 0., -.02}, Vec3::UnitZ(), 0., 0.}};

  // Verify reduced small and wide solves agree with full-system ADMM on GPU.
  auto full_opts = options;
  full_opts.eliminate_joints = false;
  full_opts.fallback_tolerance = 1e-3;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), full_opts);
  REQUIRE_FALSE(batch.contact_reports()[0].eliminated_joints);
  REQUIRE_FALSE(batch.contact_reports()[1].eliminated_joints);
  {
    INFO("world 0 reduced vs full GPU");
    compare(after_contact[0], batch.states()[0], 1e-6);
  }
  {
    INFO("world 1 wide reduced vs full GPU");
    compare(after_contact[1], batch.states()[1], 1e-5);
  }
  {
    INFO("world 0 reduced vs CPU reference");
    compare(after_contact[0],
            reference(model, states[0], zero_forces(model), w0_contacts, .001,
                      options),
            1e-6);
  }

  // Interleaving a joint-only Direct step still matches CPU reference, and a
  // second contact step reuses wide warm starts cleanly.
  batch.set_states(after_contact);
  batch.step(.001);
  const auto after_joint = batch.states();
  {
    INFO("world 0 interleaved joint-only step vs CPU reference");
    compare(after_joint[0],
            reference(model, after_contact[0], zero_forces(model), {}, .001,
                      options));
  }
  batch.step_with_contacts(.001, contacts.upload(), options);
  for (int w = 0; w < 2; ++w) {
    REQUIRE(batch.contact_reports()[w].eliminated_joints);
    REQUIRE_FALSE(batch.contact_reports()[w].accepted_fallback);
    valid(batch.contact_reports()[w], options);
  }
}

TEST_CASE("GPU low-rank contact solve takes many sliding points on one body") {
  ModelBuilder builder;
  const auto body = builder.add_body("brick", 2., Vec3{.01, .02, .02}.asDiagonal());
  const auto model = builder.build();
  const int count = GENERATE(24, 32, 60, 74);
  CAPTURE(count);
  gpu::BatchSimulator batch(model, 2);
  Contacts contacts(2, count);
  auto states = std::vector<State>(2, model.initial_state);
  std::vector<HardContact> points;
  for (int i = 0; i < count; ++i) {
    const double angle = 6.283185307179586 * i / count;
    points.push_back({0, body, {.15 * std::cos(angle), .1 * std::sin(angle), 0},
                      Vec3::UnitZ(), 0, .5});
  }
  for (int w = 0; w < 2; ++w) {
    states[w].bodies[body].pose.position = {0, 0, .05};
    states[w].bodies[body].velocity = {w ? .25 : 0., .08 * w, -.15};
    states[w].bodies[body].omega = {0, 0, .35 * w};
    contacts.counts[w] = count;
    for (int i = 0; i < count; ++i) {
      contacts.set(w, i, points[i]);
    }
  }
  gpu::ContactSolverOptions options;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  for (int step = 0; step < 3; ++step) {
    const auto before = batch.states();
    batch.step_with_contacts(.001, contacts.upload(), options);
    const auto reports = batch.contact_reports();
    for (int w = 0; w < 2; ++w) {
      CAPTURE(step, w);
      REQUIRE(reports[w].rows == 3 * count);
      REQUIRE_FALSE(reports[w].accepted_fallback);
      valid(reports[w], options);
      // The points are redundant, so compare momentum, not their impulses.
      const auto &a = before[w].bodies[body], &b = batch.states()[w].bodies[body];
      double normal = 0;
      for (int i = 0; i < count; ++i) {
        normal += reports[w].impulses[3 * i];
      }
      REQUIRE(std::abs(2. * (b.velocity.z() - a.velocity.z() + .00981) - normal) < 1e-9);
      REQUIRE(b.velocity.z() > -1e-7);
      REQUIRE(b.velocity.head<2>().norm() <= a.velocity.head<2>().norm() + 1e-9);
    }
  }
}

TEST_CASE("GPU low-rank contact solve couples two stacked bodies") {
  ModelBuilder builder;
  const Mat3 inertia = Vec3{.01, .02, .02}.asDiagonal();
  const int low = builder.add_body("low", 2., inertia, {{0, 0, .05}});
  const int high = builder.add_body("high", 1., inertia, {{0, 0, .15}});
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 1);
  Contacts contacts(1, 40);
  contacts.counts[0] = 40;
  for (int i = 0; i < 20; ++i) {
    const double angle = 6.283185307179586 * i / 20;
    const Vec3 rim{.1 * std::cos(angle), .1 * std::sin(angle), 0};
    contacts.set(0, i, {0, low, rim, Vec3::UnitZ(), 0, .5});
    contacts.set(0, 20 + i, {low, high, rim + Vec3{0, 0, .1}, Vec3::UnitZ(), 0, .5});
  }
  auto states = std::vector<State>(1, model.initial_state);
  states[0].bodies[high].velocity = {.2, 0, -.1};
  gpu::ContactSolverOptions options;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto report = batch.contact_reports()[0];
  REQUIRE(report.rows == 120);
  valid(report, options);
  double floor = 0, middle = 0;
  for (int i = 0; i < 20; ++i) {
    floor += report.impulses[3 * i];
    middle += report.impulses[3 * (20 + i)];
  }
  const auto after = batch.states()[0];
  REQUIRE(std::abs(after.bodies[high].velocity.z() + .1 + .00981 - middle) < 1e-9);
  REQUIRE(std::abs(2. * (after.bodies[low].velocity.z() + .00981) - floor + middle) < 1e-9);
}

TEST_CASE("GPU joint elimination takes more than 96 contact rows") {
  ModelBuilder builder;
  int parent = 0;
  for (int i = 0; i < 6; ++i) {
    const auto link = builder.add_body("link" + std::to_string(i), 1.5,
                                       Vec3{.02, .03, .04}.asDiagonal(),
                                       {{.2 * (i + .5), 0., .3},
                                        Eigen::Quaterniond::Identity()});
    const Vec3 turn = i % 3 == 0   ? Vec3{1.5707963267948966, 0., 0.}
                      : i % 3 == 1 ? Vec3{0., 1.5707963267948966, 0.}
                                   : Vec3{.3, -.4, .2};
    const Pose a{{i == 0 ? 0. : .1, 0., i == 0 ? .3 : 0.}, rotation_increment(turn)};
    builder.add_joint(JointType::Revolute, parent, link, a,
                      {{-.1, 0., 0.}, a.orientation});
    parent = link;
  }
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 2);
  Contacts contacts(2, 60);
  auto states = std::vector<State>(2, model.initial_state);
  const Vec3 tip = states[0].bodies[parent].pose.position;
  std::vector<HardContact> points[2];
  // World 0 stays under the packed factor's limit, world 1 exceeds it.
  for (int w = 0; w < 2; ++w) {
    states[w].bodies[parent].velocity = {.2, .06, -.15};
    const int count = contacts.counts[w] = w ? 60 : 30;
    for (int i = 0; i < count; ++i) {
      const double angle = 6.283185307179586 * i / count;
      const Vec3 off{.06 * std::cos(angle), .05 * std::sin(angle), -.02};
      points[w].push_back({0, parent, tip + off, Vec3::UnitZ(), 0., .5});
      contacts.set(w, i, points[w].back());
    }
  }
  gpu::ContactSolverOptions options;
  options.joint_baumgarte = .2;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto reduced = batch.states();
  const auto reports = batch.contact_reports();
  REQUIRE(reports[1].rows == 210);
  for (int w = 0; w < 2; ++w) {
    CAPTURE(w);
    REQUIRE(reports[w].eliminated_joints);
    REQUIRE_FALSE(reports[w].accepted_fallback);
    valid(reports[w], options);
    check_step(model, states[w], reduced[w], points[w], reports[w], .001,
               options.joint_baumgarte, 1e-7);
  }
}

TEST_CASE("GPU joint elimination keeps every contact on a separate body") {
  // An idle arm shares the model with a plug held on all sides, so no group
  // of points can stand in for the rest. 64 points exceed the elimination
  // kernel's 128 lanes.
  const int hinges = GENERATE(3, 6), count = GENERATE(33, 43, 64);
  CAPTURE(hinges, count);
  ModelBuilder builder;
  const int plug =
      builder.add_body("plug", .1, Vec3{1e-5, 1e-5, 1e-5}.asDiagonal());
  int parent = 0;
  for (int i = 0; i < hinges; ++i) {
    const auto link = builder.add_body("link" + std::to_string(i), 1.,
                                       Vec3{.002, .002, .002}.asDiagonal(),
                                       {{1., 0., .1 * (i + 1)},
                                        Eigen::Quaterniond::Identity()});
    const auto turn = rotation_increment(Vec3{0, i % 2 * 1.5707963267948966, 0});
    builder.add_joint(JointType::Revolute, parent, link,
                      {i ? Vec3{0, 0, .05} : Vec3{1., 0., .05}, turn},
                      {{0, 0, -.05}, turn});
    parent = link;
  }
  const auto model = builder.build();
  gpu::BatchSimulator batch(model, 1);
  Contacts contacts(1, count);
  contacts.counts[0] = count;
  std::vector<HardContact> points;
  for (int i = 0; i < count; ++i) {
    const double angle = 6.283185307179586 * i / count;
    const Vec3 out{std::cos(angle), std::sin(angle), 0};
    points.push_back({0, plug, .01 * out + Vec3{0, 0, .003 * (i % 5)}, -out, 0., .5});
    contacts.set(0, i, points.back());
  }
  auto states = std::vector<State>(1, model.initial_state);
  states[0].bodies[plug].velocity = {.01, .004, -.01};
  gpu::ContactSolverOptions options;
  options.penalty = .03;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto report = batch.contact_reports()[0];
  REQUIRE(report.eliminated_joints);
  valid(report, options);
  check_step(model, states[0], batch.states()[0], points, report, .001,
             options.joint_baumgarte, 1e-7);
}

TEST_CASE("GPU joint elimination takes a humanoid on more than 32 points") {
  // A floating base with 23 hinges has 29 degrees of freedom. Its 115 joint
  // rows and 34 points fill the default row limit to within one point.
  ModelBuilder builder;
  const auto add = [&](int parent, Vec3 at, Vec3 step, int index) {
    const int link = builder.add_body("link" + std::to_string(index), 1.5,
                                      Vec3{.02, .03, .025}.asDiagonal(),
                                      {at + step, Eigen::Quaterniond::Identity()});
    const Vec3 turns[] = {{0, 0, 0}, {1.5707963267948966, 0, 0},
                          {0, 1.5707963267948966, 0}};
    const auto turn = rotation_increment(turns[index % 3]);
    builder.add_joint(JointType::Revolute, parent, link, {.5 * step, turn},
                      {-.5 * step, turn});
    return link;
  };
  const Vec3 root{0, 0, .9};
  const int base = builder.add_body("base", 8., Vec3{.1, .1, .1}.asDiagonal(),
                                    {root, Eigen::Quaterniond::Identity()});
  int feet[2], index = 0;
  const auto chain = [&](int parent, Vec3 at, Vec3 step, int length) {
    for (int i = 0; i < length; ++i) {
      parent = add(parent, at, step, index++);
      at += step;
    }
    return parent;
  };
  feet[0] = chain(base, root, {0, .03, -.14}, 6);
  feet[1] = chain(base, root, {0, -.03, -.14}, 6);
  const int torso = chain(base, root, {0, 0, .2}, 1);
  chain(torso, root + Vec3{0, 0, .2}, {0, .12, -.02}, 5);
  chain(torso, root + Vec3{0, 0, .2}, {0, -.12, -.02}, 5);
  const auto model = builder.build();
  REQUIRE(model.joints.size() == 23);
  gpu::BatchSimulator batch(model, 1);
  Contacts contacts(1, 34);
  contacts.counts[0] = 34;
  auto states = std::vector<State>(1, model.initial_state);
  std::vector<HardContact> points;
  for (int i = 0; i < 34; ++i) {
    const int foot = feet[i % 2];
    const double angle = 6.283185307179586 * (i / 2) / 17;
    points.push_back({0, foot,
                      states[0].bodies[foot].pose.position +
                          Vec3{.09 * std::cos(angle), .04 * std::sin(angle), -.04},
                      Vec3::UnitZ(), 0., .6});
    contacts.set(0, i, points.back());
  }
  for (std::size_t i = 1; i < model.bodies.size(); ++i) {
    states[0].bodies[i].velocity = {.1, .03, -.2};
  }
  gpu::ContactSolverOptions options;
  options.fallback_tolerance = 0;
  batch.set_states(states);
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto report = batch.contact_reports()[0];
  REQUIRE(report.rows == 217);
  REQUIRE(report.eliminated_joints);
  valid(report, options);
  check_step(model, states[0], batch.states()[0], points, report, .001,
             options.joint_baumgarte, 1e-7);
}

TEST_CASE("GPU small-arm joint elimination falls back on rank-deficient four-bar") {
  const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
  const auto mechanism = examples::build_four_bar(.7, mount);
  const auto &model = mechanism.model;
  gpu::BatchSimulator batch(model, 1);
  Contacts contacts(1, 2);
  contacts.counts[0] = 1;
  const HardContact point{0, mechanism.coupler,
                          model.initial_state.bodies[mechanism.coupler].pose.position,
                          Vec3::UnitZ(), 0., .5};
  contacts.set(0, 0, point);
  gpu::ContactSolverOptions options;
  options.fallback_tolerance = 0;
  batch.step_with_contacts(.001, contacts.upload(), options);
  const auto report = batch.contact_reports()[0];
  // Four-bar has 20 rows of rank 17, so elimination declines and expands back
  // to full ADMM cleanly.
  REQUIRE_FALSE(report.eliminated_joints);
  valid(report, options);
  compare(batch.states()[0],
          reference(model, model.initial_state, zero_forces(model), {point},
                    .001, options));
}

TEST_CASE("GPU stream contact graph and 6-row mixed precision match FP64") {
  using Walk = examples::AnymalWalk;
  const auto model = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  auto base = examples::posed(model, Walk::stance);
  double lowest = 1e9;
  for (const auto &f : feet.spheres) {
    lowest = std::min(lowest,
                      world_point(model, base, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < base.bodies.size(); ++i) {
    base.bodies[i].pose.position.z() -= lowest;
  }
  constexpr int worlds = 16;
  std::vector<State> initial(worlds, base);
  for (int w = 0; w < worlds; ++w) {
    for (std::size_t i = 1; i < initial[w].bodies.size(); ++i) {
      initial[w].bodies[i].pose.position.z() += .002 * (w % 4);
      initial[w].bodies[i].velocity = {.1, 0, -.15};
    }
  }
  std::vector<JointDrive> drives;
  for (int j = 0; j < Walk::joints; ++j) {
    drives.push_back({j, Walk::stiffness, Walk::damping, Walk::stance[j], 0,
                      Walk::armature});
  }
  Contacts contacts(worlds, 4);
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = static_cast<int>(feet.spheres.size());
    for (std::size_t i = 0; i < feet.spheres.size(); ++i) {
      const auto &f = feet.spheres[i];
      const Vec3 p = world_point(model, initial[w], f.body, f.center);
      contacts.set(w, static_cast<int>(i),
                   {0, f.body, p - Vec3{0, 0, f.radius}, Vec3::UnitZ(),
                    p.z() - f.radius, .8});
    }
  }
  const auto batch_contacts = contacts.upload();

  auto run = [&](gpu::ContactSolverOptions opts, bool use_graph) {
    gpu::BatchSimulator sim(model, worlds);
    sim.set_joint_drives(drives);
    sim.set_states(initial);
    if (use_graph) {
      sim.step_with_contacts_stream(
          .001, 25, [&](cudaStream_t) { return batch_contacts; }, opts,
          {0, 0, -9.81}, /*use_graph=*/true, /*sync_each_step=*/false);
    } else {
      for (int s = 0; s < 25; ++s) {
        sim.step_with_contacts(.001, batch_contacts, opts);
      }
    }
    const auto reports = sim.contact_reports();
    int mixed_count = 0;
    for (int w = 0; w < worlds; ++w) {
      valid(reports[w], opts);
      mixed_count += reports[w].used_mixed_precision ? 1 : 0;
    }
    return std::pair{sim.states(), mixed_count};
  };

  gpu::ContactSolverOptions fp64_opts;
  fp64_opts.joint_baumgarte = fp64_opts.contact_baumgarte = .2;
  fp64_opts.precision = gpu::ContactPrecision::FP64;
  const auto [ref_states, ref_mixed] = run(fp64_opts, false);
  REQUIRE(ref_mixed == 0);

  // Alternating CUDA Graph capture must match ungraphed step_with_contacts.
  const auto [graph_states, graph_mixed] = run(fp64_opts, true);
  REQUIRE(graph_mixed == 0);
  for (int w = 0; w < worlds; ++w) {
    compare(graph_states[w], ref_states[w], 1e-11);
  }

  // Forced mixed precision at exact 1e-8 (fused fast refinement) matches FP64.
  auto mixed_1e8 = fp64_opts;
  mixed_1e8.precision = gpu::ContactPrecision::Mixed;
  const auto [m8_states, m8_mixed] = run(mixed_1e8, true);
  // Builds with more joint rows leave out some FP32 paths and use FP64 there.
  REQUIRE((gpu::wide_joints || m8_mixed > 0));
  for (int w = 0; w < worlds; ++w) {
    compare(m8_states[w], ref_states[w], 1e-7);
  }

  // Mixed precision at RL tolerance 1e-4 (single-pass FP32 ADMM) agrees closely.
  auto mixed_1e4 = fp64_opts;
  mixed_1e4.precision = gpu::ContactPrecision::Auto;
  mixed_1e4.tolerance = mixed_1e4.impulse_tolerance = 1e-4;
  const auto [m4_states, m4_mixed] = run(mixed_1e4, true);
  REQUIRE((gpu::wide_joints || m4_mixed > 0));
  for (int w = 0; w < worlds; ++w) {
    compare(m4_states[w], ref_states[w], 5e-4);
  }
}

TEST_CASE("CUDA ABA torque limits match maximal and support prismatic drives") {
  // Part 1: Bounded revolute drives with mixed saturated/unsaturated worlds
  // must match the maximal GPU solver across multiple steps.
  const auto m = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  constexpr int worlds = 16;
  const auto base = examples::foot_start(m, feet, false, 0);
  std::vector<State> initial(worlds, base);
  std::vector<JointDrive> drives;
  for (std::size_t j = 0; j < m.joints.size(); ++j) {
    drives.push_back({static_cast<JointId>(j), 300.0, 12.0, 0.0, 0.0, 0.02,
                      /*effort_limit=*/18.0});
  }
  std::vector<double> targets(worlds * drives.size(), 0.0);
  for (int w = 0; w < worlds; ++w) {
    // Half the worlds command a large step that saturates effort_limit; the
    // other half stay near zero error and remain unsaturated.
    const double cmd = (w % 2 == 0) ? 0.8 : 0.01;
    for (std::size_t d = 0; d < drives.size(); ++d) {
      targets[w * drives.size() + d] = (d % 2 == 0) ? cmd : -cmd;
    }
  }
  Contacts contacts(worlds, 4);
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = static_cast<int>(feet.spheres.size());
    for (std::size_t i = 0; i < feet.spheres.size(); ++i) {
      const auto &f = feet.spheres[i];
      const Vec3 p = world_point(m, initial[w], f.body, f.center);
      contacts.set(w, static_cast<int>(i),
                   {0, f.body, p - Vec3{0, 0, f.radius}, Vec3::UnitZ(),
                    p.z() - f.radius, .8});
    }
  }
  const auto batch_contacts = contacts.upload();

  gpu::BatchSimulator maximal(m, worlds);
  maximal.set_joint_drives(drives);
  maximal.set_states(initial);
  maximal.set_joint_targets(targets);

  const bool fp32 = GENERATE(false, true);
  gpu::JointSolverOptions aba_jopt;
  aba_jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                         : gpu::JointSolver::Articulated;
  gpu::BatchSimulator aba(m, worlds, 0, aba_jopt);
  const auto base_bytes = aba.workspace_bytes();
  aba.set_joint_drives(drives);
  REQUIRE(aba.workspace_bytes() > base_bytes);
  aba.set_joint_drives({});
  REQUIRE(aba.workspace_bytes() == base_bytes);
  aba.set_joint_drives(drives);
  aba.set_states(initial);
  aba.set_joint_targets(targets);

  gpu::ContactSolverOptions copts;
  copts.joint_baumgarte = copts.contact_baumgarte = .1;
  copts.tolerance = copts.impulse_tolerance = fp32 ? 1e-5 : 1e-8;
  copts.fallback_tolerance = 0;

  for (int s = 0; s < 3; ++s) {
    maximal.step_with_contacts(.001, batch_contacts, copts);
    aba.step_with_contacts(.001, batch_contacts, copts);
  }
  REQUIRE(aba.drive_limit_solves() >= 1);
  const auto max_rep = maximal.contact_reports();
  const auto aba_rep = aba.articulated_reports();
  const auto max_states = maximal.states();
  const auto aba_states = aba.states();
  int sat_count = 0, unsat_count = 0;
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(aba_rep[w].solve.saturated_drives == max_rep[w].saturated_drives);
    if (aba_rep[w].solve.saturated_drives) {
      ++sat_count;
    } else {
      ++unsat_count;
    }
    compare(aba_states[w], max_states[w], fp32 ? 2e-4 : 1e-7);
    CHECK(aba_rep[w].solve.joint_error <= copts.tolerance);
    CHECK(aba_rep[w].solve.feasibility_error <= copts.tolerance);
    CHECK(aba_rep[w].solve.complementarity_error <= copts.tolerance);
    CHECK(aba_rep[w].solve.friction_error <= copts.tolerance);
  }
  REQUIRE(sat_count > 0);
  REQUIRE(unsat_count > 0);

  // Part 2: Prismatic drive with nonzero target_velocity and effort_limit
  // (including zero armature).
  ModelBuilder pb;
  const auto slider = pb.add_body("slider", 2.0, Mat3::Identity());
  pb.add_joint(JointType::Prismatic, 0, slider);
  const auto pmodel = pb.build();
  gpu::BatchSimulator psim(pmodel, 4, 0, aba_jopt);
  std::vector<JointDrive> pdrives{{0, 500.0, 20.0, 0.0, 1.5, 0.0, 10.0}};
  psim.set_joint_drives(pdrives);
  std::vector<double> ptargets{0.01, 1.0, -1.0, 0.0};
  psim.set_joint_targets(ptargets);
  psim.step(.002, Vec3::Zero());
  const auto pstates = psim.states();
  const auto prep = psim.articulated_reports();
  // Worlds 1 and 2 have huge position error -> clamped to +/- 10 N.
  // dv = +/- dt * 10 / 2 = +/- 0.01 m/s.
  REQUIRE(prep[1].solve.saturated_drives);
  REQUIRE(prep[2].solve.saturated_drives);
  REQUIRE(std::abs(pstates[1].bodies[slider].velocity.z() - 0.01) <
          (fp32 ? 1e-5 : 1e-12));
  REQUIRE(std::abs(pstates[2].bodies[slider].velocity.z() + 0.01) <
          (fp32 ? 1e-5 : 1e-12));
  // World 3 has target=0, q=0, target_velocity=1.5 -> requests 20*1.5 = 30 N -> clamped +10 N!
  REQUIRE(prep[3].solve.saturated_drives);
  REQUIRE(std::abs(pstates[3].bodies[slider].velocity.z() - 0.01) <
          (fp32 ? 1e-5 : 1e-12));
}

TEST_CASE("CUDA ArticulatedFP32 per-world FP64 fallback rescues tight worlds") {
  const auto m = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  constexpr int worlds = 16;
  const auto base = examples::foot_start(m, feet, false, 0);
  std::vector<State> initial(worlds, base);
  for (int w = 0; w < worlds; ++w) {
    initial[w].bodies[1].velocity = {.3, -.2, -.4};
  }
  Contacts contacts(worlds, 4);
  for (int w = 0; w < worlds; ++w) {
    // Only odd worlds have active frictional foot contacts; even worlds are free.
    if (w % 2 == 1) {
      contacts.counts[w] = static_cast<int>(feet.spheres.size());
      for (std::size_t i = 0; i < feet.spheres.size(); ++i) {
        const auto &f = feet.spheres[i];
        const Vec3 p = world_point(m, initial[w], f.body, f.center);
        contacts.set(w, static_cast<int>(i),
                     {0, f.body, p - Vec3{0, 0, f.radius}, Vec3::UnitZ(),
                      p.z() - f.radius, .8});
      }
    }
  }
  const auto input = contacts.upload();

  // Tight 1e-9 tolerance exceeds FP32 precision on joint/contact checks,
  // triggering per-world FP64 fallback.
  gpu::ContactSolverOptions tight;
  tight.tolerance = 1e-9;
  tight.fallback_tolerance = 0;

  // With direct_fallback = false, pure FP32 must reject at 1e-9.
  gpu::JointSolverOptions no_fb_opt;
  no_fb_opt.solver = gpu::JointSolver::ArticulatedFP32;
  no_fb_opt.direct_fallback = false;
  gpu::BatchSimulator no_fb(m, worlds, 0, no_fb_opt);
  no_fb.set_states(initial);
  REQUIRE_THROWS_AS(no_fb.step_with_contacts(.001, input, tight),
                    std::runtime_error);
  REQUIRE(no_fb.time() == 0);

  // With default direct_fallback = true, failed FP32 worlds retry in FP64 and
  // match pure Articulated FP64.
  gpu::JointSolverOptions fb_opt;
  fb_opt.solver = gpu::JointSolver::ArticulatedFP32;
  gpu::BatchSimulator fb(m, worlds, 0, fb_opt);
  fb.set_states(initial);
  fb.step_with_contacts(.001, input, tight);

  gpu::JointSolverOptions ref_opt;
  ref_opt.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator ref(m, worlds, 0, ref_opt);
  ref.set_states(initial);
  ref.step_with_contacts(.001, input, tight);

  const auto fb_rep = fb.articulated_reports();
  const auto fb_states = fb.states();
  const auto ref_states = ref.states();
  int rescued = 0;
  for (int w = 0; w < worlds; ++w) {
    CHECK(fb_rep[w].solve.joint_error <= tight.tolerance);
    CHECK(fb_rep[w].solve.feasibility_error <= tight.tolerance);
    CHECK(fb_rep[w].solve.complementarity_error <= tight.tolerance);
    CHECK(fb_rep[w].solve.friction_error <= tight.tolerance);
    if (fb_rep[w].solve.used_fallback) {
      ++rescued;
      compare(fb_states[w], ref_states[w], 1e-11);
    }
  }
  REQUIRE(rescued > 0);
}

TEST_CASE("CUDA ABA step_with_contacts_stream matches ungraphed with CUDA Graphs") {
  using Walk = examples::AnymalWalk;
  const auto model = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  auto base = examples::posed(model, Walk::stance);
  double lowest = 1e9;
  for (const auto &f : feet.spheres) {
    lowest =
        std::min(lowest, world_point(model, base, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < base.bodies.size(); ++i) {
    base.bodies[i].pose.position.z() -= lowest;
  }
  constexpr int worlds = 16;
  std::vector<State> initial(worlds, base);
  for (int w = 0; w < worlds; ++w) {
    for (std::size_t i = 1; i < initial[w].bodies.size(); ++i) {
      initial[w].bodies[i].pose.position.z() += .002 * (w % 4);
      initial[w].bodies[i].velocity = {.1, 0, -.15};
    }
  }
  std::vector<JointDrive> drives;
  for (int j = 0; j < Walk::joints; ++j) {
    drives.push_back({j, Walk::stiffness, Walk::damping, Walk::stance[j], 0,
                      Walk::armature});
  }
  Contacts contacts(worlds, 4);
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = static_cast<int>(feet.spheres.size());
    for (std::size_t i = 0; i < feet.spheres.size(); ++i) {
      const auto &f = feet.spheres[i];
      const Vec3 p = world_point(model, initial[w], f.body, f.center);
      contacts.set(w, static_cast<int>(i),
                   {0, f.body, p - Vec3{0, 0, f.radius}, Vec3::UnitZ(),
                    p.z() - f.radius, .8});
    }
  }
  const auto batch_contacts = contacts.upload();

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions copts;
  copts.joint_baumgarte = copts.contact_baumgarte = .2;
  copts.tolerance = fp32 ? 1e-4 : 1e-8;

  auto run_mode = [&](int mode) {
    // 0: ungraphed step_with_contacts, 1: async stream, 2: CUDA Graph stream
    gpu::BatchSimulator sim(model, worlds, 0, jopt);
    sim.set_joint_drives(drives);
    sim.set_states(initial);
    // Run 15 steps, update targets mid-rollout (must reuse captured graph!),
    // then run 10 more steps.
    std::vector<double> targets2(worlds * drives.size());
    for (int w = 0; w < worlds; ++w) {
      for (int j = 0; j < Walk::joints; ++j) {
        targets2[w * Walk::joints + j] = Walk::stance[j] + 0.05 * ((j % 2) ? 1 : -1);
      }
    }
    auto step_n = [&](int n) {
      if (mode == 0) {
        for (int s = 0; s < n; ++s) {
          sim.step_with_contacts(.001, batch_contacts, copts);
        }
      } else {
        sim.step_with_contacts_stream(
            .001, n, [&](cudaStream_t) { return batch_contacts; }, copts,
            {0, 0, -9.81}, /*use_graph=*/mode == 2, /*sync_each_step=*/false);
      }
    };
    step_n(15);
    sim.set_joint_targets(targets2);
    step_n(10);
    const auto rep = sim.articulated_reports();
    for (int w = 0; w < worlds; ++w) {
      CHECK(rep[w].solve.joint_error <= copts.tolerance);
      CHECK(rep[w].solve.feasibility_error <= copts.tolerance);
      CHECK(rep[w].solve.complementarity_error <= copts.tolerance);
      CHECK(rep[w].solve.friction_error <= copts.tolerance);
    }
    return sim.states();
  };

  const auto ref = run_mode(0);
  const auto stream_states = run_mode(1);
  const auto graph_states = run_mode(2);
  for (int w = 0; w < worlds; ++w) {
    compare(stream_states[w], ref[w], 1e-11);
    compare(graph_states[w], ref[w], 1e-11);
  }

  // Multi-tree island path (prepare_islands + warp/block48) under CUDA Graph.
  {
    ModelBuilder mb;
    const auto b1 = mb.add_body("a", 1.5, Mat3::Identity(), {{0, 0, .5}});
    const auto b2 = mb.add_body("b", 1.0, Mat3::Identity(), {{2, 0, .5}});
    const auto m2 = mb.build();
    std::vector<State> s2(worlds, m2.initial_state);
    for (int w = 0; w < worlds; ++w) {
      s2[w].bodies[b1].velocity = {.2, -.1, -.3};
      s2[w].bodies[b2].velocity = {-.15, .1, -.25};
    }
    Contacts c2(worlds, 10);
    for (int w = 0; w < worlds; ++w) {
      // 9 contacts on tree 0 (block48) + 1 contact on tree 1 (warp).
      c2.counts[w] = 10;
      for (int k = 0; k < 9; ++k) {
        const double ang = 2 * 3.141592653589793 * k / 9.0;
        c2.set(w, k, {0, b1, {.2 * std::cos(ang), .2 * std::sin(ang), 0},
                      Vec3::UnitZ(), 0, .6});
      }
      c2.set(w, 9, {0, b2, {2, 0, 0}, Vec3::UnitZ(), 0, .6});
    }
    const auto up2 = c2.upload();
    gpu::BatchSimulator ref2(m2, worlds, 0, jopt), gr2(m2, worlds, 0, jopt);
    ref2.set_states(s2);
    gr2.set_states(s2);
    for (int s = 0; s < 10; ++s) {
      ref2.step_with_contacts(.001, up2, copts);
    }
    gr2.step_with_contacts_stream(
        .001, 10, [&](cudaStream_t) { return up2; }, copts, {0, 0, -9.81},
        /*use_graph=*/true, /*sync_each_step=*/false);
    const auto rs2 = ref2.states(), gs2 = gr2.states();
    for (int w = 0; w < worlds; ++w) {
      compare(gs2[w], rs2[w], 1e-11);
    }
  }

  // Also verify ArticulatedFP32 CUDA Graph on-device FP64 fallback at 1e-9.
  if (fp32) {
    gpu::BatchSimulator sim(model, worlds, 0, jopt);
    sim.set_joint_drives(drives);
    sim.set_states(initial);
    auto tight = copts;
    tight.tolerance = 1e-9;
    tight.fallback_tolerance = 0;
    sim.step_with_contacts_stream(
        .001, 5, [&](cudaStream_t) { return batch_contacts; }, tight,
        {0, 0, -9.81}, /*use_graph=*/true, /*sync_each_step=*/false);
    const auto rep = sim.articulated_reports();
    int used_fb = 0;
    for (int w = 0; w < worlds; ++w) {
      CHECK(rep[w].solve.joint_error <= tight.tolerance);
      CHECK(rep[w].solve.feasibility_error <= tight.tolerance);
      CHECK(rep[w].solve.complementarity_error <= tight.tolerance);
      CHECK(rep[w].solve.friction_error <= tight.tolerance);
      used_fb += rep[w].solve.used_fallback ? 1 : 0;
    }
    REQUIRE(used_fb > 0);
  }
}

TEST_CASE("CUDA ABA block96 wide-island FP64 and FP32 Newton solves 30 coupled contacts") {
  // 30 coupled frictional contacts in a single island (rows = 90 > 68, where
  // FP64 dense J + LM overflows shared memory and uses wide_newton scratch):
  // three 25 kg mobile bases each with 8 redundant ground contacts (24 total),
  // collaboratively supporting a 4 kg crate on 6 frictional pads (30 contacts
  // total in one connected island). Pure PGS requires >900 sweeps.
  ModelBuilder b;
  int bases[3];
  for (int r = 0; r < 3; ++r) {
    const double a = 2.0 * 3.141592653589793 * r / 3.0;
    bases[r] = b.add_body("base_" + std::to_string(r), 25.0,
                          Mat3::Identity() * 2.5,
                          {{std::cos(a), std::sin(a), 0.5}});
  }
  const int box = b.add_body("crate", 4.0, Vec3{0.06, 0.06, 0.1}.asDiagonal(),
                             {{0, 0, 0.9}});
  const auto model = b.build();

  constexpr int worlds = 8;
  std::vector<State> initial(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    for (int r = 0; r < 3; ++r) {
      initial[w].bodies[bases[r]].velocity = {0.05 * (r - 1), -0.04, -0.15};
    }
    initial[w].bodies[box].velocity = {0.08 + 0.02 * (w % 3 - 1), 0.03, -0.2};
  }
  Contacts contacts(worlds, 30);
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = 30;
    int idx = 0;
    for (int r = 0; r < 3; ++r) {
      const double a = 2.0 * 3.141592653589793 * r / 3.0;
      const double cx = std::cos(a), cy = std::sin(a);
      for (int k = 0; k < 8; ++k) {
        const double ang = 2.0 * 3.141592653589793 * k / 8.0;
        const double rad = (k % 2 == 0) ? 0.14 : 0.08;
        contacts.set(w, idx++,
                     {0, bases[r],
                      {cx + rad * std::cos(ang), cy + rad * std::sin(ang), 0.0},
                      Vec3::UnitZ(), 0.0, 0.8});
      }
      const double sx = -std::sin(a), sy = std::cos(a);
      for (int k : {-1, 1}) {
        contacts.set(w, idx++,
                     {bases[r], box,
                      {0.8 * cx + 0.1 * k * sx, 0.8 * cy + 0.1 * k * sy, 0.85},
                      Vec3::UnitZ(), -1e-4, 0.8});
      }
    }
  }
  const auto input = contacts.upload();

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions copts;
  copts.tolerance = fp32 ? 1e-4 : 1e-8;
  copts.fallback_tolerance = 0;
  copts.warm_start = false;

  gpu::BatchSimulator sim(model, worlds, 0, jopt);
  sim.set_states(initial);
  sim.step_with_contacts(.001, input, copts);
  const auto rep = sim.articulated_reports();
  for (int w = 0; w < worlds; ++w) {
    CHECK(rep[w].solve.contacts == 30);
    CHECK(rep[w].solve.iterations + rep[w].solve.redistribution_iterations < 300);
    CHECK(rep[w].solve.joint_error <= copts.tolerance);
    CHECK(rep[w].solve.feasibility_error <= copts.tolerance);
    CHECK(rep[w].solve.complementarity_error <= copts.tolerance);
    CHECK(rep[w].solve.friction_error <= copts.tolerance);
  }
}

TEST_CASE("CUDA ABA proximity warm-start survives contact flicker and slot "
          "reordering in block96") {
  // Three 25 kg bases supporting a 4 kg crate with 30 coupled contacts.
  // Step 1 solves 30 contacts; Step 2 drops one contact (29 contacts) AND
  // reverses the slot order. Warm-start must match the remaining 29 contacts
  // by (body_a, body_b, position) and converge with strictly fewer iterations
  // than a cold solve.
  ModelBuilder b;
  int bases[3];
  for (int r = 0; r < 3; ++r) {
    const double a = 2.0 * 3.141592653589793 * r / 3.0;
    bases[r] = b.add_body("base_" + std::to_string(r), 25.0,
                          Mat3::Identity() * 2.5,
                          {{std::cos(a), std::sin(a), 0.5}});
  }
  const int box = b.add_body("crate", 4.0, Vec3{0.06, 0.06, 0.1}.asDiagonal(),
                             {{0, 0, 0.9}});
  const auto model = b.build();

  constexpr int worlds = 4;
  std::vector<State> initial(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    for (int r = 0; r < 3; ++r) {
      initial[w].bodies[bases[r]].velocity = {0.03 * (r - 1), -0.02, -0.05};
    }
    initial[w].bodies[box].velocity = {0.04, 0.02, -0.06};
  }
  std::vector<HardContact> base_pts;
  for (int r = 0; r < 3; ++r) {
    const double a = 2.0 * 3.141592653589793 * r / 3.0;
    const double cx = std::cos(a), cy = std::sin(a);
    for (int k = 0; k < 8; ++k) {
      const double ang = 2.0 * 3.141592653589793 * k / 8.0;
      const double rad = (k % 2 == 0) ? 0.14 : 0.08;
      base_pts.push_back(
          {0, bases[r],
           {cx + rad * std::cos(ang), cy + rad * std::sin(ang), 0.0},
           Vec3::UnitZ(), 0.0, 0.8});
    }
    const double sx = -std::sin(a), sy = std::cos(a);
    for (int k : {-1, 1}) {
      base_pts.push_back(
          {bases[r], box,
           {0.8 * cx + 0.1 * k * sx, 0.8 * cy + 0.1 * k * sy, 0.85},
           Vec3::UnitZ(), -1e-4, 0.8});
    }
  }
  REQUIRE(base_pts.size() == 30);

  Contacts c30(worlds, 30), c29_rev(worlds, 30);
  for (int w = 0; w < worlds; ++w) {
    c30.counts[w] = 30;
    for (int i = 0; i < 30; ++i) {
      c30.set(w, i, base_pts[i]);
    }
    // Drop slot 0 and reverse the remaining 29 contacts.
    c29_rev.counts[w] = 29;
    for (int i = 0; i < 29; ++i) {
      c29_rev.set(w, i, base_pts[29 - i]);
    }
  }
  const auto dev30 = c30.upload();
  const auto dev29 = c29_rev.upload();

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions warm_opts;
  warm_opts.tolerance = fp32 ? 1e-4 : 1e-8;
  warm_opts.fallback_tolerance = 0;
  warm_opts.warm_start = true;
  gpu::ContactSolverOptions cold_opts = warm_opts;
  cold_opts.warm_start = false;

  gpu::BatchSimulator sim_warm(model, worlds, 0, jopt);
  sim_warm.set_states(initial);
  // Step 1 arrests initial impact; Step 2 establishes steady-state 30-contact
  // support impulses; Step 3 flickers to 29 contacts in reversed slot order.
  sim_warm.step_with_contacts(.001, dev30, warm_opts);
  sim_warm.step_with_contacts(.001, dev30, warm_opts);
  const auto mid_states = sim_warm.states();
  sim_warm.step_with_contacts(.001, dev29, warm_opts);
  const auto warm_rep = sim_warm.articulated_reports();

  gpu::BatchSimulator sim_cold(model, worlds, 0, jopt);
  sim_cold.set_states(mid_states);
  sim_cold.step_with_contacts(.001, dev29, cold_opts);
  const auto cold_rep = sim_cold.articulated_reports();

  for (int w = 0; w < worlds; ++w) {
    REQUIRE(warm_rep[w].solve.contacts == 29);
    CHECK(warm_rep[w].solve.feasibility_error <= warm_opts.tolerance);
    CHECK(warm_rep[w].solve.complementarity_error <= warm_opts.tolerance);
    CHECK(warm_rep[w].solve.friction_error <= warm_opts.tolerance);
    const int warm_work =
        warm_rep[w].solve.iterations + warm_rep[w].solve.redistribution_iterations;
    const int cold_work =
        cold_rep[w].solve.iterations + cold_rep[w].solve.redistribution_iterations;
    CAPTURE(w, warm_work, cold_work, warm_rep[w].solve.sticking_iterations,
            cold_rep[w].solve.sticking_iterations);
    // Warm-start with flickered count + reversed slots should finish with
    // dramatically less work than cold-start (no heavy ADMM tail).
    CHECK(warm_work < cold_work);
    CHECK(warm_work <= (fp32 ? 35 : 20));
  }
}

TEST_CASE("CUDA ABA per-tree equilibrium sleeping, transitive waking, and "
          "support-loss waking") {
  // 5 passive free boxes:
  // - box 0 rests on ground, box 1 rests on top of box 0 (2-box stack)
  // - box 2, box 3, box 4 rest independently on ground
  // - box 5 starts in mid-air (must never sleep while falling!)
  ModelBuilder b;
  const double m = 1.0;
  const Mat3 I = Vec3{0.01, 0.01, 0.01}.asDiagonal();
  int box[6];
  box[0] = b.add_body("b0", m, I, {{0.0, 0.0, 0.1}});
  box[1] = b.add_body("b1", m, I, {{0.0, 0.0, 0.3}});
  box[2] = b.add_body("b2", m, I, {{1.0, 0.0, 0.1}});
  box[3] = b.add_body("b3", m, I, {{2.0, 0.0, 0.1}});
  box[4] = b.add_body("b4", m, I, {{3.0, 0.0, 0.1}});
  box[5] = b.add_body("b5_air", m, I, {{4.0, 0.0, 2.0}});
  const auto model = b.build();

  constexpr int worlds = 4;
  constexpr double dt = 0.002;
  const auto fill_contacts = [&](Contacts &cts, bool drop_box3_support) {
    for (int w = 0; w < worlds; ++w) {
      int k = 0;
      const auto add_4 = [&](int a, int bi, double cx, double cy, double z) {
        for (double sx : {-0.08, 0.08}) {
          for (double sy : {-0.08, 0.08}) {
            cts.set(w, k++,
                    {a, bi, {cx + sx, cy + sy, z}, Vec3::UnitZ(), 0.0, 0.8});
          }
        }
      };
      add_4(0, box[0], 0.0, 0.0, 0.0);
      add_4(box[0], box[1], 0.0, 0.0, 0.2);
      add_4(0, box[2], 1.0, 0.0, 0.0);
      if (!drop_box3_support) {
        add_4(0, box[3], 2.0, 0.0, 0.0);
      }
      add_4(0, box[4], 3.0, 0.0, 0.0);
      cts.counts[w] = k;
    }
  };
  Contacts full_cts(worlds, 24), drop3_cts(worlds, 24);
  fill_contacts(full_cts, false);
  fill_contacts(drop3_cts, true);
  const auto dev_full = full_cts.upload();
  const auto dev_drop3 = drop3_cts.upload();

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions copts;
  copts.tolerance = fp32 ? 1e-4 : 1e-8;
  copts.fallback_tolerance = 0;
  copts.enable_sleeping = true;
  copts.sleep_steps = 4;

  gpu::BatchSimulator sim(model, worlds, 0, jopt);
  // Run 6 steps: boxes 0..4 should be asleep after step 4, box 5 must stay awake!
  for (int s = 0; s < 6; ++s) {
    sim.step_with_contacts(dt, dev_full, copts);
  }
  auto rep = sim.articulated_reports();
  auto st = sim.states();
  for (int w = 0; w < worlds; ++w) {
    CHECK(rep[w].solve.sleeping_trees == 5);
    // Box 5 must have fallen under gravity (~0.5 * 9.81 * (6*0.002)^2).
    CHECK(st[w].bodies[box[5]].velocity.z() < -0.1);
    // Resting boxes must stay stationary.
    for (int i = 0; i < 5; ++i) {
      CHECK(st[w].bodies[box[i]].velocity.norm() < 1e-9);
    }
  }

  // Transitive wake: apply horizontal force ONLY to box 0 (bottom of stack).
  // Both box 0 AND stacked box 1 must wake immediately on this step;
  // boxes 2, 3, 4 must remain asleep (sleeping_trees == 3).
  std::vector<Forces> pushes(worlds, zero_forces(model));
  for (int w = 0; w < worlds; ++w) {
    pushes[w][box[0]].force = {50.0, 0.0, 0.0};
  }
  sim.set_forces(pushes);
  sim.step_with_contacts(dt, dev_full, copts);
  rep = sim.articulated_reports();
  st = sim.states();
  for (int w = 0; w < worlds; ++w) {
    CHECK(rep[w].solve.sleeping_trees == 3);
    CHECK(st[w].bodies[box[0]].velocity.x() > 0.02);
    CHECK(st[w].bodies[box[1]].velocity.x() > 0.01);
    CHECK(st[w].bodies[box[2]].velocity.norm() == 0.0);
  }

  // Support-loss wake: remove ground contacts under sleeping box 3 (with forces
  // cleared). Box 3 must wake immediately and fall under gravity!
  sim.set_forces(std::vector<Forces>(worlds, zero_forces(model)));
  sim.step_with_contacts(dt, dev_drop3, copts);
  rep = sim.articulated_reports();
  st = sim.states();
  for (int w = 0; w < worlds; ++w) {
    CHECK(rep[w].solve.sleeping_trees == 2); // boxes 2 and 4 still asleep
    CHECK(st[w].bodies[box[3]].velocity.z() < -0.015);
  }

  // CUDA Graph compatibility: reset states and run 10 graphed steps; boxes 0..4
  // must transition to sleep inside the captured CUDA Graph.
  sim.set_states(std::vector<State>(worlds, model.initial_state));
  sim.step_with_contacts_stream(
      dt, 10, [&](cudaStream_t) { return dev_full; }, copts, {0, 0, -9.81},
      /*use_graph=*/true, /*sync_each_step=*/false);
  rep = sim.articulated_reports();
  for (int w = 0; w < worlds; ++w) {
    CHECK(rep[w].solve.sleeping_trees == 5);
  }
}

TEST_CASE("CUDA ABA block-parallel tree-colored bucket 3 solves 60 coupled "
          "contacts across a 10-box pile") {
  // 10 free 1 kg boxes arranged in a 5-wide x 2-high coupled brickwork pile:
  // - 5 bottom boxes each with 4 ground contacts (20)
  // - 5 top boxes each bridging two bottom boxes (4 contacts per top box = 20,
  //   plus 4 lateral contacts between adjacent bottom boxes = 20 -> 60 coupled
  //   contacts in ONE single island -> bucket 3).
  ModelBuilder b;
  const double m = 1.0;
  const Mat3 I = Vec3{0.01, 0.01, 0.01}.asDiagonal();
  int bot[5], top[5];
  for (int i = 0; i < 5; ++i) {
    bot[i] = b.add_body("bot_" + std::to_string(i), m, I, {{i * 0.25, 0.0, 0.1}});
    top[i] = b.add_body("top_" + std::to_string(i), m, I,
                        {{i * 0.25 + 0.125, 0.0, 0.3}});
  }
  const auto model = b.build();

  constexpr int worlds = 4;
  std::vector<State> initial(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    for (int i = 0; i < 5; ++i) {
      initial[w].bodies[bot[i]].velocity = {0.01 * (w % 2), 0.0, -0.05};
      initial[w].bodies[top[i]].velocity = {-0.01, 0.01, -0.08};
    }
  }
  Contacts cts(worlds, 64);
  for (int w = 0; w < worlds; ++w) {
    int k = 0;
    for (int i = 0; i < 5; ++i) {
      const double cx = i * 0.25;
      for (double sx : {-0.08, 0.08}) {
        for (double sy : {-0.08, 0.08}) {
          cts.set(w, k++,
                  {0, bot[i], {cx + sx, sy, 0.0}, Vec3::UnitZ(), 0.0, 0.7});
        }
      }
      // Top box i rests on bot[i] (left half) and bot[(i+1)%5 or bot[i]] (right).
      const double tx = cx + 0.125;
      const int right_bot = i < 4 ? bot[i + 1] : bot[i];
      for (double sy : {-0.08, 0.08}) {
        cts.set(w, k++,
                {bot[i], top[i], {tx - 0.06, sy, 0.2}, Vec3::UnitZ(), 0.0, 0.7});
        cts.set(w, k++,
                {right_bot, top[i], {tx + 0.06, sy, 0.2}, Vec3::UnitZ(), 0.0,
                 0.7});
      }
      // Extra contact pair on top of bottom boxes to push island count to 50+.
      if (i < 4) {
        for (double sy : {-0.05, 0.05}) {
          cts.set(w, k++,
                  {bot[i], bot[i + 1], {cx + 0.125, sy, 0.1}, Vec3::UnitX(),
                   0.0, 0.5});
        }
      }
    }
    cts.counts[w] = k; // 20 + 20 + 8 = 48 coupled contacts in 1 island (>32)!
  }
  const auto dev = cts.upload();

  const bool fp32 = GENERATE(false, true);
  CAPTURE(fp32);
  gpu::JointSolverOptions jopt;
  jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                     : gpu::JointSolver::Articulated;
  gpu::ContactSolverOptions copts;
  copts.tolerance = fp32 ? 1e-4 : 1e-8;
  copts.fallback_tolerance = 0;
  copts.warm_start = true;

  gpu::BatchSimulator sim(model, worlds, 0, jopt);
  sim.set_states(initial);
  sim.step_with_contacts(.001, dev, copts);
  const auto r1 = sim.articulated_reports();
  const auto s1 = sim.states();
  sim.step_with_contacts(.001, dev, copts);
  const auto r2 = sim.articulated_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(r1[w].solve.contacts == 48);
    CHECK(r1[w].solve.feasibility_error <= copts.tolerance);
    CHECK(r1[w].solve.complementarity_error <= copts.tolerance);
    CHECK(r1[w].solve.friction_error <= copts.tolerance);
    CHECK(r2[w].solve.feasibility_error <= copts.tolerance);
    CHECK(r2[w].solve.complementarity_error <= copts.tolerance);
    CHECK(r2[w].solve.friction_error <= copts.tolerance);
    // Warm-start on step 2 should converge cleanly with equal or fewer iters.
    CHECK(r2[w].solve.iterations <= r1[w].solve.iterations);
    for (int i = 0; i < 5; ++i) {
      CHECK(std::abs(s1[w].bodies[bot[i]].velocity.z()) < (fp32 ? 1e-3 : 1e-6));
      CHECK(std::abs(s1[w].bodies[top[i]].velocity.z()) < (fp32 ? 1e-3 : 1e-6));
    }
  }
}

TEST_CASE("CUDA ABA bucket-3 matrix-free PADMM solves 100:1 mass-ratio stack "
          "and 156-contact 30-block cascade") {
  SECTION("100:1 heavy-on-light 40-contact coupled stack (triggers mf_hard)") {
    // 10 boxes in a physically bridged 3+2+3+2 brickwork stack where the top
    // layer is 20 kg and the lower three layers are 0.2 kg (100:1 mass ratio,
    // cond(S W S) ~ 8.9e4) -> pure PGS stalls, exercising equilibrated
    // matrix-free PADMM + symmetric colored Block-SSOR semismooth Newton.
    ModelBuilder b;
    const double xs_l0[3] = {0.0, 0.22, 0.44};
    const double xs_l1[2] = {0.11, 0.33};
    int l0[3], l1[2], l2[3], l3[2];
    const auto add_box = [&](const std::string &name, double mass, double x,
                             double z) {
      const double s = 0.2;
      const double inertia = mass * s * s / 6.0;
      const Mat3 I = Vec3{inertia, inertia, inertia}.asDiagonal();
      return b.add_body(name, mass, I, {{x, 0.0, z}});
    };
    for (int i = 0; i < 3; ++i) {
      l0[i] = add_box("l0_" + std::to_string(i), 0.2, xs_l0[i], 0.1);
    }
    for (int i = 0; i < 2; ++i) {
      l1[i] = add_box("l1_" + std::to_string(i), 0.2, xs_l1[i], 0.3);
    }
    for (int i = 0; i < 3; ++i) {
      l2[i] = add_box("l2_" + std::to_string(i), 0.2, xs_l0[i], 0.5);
    }
    for (int i = 0; i < 2; ++i) {
      l3[i] = add_box("l3_" + std::to_string(i), 20.0, xs_l1[i], 0.7);
    }
    const auto model = b.build();

    constexpr int worlds = 4;
    std::vector<State> initial(worlds, model.initial_state);
    for (int w = 0; w < worlds; ++w) {
      for (int i = 1; i <= 10; ++i) {
        initial[w].bodies[i].velocity = {0.03 * (i % 2 ? -1 : 1), 0.01, -0.05};
      }
    }
    Contacts cts(worlds, 48);
    for (int w = 0; w < worlds; ++w) {
      int k = 0;
      // Layer 0 (3 boxes) vs ground: 12 contacts.
      for (int i = 0; i < 3; ++i) {
        for (double sx : {-0.07, 0.07}) {
          for (double sy : {-0.07, 0.07}) {
            cts.set(w, k++,
                    {0, l0[i], {xs_l0[i] + sx, sy, 0.0}, Vec3::UnitZ(), 0.0,
                     0.8});
          }
        }
      }
      // Layer 1 (2 boxes) bridging layer 0: 8 contacts.
      for (int i = 0; i < 2; ++i) {
        for (double sy : {-0.07, 0.07}) {
          cts.set(w, k++,
                  {l0[i], l1[i], {xs_l1[i] - 0.06, sy, 0.2}, Vec3::UnitZ(), 0.0,
                   0.8});
          cts.set(w, k++,
                  {l0[i + 1], l1[i], {xs_l1[i] + 0.06, sy, 0.2}, Vec3::UnitZ(),
                   0.0, 0.8});
        }
      }
      // Layer 2 (3 boxes) resting on layer 1: 12 contacts.
      for (double sy : {-0.07, 0.07}) {
        for (double sx : {0.03, 0.08}) {
          cts.set(w, k++,
                  {l1[0], l2[0], {sx, sy, 0.4}, Vec3::UnitZ(), 0.0, 0.8});
        }
        cts.set(w, k++, {l1[0], l2[1], {0.16, sy, 0.4}, Vec3::UnitZ(), 0.0, 0.8});
        cts.set(w, k++, {l1[1], l2[1], {0.28, sy, 0.4}, Vec3::UnitZ(), 0.0, 0.8});
        for (double sx : {0.36, 0.41}) {
          cts.set(w, k++,
                  {l1[1], l2[2], {sx, sy, 0.4}, Vec3::UnitZ(), 0.0, 0.8});
        }
      }
      // Layer 3 (2 heavy 20 kg boxes) bridging layer 2: 8 contacts.
      for (int i = 0; i < 2; ++i) {
        for (double sy : {-0.07, 0.07}) {
          cts.set(w, k++,
                  {l2[i], l3[i], {xs_l1[i] - 0.06, sy, 0.6}, Vec3::UnitZ(), 0.0,
                   0.8});
          cts.set(w, k++,
                  {l2[i + 1], l3[i], {xs_l1[i] + 0.06, sy, 0.6}, Vec3::UnitZ(),
                   0.0, 0.8});
        }
      }
      cts.counts[w] = k; // 12 + 8 + 12 + 8 = 40 coupled contacts in 1 island.
    }
    const auto dev = cts.upload();

    const bool fp32 = GENERATE(false, true);
    CAPTURE(fp32);
    gpu::JointSolverOptions jopt;
    jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                       : gpu::JointSolver::Articulated;
    gpu::ContactSolverOptions copts;
    copts.tolerance = fp32 ? 1e-4 : 1e-8;
    copts.fallback_tolerance = 0;
    copts.warm_start = false;

    gpu::BatchSimulator sim(model, worlds, 0, jopt);
    sim.set_states(initial);
    sim.step_with_contacts(.001, dev, copts);
    const auto rep = sim.articulated_reports();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(rep[w].solve.contacts == 40);
      CHECK(rep[w].solve.redistribution_iterations > 0);
      CHECK(rep[w].solve.feasibility_error <= copts.tolerance);
      CHECK(rep[w].solve.complementarity_error <= copts.tolerance);
      CHECK(rep[w].solve.friction_error <= copts.tolerance);
    }
  }

  SECTION("156-contact 30-block colliding cascade (>128 contacts/island)") {
    // 30 free boxes (3 layers x 10 wide brickwork) hit from the side by a
    // heavy 10 kg ram -> 156 coupled frictional contacts in ONE island,
    // exercising the dual-contact-per-thread (count > 128) path in bucket 3.
    ModelBuilder b;
    const Mat3 I1 = Vec3{0.0067, 0.0067, 0.0067}.asDiagonal();
    int grid[3][10];
    for (int ly = 0; ly < 3; ++ly) {
      for (int c = 0; c < 10; ++c) {
        const double x = c * 0.22 + (ly % 2) * 0.11;
        const double z = 0.1 + ly * 0.2;
        grid[ly][c] =
            b.add_body("g_" + std::to_string(ly * 10 + c), 1.0, I1, {{x, 0, z}});
      }
    }
    const int ram = b.add_body("ram", 10.0, I1 * 10.0, {{-0.22, 0.0, 0.1}});
    const auto model = b.build();

    constexpr int worlds = 4;
    std::vector<State> initial(worlds, model.initial_state);
    for (int w = 0; w < worlds; ++w) {
      initial[w].bodies[ram].velocity = {0.8, 0.0, 0.0};
    }
    Contacts cts(worlds, 168);
    for (int w = 0; w < worlds; ++w) {
      int k = 0;
      // 10 bottom boxes + ram vs ground: 44 contacts.
      for (int c = 0; c < 10; ++c) {
        const double x = c * 0.22;
        for (double sx : {-0.07, 0.07}) {
          for (double sy : {-0.07, 0.07}) {
            cts.set(w, k++,
                    {0, grid[0][c], {x + sx, sy, 0.0}, Vec3::UnitZ(), 0.0, 0.6});
          }
        }
      }
      for (double sx : {-0.07, 0.07}) {
        for (double sy : {-0.07, 0.07}) {
          cts.set(w, k++,
                  {0, ram, {-0.22 + sx, sy, 0.0}, Vec3::UnitZ(), 0.0, 0.6});
        }
      }
      // Ram hitting grid[0][0] (2 contacts) + 9 horizontal pairs in layer 0 (18).
      for (double sy : {-0.05, 0.05}) {
        cts.set(w, k++, {ram, grid[0][0], {-0.11, sy, 0.1}, Vec3::UnitX(), 0.0, 0.5});
      }
      for (int c = 0; c < 9; ++c) {
        for (double sy : {-0.05, 0.05}) {
          cts.set(w, k++,
                  {grid[0][c], grid[0][c + 1], {c * 0.22 + 0.11, sy, 0.1},
                   Vec3::UnitX(), 0.0, 0.5});
        }
      }
      // Layer 1 resting on layer 0 (40 contacts) + layer 2 on layer 1 (40 contacts)
      // + 6 lateral contacts in layer 1 (12 contacts) -> 156 coupled contacts.
      for (int ly = 1; ly < 3; ++ly) {
        const double z = ly * 0.2;
        for (int c = 0; c < 10; ++c) {
          const int left_b = (ly == 1) ? grid[0][c] : grid[1][c > 0 ? c - 1 : 0];
          const int right_b =
              (ly == 1) ? grid[0][c < 9 ? c + 1 : 9] : grid[1][c];
          const double x = c * 0.22 + (ly % 2) * 0.11;
          for (double sy : {-0.06, 0.06}) {
            cts.set(w, k++,
                    {left_b, grid[ly][c], {x - 0.05, sy, z}, Vec3::UnitZ(), 0.0,
                     0.6});
            cts.set(w, k++,
                    {right_b, grid[ly][c], {x + 0.05, sy, z}, Vec3::UnitZ(), 0.0,
                     0.6});
          }
        }
      }
      for (int c = 0; c < 6; ++c) {
        for (double sy : {-0.05, 0.05}) {
          cts.set(w, k++,
                  {grid[1][c], grid[1][c + 1], {c * 0.22 + 0.22, sy, 0.3},
                   Vec3::UnitX(), 0.0, 0.5});
        }
      }
      cts.counts[w] = k;
    }
    const auto dev = cts.upload();

    const bool fp32 = GENERATE(false, true);
    CAPTURE(fp32);
    gpu::JointSolverOptions jopt;
    jopt.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                       : gpu::JointSolver::Articulated;
    gpu::ContactSolverOptions copts;
    copts.tolerance = fp32 ? 1e-4 : 1e-8;
    copts.fallback_tolerance = 0;
    copts.warm_start = false;

    gpu::BatchSimulator sim(model, worlds, 0, jopt);
    sim.set_states(initial);
    sim.step_with_contacts(.001, dev, copts);
    const auto rep = sim.articulated_reports();
    const auto st = sim.states();
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(rep[w].solve.contacts == 156);
      CHECK(rep[w].solve.feasibility_error <= copts.tolerance);
      CHECK(rep[w].solve.complementarity_error <= copts.tolerance);
      CHECK(rep[w].solve.friction_error <= copts.tolerance);
      // Impulse wave must propagate across the hit bottom row.
      CHECK(st[w].bodies[grid[0][0]].velocity.x() > 0.05);
      CHECK(st[w].bodies[ram].velocity.x() < 0.78);
    }
  }
}

#if RAPIDE_GPU_JOINT_ROWS >= 384
namespace {
// As check_step, with one implicit servo per hinge at zero angle and speed.
void check_hands(const Model &model, const State &before, const State &after,
                 const std::vector<HardContact> &contacts,
                 const gpu::ContactSolveReport &report, double dt, double beta,
                 const std::vector<JointDrive> &drives, double tolerance) {
  const auto joints = maximal::assemble_constraints(model, before);
  const int n = joints.jacobian.rows(), nc = contacts.size();
  const int per = drives.empty() ? 5 : 6, nb = int(model.joints.size()) * per;
  REQUIRE(report.rows == nb + 3 * nc);
  const Eigen::VectorXd v = maximal::velocities(model, after);
  Eigen::VectorXd momentum = v - maximal::velocities(model, before);
  for (const auto &body : model.bodies) {
    if (body.dynamic()) {
      const int o = body.velocity_offset;
      momentum(o + 5) += 9.81 * dt;
      momentum.segment<3>(o) = body.inertia * momentum.segment<3>(o);
      momentum.segment<3>(o + 3) *= body.mass;
    }
  }
  double law = 0;
  Eigen::VectorXd hard(n);
  for (std::size_t j = 0; j < model.joints.size(); ++j) {
    hard.segment<5>(5 * j) = Eigen::Map<const Eigen::VectorXd>(report.impulses + per * j, 5);
    if (per == 5) continue;
    const auto &joint = model.joints[j];
    const auto &d = drives[j];
    const Vec3 axis = before.bodies[joint.a].pose.orientation * joint.frame_a.orientation * Vec3::UnitZ();
    const Vec3 a = before.bodies[joint.a].pose.orientation.conjugate() * axis;
    const Vec3 b = before.bodies[joint.b].pose.orientation.conjugate() * axis;
    const double p = report.impulses[6 * j + 5];
    const int oa = model.bodies[joint.a].velocity_offset, ob = model.bodies[joint.b].velocity_offset;
    const double rate = b.dot(v.segment<3>(ob)) - a.dot(v.segment<3>(oa));
    momentum.segment<3>(oa) += a * p;
    momentum.segment<3>(ob) -= b * p;
    law = std::max(law, std::abs(p + dt * (d.stiffness * (dt * rate - d.target) + d.damping * rate) + d.armature * rate));
  }
  momentum -= joints.jacobian.transpose() * hard;
  const double gap = (joints.jacobian * v + beta / dt * joints.residual).lpNorm<Eigen::Infinity>();
  const auto cs = maximal::assemble_contacts(model, before, [&](const Model &, const State &, double) { return contacts; }, 1e6);
  double worst = 0;
  for (int i = 0; i < nc; ++i) {
    const Vec3 normal = contacts[i].normal;
    Mat3 frame;
    frame.col(0) = normal;
    frame.col(1) = (std::abs(normal.z()) < .9 ? Vec3{0, 0, 1} : Vec3{0, 1, 0}).cross(normal).normalized();
    frame.col(2) = normal.cross(frame.col(1));
    const Vec3 p = cs.frames[i].transpose() * frame * Eigen::Map<const Vec3>(report.impulses + nb + 3 * i);
    momentum -= cs.jacobian.row(i).transpose() * p.x() + cs.tangent_jacobian.middleRows(2 * i, 2).transpose() * p.tail<2>();
    const double vn = cs.jacobian.row(i) * v;
    const Eigen::Vector2d slip = cs.tangent_jacobian.middleRows(2 * i, 2) * v;
    const double limit = contacts[i].friction * p.x();
    worst = std::max({worst, -vn, -p.x(), std::abs(vn * p.x()), p.tail<2>().norm() - limit, std::abs(p.tail<2>().dot(slip) + limit * slip.norm())});
  }
  std::cout << "  check: momentum " << momentum.lpNorm<Eigen::Infinity>() << " joints " << gap << " servo " << law << " contact " << worst << std::endl;
  CHECK(momentum.lpNorm<Eigen::Infinity>() < tolerance);
  CHECK(gap < tolerance);
  CHECK(law < tolerance);
  CHECK(worst < tolerance);
}
double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
} // namespace

TEST_CASE("Hands: free fall matches the CPU", "[hands]") {
  const std::string name = GENERATE("g1", "g1_allegro");
  const auto model = examples::robot_model(name);
  constexpr int worlds = 256;
  gpu::JointSolverOptions options;
  options.baumgarte_factor = .2;
  gpu::BatchSimulator batch(model, worlds, 0, options);
  std::vector<State> start;
  for (int w = 0; w < worlds; ++w) start.push_back(examples::robot_start(model, name, w));
  batch.set_states(start);
  SolverOptions reference;
  reference.stabilization = ConstraintStabilization::Baumgarte;
  reference.baumgarte_joint_factor = .2;
  maximal::MaximalBackend cpu;
  cpu.setup(model, reference);
  cpu.set_state(start[3]);
  batch.step(.001);
  cpu.advance(.001, zero_forces(model), {0, 0, -9.81});
  const double t = seconds();
  for (int i = 1; i < 30; ++i) batch.step(.001);
  const double ms = (seconds() - t) / 29 * 1e3;
  for (int i = 1; i < 30; ++i) cpu.advance(.001, zero_forces(model), {0, 0, -9.81});
  const auto end = batch.states();
  double x = 0, u = 0;
  for (std::size_t i = 1; i < model.bodies.size(); ++i) {
    x = std::max(x, (end[3].bodies[i].pose.position - cpu.state().bodies[i].pose.position).norm());
    u = std::max(u, (end[3].bodies[i].omega - cpu.state().bodies[i].omega).norm());
  }
  std::cout << name << " fall rank " << batch.joint_reports()[3].rank << " " << ms << " ms per step of 256 worlds, position " << x << " spin " << u << std::endl;
  CHECK(x < 1e-8);
  CHECK(u < 1e-5);
}

TEST_CASE("Hands: servos and contacts satisfy the physics", "[hands]") {
  const std::string name = GENERATE("g1", "g1_allegro");
  const bool servos = GENERATE(false, true);
  const int count = GENERATE(0, 4, 8, 10, 16, 32);
  CAPTURE(name, servos, count);
  const auto model = examples::robot_model(name);
  const auto feet = examples::robot_feet(name);
  std::vector<int> tips;
  for (std::size_t i = 1; i < model.bodies.size(); ++i) {
    for (const char *end : {"link_3.0", "link_7.0", "link_11.0", "link_15.0"}) {
      if (model.bodies[i].name.ends_with(end)) tips.push_back(i);
    }
  }
  if (tips.empty()) {
    for (std::size_t i = 1; i < model.bodies.size(); ++i) {
      if (model.bodies[i].name.find("wrist") != std::string::npos) tips.push_back(i);
    }
  }
  constexpr int worlds = 64;
  gpu::BatchSimulator batch(model, worlds);
  std::vector<JointDrive> drives;
  for (std::size_t j = 0; servos && j < model.joints.size(); ++j) {
    const bool finger = model.bodies[model.joints[j].b].name.find("link_") != std::string::npos &&
                        model.bodies[model.joints[j].b].name.find(".0") != std::string::npos;
    drives.push_back({JointId(j), finger ? 3. : 100., finger ? .1 : 2., .02 * (j % 3), 0, finger ? 1e-4 : .01});
  }
  if (servos) batch.set_joint_drives(drives);
  State state = model.initial_state;
  for (std::size_t i = 1; i < model.bodies.size(); ++i) state.bodies[i].velocity = {.1, .03, -.2};
  std::vector<HardContact> points;
  for (int i = 0; i < count; ++i) {
    if (i < int(feet.spheres.size())) {
      const auto &s = feet.spheres[i];
      const Vec3 c = world_point(model, state, s.body, s.center);
      points.push_back({0, s.body, c - Vec3{0, 0, s.radius}, Vec3::UnitZ(), 0., .6});
    } else {
      const int body = tips[i % tips.size()];
      const Vec3 at = state.bodies[body].pose.position + Vec3{.008 * std::cos(2. * i), .008 * std::sin(2. * i), -.01};
      points.push_back({0, body, at, Vec3{.2 * std::sin(1. * i), .2 * std::cos(1. * i), 1.}.normalized(), 0., .8});
    }
  }
  Contacts contacts(worlds, std::max(count, 1));
  for (int w = 0; w < worlds; ++w) {
    contacts.counts[w] = w == 1 ? 0 : count; // World 1 is in flight.
    for (int i = 0; i < count; ++i) contacts.set(w, i, points[i]);
  }
  const std::vector<State> states(worlds, state);
  const auto input = contacts.upload();
  gpu::ContactSolverOptions options;
  options.penalty = .03;
  options.fallback_tolerance = 0;
  options.warm_start = false;
  batch.set_states(states);
  double ms = 0;
  try {
    for (int repeat = 0; repeat < 3; ++repeat) {
      batch.set_states(states);
      const double t = seconds();
      batch.step_with_contacts(.001, input, options);
      ms = (seconds() - t) * 1e3;
    }
  } catch (const std::exception &e) {
    std::cout << name << " servos " << servos << " contacts " << count << " FAILED " << e.what() << std::endl;
    FAIL_CHECK(e.what());
    return;
  }
  const auto report = batch.contact_reports()[worlds - 1];
  std::cout << name << " servos " << servos << " contacts " << count << " rows " << report.rows << " eliminated " << report.eliminated_joints
            << " iterations " << report.iterations << " " << ms << " ms per cold step of 64 worlds" << std::endl;
  check_hands(model, state, batch.states()[worlds - 1], points, report, .001, options.joint_baumgarte, drives, 1e-6);
  check_hands(model, state, batch.states()[1], {}, batch.contact_reports()[1], .001, options.joint_baumgarte, drives, 1e-6);
}

TEST_CASE("Hands: standing on both feet under servos", "[hands]") {
  const std::string name = GENERATE("g1", "g1_allegro");
  const auto model = examples::robot_model(name);
  const auto feet = examples::robot_feet(name);
  constexpr int worlds = 256, steps = 1000;
  gpu::BatchSimulator batch(model, worlds);
  std::vector<JointDrive> drives;
  for (std::size_t j = 0; j < model.joints.size(); ++j) {
    const auto &link = model.bodies[model.joints[j].b].name;
    const bool finger = link.find("link_") != std::string::npos && link.ends_with(".0");
    drives.push_back({JointId(j), finger ? 3. : 300., finger ? .1 : 10., finger ? .3 : 0., 0, finger ? 1e-4 : .01});
  }
  batch.set_joint_drives(drives);
  std::vector<State> states;
  for (int w = 0; w < worlds; ++w) states.push_back(examples::foot_start(model, feet, true, w));
  batch.set_states(states);
  examples::Ground ground(model, feet, worlds);
  gpu::ContactSolverOptions options;
  options.penalty = .03;
  std::vector<double> times;
  long iterations = 0, fallbacks = 0;
  int peak = 0;
  double residual = 0;
  for (int k = 0; k < steps; ++k) {
    const auto input = ground.detect(batch);
    const double t = seconds();
    batch.step_with_contacts(.001, input, options);
    times.push_back((seconds() - t) * 1e3);
    if (k % 20 == 19) {
      for (const auto &r : batch.contact_reports()) {
        iterations += r.iterations;
        fallbacks += r.accepted_fallback;
        peak = std::max(peak, r.contacts);
        residual = std::max({residual, r.feasibility_error, r.complementarity_error, r.friction_error});
      }
    }
  }
  std::sort(times.begin(), times.end());
  const auto end = batch.states();
  double gap = 0, low = 1e9, high = -1e9;
  for (const auto &s : end) {
    const auto c = maximal::assemble_constraints(model, s);
    gap = std::max({gap, c.position_error(), c.orientation_error()});
    low = std::min(low, s.bodies[1].pose.position.z());
    high = std::max(high, s.bodies[1].pose.position.z());
  }
  std::cout << name << " stand median " << times[steps / 2] << " p99 " << times[steps * 99 / 100] << " ms per step of 256 worlds, contacts up to " << peak
            << " mean iterations " << double(iterations) / (worlds * steps / 20) << " fallbacks " << fallbacks << " residual " << residual
            << " joint gap " << gap << " pelvis height " << low << " to " << high << " start " << states[0].bodies[1].pose.position.z() << std::endl;
  CHECK(gap < 1e-3);
  CHECK(fallbacks == 0);
}
#endif
