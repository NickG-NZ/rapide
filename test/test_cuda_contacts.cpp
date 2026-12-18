#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/admm.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/maximal/state.hpp"
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>
#include <limits>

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
  constexpr std::array rows{0, 1, 8, 9, 16, 17, 24, 25, 31, 32, 33};
  constexpr int worlds = rows.size();
  gpu::BatchSimulator batch(model, worlds);
  Contacts contacts(worlds, 33);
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
      for (int i = 0; i < gpu::max_contact_solver_rows; ++i) {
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
    options.warm_start = true;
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
    REQUIRE_THROWS_AS(batch.step_with_contacts(.005, contacts.upload(), options,
                                              Vec3{0, 0, -20}),
                      std::runtime_error);
    REQUIRE(batch.contact_reports()[0].impulses[0] == cold.impulses[0]);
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
    REQUIRE(std::abs(batch.states()[0].bodies[body].velocity.z() + .005 * 9.81) <
            1e-8);
  }
}
