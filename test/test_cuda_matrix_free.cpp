#include "examples/foot_collision.hpp"
#include "examples/models/feet.hpp"
#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/admm.hpp"
#include "rapide/maximal/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/maximal/state.hpp"
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cuda_runtime_api.h>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace rapide;

namespace {
void check_mf_state(const State &actual, const State &expected,
                    double pos_tol = 1e-8, double vel_tol = 1e-7) {
  REQUIRE(actual.bodies.size() == expected.bodies.size());
  for (std::size_t b = 0; b < actual.bodies.size(); ++b) {
    const auto &a = actual.bodies[b];
    const auto &r = expected.bodies[b];
    REQUIRE((a.pose.position - r.pose.position).norm() < pos_tol);
    REQUIRE(a.pose.orientation.angularDistance(r.pose.orientation) < pos_tol);
    REQUIRE((a.omega - r.omega).norm() < vel_tol);
    REQUIRE((a.velocity - r.velocity).norm() < vel_tol);
  }
}

void check_mf_report(const gpu::JointSolveReport &a,
                     const gpu::JointSolveReport &b) {
  REQUIRE(a.rank == b.rank);
  REQUIRE(a.iterations == b.iterations);
  REQUIRE(a.used_fallback == b.used_fallback);
  REQUIRE(a.stabilization_error == b.stabilization_error);
  for (int i = 0; i < gpu::max_joint_rows; ++i) {
    REQUIRE(a.impulses[i] == b.impulses[i]);
  }
}

Model build_slider_forest(int sliders) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .2, .02, -.01, .02, .3, .015, -.01, .015, .4;
  for (int i = 0; i < sliders; ++i) {
    const Pose pose{{.5 * i, .1 * (i % 7), .2},
                    rotation_increment(Vec3{.05 * (i % 5), -.03, .07})};
    const int body = builder.add_body("slider_" + std::to_string(i),
                                      1. + .1 * (i % 5), inertia, pose,
                                      {.01, -.02, .015});
    const Pose anchor{pose.position, pose.orientation};
    // Exercise static body on both sides (a=0 and b=0).
    if (i % 2 == 0) {
      builder.add_joint(JointType::Prismatic, 0, body, anchor, {});
    } else {
      builder.add_joint(JointType::Prismatic, body, 0, {}, anchor);
    }
  }
  return builder.build();
}

Model build_gpu_hinge_chain(int links, bool close_loop = false) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .02, .003, -.002, .003, .04, .001, -.002, .001, .05;
  int prev = 0;
  Vec3 joint_pos = Vec3::Zero();
  for (int i = 0; i < links; ++i) {
    // Geometrically exact chain; for close_loop, arch slightly and close at exact tip.
    const double angle =
        close_loop ? .15 * std::sin(2. * 3.141592653589793 * i / links)
                   : .15 * std::sin(.1 * i);
    const Eigen::Quaterniond q = rotation_increment(Vec3{0., 0., angle});
    const Vec3 half = q * Vec3{.1, 0., 0.};
    const Pose pose{joint_pos + half, q};
    const int body = builder.add_body("link_" + std::to_string(i),
                                      1. + .05 * (i % 5), inertia, pose);
    const Pose frame_a = i == 0 ? Pose{{0., 0., 0.}} : Pose{{.1, 0., 0.}};
    const Pose frame_b{{-.1, 0., 0.}};
    builder.add_joint(JointType::Revolute, prev, body, frame_a, frame_b);
    joint_pos += 2. * half;
    prev = body;
  }
  if (close_loop && links >= 3) {
    // Reversed static endpoint (dynamic -> static) closing at exact end position.
    builder.add_joint(JointType::Revolute, prev, 0, {{.1, 0., 0.}},
                      {joint_pos});
  }
  return builder.build();
}
} // namespace

TEST_CASE(
    "CUDA matrix-free solver matches CPU on loops, robots and preconditioners") {
  const auto precond = GENERATE(gpu::MatrixFreePreconditioner::Diagonal,
                                gpu::MatrixFreePreconditioner::BlockJacobi,
                                gpu::MatrixFreePreconditioner::BlockSSOR);
  // 1. Four-bar redundant loop (20 rows, rank 17), uneven batch.
  {
    const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
    const auto mechanism = examples::build_four_bar(.7, mount);
    const auto &model = mechanism.model;
    constexpr int worlds = 67;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner = precond;
    config.baumgarte_factor = .2;
    config.profile = true;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == 20);
    REQUIRE(batch.workspace_bytes() > 0);

    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    std::vector<maximal::MaximalBackend> cpu(worlds);
    std::vector<State> initial;
    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      cpu[w].setup(model, cpu_opts);
      const auto variant = examples::build_four_bar(.5 + .004 * w, mount);
      cpu[w].set_state(variant.model.initial_state);
      initial.push_back(cpu[w].state());
      loads[w][mechanism.crank].torque =
          mount.orientation * Vec3{0, 0, .2 + .01 * w};
    }
    batch.set_states(initial);
    batch.set_forces(loads);
    for (int step = 0; step < 30; ++step) {
      batch.step(.001);
      for (int w = 0; w < worlds; ++w) {
        cpu[w].advance(.001, loads[w], {0, 0, -9.81});
      }
    }
    const auto actual = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * 20);
    const auto t = batch.timings();
    REQUIRE(t.rows_ms > 0);
    REQUIRE(t.matrix_ms > 0);
    REQUIRE(t.decomposition_ms > 0);
    REQUIRE(t.integration_ms > 0);
    for (int w = 0; w < worlds; ++w) {
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].iterations > 0);
      REQUIRE_FALSE(reports[w].used_fallback);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      for (int r = 0; r < 20; ++r) {
        REQUIRE(impulses[w * 20 + r] == reports[w].impulses[r]);
      }
      check_mf_state(actual[w], cpu[w].state());
    }
  }

  // 2. Inline-four (65 rows, rank 53), Payload (76 rows), and G1 (115 rows).
  for (const std::string name : {"inline_four", "payload", "g1"}) {
    const Model model = examples::robot_model(name);
    constexpr int worlds = 9;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner = precond;
    config.baumgarte_factor = .2;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    std::vector<State> initial;
    std::vector<Forces> loads;
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::robot_start(model, name, w));
      loads.push_back(examples::robot_forces(model, name, w));
    }
    batch.set_states(initial);
    batch.set_forces(loads);
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    for (int k = 0; k < 5; ++k) {
      batch.step(.001);
    }
    const auto actual = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    const int R = static_cast<int>(batch.joint_row_count());
    for (int w : {0, 4, worlds - 1}) {
      CAPTURE(name, int(precond), w);
      maximal::MaximalBackend cpu;
      cpu.setup(model, cpu_opts);
      cpu.set_state(initial[w]);
      State before_last = initial[w];
      for (int k = 0; k < 5; ++k) {
        if (k == 4) {
          before_last = cpu.state();
        }
        cpu.advance(.001, loads[w], {0, 0, -9.81});
      }
      check_mf_state(actual[w], cpu.state());
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      // Compare net body impulse J^T p for redundant and non-redundant systems.
      const auto joints = maximal::assemble_constraints(model, before_last);
      const Eigen::Map<const Eigen::VectorXd> p_gpu(impulses.data() + w * R, R);
      const auto net_diff = joints.jacobian.transpose() *
                            (p_gpu - cpu.report().constraint_impulses);
      REQUIRE(net_diff.lpNorm<Eigen::Infinity>() < 1e-7);
    }
  }
}

TEST_CASE("CUDA matrix-free removes 128-row cap and scales memory linearly") {
  // Independent sliders sweep across 130, 225, 300, 1025 and 2050 rows.
  std::vector<std::pair<int, std::size_t>> bytes_by_rows;
  for (int sliders : {26, 45, 60, 205, 410}) {
    const int expected_rows = 5 * sliders;
    const Model model = build_slider_forest(sliders);
    constexpr int worlds = 17;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner =
        gpu::MatrixFreePreconditioner::BlockJacobi;
    config.baumgarte_factor = .2;
    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == std::size_t(expected_rows));
    bytes_by_rows.emplace_back(expected_rows, batch.workspace_bytes());

    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      for (int i = 0; i < sliders; ++i) {
        loads[w][i + 1].force = {1. + .05 * w + .01 * i, -2. + .02 * i, 3.};
        loads[w][i + 1].torque = {.2 + .005 * i, -.15, .1 * (w % 5 + 1)};
      }
    }
    batch.set_forces(loads);
    batch.step(.001);
    const auto states = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * expected_rows);

    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    for (int w : {0, worlds - 1}) {
      CAPTURE(expected_rows, w);
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      const double first_imp = impulses[w * expected_rows];
      const double last_imp = impulses[w * expected_rows + expected_rows - 1];
      REQUIRE(std::abs(first_imp) > 1e-6);
      REQUIRE(std::abs(last_imp) > 1e-6);
      const auto c = maximal::assemble_constraints(model, states[w]);
      REQUIRE(c.position_error() < 1e-5);
      REQUIRE(c.orientation_error() < 1e-5);
      for (int idx : {0, sliders - 1}) {
        REQUIRE(states[w].bodies[idx + 1].omega.norm() < 1e-8);
      }
      if (sliders <= 60) {
        maximal::MaximalBackend cpu;
        cpu.setup(model, cpu_opts);
        cpu.advance(.001, loads[w], {0, 0, -9.81});
        check_mf_state(states[w], cpu.state());
        for (int r : {0, expected_rows - 1}) {
          REQUIRE(std::abs(impulses[w * expected_rows + r] -
                           cpu.report().constraint_impulses[r]) < 1e-8);
        }
      }
    }
  }
  // Verify linear storage growth: doubling rows from 1,025 to 2,050 must
  // stay linear (ratio ~ 2.0, nowhere near quadratic 4.0).
  const auto bytes_1025 = bytes_by_rows[3].second;
  const auto bytes_2050 = bytes_by_rows[4].second;
  const double ratio = double(bytes_2050) / double(bytes_1025);
  CAPTURE(bytes_1025, bytes_2050, ratio);
  REQUIRE(ratio > 1.7);
  REQUIRE(ratio < 2.2);
}

TEST_CASE("CUDA matrix-free solves connected 210-hinge 1050-row chain and loop") {
  for (const bool close_loop : {false, true}) {
    const int links = 210;
    const Model model = build_gpu_hinge_chain(links, close_loop);
    const int expected_rows = 5 * (links + (close_loop ? 1 : 0));
    constexpr int worlds = 9;
    gpu::JointSolverOptions config;
    config.solver = gpu::JointSolver::MatrixFree;
    config.matrix_free_preconditioner =
        gpu::MatrixFreePreconditioner::BlockSSOR;
    config.matrix_free_max_iterations = 4000;
    config.baumgarte_factor = .2;
    config.profile = true;
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = config.baumgarte_factor;
    maximal::MaximalBackend cpu;
    cpu.setup(model, cpu_opts);
    const State start_state = cpu.state();

    gpu::BatchSimulator batch(model, worlds, 0, config);
    REQUIRE(batch.joint_row_count() == std::size_t(expected_rows));
    batch.set_states(std::vector<State>(worlds, start_state));

    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      loads[w].back().force = {.5 * w, -3. - .5 * w, -5.};
      loads[w][105].torque = {.4, -.3, .2 + .05 * w};
      loads[w][1].force = {2., 1., 0.};
    }
    batch.set_forces(loads);
    batch.step(.001);
    const auto states = batch.states();
    const auto reports = batch.joint_reports();
    const auto impulses = batch.joint_impulses();
    REQUIRE(impulses.size() == std::size_t(worlds) * expected_rows);

    for (int w : {0, worlds - 1}) {
      CAPTURE(close_loop, expected_rows, w, reports[w].iterations,
              reports[w].stabilization_error);
      REQUIRE(reports[w].rank == -1);
      REQUIRE(reports[w].iterations > 0);
      REQUIRE(reports[w].stabilization_error <= config.velocity_tolerance);
      // Verify first and last rows contribute.
      const double head_norm = std::abs(impulses[w * expected_rows + 0]) +
                               std::abs(impulses[w * expected_rows + 1]) +
                               std::abs(impulses[w * expected_rows + 2]);
      const double tail_norm =
          std::abs(impulses[w * expected_rows + expected_rows - 5]) +
          std::abs(impulses[w * expected_rows + expected_rows - 4]) +
          std::abs(impulses[w * expected_rows + expected_rows - 3]);
      REQUIRE(head_norm > 1e-6);
      REQUIRE(tail_norm > 1e-6);

      if (w == 0) {
        cpu.advance(.001, loads[w], {0, 0, -9.81});
        check_mf_state(states[w], cpu.state(), 1e-7, 1e-6);
      }
    }
  }
}

TEST_CASE("CUDA matrix-free handles zero RHS, failures and full rollback") {
  ModelBuilder builder;
  const int pinned = builder.add_body("pinned", 1., Mat3::Identity());
  const int free_body = builder.add_body("free", 1., Mat3::Identity());
  builder.add_joint(JointType::Fixed, 0, pinned);
  builder.add_joint(JointType::Fixed, 0, pinned); // 6 redundant rows
  const Model model = builder.build();

  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MatrixFree;
  config.matrix_free_preconditioner = gpu::MatrixFreePreconditioner::BlockSSOR;
  config.profile = true;
  gpu::BatchSimulator batch(model, 5, 0, config);

  // Zero-RHS step finishes in 0 iterations.
  batch.step(.001, Vec3::Zero());
  REQUIRE(batch.time() == .001);
  for (const auto &r : batch.joint_reports()) {
    REQUIRE(r.iterations == 0);
    REQUIRE(r.rank == -1);
    REQUIRE(r.stabilization_error <= config.velocity_tolerance);
  }

  // Successful loaded step.
  std::vector<Forces> loads(5, zero_forces(model));
  for (int w = 0; w < 5; ++w) {
    loads[w][pinned].force = {10. + w, -5., 2.};
    loads[w][free_body].force = {1. + w, 0., 0.};
  }
  batch.set_forces(loads);
  batch.step(.001);
  const auto saved_states = batch.states();
  const auto saved_reports = batch.joint_reports();
  const auto saved_impulses = batch.joint_impulses();
  const auto saved_timings = batch.timings();
  const double saved_time = batch.time();

  // Inject solver overflow into world 3 only.
  auto bad_loads = loads;
  bad_loads[3][pinned].force.x() = std::numeric_limits<double>::max();
  batch.set_forces(bad_loads);
  REQUIRE_THROWS_AS(batch.step(2.), std::runtime_error);
  REQUIRE(batch.time() == saved_time);
  REQUIRE(batch.timings().decomposition_ms == saved_timings.decomposition_ms);
  const auto after_states = batch.states();
  const auto after_reports = batch.joint_reports();
  const auto after_impulses = batch.joint_impulses();
  for (int w = 0; w < 5; ++w) {
    check_mf_state(after_states[w], saved_states[w], 1e-15, 1e-15);
    check_mf_report(after_reports[w], saved_reports[w]);
  }
  REQUIRE(after_impulses == saved_impulses);

  // Inject integration overflow on the unpinned free body in world 3.
  bad_loads = loads;
  bad_loads[3][free_body].force.x() = std::numeric_limits<double>::max();
  batch.set_forces(bad_loads);
  REQUIRE_THROWS_AS(batch.step(2.), std::runtime_error);
  REQUIRE(batch.time() == saved_time);
  REQUIRE(batch.joint_impulses() == saved_impulses);

  // Restore valid loads and verify next valid step matches a clean run.
  batch.set_forces(loads);
  batch.step(.001);
  REQUIRE(batch.time() == saved_time + .001);

  gpu::BatchSimulator clean(model, 5, 0, config);
  clean.step(.001, Vec3::Zero());
  clean.set_forces(loads);
  clean.step(.001);
  clean.step(.001);
  const auto recovered = batch.states();
  const auto expected = clean.states();
  for (int w = 0; w < 5; ++w) {
    check_mf_state(recovered[w], expected[w], 1e-14, 1e-14);
  }

  // Inconsistent RHS (conflicting fixed joints) must fail and roll back.
  Model bad_model = model;
  bad_model.joints.back().frame_a.position.x() = .1;
  gpu::BatchSimulator bad_batch(bad_model, 3, 0, config);
  REQUIRE_THROWS_AS(bad_batch.step(.001), std::runtime_error);
  REQUIRE(bad_batch.time() == 0.);
  for (const auto &v : bad_batch.joint_impulses()) {
    REQUIRE(v == 0.);
  }
}

namespace {
template <class T> struct MfDeviceBuf {
  T *data = nullptr;
  explicit MfDeviceBuf(std::size_t n) {
    const auto err =
        cudaMalloc(reinterpret_cast<void **>(&data), std::max<std::size_t>(1, n) * sizeof(T));
    if (err != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(err));
    }
  }
  ~MfDeviceBuf() { cudaFree(data); }
  MfDeviceBuf(const MfDeviceBuf &) = delete;
  MfDeviceBuf &operator=(const MfDeviceBuf &) = delete;
  void upload(const std::vector<T> &v) {
    if (v.empty()) {
      return;
    }
    const auto err = cudaMemcpy(data, v.data(), v.size() * sizeof(T),
                                cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(err));
    }
  }
};

struct MfContacts {
  int worlds, capacity;
  std::vector<gpu::DeviceContact> host;
  std::vector<int> counts, status;
  MfDeviceBuf<gpu::DeviceContact> d_contacts;
  MfDeviceBuf<int> d_counts, d_status;

  MfContacts(int w, int cap)
      : worlds(w), capacity(cap), host(std::size_t(w) * std::max(1, cap)),
        counts(w, 0), status(w, 0), d_contacts(std::size_t(w) * std::max(1, cap)),
        d_counts(w), d_status(w) {}

  void set(int w, int idx, const HardContact &c) {
    host[std::size_t(w) * capacity + idx] = {
        c.body_a,
        c.body_b,
        {c.point.x(), c.point.y(), c.point.z()},
        {c.normal.x(), c.normal.y(), c.normal.z()},
        c.gap,
        c.friction};
  }

  gpu::DeviceContactBatch upload() {
    if (capacity > 0) {
      d_contacts.upload(host);
    }
    d_counts.upload(counts);
    d_status.upload(status);
    return {capacity > 0 ? d_contacts.data : nullptr, d_counts.data,
            d_status.data, capacity};
  }
};

State mf_contact_cpu_ref(const Model &model, State state, const Forces &forces,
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
  const int nb = joints.jacobian.rows(), nc = int(contacts.size()),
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
    SolverOptions opts;
    opts.position_tolerance = opts.orientation_tolerance =
        opts.velocity_tolerance = 10 * config.tolerance;
    opts.contact_tolerance = opts.friction_tolerance = config.tolerance;
    opts.contact_admm_penalty = config.penalty;
    opts.max_contact_iterations = std::max(config.max_iterations, 10000);
    opts.friction_model =
        config.friction_model == gpu::ContactFrictionModel::Coulomb
            ? FrictionModel::Coulomb
            : FrictionModel::ConvexCone;
    const auto sol =
        maximal::solve_contact_admm(j * inverse * j.transpose(), rhs, nb, opts,
                                    mu, config.impulse_tolerance);
    velocity += inverse * j.transpose() * sol.impulses;
  }
  maximal::set_velocities(model, state, velocity);
  maximal::retract(model, state, dt * velocity);
  return state;
}

void check_contact_valid(const gpu::ContactSolveReport &r,
                         gpu::ContactSolverOptions o) {
  REQUIRE(r.status == 0);
  REQUIRE(r.iterations > 0);
  REQUIRE(r.primal_error <= o.impulse_tolerance);
  REQUIRE(r.dual_error <= o.tolerance);
  REQUIRE(r.feasibility_error <= o.tolerance);
  REQUIRE(r.complementarity_error <= o.tolerance);
  REQUIRE(r.friction_error <= o.tolerance);
}
} // namespace

TEST_CASE(
    "CUDA matrix-free contacts match CPU ADMM across friction models and methods") {
  ModelBuilder builder;
  const int mount = builder.add_body("mount", 2., Mat3::Identity());
  const int box = builder.add_body(
      "box", 1.5, Vec3{.3, .4, .5}.asDiagonal(), {{0., 0., .5}});
  builder.add_joint(JointType::Fixed, 0, mount);
  builder.add_joint(JointType::Fixed, 0, mount); // Redundant bilateral joints
  const Model model = builder.build();

  constexpr int worlds = 13, capacity = 8;
  const auto method = GENERATE(gpu::MatrixFreeContactMethod::ADMM,
                               gpu::MatrixFreeContactMethod::ProjectedTwistSweep);
  const auto friction_mode = GENERATE(gpu::ContactFrictionModel::Coulomb,
                                      gpu::ContactFrictionModel::ConvexCone);
  gpu::JointSolverOptions j_opts;
  j_opts.solver = gpu::JointSolver::MatrixFree;
  j_opts.profile = true;
  gpu::BatchSimulator batch(model, worlds, 0, j_opts);

  MfContacts contacts(worlds, capacity);
  std::vector<State> initial(worlds, model.initial_state);
  std::vector<Forces> forces(worlds, zero_forces(model));
  std::vector<State> expected;
  gpu::ContactSolverOptions c_opts;
  c_opts.friction_model = friction_mode;
  c_opts.matrix_free_method = method;
  c_opts.matrix_free_contact_blocks = true;
  c_opts.contact_baumgarte = .2;
  c_opts.max_iterations = 8000;
  for (int w = 0; w < worlds; ++w) {
    initial[w].bodies[box].velocity = {w % 2 ? 2. : .001, .01, -.3};
    forces[w][mount].force = {.1, .2, -1.};
    forces[w][box].torque = {.01, -.02, .03};
    std::vector<HardContact> cs;
    const int nc = (w == 0) ? 0 : (w % 4 == 0 ? 4 : capacity);
    for (int i = 0; i < nc; ++i) {
      const double mu = w % 3 == 0 ? 0. : .4;
      cs.push_back({mount,
                    box,
                    {i % 2 ? .25 : -.25, i % 4 < 2 ? .25 : -.25, 0.},
                    Vec3::UnitZ(),
                    -.01,
                    mu});
      contacts.set(w, i, cs.back());
    }
    contacts.counts[w] = nc;
    expected.push_back(
        mf_contact_cpu_ref(model, initial[w], forces[w], cs, .005, c_opts));
  }
  batch.set_states(initial);
  batch.set_forces(forces);
  batch.step_with_contacts(.005, contacts.upload(), c_opts);

  const auto actual = batch.states();
  const auto reports = batch.contact_reports();
  const auto c_impulses = batch.contact_impulses();
  const auto j_impulses = batch.joint_impulses();
  REQUIRE(c_impulses.world_count() == std::size_t(worlds));
  for (int w = 0; w < worlds; ++w) {
    CAPTURE(int(method), int(friction_mode), w, reports[w].iterations,
            reports[w].inner_iterations);
    check_mf_state(actual[w], expected[w], 5e-7, 5e-7);
    check_contact_valid(reports[w], c_opts);
    if (method == gpu::MatrixFreeContactMethod::ADMM && reports[w].rows > 0) {
      REQUIRE(reports[w].inner_iterations > 0);
    }
    REQUIRE(c_impulses[w].size() == std::size_t(reports[w].rows));
    // First nb contact impulses match joint_impulses() in model order.
    for (int r = 0; r < 12; ++r) {
      REQUIRE(c_impulses[w][r] == j_impulses[w * 12 + r]);
    }
  }
}

TEST_CASE("CUDA matrix-free couples closed loops with frictional contact") {
  // Spatial four-bar (20 rows, rank 17) whose coupler hits a frictional plane.
  const auto fb = examples::build_four_bar(.6);
  const Model &model = fb.model;
  constexpr int worlds = 9;
  gpu::JointSolverOptions j_opts;
  j_opts.solver = gpu::JointSolver::MatrixFree;
  gpu::BatchSimulator batch(model, worlds, 0, j_opts);

  std::vector<State> initial(worlds, model.initial_state);
  std::vector<Forces> loads(worlds, zero_forces(model));
  MfContacts contacts(worlds, 2);
  gpu::ContactSolverOptions c_opts;
  c_opts.joint_baumgarte = .2;
  c_opts.contact_baumgarte = .2;
  c_opts.max_iterations = 4000;
  std::vector<State> expected;
  for (int w = 0; w < worlds; ++w) {
    loads[w][fb.crank].torque = {0., 0., -2. - .2 * w};
    const Vec3 p = initial[w].bodies[fb.coupler].pose.position;
    std::vector<HardContact> cs = {
        {0, fb.coupler, p + Vec3{-.5, 0., 0.}, Vec3::UnitY(), -.002, .5},
        {0, fb.coupler, p + Vec3{.5, 0., 0.}, Vec3::UnitY(), -.001, .5},
    };
    contacts.counts[w] = 2;
    contacts.set(w, 0, cs[0]);
    contacts.set(w, 1, cs[1]);
    expected.push_back(
        mf_contact_cpu_ref(model, initial[w], loads[w], cs, .001, c_opts));
  }
  batch.set_states(initial);
  batch.set_forces(loads);
  batch.step_with_contacts(.001, contacts.upload(), c_opts);

  const auto actual = batch.states();
  const auto reports = batch.contact_reports();
  for (int w = 0; w < worlds; ++w) {
    CAPTURE(w, reports[w].iterations, reports[w].inner_iterations);
    check_contact_valid(reports[w], c_opts);
    check_mf_state(actual[w], expected[w], 5e-7, 5e-7);
    REQUIRE(reports[w].rows == 26); // 20 joint rows + 6 frictional contact rows
  }
}

TEST_CASE("CUDA matrix-free removes 224-row contact cap beyond 1024 active rows") {
  // Hinged foot/plate (5 joint rows) resting on a dense patch of 345 frictional
  // contact points = 1,035 contact rows -> 1,040 active coupled rows (>1,024!).
  ModelBuilder builder;
  const int arm = builder.add_body(
      "arm", 2., Vec3{.2, .2, .2}.asDiagonal(), {{0., 0., .5}});
  const int plate = builder.add_body(
      "plate", 5., Vec3{1., 1., 1.}.asDiagonal(), {{0., 0., 0.}});
  builder.add_joint(JointType::Revolute, arm, plate, {{0., 0., -.5}}, {});
  const Model model = builder.build();

  constexpr int worlds = 7;
  constexpr int dense_points = 345; // 345 * 3 = 1,035 contact rows + 5 joint = 1,040 rows!
  gpu::JointSolverOptions j_opts;
  j_opts.solver = gpu::JointSolver::MatrixFree;
  gpu::BatchSimulator batch(model, worlds, 0, j_opts);

  // First step with smaller capacity (150 points) to exercise reserve growth
  // and measure linear workspace memory scaling!
  gpu::ContactSolverOptions c_opts;
  c_opts.joint_baumgarte = .2;
  c_opts.contact_baumgarte = .2;
  c_opts.penalty = 1.;
  c_opts.max_iterations = 8000;
  c_opts.warm_start = false;

  std::vector<State> initial(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    initial[w].bodies[plate].velocity = {.05 * (w % 3 + 1), 0., -.1};
    initial[w].bodies[arm].velocity = {.05 * (w % 3 + 1), 0., -.1};
  }
  batch.set_states(initial);

  MfContacts small_c(worlds, 150);
  for (int w = 0; w < worlds; ++w) {
    small_c.counts[w] = (w == 0) ? 0 : 150;
    for (int i = 0; i < small_c.counts[w]; ++i) {
      const double x = -.3 + .6 * (i % 15) / 14.;
      const double y = -.2 + .4 * (i / 15) / 9.;
      small_c.set(w, i, {0, plate, {x, y, 0.}, Vec3::UnitZ(), 0., .6});
    }
  }
  batch.step_with_contacts(.001, small_c.upload(), c_opts);
  const std::size_t bytes_150 = batch.workspace_bytes();

  // Grow contact capacity to 345 points (1,040 active coupled rows!).
  // Mix varying counts across worlds: 0, 1, 75, 100, 345, 345, 345.
  batch.set_states(initial);
  MfContacts dense_c(worlds, dense_points);
  const std::array<int, worlds> counts{0, 1, 75, 100, dense_points, dense_points,
                                       dense_points};
  for (int w = 0; w < worlds; ++w) {
    dense_c.counts[w] = counts[w];
    for (int i = 0; i < counts[w]; ++i) {
      // 23 x 15 grid = 345 distinct contact points across the sole patch.
      const double x = -.3 + .6 * (i % 23) / 22.;
      const double y = -.2 + .4 * (i / 23) / 14.;
      dense_c.set(w, i, {0, plate, {x, y, 0.}, Vec3::UnitZ(), 0., .6});
    }
  }
  batch.step_with_contacts(.001, dense_c.upload(), c_opts);
  const std::size_t bytes_345 = batch.workspace_bytes();
  // Verify linear contact memory growth (345/150 = 2.3x -> ratio must be < 2.6, nowhere near 5.29x!).
  const double mem_ratio = double(bytes_345) / double(bytes_150);
  CAPTURE(bytes_150, bytes_345, mem_ratio);
  REQUIRE(mem_ratio < 2.6);

  const auto reports = batch.contact_reports();
  const auto impulses = batch.contact_impulses();
  const auto states = batch.states();
  REQUIRE(impulses.world_count() == std::size_t(worlds));
  for (int w = 0; w < worlds; ++w) {
    const int expected_rows = 5 + 3 * counts[w];
    CAPTURE(w, counts[w], expected_rows, reports[w].iterations,
            reports[w].inner_iterations);
    check_contact_valid(reports[w], c_opts);
    REQUIRE(reports[w].rows == expected_rows);
    REQUIRE(impulses[w].size() == std::size_t(expected_rows));
    if (counts[w] == dense_points) {
      // Explicitly verify first and last contact rows beyond old 224 and 1024 limits!
      const auto span = impulses[w];
      REQUIRE(span.size() == 1040);
      double total_normal = 0., total_tx = 0.;
      for (int i = 0; i < dense_points; ++i) {
        const double pn = span[5 + 3 * i];
        REQUIRE(pn >= -1e-12);
        total_normal += pn;
        total_tx += span[5 + 3 * i + 1];
      }
      // First contact point (index 5) and last contact point (index 1037) carry load!
      REQUIRE(span[5] > 0.);
      REQUIRE(span[5 + 3 * (dense_points - 1)] > 0.);
      // Total normal impulse stops downward velocity + gravity of coupled bodies.
      REQUIRE(total_normal > .5);
      // Plate vertical motion is stopped by the 345-point patch; tangential
      // motion sticks on low-speed worlds (w%3==0) and decelerates via
      // Coulomb sliding on higher-speed worlds (w%3!=0).
      REQUIRE(std::abs(states[w].bodies[plate].velocity.z()) < 1e-6);
      const double vx0 = initial[w].bodies[plate].velocity.x();
      const double vx1 = states[w].bodies[plate].velocity.x();
      if (w % 3 == 0) {
        REQUIRE(std::abs(vx1) < 1e-6);
      } else {
        REQUIRE(vx1 > 0.);
        REQUIRE(vx1 < vx0 - .05);
      }
    }
  }

  // Test full rollback on >224-row contact batch (verifying committed
  // variable-length contact_impulses survive every failure mode!).
  const auto saved_states = states;
  const auto saved_reports = reports;
  const auto saved_impulses = impulses;
  const double saved_time = batch.time();
  for (int kind = 0; kind < 6; ++kind) {
    auto saved_contact = dense_c.host[std::size_t(5) * dense_points];
    dense_c.status[5] = (kind == 0) ? 1 : 0;
    dense_c.counts[5] = (kind == 1) ? dense_points + 1 : dense_points;
    if (kind == 2) {
      dense_c.host[std::size_t(5) * dense_points].normal.z =
          std::numeric_limits<double>::quiet_NaN();
    }
    if (kind == 3) {
      dense_c.host[std::size_t(5) * dense_points].b = 99;
    }
    if (kind == 4) {
      dense_c.host[std::size_t(5) * dense_points].b = 0; // static-static
    }
    auto fail_opts = c_opts;
    if (kind == 5) {
      fail_opts.max_iterations = 1;
      dense_c.host[std::size_t(5) * dense_points].gap = -.2;
    }
    REQUIRE_THROWS_AS(
        batch.step_with_contacts(.001, dense_c.upload(), fail_opts),
        std::runtime_error);
    REQUIRE(batch.time() == saved_time);
    const auto after_states = batch.states();
    const auto after_impulses = batch.contact_impulses();
    REQUIRE(after_impulses.values == saved_impulses.values);
    REQUIRE(after_impulses.offsets == saved_impulses.offsets);
    for (int w = 0; w < worlds; ++w) {
      check_mf_state(after_states[w], saved_states[w], 1e-15, 1e-15);
      REQUIRE(batch.contact_reports()[w].iterations ==
              saved_reports[w].iterations);
    }
    dense_c.host[std::size_t(5) * dense_points] = saved_contact;
    dense_c.status[5] = 0;
    dense_c.counts[5] = dense_points;
  }
  // Subsequent valid step succeeds cleanly.
  REQUIRE_NOTHROW(batch.step_with_contacts(.001, dense_c.upload(), c_opts));
  REQUIRE(batch.time() > saved_time);
}

TEST_CASE(
    "CUDA matrix-free contacts support zero-joint models and G1 foot support") {
  // 1. Zero-joint free body with frictional contacts (exercises owns_dv path).
  {
    ModelBuilder builder;
    const int box = builder.add_body(
        "box", 2., Vec3{.3, .3, .3}.asDiagonal(), {{0., 0., .02}});
    const Model model = builder.build();
    gpu::JointSolverOptions j_opts;
    j_opts.solver = gpu::JointSolver::MatrixFree;
    gpu::BatchSimulator batch(model, 5, 0, j_opts);
    std::vector<State> initial(5, model.initial_state);
    for (int w = 0; w < 5; ++w) {
      initial[w].bodies[box].velocity = {.2 * (w + 1), 0., -.1};
    }
    batch.set_states(initial);
    MfContacts contacts(5, 4);
    gpu::ContactSolverOptions c_opts;
    c_opts.contact_baumgarte = .2;
    for (int w = 0; w < 5; ++w) {
      contacts.counts[w] = w == 0 ? 0 : 4;
      for (int i = 0; i < contacts.counts[w]; ++i) {
        contacts.set(w, i,
                     {0,
                      box,
                      {i % 2 ? .1 : -.1, i < 2 ? .1 : -.1, 0.},
                      Vec3::UnitZ(),
                      0.,
                      .5});
      }
    }
    batch.step_with_contacts(.005, contacts.upload(), c_opts);
    const auto states = batch.states();
    const auto reports = batch.contact_reports();
    for (int w = 0; w < 5; ++w) {
      check_contact_valid(reports[w], c_opts);
      if (w > 0) {
        REQUIRE(std::abs(states[w].bodies[box].velocity.z()) < 1e-6);
      }
    }
  }

  // 2. G1 humanoid standing on 8 frictional foot spheres vs default Rapide ADMM.
  {
    const Model model = examples::robot_model("g1");
    const auto feet = examples::robot_feet("g1");
    constexpr int worlds = 8;
    std::vector<State> initial;
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::foot_start(model, feet, false, w));
    }
    examples::FootLayout layout{};
    std::vector<int> links;
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          int(std::find(links.begin(), links.end(), s.body) - links.begin());
      const Vec3 d = s.center - model.bodies[s.body].com;
      layout.spheres[layout.count++] = {s.body, slot, {d.x(), d.y(), d.z()},
                                        s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
    MfDeviceBuf<double> poses(28 * worlds);
    MfDeviceBuf<gpu::DeviceContact> d_contacts(worlds * feet.spheres.size());
    MfDeviceBuf<int> d_counts(worlds), d_status(worlds);
    auto detect = [&](gpu::BatchSimulator &sim) -> gpu::DeviceContactBatch {
      for (std::size_t i = 0; i < links.size(); i += 2) {
        sim.copy_pair_poses_to_device(links[i], links[i + 1],
                                      poses.data + 7 * i * worlds, 14 * worlds);
      }
      examples::detect_feet(layout, poses.data, worlds, d_contacts.data,
                            d_counts.data, d_status.data);
      return {d_contacts.data, d_counts.data, d_status.data, layout.count};
    };

    gpu::BatchSimulator ref(model, worlds);
    gpu::JointSolverOptions mf_j;
    mf_j.solver = gpu::JointSolver::MatrixFree;
    gpu::BatchSimulator mf(model, worlds, 0, mf_j);
    ref.set_states(initial);
    mf.set_states(initial);

    gpu::ContactSolverOptions c_opts;
    c_opts.penalty = .03;
    c_opts.warm_start = true;
    c_opts.max_iterations = 4000;
    for (int step = 0; step < 5; ++step) {
      ref.step_with_contacts(.001, detect(ref), c_opts);
      mf.step_with_contacts(.001, detect(mf), c_opts);
    }
    const auto s_ref = ref.states();
    const auto s_mf = mf.states();
    const auto r_mf = mf.contact_reports();
    for (int w = 0; w < worlds; ++w) {
      CAPTURE(w, r_mf[w].iterations, r_mf[w].inner_iterations);
      check_contact_valid(r_mf[w], c_opts);
      REQUIRE(r_mf[w].rows == 139); // 115 joints + 8*3 contacts
      check_mf_state(s_mf[w], s_ref[w], 2e-6, 2e-5);
    }
  }
}

TEST_CASE("CUDA matrix-free mixed-precision bilateral IR-PCG matches FP64 and CPU") {
  // 1. Warp-per-world fast path (four_bar R=20, g1 R=115) across all 3 preconds.
  for (const auto precond : {gpu::MatrixFreePreconditioner::Diagonal,
                             gpu::MatrixFreePreconditioner::BlockJacobi,
                             gpu::MatrixFreePreconditioner::BlockSSOR}) {
    // four_bar (closed loop, rank-deficient)
    {
      const auto fb = examples::build_four_bar(.7);
      constexpr int worlds = 17; // Not a multiple of 4 to test partial warps!
      std::vector<State> init(worlds, fb.model.initial_state);
      std::vector<Forces> loads(worlds, zero_forces(fb.model));
      for (int w = 0; w < worlds; ++w) {
        loads[w][fb.crank].torque = {0., 0., .3 + .1 * (w % 5)};
      }
      gpu::JointSolverOptions fp64_o, mix_o;
      fp64_o.solver = mix_o.solver = gpu::JointSolver::MatrixFree;
      fp64_o.baumgarte_factor = mix_o.baumgarte_factor = .2;
      fp64_o.matrix_free_preconditioner = mix_o.matrix_free_preconditioner =
          precond;
      mix_o.matrix_free_mixed_precision = true;
      gpu::BatchSimulator ref(fb.model, worlds, 0, fp64_o);
      gpu::BatchSimulator mix(fb.model, worlds, 0, mix_o);
      ref.set_states(init);
      ref.set_forces(loads);
      mix.set_states(init);
      mix.set_forces(loads);
      for (int k = 0; k < 5; ++k) {
        ref.step(.001);
        mix.step(.001);
      }
      const auto sr = ref.states(), sm = mix.states();
      const auto rm = mix.joint_reports();
      for (int w = 0; w < worlds; ++w) {
        CAPTURE(int(precond), w, rm[w].iterations, rm[w].used_fallback,
                rm[w].stabilization_error);
        REQUIRE(rm[w].stabilization_error <= mix_o.velocity_tolerance);
        check_mf_state(sm[w], sr[w], 1e-7, 1e-7);
      }
    }
    // g1 (115 rows, 24 bodies)
    {
      const Model model = examples::robot_model("g1");
      constexpr int worlds = 13;
      std::vector<State> init(worlds);
      std::vector<Forces> loads(worlds);
      for (int w = 0; w < worlds; ++w) {
        init[w] = examples::robot_start(model, "g1", w % 8);
        loads[w] = examples::robot_forces(model, "g1", w % 8);
      }
      gpu::JointSolverOptions fp64_o, mix_o;
      fp64_o.solver = mix_o.solver = gpu::JointSolver::MatrixFree;
      fp64_o.baumgarte_factor = mix_o.baumgarte_factor = .2;
      fp64_o.matrix_free_preconditioner = mix_o.matrix_free_preconditioner =
          precond;
      mix_o.matrix_free_mixed_precision = true;
      gpu::BatchSimulator ref(model, worlds, 0, fp64_o);
      gpu::BatchSimulator mix(model, worlds, 0, mix_o);
      ref.set_states(init);
      ref.set_forces(loads);
      mix.set_states(init);
      mix.set_forces(loads);
      for (int k = 0; k < 5; ++k) {
        ref.step(.001);
        mix.step(.001);
      }
      const auto sr = ref.states(), sm = mix.states();
      const auto rm = mix.joint_reports();
      for (int w = 0; w < worlds; ++w) {
        CAPTURE(int(precond), w, rm[w].iterations, rm[w].used_fallback,
                rm[w].stabilization_error);
        REQUIRE(rm[w].stabilization_error <= mix_o.velocity_tolerance);
        check_mf_state(sm[w], sr[w], 1e-7, 1e-7);
      }
    }
  }

  // 2. Unbounded block mixed-precision IR-PCG on 210-hinge chain (1,050 rows)
  // and 211-hinge closed loop (1,055 rows), including seamless FP64 fallback.
  for (const bool closed : {false, true}) {
    ModelBuilder builder;
    Mat3 inertia;
    inertia << .02, .003, -.002, .003, .04, .001, -.002, .001, .05;
    int prev = 0;
    Vec3 jpos = Vec3::Zero();
    constexpr int links = 210;
    for (int i = 0; i < links; ++i) {
      const double ang = closed ? .15 * std::sin(2. * M_PI * i / links)
                                : .15 * std::sin(.1 * i);
      const Eigen::Quaterniond q = rotation_increment(Vec3{0., 0., ang});
      const Vec3 half = q * Vec3{.1, 0., 0.};
      const int body = builder.add_body("l" + std::to_string(i),
                                        1. + .05 * (i % 5), inertia,
                                        {jpos + half, q});
      builder.add_joint(JointType::Revolute, prev, body,
                        i == 0 ? Pose{{0., 0., 0.}} : Pose{{.1, 0., 0.}},
                        {{-.1, 0., 0.}});
      jpos += 2. * half;
      prev = body;
    }
    if (closed) {
      builder.add_joint(JointType::Revolute, prev, 0, {{.1, 0., 0.}}, {jpos});
    }
    const Model model = builder.build();
    constexpr int worlds = 3;
    std::vector<State> init(worlds, model.initial_state);
    std::vector<Forces> loads(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      loads[w].back().force = {.5 * w, -3. - .5 * w, -5.};
    }
    gpu::JointSolverOptions fp64_o, mix_o;
    fp64_o.solver = mix_o.solver = gpu::JointSolver::MatrixFree;
    fp64_o.baumgarte_factor = mix_o.baumgarte_factor = .2;
    fp64_o.matrix_free_preconditioner = mix_o.matrix_free_preconditioner =
        gpu::MatrixFreePreconditioner::BlockSSOR;
    fp64_o.matrix_free_max_iterations = mix_o.matrix_free_max_iterations = 8000;
    mix_o.matrix_free_mixed_precision = true;
    gpu::BatchSimulator ref(model, worlds, 0, fp64_o);
    gpu::BatchSimulator mix(model, worlds, 0, mix_o);
    ref.set_states(init);
    ref.set_forces(loads);
    mix.set_states(init);
    mix.set_forces(loads);
    ref.step(.001);
    mix.step(.001);
    const auto sr = ref.states(), sm = mix.states();
    const auto rm = mix.joint_reports();
    for (int w = 0; w < worlds; ++w) {
      CAPTURE(closed, w, rm[w].iterations, rm[w].used_fallback,
              rm[w].stabilization_error);
      REQUIRE(rm[w].stabilization_error <= mix_o.velocity_tolerance);
      check_mf_state(sm[w], sr[w], 5e-7, 2e-6);
    }
  }
}

TEST_CASE("CUDA matrix-free tiled assembled control matches matrix-free") {
  const Model model = examples::robot_model("g1");
  constexpr int worlds = 9;
  std::vector<State> init(worlds);
  std::vector<Forces> loads(worlds);
  for (int w = 0; w < worlds; ++w) {
    init[w] = examples::robot_start(model, "g1", w % 8);
    loads[w] = examples::robot_forces(model, "g1", w % 8);
  }
  gpu::JointSolverOptions mf_o, asm_o;
  mf_o.solver = asm_o.solver = gpu::JointSolver::MatrixFree;
  mf_o.baumgarte_factor = asm_o.baumgarte_factor = .2;
  mf_o.matrix_free_preconditioner = asm_o.matrix_free_preconditioner =
      gpu::MatrixFreePreconditioner::BlockJacobi;
  asm_o.matrix_free_assembled_control = true;

  gpu::BatchSimulator mf(model, worlds, 0, mf_o);
  gpu::BatchSimulator ctrl(model, worlds, 0, asm_o);
  REQUIRE(ctrl.workspace_bytes() > mf.workspace_bytes());
  mf.set_states(init);
  mf.set_forces(loads);
  ctrl.set_states(init);
  ctrl.set_forces(loads);
  for (int k = 0; k < 5; ++k) {
    mf.step(.001);
    ctrl.step(.001);
  }
  const auto sm = mf.states(), sc = ctrl.states();
  const auto rm = mf.joint_reports(), rc = ctrl.joint_reports();
  for (int w = 0; w < worlds; ++w) {
    REQUIRE(rc[w].stabilization_error <= asm_o.velocity_tolerance);
    REQUIRE(rc[w].iterations == rm[w].iterations);
    check_mf_state(sc[w], sm[w], 1e-10, 1e-10);
  }
}

TEST_CASE("CUDA matrix-free mixed-precision and BlockSSOR contacts match FP64") {
  // 1. G1 foot support (139 coupled rows -> warp fast path) with Mixed + BJac
  // and Mixed + BlockSSOR vs default Rapide across 5 steps.
  {
    const Model model = examples::robot_model("g1");
    const auto feet = examples::robot_feet("g1");
    constexpr int worlds = 9;
    std::vector<State> initial;
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::foot_start(model, feet, false, w % 8));
    }
    examples::FootLayout layout{};
    std::vector<int> links;
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          int(std::find(links.begin(), links.end(), s.body) - links.begin());
      const Vec3 d = s.center - model.bodies[s.body].com;
      layout.spheres[layout.count++] = {s.body, slot, {d.x(), d.y(), d.z()},
                                        s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
    MfDeviceBuf<double> poses(28 * worlds);
    MfDeviceBuf<gpu::DeviceContact> d_contacts(worlds * feet.spheres.size());
    MfDeviceBuf<int> d_counts(worlds), d_status(worlds);
    auto detect = [&](gpu::BatchSimulator &sim) -> gpu::DeviceContactBatch {
      for (std::size_t i = 0; i < links.size(); i += 2) {
        sim.copy_pair_poses_to_device(links[i], links[i + 1],
                                      poses.data + 7 * i * worlds, 14 * worlds);
      }
      examples::detect_feet(layout, poses.data, worlds, d_contacts.data,
                            d_counts.data, d_status.data);
      return {d_contacts.data, d_counts.data, d_status.data, layout.count};
    };

    gpu::BatchSimulator ref(model, worlds);
    ref.set_states(initial);
    gpu::ContactSolverOptions ref_c;
    ref_c.penalty = .03;
    ref_c.warm_start = true;
    for (int k = 0; k < 5; ++k) {
      ref.step_with_contacts(.001, detect(ref), ref_c);
    }
    const auto s_ref = ref.states();

    for (const bool use_ssor : {false, true}) {
      gpu::JointSolverOptions mf_j;
      mf_j.solver = gpu::JointSolver::MatrixFree;
      gpu::BatchSimulator mf(model, worlds, 0, mf_j);
      mf.set_states(initial);
      gpu::ContactSolverOptions c_opts = ref_c;
      c_opts.matrix_free_mixed_precision = true;
      c_opts.matrix_free_block_ssor = use_ssor;
      c_opts.max_iterations = 4000;
      for (int k = 0; k < 5; ++k) {
        mf.step_with_contacts(.001, detect(mf), c_opts);
      }
      const auto s_mf = mf.states();
      const auto r_mf = mf.contact_reports();
      for (int w = 0; w < worlds; ++w) {
        CAPTURE(use_ssor, w, r_mf[w].iterations, r_mf[w].inner_iterations,
                r_mf[w].used_mixed_precision, r_mf[w].used_fallback);
        check_contact_valid(r_mf[w], c_opts);
        REQUIRE(r_mf[w].used_mixed_precision);
        check_mf_state(s_mf[w], s_ref[w], 2e-6, 2e-5);
      }
    }
  }

  // 1b. H1 foot support (119 coupled rows, nearly rigid ankle roll Schur mode
  // ~9.4e-6) with sticking predictor ON (1 outer iter, 0 fallback) and OFF
  // (exercises contact-only ADMM early penalty balancing + warm-start fix).
  {
    const Model model = examples::robot_model("h1");
    const auto feet = examples::robot_feet("h1");
    constexpr int worlds = 4;
    std::vector<State> initial;
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::foot_start(model, feet, false, w));
    }
    examples::FootLayout layout{};
    std::vector<int> links;
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          int(std::find(links.begin(), links.end(), s.body) - links.begin());
      const Vec3 d = s.center - model.bodies[s.body].com;
      layout.spheres[layout.count++] = {s.body, slot, {d.x(), d.y(), d.z()},
                                        s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
    MfDeviceBuf<double> poses(28 * worlds);
    MfDeviceBuf<gpu::DeviceContact> d_contacts(worlds * feet.spheres.size());
    MfDeviceBuf<int> d_counts(worlds), d_status(worlds);
    auto detect = [&](gpu::BatchSimulator &sim) -> gpu::DeviceContactBatch {
      for (std::size_t i = 0; i < links.size(); i += 2) {
        sim.copy_pair_poses_to_device(links[i], links[i + 1],
                                      poses.data + 7 * i * worlds, 14 * worlds);
      }
      examples::detect_feet(layout, poses.data, worlds, d_contacts.data,
                            d_counts.data, d_status.data);
      return {d_contacts.data, d_counts.data, d_status.data, layout.count};
    };

    gpu::ContactSolverOptions c_opts;
    c_opts.joint_baumgarte = .2;
    c_opts.contact_baumgarte = .2;
    c_opts.penalty = .03;
    c_opts.max_iterations = 2000;
    c_opts.warm_start = true;
    gpu::BatchSimulator ref(model, worlds);
    ref.set_states(initial);
    for (int k = 0; k < 4; ++k) {
      ref.step_with_contacts(.001, detect(ref), c_opts);
    }
    const auto s_ref = ref.states();

    for (const bool stick : {true, false}) {
      gpu::JointSolverOptions mf_j;
      mf_j.solver = gpu::JointSolver::MatrixFree;
      gpu::BatchSimulator mf(model, worlds, 0, mf_j);
      mf.set_states(initial);
      c_opts.matrix_free_mixed_precision = true;
      c_opts.warm_start = stick;
      c_opts.sticking_predictor = stick;
      for (int k = 0; k < 4; ++k) {
        mf.step_with_contacts(.001, detect(mf), c_opts);
      }
      const auto s_mf = mf.states();
      const auto r_mf = mf.contact_reports();
      for (int w = 0; w < worlds; ++w) {
        CAPTURE(stick, w, r_mf[w].iterations, r_mf[w].inner_iterations,
                r_mf[w].used_fallback);
        check_contact_valid(r_mf[w], c_opts);
        REQUIRE(r_mf[w].used_mixed_precision);
        if (stick) {
          REQUIRE(r_mf[w].iterations == 1);
          REQUIRE(!r_mf[w].used_fallback);
        }
        check_mf_state(s_mf[w], s_ref[w], 2e-6, 2e-5);
      }
    }
  }

  // 2. Unbounded block mixed-precision contact ADMM at 1,040 active rows!
  {
    ModelBuilder builder;
    const int arm = builder.add_body(
        "arm", 2., Vec3{.2, .2, .2}.asDiagonal(), {{0., 0., .5}});
    const int plate = builder.add_body(
        "plate", 5., Vec3{1., 1., 1.}.asDiagonal(), {{0., 0., 0.}});
    builder.add_joint(JointType::Revolute, arm, plate, {{0., 0., -.5}}, {});
    const Model model = builder.build();
    constexpr int worlds = 4, dense_points = 345;
    std::vector<State> initial(worlds, model.initial_state);
    for (int w = 0; w < worlds; ++w) {
      initial[w].bodies[plate].velocity = {.05 * (w % 3 + 1), 0., -.1};
      initial[w].bodies[arm].velocity = {.05 * (w % 3 + 1), 0., -.1};
    }
    MfContacts dense_c(worlds, dense_points);
    for (int w = 0; w < worlds; ++w) {
      dense_c.counts[w] = w == 0 ? 0 : dense_points;
      for (int i = 0; i < dense_c.counts[w]; ++i) {
        const double x = -.3 + .6 * (i % 23) / 22.;
        const double y = -.2 + .4 * (i / 23) / 14.;
        dense_c.set(w, i, {0, plate, {x, y, 0.}, Vec3::UnitZ(), 0., .6});
      }
    }
    gpu::JointSolverOptions mf_j;
    mf_j.solver = gpu::JointSolver::MatrixFree;
    gpu::BatchSimulator mf(model, worlds, 0, mf_j);
    mf.set_states(initial);
    gpu::ContactSolverOptions c_opts;
    c_opts.joint_baumgarte = .2;
    c_opts.contact_baumgarte = .2;
    c_opts.penalty = 1.;
    c_opts.max_iterations = 4000;
    c_opts.warm_start = false;
    c_opts.matrix_free_mixed_precision = true;
    mf.step_with_contacts(.001, dense_c.upload(), c_opts);
    const auto reports = mf.contact_reports();
    const auto states = mf.states();
    for (int w = 0; w < worlds; ++w) {
      CAPTURE(w, reports[w].iterations, reports[w].inner_iterations);
      check_contact_valid(reports[w], c_opts);
      REQUIRE(reports[w].used_mixed_precision);
      if (w > 0) {
        REQUIRE(reports[w].rows == 1040);
        REQUIRE(std::abs(states[w].bodies[plate].velocity.z()) < 1e-6);
      }
    }
  }
}
