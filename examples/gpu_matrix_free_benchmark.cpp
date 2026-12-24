#include "examples/foot_collision.hpp"
#include "examples/models/feet.hpp"
#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

using namespace rapide;
using Clock = std::chrono::steady_clock;

namespace {
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double percentile(std::vector<double> values, double q) {
  if (values.empty()) {
    return 0.;
  }
  std::sort(values.begin(), values.end());
  const std::size_t idx = std::min(
      values.size() - 1,
      static_cast<std::size_t>(std::ceil(q * values.size())) - 1);
  return values[idx];
}

template <class T> struct DeviceBuf {
  T *data = nullptr;
  explicit DeviceBuf(std::size_t n) {
    if (n > 0) {
      const auto err =
          cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T));
      if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
      }
    }
  }
  ~DeviceBuf() { cudaFree(data); }
  DeviceBuf(const DeviceBuf &) = delete;
  DeviceBuf &operator=(const DeviceBuf &) = delete;
};

struct FootDetector {
  examples::FootLayout layout{};
  std::vector<int> links;
  int worlds = 0;
  DeviceBuf<double> poses;
  DeviceBuf<gpu::DeviceContact> contacts;
  DeviceBuf<int> counts, status;

  FootDetector(const Model &model, const examples::Feet &feet, int n)
      : worlds(n), poses(28 * std::size_t(n)),
        contacts(std::size_t(n) * feet.spheres.size()), counts(n), status(n) {
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          int(std::find(links.begin(), links.end(), s.body) - links.begin());
      const Vec3 d = s.center - model.bodies.at(s.body).com;
      layout.spheres[layout.count++] = {
          s.body, slot, {d.x(), d.y(), d.z()}, s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
  }

  gpu::DeviceContactBatch detect(gpu::BatchSimulator &sim) {
    for (std::size_t i = 0; i < links.size(); i += 2) {
      sim.copy_pair_poses_to_device(links[i], links[i + 1],
                                    poses.data + 7 * i * worlds, 14 * worlds);
    }
    examples::detect_feet(layout, poses.data, worlds, contacts.data,
                          counts.data, status.data);
    return {contacts.data, counts.data, status.data, layout.count};
  }
};

Model build_sliders(int count) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .2, .02, -.01, .02, .3, .015, -.01, .015, .4;
  for (int i = 0; i < count; ++i) {
    const Pose pose{{.5 * i, .1 * (i % 7), .2},
                    rotation_increment(Vec3{.05 * (i % 5), -.03, .07})};
    const int body = builder.add_body("s" + std::to_string(i),
                                      1. + .1 * (i % 5), inertia, pose);
    builder.add_joint(JointType::Prismatic, 0, body, pose, {});
  }
  return builder.build();
}

Model build_chain(int links, bool close_loop) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .02, .003, -.002, .003, .04, .001, -.002, .001, .05;
  int prev = 0;
  Vec3 joint_pos = Vec3::Zero();
  for (int i = 0; i < links; ++i) {
    const double angle =
        close_loop ? .15 * std::sin(2. * 3.141592653589793 * i / links)
                   : .15 * std::sin(.1 * i);
    const Eigen::Quaterniond q = rotation_increment(Vec3{0., 0., angle});
    const Vec3 half = q * Vec3{.1, 0., 0.};
    const Pose pose{joint_pos + half, q};
    const int body = builder.add_body("l" + std::to_string(i),
                                      1. + .05 * (i % 5), inertia, pose);
    const Pose fa = i == 0 ? Pose{{0., 0., 0.}} : Pose{{.1, 0., 0.}};
    builder.add_joint(JointType::Revolute, prev, body, fa, {{-.1, 0., 0.}});
    joint_pos += 2. * half;
    prev = body;
  }
  if (close_loop && links >= 3) {
    builder.add_joint(JointType::Revolute, prev, 0, {{.1, 0., 0.}},
                      {joint_pos});
  }
  return builder.build();
}

struct SolverSpec {
  const char *label;
  gpu::JointSolver solver;
  gpu::MatrixFreePreconditioner precond =
      gpu::MatrixFreePreconditioner::BlockJacobi;
  double omega = 1.0;
  bool mixed = false;
  bool assembled_ctrl = false;
};

void bench_case(const std::string &name, const Model &model,
                const std::vector<State> &initial,
                const std::vector<Forces> &loads, const SolverSpec &spec,
                int worlds, int steps, int trials, double dt, double beta,
                bool check_cpu) {
  gpu::JointSolverOptions config;
  config.solver = spec.solver;
  config.matrix_free_preconditioner = spec.precond;
  config.matrix_free_ssor_omega = spec.omega;
  config.matrix_free_mixed_precision = spec.mixed;
  config.matrix_free_assembled_control = spec.assembled_ctrl;
  config.matrix_free_max_iterations = 8000;
  config.baumgarte_factor = beta;

  std::vector<State> cpu_ref;
  const int variants = std::min(worlds, 8);
  if (check_cpu) {
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = beta;
    for (int w = 0; w < variants; ++w) {
      maximal::MaximalBackend cpu;
      cpu.setup(model, cpu_opts);
      cpu.set_state(initial[w]);
      for (int k = 0; k < steps; ++k) {
        cpu.advance(dt, loads[w], {0, 0, -9.81});
      }
      cpu_ref.push_back(cpu.state());
    }
  }

  std::size_t bytes = 0, row_count = 0;
  std::vector<double> trial_wall, step_latencies;
  double max_state_err = 0., max_res = 0., mean_iters = 0., max_iters = 0.;
  double fallback_frac = 0., max_gap = 0.;
  {
    gpu::BatchSimulator batch(model, worlds, 0, config);
    bytes = batch.workspace_bytes();
    row_count = batch.joint_row_count();
    batch.set_states(initial);
    batch.set_forces(loads);
    for (int k = 0; k < 5; ++k) {
      batch.step(dt);
    }
    for (int t = 0; t < trials; ++t) {
      batch.set_states(initial);
      const auto t0 = Clock::now();
      for (int k = 0; k < steps; ++k) {
        const auto s0 = Clock::now();
        batch.step(dt);
        if (t == trials - 1) {
          step_latencies.push_back(ms_since(s0));
        }
      }
      trial_wall.push_back(ms_since(t0));
    }
    const auto reports = batch.joint_reports();
    const auto states = batch.states();
    double sum_iters = 0., sum_fb = 0.;
    for (int w = 0; w < worlds; ++w) {
      sum_iters += reports[w].iterations;
      sum_fb += reports[w].used_fallback ? 1. : 0.;
      max_iters = std::max(max_iters, double(reports[w].iterations));
      max_res = std::max(max_res, reports[w].stabilization_error);
    }
    mean_iters = sum_iters / worlds;
    fallback_frac = sum_fb / worlds;
    for (int w = 0; w < variants; ++w) {
      const auto c = maximal::assemble_constraints(model, states[w]);
      max_gap = std::max(max_gap, c.position_error());
      if (check_cpu) {
        for (std::size_t b = 1; b < model.bodies.size(); ++b) {
          const auto &a = states[w].bodies[b], &r = cpu_ref[w].bodies[b];
          max_state_err = std::max(
              {max_state_err, (a.pose.position - r.pose.position).norm(),
               a.pose.orientation.angularDistance(r.pose.orientation),
               (a.velocity - r.velocity).norm(), (a.omega - r.omega).norm()});
        }
      }
    }
  }

  config.profile = true;
  double rows_ms = 0., setup_ms = 0., solve_ms = 0., integ_ms = 0.;
  {
    gpu::BatchSimulator prof(model, worlds, 0, config);
    prof.set_states(initial);
    prof.set_forces(loads);
    for (int k = 0; k < steps; ++k) {
      prof.step(dt);
      const auto tm = prof.timings();
      rows_ms += tm.rows_ms;
      setup_ms += tm.matrix_ms;
      solve_ms += tm.decomposition_ms + tm.reconstruction_ms;
      integ_ms += tm.integration_ms;
    }
  }
  std::sort(trial_wall.begin(), trial_wall.end());
  const double med_wall = trial_wall[trial_wall.size() / 2];
  const double wsps = worlds * steps * 1000. / med_wall;
  std::cout << name << ',' << spec.label << ',' << worlds << ','
            << model.bodies.size() << ',' << row_count << ',' << steps << ','
            << bytes << ',' << med_wall << ',' << wsps << ','
            << percentile(step_latencies, .50) << ','
            << percentile(step_latencies, .95) << ','
            << percentile(step_latencies, .99) << ',' << rows_ms / steps << ','
            << setup_ms / steps << ',' << solve_ms / steps << ','
            << integ_ms / steps << ',' << mean_iters << ',' << max_iters
            << ",0," << fallback_frac << ',' << max_res << ',' << max_gap
            << ",0," << max_state_err << std::endl;
}

struct ContactSpec {
  const char *label;
  bool matrix_free;
  gpu::MatrixFreeContactMethod method = gpu::MatrixFreeContactMethod::ADMM;
  bool mixed = false;
  bool ssor = false;
  double penalty = .03;
};

void bench_foot_case(const std::string &robot_name, bool landing,
                     const ContactSpec &spec, int worlds, int steps, int trials,
                     double dt, const std::vector<State> &ref_states) {
  const Model model = examples::robot_model(robot_name);
  const auto feet = examples::robot_feet(robot_name);
  std::vector<State> initial;
  initial.reserve(worlds);
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::foot_start(model, feet, landing, w));
  }
  FootDetector detector(model, feet, worlds);

  gpu::JointSolverOptions j_opts;
  if (spec.matrix_free) {
    j_opts.solver = gpu::JointSolver::MatrixFree;
  }
  gpu::ContactSolverOptions c_opts;
  c_opts.penalty = spec.penalty;
  c_opts.warm_start = true;
  c_opts.matrix_free_method = spec.method;
  c_opts.matrix_free_mixed_precision = spec.mixed;
  c_opts.matrix_free_block_ssor = spec.ssor;
  c_opts.max_iterations =
      spec.method == gpu::MatrixFreeContactMethod::ProjectedTwistSweep ? 8000
                                                                       : 4000;

  std::size_t bytes = 0;
  int active_rows = 0;
  std::vector<double> trial_wall, step_latencies;
  double max_res = 0., mean_iters = 0., max_iters = 0., mean_inner = 0.;
  double fallback_frac = 0., max_gap = 0., min_cgap = 1., max_ref_err = 0.;
  {
    gpu::BatchSimulator batch(model, worlds, 0, j_opts);
    batch.set_states(initial);
    for (int k = 0; k < 5; ++k) {
      batch.step_with_contacts(dt, detector.detect(batch), c_opts);
    }
    bytes = batch.workspace_bytes();
    for (int t = 0; t < trials; ++t) {
      batch.set_states(initial);
      const auto t0 = Clock::now();
      for (int k = 0; k < steps; ++k) {
        const auto s0 = Clock::now();
        batch.step_with_contacts(dt, detector.detect(batch), c_opts);
        if (t == trials - 1) {
          step_latencies.push_back(ms_since(s0));
        }
      }
      trial_wall.push_back(ms_since(t0));
    }
    const auto reports = batch.contact_reports();
    const auto states = batch.states();
    double sum_it = 0., sum_in = 0., sum_fb = 0.;
    for (int w = 0; w < worlds; ++w) {
      const auto &r = reports[w];
      active_rows = std::max(active_rows, r.rows);
      sum_it += r.iterations;
      sum_in += r.inner_iterations;
      sum_fb += r.used_fallback ? 1. : 0.;
      max_iters = std::max(max_iters, double(r.iterations));
      max_res = std::max({max_res, r.feasibility_error, r.complementarity_error,
                          r.friction_error, r.primal_error, r.dual_error});
    }
    mean_iters = sum_it / worlds;
    mean_inner = sum_in / worlds;
    fallback_frac = sum_fb / worlds;
    const int variants = std::min(worlds, 8);
    for (int w = 0; w < variants; ++w) {
      const auto c = maximal::assemble_constraints(model, states[w]);
      max_gap = std::max(max_gap, c.position_error());
      for (const auto &s : feet.spheres) {
        min_cgap = std::min(
            min_cgap,
            world_point(model, states[w], s.body, s.center).z() - s.radius);
      }
      if (!ref_states.empty()) {
        for (std::size_t b = 1; b < model.bodies.size(); ++b) {
          const auto &a = states[w].bodies[b], &r = ref_states[w].bodies[b];
          max_ref_err = std::max(
              {max_ref_err, (a.pose.position - r.pose.position).norm(),
               a.pose.orientation.angularDistance(r.pose.orientation)});
        }
      }
    }
  }

  j_opts.profile = true;
  double rows_ms = 0., setup_ms = 0., solve_ms = 0., integ_ms = 0.;
  {
    gpu::BatchSimulator prof(model, worlds, 0, j_opts);
    prof.set_states(initial);
    for (int k = 0; k < steps; ++k) {
      prof.step_with_contacts(dt, detector.detect(prof), c_opts);
      const auto tm = prof.timings();
      rows_ms += tm.rows_ms;
      setup_ms += tm.matrix_ms;
      solve_ms += tm.decomposition_ms + tm.reconstruction_ms;
      integ_ms += tm.integration_ms;
    }
  }
  std::sort(trial_wall.begin(), trial_wall.end());
  const double med_wall = trial_wall[trial_wall.size() / 2];
  const double wsps = worlds * steps * 1000. / med_wall;
  const std::string cname =
      robot_name + (landing ? "_landing" : "_support");
  std::cout << cname << ',' << spec.label << ',' << worlds << ','
            << model.bodies.size() << ',' << active_rows << ',' << steps << ','
            << bytes << ',' << med_wall << ',' << wsps << ','
            << percentile(step_latencies, .50) << ','
            << percentile(step_latencies, .95) << ','
            << percentile(step_latencies, .99) << ',' << rows_ms / steps << ','
            << setup_ms / steps << ',' << solve_ms / steps << ','
            << integ_ms / steps << ',' << mean_iters << ',' << max_iters << ','
            << mean_inner << ',' << fallback_frac << ',' << max_res << ','
            << max_gap << ',' << min_cgap << ',' << max_ref_err << std::endl;
}

void bench_dense_patch(int worlds, int steps, int trials, double dt) {
  ModelBuilder builder;
  const int arm = builder.add_body("arm", 2., Vec3{.2, .2, .2}.asDiagonal(),
                                   {{0., 0., .5}});
  const int plate = builder.add_body("plate", 5., Vec3{1., 1., 1.}.asDiagonal(),
                                     {{0., 0., 0.}});
  builder.add_joint(JointType::Revolute, arm, plate, {{0., 0., -.5}}, {});
  const Model model = builder.build();
  constexpr int pts = 345; // 1,035 contact + 5 joint = 1,040 active rows!

  std::vector<State> initial(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    initial[w].bodies[plate].velocity = {.05, 0., -.1};
    initial[w].bodies[arm].velocity = {.05, 0., -.1};
  }
  std::vector<gpu::DeviceContact> h_contacts(std::size_t(worlds) * pts);
  std::vector<int> h_counts(worlds, pts), h_status(worlds, 0);
  for (int w = 0; w < worlds; ++w) {
    for (int i = 0; i < pts; ++i) {
      const double x = -.3 + .6 * (i % 23) / 22.;
      const double y = -.2 + .4 * (i / 23) / 14.;
      h_contacts[std::size_t(w) * pts + i] = {
          0, plate, {x, y, 0.}, {0., 0., 1.}, 0., .6};
    }
  }
  DeviceBuf<gpu::DeviceContact> d_c(h_contacts.size());
  DeviceBuf<int> d_cnt(worlds), d_st(worlds);
  cudaMemcpy(d_c.data, h_contacts.data(),
             h_contacts.size() * sizeof(gpu::DeviceContact),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_cnt.data, h_counts.data(), worlds * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_st.data, h_status.data(), worlds * sizeof(int),
             cudaMemcpyHostToDevice);
  const gpu::DeviceContactBatch batch_c{d_c.data, d_cnt.data, d_st.data, pts};

  for (const bool mixed : {false, true}) {
    gpu::JointSolverOptions j_opts;
    j_opts.solver = gpu::JointSolver::MatrixFree;
    gpu::ContactSolverOptions c_opts;
    c_opts.joint_baumgarte = .2;
    c_opts.contact_baumgarte = .2;
    c_opts.penalty = 1.;
    c_opts.warm_start = true;
    c_opts.max_iterations = 4000;
    c_opts.matrix_free_mixed_precision = mixed;

    std::size_t bytes = 0;
    std::vector<double> trial_wall, step_latencies;
    double max_res = 0., mean_it = 0., max_it = 0., mean_in = 0., fb = 0.;
    {
      gpu::BatchSimulator sim(model, worlds, 0, j_opts);
      sim.set_states(initial);
      sim.step_with_contacts(dt, batch_c, c_opts);
      bytes = sim.workspace_bytes();
      for (int t = 0; t < trials; ++t) {
        sim.set_states(initial);
        const auto t0 = Clock::now();
        for (int k = 0; k < steps; ++k) {
          const auto s0 = Clock::now();
          sim.step_with_contacts(dt, batch_c, c_opts);
          if (t == trials - 1) {
            step_latencies.push_back(ms_since(s0));
          }
        }
        trial_wall.push_back(ms_since(t0));
      }
      const auto reports = sim.contact_reports();
      for (int w = 0; w < worlds; ++w) {
        mean_it += reports[w].iterations;
        mean_in += reports[w].inner_iterations;
        fb += reports[w].used_fallback ? 1. : 0.;
        max_it = std::max(max_it, double(reports[w].iterations));
        max_res = std::max({max_res, reports[w].feasibility_error,
                            reports[w].complementarity_error,
                            reports[w].friction_error});
      }
      mean_it /= worlds;
      mean_in /= worlds;
      fb /= worlds;
    }
    std::sort(trial_wall.begin(), trial_wall.end());
    const double med_wall = trial_wall[trial_wall.size() / 2];
    const double wsps = worlds * steps * 1000. / med_wall;
    std::cout << "plate_345_1040," << (mixed ? "mf_admm_mixed" : "mf_admm_fp64")
              << ',' << worlds << ',' << model.bodies.size() << ",1040," << steps
              << ',' << bytes << ',' << med_wall << ',' << wsps << ','
              << percentile(step_latencies, .50) << ','
              << percentile(step_latencies, .95) << ','
              << percentile(step_latencies, .99) << ",0,0,0,0," << mean_it
              << ',' << max_it << ',' << mean_in << ',' << fb << ',' << max_res
              << ",0,0,0" << std::endl;
  }
}

// Compute physically stable, subtree-inertia-scaled equal-and-opposite joint
// PD torques in world frame for revolute robots. Uses direct-child reflected
// inertia so heavy legs stand cleanly while light distal links (e.g. G1
// wrists/ankles) satisfy explicit-Euler stability (kd * dt / I_eff <= 0.4).
void compute_pd_forces(const Model &model, const std::vector<State> &states,
                       double t, bool locomotion, double dt,
                       std::vector<Forces> &out) {
  std::vector<double> subtree_i(model.bodies.size(), 0.);
  for (std::size_t bi = 1; bi < model.bodies.size(); ++bi) {
    subtree_i[bi] = std::max(1e-5, model.bodies[bi].inertia.trace() / 3.);
  }
  for (const auto &j : model.joints) {
    if (j.a > 0 && j.b > 0) {
      const auto &cb = model.bodies[j.b];
      const double r2 = (j.frame_a.position - model.bodies[j.a].com).squaredNorm();
      subtree_i[j.a] += std::max(1e-5, cb.inertia.trace() / 3.) + cb.mass * r2;
    }
  }
  out.resize(states.size());
  for (std::size_t w = 0; w < states.size(); ++w) {
    out[w] = zero_forces(model);
    const auto &st = states[w];
    for (std::size_t ji = 0; ji < model.joints.size(); ++ji) {
      const auto &j = model.joints[ji];
      if (j.type != JointType::Revolute) {
        continue;
      }
      const auto &a = st.bodies[j.a];
      const auto &b = st.bodies[j.b];
      const double i_eff = subtree_i[j.b];
      const double kp = std::min(180., 0.08 * i_eff / (dt * dt));
      const double kd = std::min(10., 0.40 * i_eff / dt);
      const Eigen::Quaterniond qa = a.pose.orientation * j.frame_a.orientation;
      const Eigen::Quaterniond qb = b.pose.orientation * j.frame_b.orientation;
      const Eigen::Quaterniond qrel = qa.conjugate() * qb;
      const double sign = qrel.w() < 0. ? -1. : 1.;
      const double q_ang = 2. * std::atan2(sign * qrel.z(), sign * qrel.w());
      const Vec3 axis_w = qa * Vec3::UnitZ();
      const Vec3 wa = a.pose.orientation * a.omega;
      const Vec3 wb = b.pose.orientation * b.omega;
      const double qd = (wb - wa).dot(axis_w);
      double q_ref = 0.;
      if (locomotion) {
        const double phase = 2. * 3.141592653589793 * 1.5 * t +
                             (ji % 2 ? 3.141592653589793 : 0.);
        q_ref = 0.03 * std::sin(phase);
      }
      const double tau = std::clamp(-kp * (q_ang - q_ref) - kd * qd, -100., 100.);
      const Vec3 torque_w = axis_w * tau;
      out[w][j.b].torque += torque_w;
      if (j.a > 0) {
        out[w][j.a].torque -= torque_w;
      }
    }
  }
}

void write_paired_poses(std::ostream &out, const Model &model,
                        const std::string &name, const std::string &scen,
                        const std::string &preset, int worlds,
                        const std::vector<State> &states) {
  const int sample_worlds = std::min(worlds, 8);
  for (int w = 0; w < sample_worlds; ++w) {
    const auto &s = states[w];
    for (std::size_t i = 1; i < s.bodies.size(); ++i) {
      const Vec3 origin = world_point(model, s, static_cast<int>(i), Vec3::Zero());
      const auto &q = s.bodies[i].pose.orientation;
      out << name << ',' << scen << ',' << worlds << ',' << preset << ',' << w
          << ',' << i << ',' << origin.x() << ',' << origin.y() << ','
          << origin.z() << ',' << q.x() << ',' << q.y() << ',' << q.z() << ','
          << q.w() << '\n';
    }
  }
}

// Exact 1-DOF analytic reference matching examples/gpu_joint_benchmark.cpp.
std::array<double, 2> check_four_bar_paired(const std::vector<State> &states,
                                            const examples::FourBar &mechanism,
                                            const Pose &mount, int steps,
                                            double dt) {
  const auto inverse = mount.orientation.conjugate();
  const Vec3 gravity = inverse * Vec3{0, 0, -9.81};
  double gap = 0, angle_error = 0;
  for (std::size_t w = 0; w < states.size(); ++w) {
    const auto &bodies = states[w].bodies;
    const auto &follower = bodies[mechanism.follower].pose;
    const Vec3 end = inverse * (follower.position - mount.position +
                                follower.orientation * Vec3{-.5, 0, 0});
    const Vec3 crank = inverse * (bodies[mechanism.crank].pose.position -
                                  mount.position);
    double angle = .5 + .003 * (w % 129), speed = 0;
    for (int i = 0; i < steps; ++i) {
      const double torque = .2 + .01 * (w % 129) +
                            3 * (gravity.y() * std::cos(angle) -
                                 gravity.x() * std::sin(angle));
      speed += dt * torque / (8. / 3.);
      angle += dt * speed;
    }
    gap = std::max(gap, (end - Vec3{2, 0, 0}).norm());
    angle_error = std::max(
        angle_error, std::abs(std::atan2(crank.y(), crank.x()) - angle));
  }
  return {gap, angle_error};
}

void run_paired_joint(int worlds, int steps, int trials, double dt) {
  std::cout << std::setprecision(10)
            << "model,case,preset,worlds,trials,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,max_gap,max_angle,min_gap_m,"
               "max_residual,mean_iters,fallback_frac\n";
  const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
  const auto fb = examples::build_four_bar(.7, mount);
  SolverOptions ref_opts;
  ref_opts.stabilization = ConstraintStabilization::Baumgarte;
  ref_opts.baumgarte_joint_factor = .2;
  std::vector<State> init;
  init.reserve(worlds);
  std::vector<Forces> loads(worlds, zero_forces(fb.model));
  for (int w = 0; w < worlds; ++w) {
    if (w >= 129) {
      const auto copy = init[w % 129];
      init.push_back(copy);
      loads[w] = loads[w % 129];
      continue;
    }
    maximal::MaximalBackend ref;
    ref.setup(fb.model, ref_opts);
    ref.set_state(examples::build_four_bar(.5 + .003 * (w % 129), mount)
                      .model.initial_state);
    init.push_back(ref.state());
    loads[w][fb.crank].torque =
        mount.orientation * Vec3{0, 0, .2 + .01 * (w % 129)};
  }
  struct Preset {
    const char *name;
    gpu::MatrixFreePreconditioner precond;
    bool mixed;
  };
  const Preset presets[] = {
      {"mf_fp64_diag", gpu::MatrixFreePreconditioner::Diagonal, false},
      {"mf_mixed_diag", gpu::MatrixFreePreconditioner::Diagonal, true},
      {"mf_mixed_bjacobi", gpu::MatrixFreePreconditioner::BlockJacobi, true},
  };
  for (const auto &p : presets) {
    gpu::JointSolverOptions opts;
    opts.solver = gpu::JointSolver::MatrixFree;
    opts.baumgarte_factor = .2;
    opts.matrix_free_preconditioner = p.precond;
    opts.matrix_free_mixed_precision = p.mixed;
    gpu::BatchSimulator sim(fb.model, worlds, 0, opts);
    sim.set_states(init);
    sim.set_forces(loads);
    for (int k = 0; k < 10; ++k) {
      sim.step(dt);
    }
    std::vector<double> wall(trials);
    for (int t = 0; t < trials; ++t) {
      sim.set_states(init);
      const auto t0 = Clock::now();
      for (int k = 0; k < steps; ++k) {
        sim.step(dt);
      }
      wall[t] = ms_since(t0);
    }
    const auto reports = sim.joint_reports();
    const auto states = sim.states();
    const auto err = check_four_bar_paired(states, fb, mount, steps, dt);
    double max_res = 0., mean_it = 0., fb_frac = 0.;
    for (int w = 0; w < worlds; ++w) {
      max_res = std::max(max_res, reports[w].stabilization_error);
      mean_it += reports[w].iterations;
      fb_frac += reports[w].used_fallback ? 1. : 0.;
    }
    std::sort(wall.begin(), wall.end());
    const double med = wall[trials / 2];
    std::cout << "four_bar,loop," << p.name << ',' << worlds << ',' << trials
              << ',' << steps << ',' << sim.workspace_bytes() << ',' << med
              << ',' << (worlds * steps * 1000. / med) << ',' << err[0] << ','
              << err[1] << ",0," << max_res << ',' << (mean_it / worlds) << ','
              << (fb_frac / worlds) << std::endl;
  }
}

void run_paired_robot(int worlds, int steps, int trials, double dt,
                      std::ostream *poses) {
  std::cout << std::setprecision(10)
            << "model,case,preset,worlds,trials,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,max_gap,max_angle,min_gap_m,"
               "max_residual,mean_iters,fallback_frac\n";
  if (poses) {
    *poses << std::setprecision(17)
           << "model,case,worlds,preset,world,body,x,y,z,qx,qy,qz,qw\n";
  }
  struct Preset {
    const char *name;
    gpu::MatrixFreePreconditioner precond;
    bool mixed;
  };
  const Preset presets[] = {
      {"mf_fp64_diag", gpu::MatrixFreePreconditioner::Diagonal, false},
      {"mf_mixed_diag", gpu::MatrixFreePreconditioner::Diagonal, true},
      {"mf_mixed_bjacobi", gpu::MatrixFreePreconditioner::BlockJacobi, true},
  };
  for (const char *name :
       {"fr3", "anymal_c", "g1_arms", "h1", "g1", "payload", "inline_four"}) {
    const Model model = examples::robot_model(name);
    std::vector<State> init(worlds);
    std::vector<Forces> loads(worlds);
    for (int w = 0; w < worlds; ++w) {
      init[w] = examples::robot_start(model, name, w % 8);
      loads[w] = examples::robot_forces(model, name, w % 8);
    }
    const bool grounded = !maximal::grounded_hinges(model).empty();
    for (const auto &p : presets) {
      gpu::JointSolverOptions opts;
      opts.solver = gpu::JointSolver::MatrixFree;
      opts.baumgarte_factor = grounded ? 1. : .2;
      if (grounded) {
        opts.hinge_integration = HingeIntegration::Curvature;
      }
      opts.matrix_free_preconditioner = p.precond;
      opts.matrix_free_mixed_precision = p.mixed;
      gpu::BatchSimulator sim(model, worlds, 0, opts);
      sim.set_states(init);
      sim.set_forces(loads);
      for (int k = 0; k < 10; ++k) {
        sim.step(dt);
      }
      std::vector<double> wall(trials);
      for (int t = 0; t < trials; ++t) {
        sim.set_states(init);
        const auto t0 = Clock::now();
        for (int k = 0; k < steps; ++k) {
          sim.step(dt);
        }
        wall[t] = ms_since(t0);
      }
      const auto reports = sim.joint_reports();
      const auto states = sim.states();
      double max_res = 0., mean_it = 0., fb_frac = 0., max_gap = 0.,
             max_angle = 0.;
      for (int w = 0; w < worlds; ++w) {
        max_res = std::max(max_res, reports[w].stabilization_error);
        mean_it += reports[w].iterations;
        fb_frac += reports[w].used_fallback ? 1. : 0.;
        if (w < 8) {
          const auto c = maximal::assemble_constraints(model, states[w]);
          max_gap = std::max(max_gap, c.position_error());
          max_angle = std::max(max_angle, c.orientation_error());
        }
      }
      if (poses) {
        write_paired_poses(*poses, model, name, "joints", p.name, worlds,
                           states);
      }
      std::sort(wall.begin(), wall.end());
      const double med = wall[trials / 2];
      std::cout << name << ",joints," << p.name << ',' << worlds << ','
                << trials << ',' << steps << ',' << sim.workspace_bytes() << ','
                << med << ',' << (worlds * steps * 1000. / med) << ','
                << max_gap << ',' << max_angle << ",0," << max_res << ','
                << (mean_it / worlds) << ',' << (fb_frac / worlds) << std::endl;
    }
  }
}

void run_paired_foot(int worlds, int steps, int trials, double dt,
                     std::ostream *poses) {
  std::cout << std::setprecision(10)
            << "model,case,preset,worlds,trial,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,max_gap,max_angle,min_gap_m,"
               "max_residual,mean_iters,mean_inner_iters,fallback_frac\n";
  if (poses) {
    *poses << std::setprecision(17)
           << "model,case,worlds,preset,world,body,x,y,z,qx,qy,qz,qw\n";
  }
  for (const char *name : {"g1", "anymal_c", "h1"}) {
    const Model model = examples::robot_model(name);
    const auto feet = examples::robot_feet(name);
    FootDetector detector(model, feet, worlds);
    for (const bool landing : {false, true}) {
      const std::string scen = landing ? "landing" : "support";
      std::vector<State> init;
      init.reserve(worlds);
      for (int w = 0; w < worlds; ++w) {
        init.push_back(examples::foot_start(model, feet, landing, w));
      }
      gpu::JointSolverOptions j_opts;
      j_opts.solver = gpu::JointSolver::MatrixFree;
      gpu::ContactSolverOptions c_opts;
      // Match gpu_foot_benchmark tuned preset exactly (joint/contact beta=0.01).
      c_opts.joint_baumgarte = .01;
      c_opts.contact_baumgarte = .01;
      c_opts.penalty = .03;
      c_opts.warm_start = true;
      c_opts.max_iterations = 4000;
      c_opts.matrix_free_mixed_precision = true;

      gpu::BatchSimulator sim(model, worlds, 0, j_opts);
      sim.set_states(init);
      for (int k = 0; k < 10; ++k) {
        sim.step_with_contacts(dt, detector.detect(sim), c_opts);
      }
      std::vector<double> wall(trials);
      for (int t = 0; t < trials; ++t) {
        sim.set_states(init);
        const auto t0 = Clock::now();
        for (int k = 0; k < steps; ++k) {
          sim.step_with_contacts(dt, detector.detect(sim), c_opts);
        }
        wall[t] = ms_since(t0);
      }
      const auto reports = sim.contact_reports();
      const auto states = sim.states();
      double max_res = 0., mean_it = 0., mean_in = 0., fb_frac = 0.,
             max_gap = 0., max_angle = 0., min_cgap = 1.;
      for (int w = 0; w < worlds; ++w) {
        max_res = std::max({max_res, reports[w].feasibility_error,
                            reports[w].complementarity_error,
                            reports[w].friction_error});
        mean_it += reports[w].iterations;
        mean_in += reports[w].inner_iterations;
        fb_frac += reports[w].used_fallback ? 1. : 0.;
        for (const auto &s : feet.spheres) {
          min_cgap = std::min(
              min_cgap,
              world_point(model, states[w], s.body, s.center).z() - s.radius);
        }
        if (w < 8) {
          const auto c = maximal::assemble_constraints(model, states[w]);
          max_gap = std::max(max_gap, c.position_error());
          max_angle = std::max(max_angle, c.orientation_error());
        }
      }
      if (poses) {
        write_paired_poses(*poses, model, name, scen, "mf_admm_mixed", worlds,
                           states);
      }
      for (int t = 0; t < trials; ++t) {
        std::cout << name << ',' << scen << ",mf_admm_mixed," << worlds << ','
                  << t << ',' << steps << ',' << sim.workspace_bytes() << ','
                  << wall[t] << ',' << (worlds * steps * 1000. / wall[t]) << ','
                  << max_gap << ',' << max_angle << ',' << min_cgap << ','
                  << max_res << ',' << (mean_it / worlds) << ','
                  << (mean_in / worlds) << ',' << (fb_frac / worlds)
                  << std::endl;
      }
    }
  }
}

void run_extras(int worlds, int steps, int trials, double dt) {
  auto mech_energy = [](const Model &model, const State &st) {
    double e = 0.;
    for (std::size_t i = 1; i < model.bodies.size(); ++i) {
      const auto &b = model.bodies[i];
      const auto &s = st.bodies[i];
      const Vec3 com_w = world_point(model, st, static_cast<int>(i), b.com);
      e += 0.5 * b.mass * s.velocity.squaredNorm() +
           0.5 * s.omega.dot(b.inertia * s.omega) + b.mass * 9.81 * com_w.z();
    }
    return e;
  };
  auto max_slip = [](const Model &model, const State &st,
                     const examples::Feet &feet) {
    double slip = 0.;
    for (const auto &s : feet.spheres) {
      const Vec3 p = world_point(model, st, s.body, s.center);
      if (p.z() - s.radius <= 1e-3) {
        const auto &bs = st.bodies[s.body];
        const Vec3 r = bs.pose.orientation * (s.center - model.bodies[s.body].com);
        const Vec3 v = bs.velocity + (bs.pose.orientation * bs.omega).cross(r);
        slip = std::max(slip, std::hypot(v.x(), v.y()));
      }
    }
    return slip;
  };

  std::cout << std::setprecision(10)
            << "case,regime,solver,worlds,rows,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,p50_step_ms,p95_step_ms,p99_step_ms,"
               "mean_iters,mean_inner_iters,fallback_frac,max_residual,"
               "max_gap_m,min_contact_gap_m,max_slip_m_s,energy_J,"
               "energy_rel_diff,max_pose_err_m\n";

  // 1. Cold solve vs identical-contact replay vs end-to-end (with detection)
  //    plus slip & energy parity vs Rapide default.
  for (const char *rname : {"anymal_c", "g1", "h1"}) {
    const Model model = examples::robot_model(rname);
    const auto feet = examples::robot_feet(rname);
    std::vector<State> initial;
    initial.reserve(worlds);
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(examples::foot_start(model, feet, false, w));
    }
    FootDetector detector(model, feet, worlds);

    struct Regime {
      const char *name;
      bool warm_start;
      bool fixed_contacts;
    };
    const Regime regimes[] = {
        {"cold_end_to_end", false, false},
        {"warm_fixed_replay", true, true},
        {"warm_end_to_end", true, false},
    };
    for (const auto &reg : regimes) {
      std::vector<State> ref_states;
      double ref_energy = 0.;
      for (const bool mf : {false, true}) {
        gpu::JointSolverOptions j_opts;
        if (mf) {
          j_opts.solver = gpu::JointSolver::MatrixFree;
        }
        gpu::ContactSolverOptions c_opts;
        c_opts.penalty = .03;
        c_opts.warm_start = reg.warm_start;
        c_opts.max_iterations = 4000;
        c_opts.matrix_free_mixed_precision = mf;

        gpu::BatchSimulator sim(model, worlds, 0, j_opts);
        sim.set_states(initial);
        const auto fixed_c = detector.detect(sim);
        for (int k = 0; k < 5; ++k) {
          sim.step_with_contacts(
              dt, reg.fixed_contacts ? fixed_c : detector.detect(sim), c_opts);
        }
        const std::size_t bytes = sim.workspace_bytes();
        std::vector<double> wall, lats;
        for (int t = 0; t < trials; ++t) {
          sim.set_states(initial);
          const auto t0 = Clock::now();
          for (int k = 0; k < steps; ++k) {
            const auto s0 = Clock::now();
            sim.step_with_contacts(
                dt, reg.fixed_contacts ? fixed_c : detector.detect(sim), c_opts);
            if (t == trials - 1) {
              lats.push_back(ms_since(s0));
            }
          }
          wall.push_back(ms_since(t0));
        }
        const auto reps = sim.contact_reports();
        const auto states = sim.states();
        double max_res = 0., sum_it = 0., sum_in = 0., sum_fb = 0.;
        int rows = 0;
        for (int w = 0; w < worlds; ++w) {
          rows = std::max(rows, reps[w].rows);
          sum_it += reps[w].iterations;
          sum_in += reps[w].inner_iterations;
          sum_fb += reps[w].used_fallback ? 1. : 0.;
          max_res = std::max({max_res, reps[w].feasibility_error,
                              reps[w].complementarity_error,
                              reps[w].friction_error});
        }
        double max_gap = 0., min_cgap = 1., slip = 0., energy = 0., pose_err = 0.;
        const int sample = std::min(worlds, 8);
        for (int w = 0; w < sample; ++w) {
          const auto c = maximal::assemble_constraints(model, states[w]);
          max_gap = std::max(max_gap, c.position_error());
          for (const auto &s : feet.spheres) {
            min_cgap = std::min(
                min_cgap,
                world_point(model, states[w], s.body, s.center).z() - s.radius);
          }
          slip = std::max(slip, max_slip(model, states[w], feet));
          energy += mech_energy(model, states[w]) / sample;
          if (mf && !ref_states.empty()) {
            for (std::size_t b = 1; b < model.bodies.size(); ++b) {
              pose_err = std::max(
                  pose_err,
                  (states[w].bodies[b].pose.position -
                   ref_states[w].bodies[b].pose.position)
                      .norm());
            }
          }
        }
        if (!mf) {
          ref_states.assign(states.begin(), states.begin() + sample);
          ref_energy = energy;
        }
        const double e_rel =
            mf ? std::abs(energy - ref_energy) / std::max(1., std::abs(ref_energy))
               : 0.;
        std::sort(wall.begin(), wall.end());
        const double med = wall[trials / 2];
        std::cout << rname << "_support," << reg.name << ','
                  << (mf ? "mf_admm_mixed" : "rapide_default") << ',' << worlds
                  << ',' << rows << ',' << steps << ',' << bytes << ',' << med
                  << ',' << (worlds * steps * 1000. / med) << ','
                  << percentile(lats, .50) << ',' << percentile(lats, .95)
                  << ',' << percentile(lats, .99) << ',' << (sum_it / worlds)
                  << ',' << (sum_in / worlds) << ',' << (sum_fb / worlds) << ','
                  << max_res << ',' << max_gap << ',' << min_cgap << ',' << slip
                  << ',' << energy << ',' << e_rel << ',' << pose_err
                  << std::endl;
      }
    }
  }

  // 2. Dense humanoid foot patch beyond 224 rows: G1 with 40 sole points
  //    (20 per foot = 120 contact rows + 115 joint rows = 235 active rows).
  {
    const int dworlds = std::min(worlds, 1024);
    const int dsteps = 20;
    const Model model = examples::robot_model("g1");
    const auto feet = examples::robot_feet("g1");
    std::vector<examples::FootSphere> dense_spheres;
    for (int foot = 0; foot < 2; ++foot) {
      const auto &s0 = feet.spheres[4 * foot + 0];
      const auto &s1 = feet.spheres[4 * foot + 1];
      const auto &s2 = feet.spheres[4 * foot + 2];
      const auto &s3 = feet.spheres[4 * foot + 3];
      for (int iu = 0; iu < 5; ++iu) {
        const double u = iu / 4.;
        for (int iv = 0; iv < 4; ++iv) {
          const double v = iv / 3.;
          const Vec3 c = (1. - u) * ((1. - v) * s0.center + v * s1.center) +
                         u * ((1. - v) * s2.center + v * s3.center);
          dense_spheres.push_back({s0.body, c, s0.radius});
        }
      }
    }
    const int pts = static_cast<int>(dense_spheres.size()); // 40 spheres
    std::vector<State> initial;
    initial.reserve(dworlds);
    for (int w = 0; w < dworlds; ++w) {
      initial.push_back(examples::foot_start(model, feet, false, w));
    }
    std::vector<gpu::DeviceContact> h_c(std::size_t(dworlds) * pts);
    std::vector<int> h_cnt(dworlds, pts), h_st(dworlds, 0);
    for (int w = 0; w < dworlds; ++w) {
      for (int i = 0; i < pts; ++i) {
        const auto &sp = dense_spheres[i];
        const Vec3 p = world_point(model, initial[w], sp.body, sp.center);
        const double gap = p.z() - sp.radius;
        h_c[std::size_t(w) * pts + i] = {
            0, sp.body, {p.x(), p.y(), p.z() - sp.radius}, {0., 0., 1.}, gap, .8};
      }
    }
    DeviceBuf<gpu::DeviceContact> d_c(h_c.size());
    DeviceBuf<int> d_cnt(dworlds), d_st(dworlds);
    cudaMemcpy(d_c.data, h_c.data(), h_c.size() * sizeof(gpu::DeviceContact),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_cnt.data, h_cnt.data(), dworlds * sizeof(int),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_st.data, h_st.data(), dworlds * sizeof(int),
               cudaMemcpyHostToDevice);
    const gpu::DeviceContactBatch cbatch{d_c.data, d_cnt.data, d_st.data, pts};

    // Confirm existing Rapide rejects >224 coupled rows cleanly.
    bool default_rejected = false;
    try {
      gpu::BatchSimulator base(model, 8);
      base.set_states(std::span<const State>(initial.data(), 8));
      gpu::ContactSolverOptions c_opts;
      c_opts.penalty = .03;
      base.step_with_contacts(dt, {d_c.data, d_cnt.data, d_st.data, pts}, c_opts);
    } catch (const std::exception &) {
      default_rejected = true;
    }
    if (!default_rejected) {
      std::cerr << "[WARN] Expected default Rapide to reject 235-row dense G1 patch\n";
    }

    gpu::JointSolverOptions j_opts;
    j_opts.solver = gpu::JointSolver::MatrixFree;
    gpu::ContactSolverOptions c_opts;
    c_opts.penalty = .03;
    c_opts.warm_start = true;
    c_opts.max_iterations = 4000;
    c_opts.matrix_free_mixed_precision = true;

    gpu::BatchSimulator sim(model, dworlds, 0, j_opts);
    sim.set_states(initial);
    sim.step_with_contacts(dt, cbatch, c_opts);
    const std::size_t bytes = sim.workspace_bytes();
    std::vector<double> wall, lats;
    for (int t = 0; t < trials; ++t) {
      sim.set_states(initial);
      const auto t0 = Clock::now();
      for (int k = 0; k < dsteps; ++k) {
        const auto s0 = Clock::now();
        sim.step_with_contacts(dt, cbatch, c_opts);
        if (t == trials - 1) {
          lats.push_back(ms_since(s0));
        }
      }
      wall.push_back(ms_since(t0));
    }
    const auto reps = sim.contact_reports();
    const auto states = sim.states();
    const auto impulses = sim.contact_impulses();
    double max_res = 0., sum_it = 0., sum_in = 0., sum_fb = 0.;
    for (int w = 0; w < dworlds; ++w) {
      sum_it += reps[w].iterations;
      sum_in += reps[w].inner_iterations;
      sum_fb += reps[w].used_fallback ? 1. : 0.;
      max_res = std::max({max_res, reps[w].feasibility_error,
                          reps[w].complementarity_error,
                          reps[w].friction_error});
    }
    double max_gap = 0., min_cgap = 1., slip = 0., energy = 0.;
    for (int w = 0; w < 8; ++w) {
      const auto c = maximal::assemble_constraints(model, states[w]);
      max_gap = std::max(max_gap, c.position_error());
      for (const auto &sp : dense_spheres) {
        min_cgap = std::min(
            min_cgap,
            world_point(model, states[w], sp.body, sp.center).z() - sp.radius);
      }
      slip = std::max(slip, max_slip(model, states[w], feet));
      energy += mech_energy(model, states[w]) / 8.;
    }
    // Verify variable-length impulses beyond 224 rows (row 234 is last contact).
    if (impulses[0].size() != 235) {
      throw std::runtime_error("Unexpected dense G1 impulse count");
    }
    std::sort(wall.begin(), wall.end());
    const double med = wall[trials / 2];
    std::cout << "g1_dense_40_235,beyond_224_cap,mf_admm_mixed," << dworlds
              << ",235," << dsteps << ',' << bytes << ',' << med << ','
              << (dworlds * dsteps * 1000. / med) << ','
              << percentile(lats, .50) << ',' << percentile(lats, .95) << ','
              << percentile(lats, .99) << ',' << (sum_it / dworlds) << ','
              << (sum_in / dworlds) << ',' << (sum_fb / dworlds) << ','
              << max_res << ',' << max_gap << ',' << min_cgap << ',' << slip
              << ',' << energy << ",0,0" << std::endl;
  }
}

void bench_rollout(const std::string &robot_name, const std::string &scenario,
                   bool matrix_free, int worlds, int steps, double dt,
                   std::vector<State> *out_final,
                   const std::vector<State> *ref_final) {
  const Model model = examples::robot_model(robot_name);
  const auto feet = examples::robot_feet(robot_name);
  const bool landing = (scenario == "landing");
  const bool locomotion = (scenario == "locomotion");
  std::vector<State> initial;
  initial.reserve(worlds);
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::foot_start(model, feet, landing, w));
  }
  FootDetector detector(model, feet, worlds);

  gpu::JointSolverOptions j_opts;
  if (matrix_free) {
    j_opts.solver = gpu::JointSolver::MatrixFree;
  }
  gpu::ContactSolverOptions c_opts;
  c_opts.joint_baumgarte = .2;
  c_opts.contact_baumgarte = .2;
  c_opts.penalty = .03;
  c_opts.warm_start = true;
  c_opts.max_iterations = 4000;
  c_opts.matrix_free_mixed_precision = matrix_free;

  gpu::BatchSimulator sim(model, worlds, 0, j_opts);
  sim.set_states(initial);
  std::vector<Forces> pd_forces;

  double max_res = 0., max_gap = 0., min_cgap = 1.;
  double sum_contacts = 0., min_contacts = 1e9, max_contacts = 0.;
  double sum_iters = 0., sum_inner = 0., sum_fb = 0.;
  int falls = 0, completed_steps = 0;
  const auto t0 = Clock::now();
  try {
    for (int k = 0; k < steps; ++k) {
      compute_pd_forces(model, sim.states(), k * dt, locomotion, dt, pd_forces);
      sim.set_forces(pd_forces);
      sim.step_with_contacts(dt, detector.detect(sim), c_opts);
      completed_steps = k + 1;
      if (k == 0 || (k + 1) % 50 == 0 || k + 1 == steps) {
        const auto reps = sim.contact_reports();
        double step_c = 0.;
        for (int w = 0; w < worlds; ++w) {
          step_c += reps[w].contacts;
          sum_iters += reps[w].iterations;
          sum_inner += reps[w].inner_iterations;
          sum_fb += reps[w].used_fallback ? 1. : 0.;
          max_res = std::max(
              {max_res, reps[w].feasibility_error, reps[w].complementarity_error,
               reps[w].friction_error, reps[w].primal_error, reps[w].dual_error});
        }
        const double mean_c = step_c / worlds;
        sum_contacts += mean_c;
        min_contacts = std::min(min_contacts, mean_c);
        max_contacts = std::max(max_contacts, mean_c);
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "[ROLLOUT FAIL] " << robot_name << "_" << scenario << " "
              << (matrix_free ? "mf_admm_mixed" : "rapide_default")
              << " at step " << completed_steps << ": " << e.what() << "\n";
  }
  const double wall_ms = ms_since(t0);
  const auto final_states = sim.states();
  if (out_final) {
    *out_final = final_states;
  }
  double max_ref_err = 0.;
  for (int w = 0; w < worlds; ++w) {
    const auto &st = final_states[w];
    if (st.bodies[1].pose.position.z() < 0.5 * feet.height) {
      ++falls;
    }
    const auto c = maximal::assemble_constraints(model, st);
    max_gap = std::max(max_gap, c.position_error());
    for (const auto &s : feet.spheres) {
      min_cgap = std::min(
          min_cgap, world_point(model, st, s.body, s.center).z() - s.radius);
    }
    if (ref_final && w < static_cast<int>(ref_final->size())) {
      for (std::size_t b = 1; b < model.bodies.size(); ++b) {
        max_ref_err = std::max(
            max_ref_err,
            (st.bodies[b].pose.position - (*ref_final)[w].bodies[b].pose.position)
                .norm());
      }
    }
  }
  const int samples = std::max(1, 1 + completed_steps / 50);
  std::cout << robot_name << '_' << scenario << ','
            << (matrix_free ? "mf_admm_mixed" : "rapide_default") << ','
            << worlds << ',' << model.bodies.size() << ','
            << model.joints.size() * 5 + 3 * feet.spheres.size() << ','
            << completed_steps << ',' << sim.workspace_bytes() << ',' << wall_ms
            << ',' << (completed_steps > 0 ? worlds * completed_steps * 1000. / wall_ms : 0.)
            << ',' << min_contacts << ',' << sum_contacts / samples << ','
            << max_contacts << ',' << falls << ",0,0,0,"
            << sum_iters / (samples * worlds) << ',' << steps << ','
            << sum_inner / (samples * worlds) << ','
            << sum_fb / (samples * worlds) << ',' << max_res << ',' << max_gap
            << ',' << min_cgap << ',' << max_ref_err << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  const int worlds = argc > 1 ? std::stoi(argv[1]) : 4096;
  const int steps = argc > 2 ? std::stoi(argv[2]) : 50;
  const std::string mode = argc > 3 ? argv[3] : "all";
  const std::string pose_path = argc > 4 ? argv[4] : "";
  constexpr int trials = 3;
  constexpr double dt = .001;
  constexpr double beta = .2;

  if (mode == "paired_joint") {
    run_paired_joint(worlds, steps, trials, dt);
    return 0;
  }
  if (mode == "extras") {
    run_extras(worlds, steps, trials, dt);
    return 0;
  }
  if (mode == "paired_robot" || mode == "paired_foot") {
    std::ofstream pose_file;
    if (!pose_path.empty()) {
      pose_file.open(pose_path);
      if (!pose_file) {
        throw std::runtime_error("Cannot open pose file: " + pose_path);
      }
    }
    if (mode == "paired_robot") {
      run_paired_robot(worlds, steps, trials, dt,
                       pose_path.empty() ? nullptr : &pose_file);
    } else {
      run_paired_foot(worlds, steps, trials, dt,
                      pose_path.empty() ? nullptr : &pose_file);
    }
    return 0;
  }

  std::cout << std::setprecision(10)
            << "model,solver,worlds,bodies,rows,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,p50_step_ms,p95_step_ms,p99_step_ms,"
               "rows_ms,setup_ms,solve_ms,integration_ms,mean_iters,max_iters,"
               "mean_inner_iters,fallback_frac,max_residual,max_gap_m,"
               "min_contact_gap_m,max_cpu_err\n";

  const std::vector<SolverSpec> mf_specs = {
      {"mf_diag", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::Diagonal, 1.0, false, false},
      {"mf_bjacobi", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, false, false},
      {"mf_bssor", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockSSOR, 1.0, false, false},
      {"mf_mixed_diag", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::Diagonal, 1.0, true, false},
      {"mf_mixed_bjacobi", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, true, false},
      {"mf_mixed_bssor", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockSSOR, 1.0, true, false},
  };

  const bool fast_robots = (mode == "robots_fast");
  if (mode == "all" || mode == "robots" || fast_robots) {
    const std::vector<SolverSpec> run_mf =
        fast_robots
            ? std::vector<SolverSpec>{
                  {"mf_mixed_diag", gpu::JointSolver::MatrixFree,
                   gpu::MatrixFreePreconditioner::Diagonal, 1.0, true, false},
                  {"mf_mixed_bjacobi", gpu::JointSolver::MatrixFree,
                   gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, true,
                   false},
                  {"mf_diag", gpu::JointSolver::MatrixFree,
                   gpu::MatrixFreePreconditioner::Diagonal, 1.0, false, false},
              }
            : mf_specs;
    {
      const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
      const auto fb = examples::build_four_bar(.7, mount);
      std::vector<State> init(worlds);
      std::vector<Forces> loads(worlds, zero_forces(fb.model));
      SolverOptions opts;
      opts.stabilization = ConstraintStabilization::Baumgarte;
      opts.baumgarte_joint_factor = beta;
      for (int w = 0; w < 8; ++w) {
        maximal::MaximalBackend ref;
        ref.setup(fb.model, opts);
        ref.set_state(
            examples::build_four_bar(.5 + .03 * w, mount).model.initial_state);
        init[w] = ref.state();
        loads[w][fb.crank].torque = mount.orientation * Vec3{0, 0, .2 + .05 * w};
      }
      for (int w = 8; w < worlds; ++w) {
        init[w] = init[w % 8];
        loads[w] = loads[w % 8];
      }
      std::vector<SolverSpec> base_fb = {
          {"direct", gpu::JointSolver::Direct},
          {"mixed", gpu::JointSolver::MixedDirect},
      };
      if (!fast_robots) {
        base_fb.push_back({"pcg_dense", gpu::JointSolver::PCG});
        base_fb.push_back({"mf_assembled_ctrl", gpu::JointSolver::MatrixFree,
                           gpu::MatrixFreePreconditioner::BlockJacobi, 1.0,
                           false, true});
      }
      for (const auto &s : base_fb) {
        bench_case("four_bar", fb.model, init, loads, s, worlds, steps, trials,
                   dt, beta, true);
      }
      for (const auto &s : run_mf) {
        bench_case("four_bar", fb.model, init, loads, s, worlds, steps, trials,
                   dt, beta, true);
      }
    }

    for (const auto &rc : examples::robot_cases) {
      const std::string name = rc.name;
      const Model model = examples::robot_model(name);
      std::vector<State> init(worlds);
      std::vector<Forces> loads(worlds);
      for (int w = 0; w < 8; ++w) {
        init[w] = examples::robot_start(model, name, w);
        loads[w] = examples::robot_forces(model, name, w);
      }
      for (int w = 8; w < worlds; ++w) {
        init[w] = init[w % 8];
        loads[w] = loads[w % 8];
      }
      std::vector<SolverSpec> base_r = {
          {"sparse", gpu::JointSolver::SparseDirect},
          {"mixed", gpu::JointSolver::MixedDirect},
      };
      if (!fast_robots) {
        base_r.push_back({"mf_assembled_ctrl", gpu::JointSolver::MatrixFree,
                          gpu::MatrixFreePreconditioner::BlockJacobi, 1.0,
                          false, true});
      }
      for (const auto &s : base_r) {
        bench_case(name, model, init, loads, s, worlds, steps, trials, dt, beta,
                   true);
      }
      for (const auto &s : run_mf) {
        bench_case(name, model, init, loads, s, worlds, steps, trials, dt, beta,
                   true);
      }
    }
  }

  if (mode == "all" || mode == "scale") {
    const int scale_worlds = std::min(worlds, 1024);
    for (int sliders : {26, 45, 60, 205, 410}) {
      const Model model = build_sliders(sliders);
      std::vector<State> init(scale_worlds, model.initial_state);
      std::vector<Forces> loads(scale_worlds, zero_forces(model));
      for (int w = 0; w < scale_worlds; ++w) {
        for (int i = 0; i < sliders; ++i) {
          loads[w][i + 1].force = {1. + .1 * (w % 8), -2., 3.};
          loads[w][i + 1].torque = {.2, -.15, .1};
        }
      }
      const std::string label = "sliders_" + std::to_string(5 * sliders);
      for (const auto &s : std::vector<SolverSpec>{
               {"mf_bjacobi", gpu::JointSolver::MatrixFree,
                gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, false, false},
               {"mf_mixed_bjacobi", gpu::JointSolver::MatrixFree,
                gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, true, false}}) {
        bench_case(label, model, init, loads, s, scale_worlds, 10, trials, dt,
                   beta, sliders <= 60);
      }
    }

    const int chain_worlds = std::min(worlds, 256);
    for (const bool closed : {false, true}) {
      const Model model = build_chain(210, closed);
      std::vector<State> init(chain_worlds, model.initial_state);
      std::vector<Forces> loads(chain_worlds, zero_forces(model));
      for (int w = 0; w < chain_worlds; ++w) {
        loads[w].back().force = {.5 * (w % 8), -3. - .5 * (w % 8), -5.};
        loads[w][105].torque = {.4, -.3, .2};
      }
      const std::string label = closed ? "chain210_loop_1055" : "chain210_1050";
      for (const auto &s : std::vector<SolverSpec>{
               {"mf_bjacobi", gpu::JointSolver::MatrixFree,
                gpu::MatrixFreePreconditioner::BlockJacobi, 1.0, false, false},
               {"mf_bssor", gpu::JointSolver::MatrixFree,
                gpu::MatrixFreePreconditioner::BlockSSOR, 1.0, false, false},
               {"mf_mixed_bssor", gpu::JointSolver::MatrixFree,
                gpu::MatrixFreePreconditioner::BlockSSOR, 1.0, true, false}}) {
        bench_case(label, model, init, loads, s, chain_worlds, 10, trials, dt,
                   beta, false);
      }
    }
  }

  if (mode == "all" || mode == "contacts" || mode == "contacts_fast" ||
      mode == "contacts_twist") {
    for (const char *rname : {"anymal_c", "g1", "h1"}) {
      for (const bool landing : {false, true}) {
        const Model model = examples::robot_model(rname);
        const auto feet = examples::robot_feet(rname);
        std::vector<State> ref_init(8);
        for (int w = 0; w < 8; ++w) {
          ref_init[w] = examples::foot_start(model, feet, landing, w);
        }
        FootDetector det8(model, feet, 8);
        gpu::BatchSimulator ref_sim(model, 8);
        ref_sim.set_states(ref_init);
        gpu::ContactSolverOptions ref_c;
        ref_c.penalty = .03;
        ref_c.warm_start = true;
        for (int k = 0; k < steps; ++k) {
          ref_sim.step_with_contacts(dt, det8.detect(ref_sim), ref_c);
        }
        const auto ref_states = ref_sim.states();

        std::vector<ContactSpec> specs;
        if (mode == "contacts_twist") {
          specs = {
              {"mf_admm_mixed", true, gpu::MatrixFreeContactMethod::ADMM, true,
               false, .03},
              {"mf_twist_sweep", true,
               gpu::MatrixFreeContactMethod::ProjectedTwistSweep, false, false,
               .03},
          };
        } else if (mode == "contacts_fast") {
          specs = {
              {"rapide_default", false, gpu::MatrixFreeContactMethod::ADMM,
               false, false, .03},
              {"mf_admm_mixed", true, gpu::MatrixFreeContactMethod::ADMM, true,
               false, .03},
              {"mf_admm_mixed_ssor", true, gpu::MatrixFreeContactMethod::ADMM,
               true, true, .03},
          };
        } else {
          specs = {
              {"rapide_default", false, gpu::MatrixFreeContactMethod::ADMM,
               false, false, .03},
              {"mf_admm_mixed", true, gpu::MatrixFreeContactMethod::ADMM, true,
               false, .03},
              {"mf_admm_mixed_ssor", true, gpu::MatrixFreeContactMethod::ADMM,
               true, true, .03},
              {"mf_admm_fp64", true, gpu::MatrixFreeContactMethod::ADMM, false,
               false, .03},
          };
        }
        for (const auto &sp : specs) {
          try {
            bench_foot_case(rname, landing, sp, worlds, steps, trials, dt,
                            ref_states);
          } catch (const std::exception &e) {
            std::cerr << "[WARN] " << rname
                      << (landing ? "_landing " : "_support ") << sp.label
                      << ": " << e.what() << "\n";
          }
        }
      }
    }
    if (mode != "contacts_twist") {
      bench_dense_patch(std::min(worlds, 256), 10, trials, dt);
    }
  }

  if (mode == "rollout") {
    for (const char *rname : {"anymal_c", "g1", "h1"}) {
      for (const char *scen : {"support", "landing", "locomotion"}) {
        std::vector<State> ref_final;
        bench_rollout(rname, scen, false, worlds, steps, dt, &ref_final,
                      nullptr);
        bench_rollout(rname, scen, true, worlds, steps, dt, nullptr,
                      &ref_final);
      }
    }
  }
  if (mode == "rollout_anymal") {
    for (const char *scen : {"support", "landing", "locomotion"}) {
      std::vector<State> ref_final;
      bench_rollout("anymal_c", scen, false, worlds, steps, dt, &ref_final,
                    nullptr);
      bench_rollout("anymal_c", scen, true, worlds, steps, dt, nullptr,
                    &ref_final);
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
