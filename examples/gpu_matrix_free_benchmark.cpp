#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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
  std::vector<double> trial_wall;
  std::vector<double> step_latencies;
  double max_state_err = 0., max_res = 0., mean_iters = 0., max_iters = 0.;
  double max_gap = 0.;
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
    double sum_iters = 0.;
    for (int w = 0; w < worlds; ++w) {
      sum_iters += reports[w].iterations;
      max_iters = std::max(max_iters, double(reports[w].iterations));
      max_res = std::max(max_res, reports[w].stabilization_error);
    }
    mean_iters = sum_iters / worlds;
    for (int w = 0; w < variants; ++w) {
      const auto c = maximal::assemble_constraints(model, states[w]);
      max_gap = std::max(max_gap, c.position_error());
      if (check_cpu) {
        for (std::size_t b = 1; b < model.bodies.size(); ++b) {
          const auto &a = states[w].bodies[b], &r = cpu_ref[w].bodies[b];
          max_state_err =
              std::max({max_state_err, (a.pose.position - r.pose.position).norm(),
                        a.pose.orientation.angularDistance(r.pose.orientation),
                        (a.velocity - r.velocity).norm(),
                        (a.omega - r.omega).norm()});
        }
      }
    }
  }

  // Separate profiled pass for stage timings (setup vs solve).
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
            << model.bodies.size() << ',' << row_count << ',' << steps
            << ',' << bytes << ',' << med_wall << ',' << wsps << ','
            << percentile(step_latencies, .50) << ','
            << percentile(step_latencies, .95) << ','
            << percentile(step_latencies, .99) << ',' << rows_ms / steps << ','
            << setup_ms / steps << ',' << solve_ms / steps << ','
            << integ_ms / steps << ',' << mean_iters << ',' << max_iters << ','
            << max_res << ',' << max_gap << ',' << max_state_err << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  const int worlds = argc > 1 ? std::stoi(argv[1]) : 4096;
  const int steps = argc > 2 ? std::stoi(argv[2]) : 50;
  const std::string mode = argc > 3 ? argv[3] : "all";
  constexpr int trials = 3;
  constexpr double dt = .001;
  constexpr double beta = .2;

  std::cout << std::setprecision(10)
            << "model,solver,worlds,bodies,rows,steps,workspace_bytes,wall_ms,"
               "world_steps_per_second,p50_step_ms,p95_step_ms,p99_step_ms,"
               "rows_ms,setup_ms,solve_ms,integration_ms,mean_iters,max_iters,"
               "max_residual,max_gap_m,max_cpu_err\n";

  const std::vector<SolverSpec> mf_specs = {
      {"mf_diag", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::Diagonal},
      {"mf_bjacobi", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockJacobi},
      {"mf_bssor", gpu::JointSolver::MatrixFree,
       gpu::MatrixFreePreconditioner::BlockSSOR, 1.0},
  };

  if (mode == "all" || mode == "robots") {
    // Four-bar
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
        ref.set_state(examples::build_four_bar(.5 + .03 * w, mount).model.initial_state);
        init[w] = ref.state();
        loads[w][fb.crank].torque = mount.orientation * Vec3{0, 0, .2 + .05 * w};
      }
      for (int w = 8; w < worlds; ++w) {
        init[w] = init[w % 8];
        loads[w] = loads[w % 8];
      }
      for (const auto &s : std::vector<SolverSpec>{
               {"direct", gpu::JointSolver::Direct},
               {"mixed", gpu::JointSolver::MixedDirect},
               {"pcg_dense", gpu::JointSolver::PCG}}) {
        bench_case("four_bar", fb.model, init, loads, s, worlds, steps, trials,
                   dt, beta, true);
      }
      for (const auto &s : mf_specs) {
        bench_case("four_bar", fb.model, init, loads, s, worlds, steps, trials,
                   dt, beta, true);
      }
    }

    // Standard robot & closed-loop mechanisms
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
      for (const auto &s : std::vector<SolverSpec>{
               {"sparse", gpu::JointSolver::SparseDirect},
               {"mixed", gpu::JointSolver::MixedDirect}}) {
        bench_case(name, model, init, loads, s, worlds, steps, trials, dt, beta,
                   true);
      }
      for (const auto &s : mf_specs) {
        bench_case(name, model, init, loads, s, worlds, steps, trials, dt, beta,
                   true);
      }
    }
  }

  if (mode == "all" || mode == "scale") {
    // Row-count sweep past old limits: 130, 225, 300, 1025, 2050 rows.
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
      for (const auto &s : mf_specs) {
        bench_case(label, model, init, loads, s, scale_worlds, 10, trials, dt,
                   beta, sliders <= 60);
      }
    }

    // Connected 210-hinge chain (1,050 rows) and closed loop (1,055 rows).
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
      for (const auto &s : mf_specs) {
        bench_case(label, model, init, loads, s, chain_worlds, 10, trials, dt,
                   beta, false);
      }
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
