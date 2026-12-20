#include "examples/benchmark_sweep.hpp"
#include "examples/models/four_bar.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iomanip>
#include <iostream>
#include <span>
#include <string_view>

using namespace rapide;
using Clock = std::chrono::steady_clock;
constexpr int steps = 50, trials = 3, warmup = 10;
constexpr double dt = .001;

static double milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

static double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

static double error(const std::vector<State> &a, const std::vector<State> &b) {
  double maximum = 0;
  for (std::size_t w = 0; w < a.size(); ++w) {
    for (std::size_t body = 0; body < a[w].bodies.size(); ++body) {
      const auto &x = a[w].bodies[body], &y = b[w].bodies[body];
      for (double value :
           {(x.pose.position - y.pose.position).norm(),
            x.pose.orientation.angularDistance(y.pose.orientation),
            (x.velocity - y.velocity).norm(), (x.omega - y.omega).norm()}) {
        if (!std::isfinite(value)) {
          throw std::runtime_error("Nonfinite benchmark state error");
        }
        maximum = std::max(maximum, value);
      }
    }
  }
  if (maximum > 1e-8) {
    throw std::runtime_error("Benchmark CPU parity failed");
  }
  return maximum;
}

// Independent 1-DOF reference for the tilted parallelogram. The two
// rotating links each contribute 1/3 and the translating coupler 2 to the
// effective inertia. Each trial starts at rest.
static std::array<double, 2>
check_four_bar(const std::vector<State> &states,
               const examples::FourBar &mechanism, const Pose &mount) {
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
  if (gap >= 1e-4 || angle_error >= 1e-4) {
    throw std::runtime_error("Benchmark four-bar closure or angle failed");
  }
  return {gap, angle_error};
}

int main(int argc, char **argv) try {
  const bool paired = argc == 3;
  const bool mixed = paired && std::string_view(argv[2]) == "mixed";
  const examples::BenchmarkSweep sweep(paired ? argv[1] : "4096",
                                       paired && !mixed ? argv[2] : "tuned");
  const bool large =
      paired || (argc == 2 && std::string_view(argv[1]) == "--large");
  if (argc != 1 && !large) {
    throw std::invalid_argument(
        "Usage: gpu_joint_benchmark [--large | worlds default|tuned|mixed]");
  }
  if (!gpu::cuda_available()) {
    throw std::runtime_error("CUDA device required");
  }
  const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
  const auto mechanism = examples::build_four_bar(.7, mount);
  const auto &model = mechanism.model;
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor =
      sweep.defaults ? gpu::JointSolverOptions{}.baumgarte_factor : .2;
  std::cout << std::setprecision(10);
  std::cout
      << "worlds,mode,steps,trials,wall_ms,min_wall_ms,max_wall_ms,transfer_ms,"
         "roundtrip_ms,world_steps_per_second,rows_ms,matrix_ms,decomposition_"
         "ms,reconstruction_ms,integration_ms,max_state_error,"
         "stepping_world_steps_per_second"
      << (paired ? ",max_gap,max_angle" : "")
      << (mixed ? ",fallback_world_steps,max_residual" : "") << '\n';
  std::vector<int> sizes = large
      ? std::vector<int>{4096, 8192, 16384, 32768, 65536}
      : std::vector<int>{1, 16, 128, 1024, 4096};
  if (paired) {
    sizes = {sweep.worlds};
  }
  for (int worlds : sizes) {
    std::vector<State> initial;
    std::vector<Forces> forces(worlds, zero_forces(model));
    for (int w = 0; w < worlds; ++w) {
      if (large && w >= 129) {
        const auto start = initial[w % 129];
        initial.push_back(start);
        forces[w] = forces[w % 129];
        continue;
      }
      maximal::MaximalBackend reference;
      reference.setup(model, options);
      reference.set_state(examples::build_four_bar(.5 + .003 * (w % 129), mount)
                              .model.initial_state);
      initial.push_back(reference.state());
      forces[w][mechanism.crank].torque =
          mount.orientation * Vec3{0, 0, .2 + .01 * (w % 129)};
    }
    std::vector<State> expected;
    // Only 129 initial states and loads are distinct. The large sweep
    // checks every final world against its corresponding CPU trajectory.
    if (large) {
      for (int w = 0; w < std::min(worlds, 129); ++w) {
        maximal::MaximalBackend cpu;
        cpu.setup(model, options);
        cpu.set_state(initial[w]);
        for (int k = 0; k < steps; ++k) {
          cpu.advance(dt, forces[w], {0, 0, -9.81});
        }
        expected.push_back(cpu.state());
      }
      for (int w = 129; w < worlds; ++w) {
        const auto copy = expected[w % 129];
        expected.push_back(copy);
      }
    }
    // CPU setup/state projection is excluded, as is GPU construction below.
    for (int workers = 1; !large && workers <= 2; ++workers) {
      std::vector<maximal::MaximalBackend> cpu(worlds);
      for (int w = 0; w < worlds; ++w) {
        cpu[w].setup(model, options);
      }
      const auto run = [&](int count) {
        auto work = [&](int worker) {
          for (int step = 0; step < count; ++step) {
            for (int w = worker; w < worlds; w += workers) {
              cpu[w].advance(dt, forces[w], {0, 0, -9.81});
            }
          }
        };
        if (workers == 1) {
          work(0);
        } else {
          auto other = std::async(std::launch::async, work, 1);
          work(0);
          other.get();
        }
      };
      run(warmup);
      std::vector<double> wall;
      for (int trial = 0; trial < trials; ++trial) {
        for (int w = 0; w < worlds; ++w) {
          cpu[w].set_state(initial[w]);
        }
        const auto start = Clock::now();
        run(steps);
        wall.push_back(milliseconds(start));
      }
      std::vector<State> actual;
      for (const auto &sim : cpu) {
        actual.push_back(sim.state());
      }
      if (workers == 1) {
        expected = actual;
      }
      const double difference = error(actual, expected);
      std::cout << worlds << ",cpu" << workers << ',' << steps << ',' << trials
                << ',' << median(wall) << ','
                << *std::min_element(wall.begin(), wall.end()) << ','
                << *std::max_element(wall.begin(), wall.end()) << ",0,"
                << median(wall) << ',' << worlds * steps * 1000. / median(wall)
                << ",0,0,0,0,0," << difference << ','
                << worlds * steps * 1000. / median(wall) << std::endl;
    }
    using Solver = gpu::JointSolver;
    using Reconstruction = gpu::ImpulseReconstruction;
    struct Mode {
      const char *name;
      Solver solver;
      bool fallback = true;
      Reconstruction reconstruction = Reconstruction::WarpPerWorld;
    };
    constexpr Mode modes[] = {
        {"gpu_thread", Solver::Eigen, true, Reconstruction::ThreadPerWorld},
        {"gpu_warp", Solver::Eigen},
        {"gpu_pcg", Solver::PCG},
        {"gpu_pcg_strict", Solver::PCG, false},
        {"gpu_direct", Solver::Direct},
        {"gpu_mixed", Solver::MixedDirect},
        {"gpu_mixed_strict", Solver::MixedDirect, false},
    };
    const Mode single[] = {mixed ? Mode{"gpu_mixed", Solver::MixedDirect}
                           : sweep.defaults ? Mode{"gpu_auto", Solver::Auto}
                                            : Mode{"gpu_direct", Solver::Direct}};
    const std::span<const Mode> selected = paired ? std::span<const Mode>(single)
                                                 : std::span<const Mode>(modes);
    for (const auto &mode : selected) {
      if (!paired && large && mode.solver != Solver::MixedDirect &&
          mode.solver != Solver::Direct) {
        continue;
      }
      gpu::JointSolverOptions config;
      config.baumgarte_factor = options.baumgarte_joint_factor;
      config.reconstruction = mode.reconstruction;
      config.solver = mode.solver;
      config.pcg_fallback = config.direct_fallback = mode.fallback;
      gpu::BatchSimulator batch(model, worlds, 0, config);
      batch.set_states(initial);
      batch.set_forces(forces);
      for (int i = 0; i < warmup; ++i) {
        batch.step(dt);
      }
      std::vector<double> wall, transfers, total;
      double difference = 0;
      std::array<double, 2> errors{};
      for (int trial = 0; trial < trials; ++trial) {
        const auto start = Clock::now();
        batch.set_states(initial);
        batch.set_forces(forces);
        const auto start_steps = Clock::now();
        for (int step = 0; step < steps; ++step) {
          batch.step(dt);
        }
        const double elapsed = milliseconds(start_steps);
        const auto actual = batch.states();
        const double elapsed_total = milliseconds(start);
        wall.push_back(elapsed);
        total.push_back(elapsed_total);
        transfers.push_back(elapsed_total - elapsed);
        difference = std::max(difference, error(actual, expected));
        errors = check_four_bar(actual, mechanism, mount);
      }
      // Separate instrumented pass; event recording is absent from wall
      // timings.
      config.profile = true;
      gpu::BatchSimulator profiled(model, worlds, 0, config);
      profiled.set_states(initial);
      profiled.set_forces(forces);
      for (int i = 0; i < warmup; ++i) {
        profiled.step(dt);
      }
      profiled.set_states(initial);
      double stage[5] = {};
      for (int step = 0; step < steps; ++step) {
        profiled.step(dt);
        const auto t = profiled.timings();
        stage[0] += t.rows_ms;
        stage[1] += t.matrix_ms;
        stage[2] += t.decomposition_ms;
        stage[3] += t.reconstruction_ms;
        stage[4] += t.integration_ms;
      }
      difference = std::max(difference, error(profiled.states(), expected));
      const auto reports = batch.joint_reports();
      for (const auto &r : reports) {
        if ((r.rank != 17 && !(config.solver == gpu::JointSolver::PCG &&
                                r.rank == -1)) ||
            (!mixed && mode.solver != Solver::PCG && r.used_fallback) ||
            r.stabilization_error > config.velocity_tolerance) {
          throw std::runtime_error("Benchmark joint diagnostics failed");
        }
      }
      // Count every retry without perturbing timed runs or stage timings.
      std::size_t retries = 0;
      double residual = 0;
      if (mixed) {
        batch.set_states(initial);
        for (int step = 0; step < steps; ++step) {
          batch.step(dt);
          for (const auto &r : batch.joint_reports()) {
            retries += r.used_fallback;
            residual = std::max(residual, r.stabilization_error);
          }
        }
      }
      std::cout << worlds << ',' << mode.name << ',' << steps << ',' << trials
                << ',' << median(wall) << ','
                << *std::min_element(wall.begin(), wall.end()) << ','
                << *std::max_element(wall.begin(), wall.end()) << ','
                << median(transfers) << ',' << median(total) << ','
                << worlds * steps * 1000. / median(total);
      for (auto value : stage) {
        std::cout << ',' << value / steps;
      }
      std::cout << ',' << difference << ','
                << worlds * steps * 1000. / median(wall);
      if (paired) {
        std::cout << ',' << errors[0] << ',' << errors[1];
      }
      if (mixed) {
        std::cout << ',' << retries << ',' << residual;
      }
      std::cout << std::endl;
    }
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
