// Built by modal_retry.py. Compare the same four-bar load and starting
// states with the old whole-batch and current selective retry policies.
#include "examples/models/four_bar.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/backend.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
constexpr double dt = .001;
constexpr int steps = 50, trials = 3, warmup = 10;

// The final report alone cannot distinguish Direct from Direct -> Eigen.
// Count systems actually submitted to cuSOLVER in each diagnostic step.
static int eigen_worlds;
extern "C" decltype(cusolverDnDsyevjBatched) __real_cusolverDnDsyevjBatched;
extern "C" cusolverStatus_t __wrap_cusolverDnDsyevjBatched(
    cusolverDnHandle_t handle, cusolverEigMode_t mode, cublasFillMode_t uplo,
    int n, double *a, int lda, double *w, double *work, int lwork, int *info,
    syevjInfo_t params, int count) {
  eigen_worlds += count;
  return __real_cusolverDnDsyevjBatched(handle, mode, uplo, n, a, lda, w, work,
                                       lwork, info, params, count);
}

static std::size_t free_bytes() {
  std::size_t available, total;
  if (cudaMemGetInfo(&available, &total) != cudaSuccess) {
    throw std::runtime_error("GPU memory query failed");
  }
  return available;
}

static State reference(const Model &model, const State &initial,
                       const Forces &forces) {
  SolverOptions config;
  config.stabilization = ConstraintStabilization::Baumgarte;
  config.baumgarte_joint_factor = .2;
  maximal::MaximalBackend cpu;
  cpu.setup(model, config);
  cpu.set_state(initial);
  for (int k = 0; k < steps; ++k) {
    cpu.advance(dt, forces, Vec3::Zero());
  }
  return cpu.state();
}

static double error(const State &actual, const State &expected) {
  double maximum = 0;
  for (std::size_t i = 0; i < actual.bodies.size(); ++i) {
    const auto &a = actual.bodies[i], &b = expected.bodies[i];
    for (double e : {(a.pose.position - b.pose.position).norm(),
                     a.pose.orientation.angularDistance(b.pose.orientation),
                     (a.velocity - b.velocity).norm(),
                     (a.omega - b.omega).norm()}) {
      if (!std::isfinite(e) || e > 1e-8) {
        throw std::runtime_error("Four-bar CPU parity failed");
      }
      maximum = std::max(maximum, e);
    }
  }
  return maximum;
}

int main(int argc, char **argv) try {
  if (argc != 3 || (std::string(argv[1]) != "before" &&
                    std::string(argv[1]) != "after")) {
    throw std::invalid_argument("Expected before|after and world count");
  }
  const bool before = std::string(argv[1]) == "before";
  const int worlds = std::stoi(argv[2]);
  if (worlds < 64) {
    throw std::invalid_argument("The 64-rejection case needs at least 64 worlds");
  }
  const auto mechanism = examples::build_four_bar(.7);
  const auto &model = mechanism.model;
  const auto near = examples::build_four_bar(.002).model.initial_state;
  auto load = zero_forces(model);
  load[mechanism.crank].torque = {0, 0, 1};
  const auto normal_result = reference(model, model.initial_state, load);
  const auto near_result = reference(model, near, load);
  std::cout << std::setprecision(12)
            << "version,worlds,near_singular,steps,trials,direct_steps,"
               "direct_world_steps,eigen_steps,eigen_world_steps,"
               "trial1_ms,trial2_ms,trial3_ms,batch_us,world_steps_per_second,"
               "gpu_bytes_delta,max_state_error,max_residual\n";
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::MixedDirect;
  config.baumgarte_factor = .2;
  // Initialize CUDA and cuSOLVER before measuring the batch memory delta.
  { gpu::BatchSimulator probe(model, 1, 0, config); }
  const auto available = free_bytes();
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_forces(std::vector<Forces>(worlds, load));
  for (int hard : {0, 1, 16, 64, (worlds + 50) / 100, (worlds + 5) / 10,
                   worlds / 2, worlds}) {
    std::vector<State> initial(worlds, model.initial_state);
    std::fill(initial.end() - hard, initial.end(), near);
    batch.set_states(initial);
    for (int k = 0; k < warmup; ++k) {
      batch.step(dt, Vec3::Zero());
    }
    const auto bytes = available - free_bytes();
    std::vector<double> times;
    double maximum = 0, residual = 0;
    int direct_steps = 0, eigen_steps = 0;
    int direct_total = 0, eigen_total = 0;
    for (int trial = 0; trial <= trials; ++trial) {
      // Inspect every report in a separate pass so downloads never enter
      // the throughput measurements.
      const bool inspect = trial == trials;
      batch.set_states(initial);
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < steps; ++k) {
        if (inspect) {
          eigen_worlds = 0;
        }
        batch.step(dt, Vec3::Zero());
        if (inspect) {
          const auto reports = batch.joint_reports();
          int direct = 0;
          for (int w = 0; w < worlds; ++w) {
            const auto &r = reports[w];
            const bool retry = before ? hard > 0 : w >= worlds - hard;
            if (r.used_fallback != retry || r.rank != 17 ||
                !std::isfinite(r.stabilization_error) ||
                r.stabilization_error > config.velocity_tolerance) {
              throw std::runtime_error("Unexpected retry, rank or residual at "
                                       "world " + std::to_string(w) +
                                       " step " + std::to_string(k));
            }
            direct += r.used_fallback;
            residual = std::max(residual, r.stabilization_error);
          }
          direct_steps += direct != 0;
          direct_total += direct;
          eigen_steps += eigen_worlds != 0;
          eigen_total += eigen_worlds;
        }
      }
      if (!inspect) {
        const auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(
            std::chrono::duration<double, std::milli>(elapsed).count());
      }
      const auto states = batch.states();
      for (int w = 0; w < worlds; ++w) {
        const auto &expected = w < worlds - hard ? normal_result : near_result;
        maximum = std::max(maximum, error(states[w], expected));
      }
    }
    std::cout << argv[1] << ',' << worlds << ',' << hard << ',' << steps << ','
              << trials << ',' << direct_steps << ',' << direct_total << ','
              << eigen_steps << ',' << eigen_total;
    for (double ms : times) {
      std::cout << ',' << ms;
    }
    std::sort(times.begin(), times.end());
    const double ms = times[trials / 2];
    std::cout << ',' << ms * 1000 / steps << ',' << worlds * steps * 1000. / ms
              << ',' << bytes << ',' << maximum << ',' << residual << std::endl;
  }
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
