#include "examples/models/feet.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cuda_runtime_api.h>
#include <iostream>
#include <string_view>

using namespace rapide;

namespace {
template <class T> struct Device {
  T *data = nullptr;

  explicit Device(const std::vector<T> &values) {
    const auto bytes = values.size() * sizeof(T);
    if (bytes &&
        (cudaMalloc(reinterpret_cast<void **>(&data), bytes) != cudaSuccess ||
         cudaMemcpy(data, values.data(), bytes, cudaMemcpyHostToDevice) !=
             cudaSuccess)) {
      cudaFree(data);
      throw std::runtime_error("Contact upload failed");
    }
  }

  ~Device() { cudaFree(data); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};

// Replay the same support problem. Time one synchronous step, excluding
// state reset and contact generation. Neither solver has a previous impulse.
void run(const std::string &name, const Model &model, const State &state,
         const std::vector<gpu::DeviceContact> &points, int worlds,
         gpu::JointSolver solver) {
  const bool aba = solver == gpu::JointSolver::Articulated;
  const int n = int(points.size());
  std::vector<gpu::DeviceContact> all;
  all.reserve(worlds * n);
  for (int w = 0; w < worlds; ++w) {
    all.insert(all.end(), points.begin(), points.end());
  }
  Device<gpu::DeviceContact> contacts(all);
  Device<int> counts(std::vector<int>(worlds, n)),
      status(std::vector<int>(worlds, 0));
  const gpu::DeviceContactBatch input{contacts.data, counts.data, status.data,
                                      n};
  const std::vector<State> initial(worlds, state);
  gpu::JointSolverOptions config;
  config.solver = solver;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  std::array<double, 7> times{};
  using Clock = std::chrono::steady_clock;
  std::cout << name << ',' << worlds << ',' << model.joints.size() * 5 << ','
            << n * 3 << ',' << (aba ? "aba_pgs" : "auto") << ',';
  for (int k = -2; k < int(times.size()); ++k) {
    batch.set_states(initial);
    const auto start = Clock::now();
    try {
      if (n) {
        batch.step_with_contacts(.001, input);
      } else {
        batch.step(.001);
      }
    } catch (const std::runtime_error &error) {
      if (batch.time() != 0 ||
          std::string_view(error.what()).find("was not committed") ==
              std::string_view::npos) {
        throw;
      }
      std::cerr << name << ": " << error.what() << '\n';
      std::cout << "failed,,,,\n";
      return;
    }
    if (k >= 0) {
      times[k] = std::chrono::duration<double, std::milli>(Clock::now() - start)
                     .count();
    }
  }
  std::sort(times.begin(), times.end());
  const double ms = times[times.size() / 2];
  const auto report = aba ? batch.articulated_reports().front().solve
                          : gpu::ArticulatedSolveReport{};
  const int sweeps = aba ? report.iterations
                     : n ? batch.contact_reports().front().iterations
                         : 0;
  std::cout << "ok," << ms << ',' << 1000 * worlds / ms << ',' << sweeps << ','
            << report.sticking_iterations << '\n';
}
} // namespace

int main() {
  std::cout << "case,worlds,joint_rows,contact_rows,solver,status,median_ms,"
               "world_steps_s,iterations,sticking_iterations\n";
  for (const std::string name : {"anymal_c", "g1", "h1"}) {
    const auto m = examples::robot_model(name);
    const auto feet = examples::robot_feet(name);
    const auto state = examples::foot_start(m, feet, false, 0);
    std::vector<gpu::DeviceContact> points;
    for (const auto &s : feet.spheres) {
      Vec3 p = world_point(m, state, s.body, s.center);
      p.z() -= s.radius;
      if (p.z() <= .001) {
        points.push_back(
            {0, s.body, {p.x(), p.y(), p.z()}, {0, 0, 1}, p.z(), .6});
      }
    }
    for (auto solver :
         {gpu::JointSolver::Auto, gpu::JointSolver::Articulated}) {
      run(name, m, state, {}, 4096, solver);
      run(name, m, state, {points.at(0)}, 4096, solver);
      run(name, m, state, points, 4096, solver);
    }
  }
  ModelBuilder chain;
  int tip = chain.add_body("base", 1, Mat3::Identity());
  for (int i = 1; i <= 210; ++i) {
    const int link =
        chain.add_body("link", 1, Mat3::Identity(), {{0, 0, -double(i)}});
    chain.add_joint(JointType::Revolute, tip, link, {{0, 0, -1}});
    tip = link;
  }
  const auto arm = chain.build();
  run("chain", arm, arm.initial_state,
      {{0, tip, {0, 0, -210}, {0, 0, 1}, 0, .5}}, 4096,
      gpu::JointSolver::Articulated);

  ModelBuilder builder;
  std::vector<gpu::DeviceContact> points;
  for (int i = 1; i <= 345; ++i) {
    const int id = builder.add_body("slider", 1, Mat3::Identity());
    builder.add_joint(JointType::Prismatic, 0, id);
    points.push_back({0, id, {}, {0, 0, 1}, 0, .5});
    if (i == 20 || i == 345) {
      const auto m = builder.build();
      if (i == 20) {
        run("sliders", m, m.initial_state, points, 4096,
            gpu::JointSolver::Auto);
      }
      run("sliders", m, m.initial_state, points, 4096,
          gpu::JointSolver::Articulated);
    }
  }
}
