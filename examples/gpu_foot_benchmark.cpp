#include "examples/benchmark_sweep.hpp"
#include "examples/foot_collision.hpp"
#include "examples/models/feet.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace rapide;
using Clock = std::chrono::steady_clock;
constexpr double dt = .001;

namespace {
template <class T> struct Device {
  T *data = nullptr;

  explicit Device(std::size_t n) {
    if (const auto code =
            cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T));
        code != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(code));
    }
  }

  ~Device() { cudaFree(data); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};

struct Ground {
  examples::FootLayout layout{};
  std::vector<int> links;
  int worlds;
  Device<double> poses;
  Device<gpu::DeviceContact> contacts;
  Device<int> counts, status;

  Ground(const Model &model, const examples::Feet &feet, int n)
      : worlds(n), poses(28 * n), contacts(n * feet.spheres.size()), counts(n),
        status(n) {
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          std::find(links.begin(), links.end(), s.body) - links.begin();
      const Vec3 d = s.center - model.bodies.at(s.body).com;
      if (layout.count == examples::FootLayout::limit || slot >= 4) {
        throw std::runtime_error("Foot layout overflow");
      }
      layout.spheres[layout.count++] = {
          s.body, slot, {d.x(), d.y(), d.z()}, s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
  }

  gpu::DeviceContactBatch detect(gpu::BatchSimulator &batch) {
    for (int i = 0; i < links.size(); i += 2) {
      batch.copy_pair_poses_to_device(links[i], links[i + 1],
                                      poses.data + 7 * i * worlds, 14 * worlds);
    }
    examples::detect_feet(layout, poses.data, worlds, contacts.data,
                          counts.data, status.data);
    return {contacts.data, counts.data, status.data, layout.count};
  }
};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

// Stress changing corner loads and impacts on the humanoids separately
// from the timed ANYmal comparison. Keep a failure local to its case.
void humanoid_contacts() {
  constexpr int worlds = 8;
  std::cout << "robot,case,worlds,completed_steps,peak_sweeps,peak_"
               "redistribution,status\n";
  for (std::string name : {"g1", "h1"}) {
    const auto model = examples::robot_model(name);
    const auto feet = examples::robot_feet(name);
    for (bool landing : {false, true}) {
      gpu::JointSolverOptions options;
      options.solver = gpu::JointSolver::Articulated;
      gpu::BatchSimulator batch(model, worlds, 0, options);
      std::vector<State> initial;
      for (int w = 0; w < worlds; ++w) {
        initial.push_back(examples::foot_start(model, feet, landing, w));
      }
      batch.set_states(initial);
      Ground ground(model, feet, worlds);
      int peak = 0, retries = 0, completed = 0;
      for (; completed < 200; ++completed) {
        try {
          batch.step_with_contacts(dt, ground.detect(batch));
        } catch (const std::runtime_error &error) {
          if (std::string_view(error.what()).find("was not committed") ==
              std::string_view::npos) {
            throw;
          }
          std::cerr << name << ' ' << (landing ? "landing" : "support") << ' '
                    << error.what() << '\n';
          break;
        }
        for (const auto &r : batch.articulated_reports()) {
          peak = std::max(peak, r.solve.iterations);
          retries = std::max(retries, r.solve.redistribution_iterations);
        }
      }
      std::cout << name << ',' << (landing ? "landing" : "support") << ','
                << worlds << ',' << completed << ',' << peak << ',' << retries
                << ',' << (completed == 200 ? "ok" : "failed") << std::endl;
    }
  }
}

// Pair the one-step articulated benchmark with Steel, then test the same
// robot over a trajectory. The latter includes collision on every step.
void anymal_comparison(std::ostream &samples, std::ostream *trajectory) {
  constexpr int worlds = 4096;
  const auto model = examples::robot_model("anymal_c");
  std::cout
      << std::setprecision(12)
      << "case,solver,trial,steps,ms_per_step,contacts,iterations,min_gap_m\n";
  samples << std::setprecision(16)
          << "case,solver,world,body,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz\n";
  if (trajectory) {
    *trajectory
        << "case,solver,step,ms,contacts,iterations,peak_sweeps,max_residual\n";
  }
  for (std::string_view scenario : {"one", "four", "support", "landing"}) {
    const bool cold = scenario == "one" || scenario == "four";
    if (cold && trajectory) {
      continue;
    }
    const int steps = trajectory ? 2000 : cold ? 1 : 50;
    auto feet = examples::robot_feet("anymal_c");
    if (scenario == "one") {
      feet.spheres.resize(1);
    }
    std::vector<State> initial;
    initial.reserve(worlds);
    for (int w = 0; w < worlds; ++w) {
      initial.push_back(
          examples::foot_start(model, feet, scenario == "landing", w));
    }
    Ground ground(model, feet, worlds);
    for (std::string_view solver : {"auto", "tuned", "aba"}) {
      if (trajectory && solver != "aba") {
        continue;
      }
      gpu::JointSolverOptions joints;
      gpu::ContactSolverOptions options;
      if (solver == "aba") {
        joints.solver = gpu::JointSolver::Articulated;
      } else if (solver == "tuned") {
        options.penalty = .03;
      }
      gpu::BatchSimulator batch(model, worlds, 0, joints);
      const int trials = trajectory ? 1 : cold ? 21 : 5;
      for (int trial = cold ? -5 : -1; trial < trials; ++trial) {
        batch.set_states(initial);
        const auto fixed =
            cold ? ground.detect(batch) : gpu::DeviceContactBatch{};
        const auto start = Clock::now();
        double total = 0;
        for (int i = 0; i < (trajectory && trial < 0 ? 50 : steps); ++i) {
          const auto begin = trajectory ? Clock::now() : start;
          batch.step_with_contacts(dt, cold ? fixed : ground.detect(batch),
                                   options);
          if (trajectory && trial >= 0) {
            const double ms = elapsed(begin);
            total += ms;
            *trajectory << scenario << ',' << solver << ',' << i + 1 << ','
                        << ms;
            if ((i + 1) % 100 == 0 || i == 0) {
              int contacts = 0, sweeps = 0, peak = 0;
              double error = 0;
              for (const auto &world : batch.articulated_reports()) {
                const auto &r = world.solve;
                contacts += r.contacts;
                sweeps += r.iterations;
                peak = std::max(peak, r.iterations);
                error =
                    std::max({error, r.friction_error, r.joint_error,
                              r.complementarity_error, r.feasibility_error});
              }
              *trajectory << ',' << double(contacts) / worlds << ','
                          << double(sweeps) / worlds << ',' << peak << ','
                          << error;
            } else {
              *trajectory << ",,,,";
            }
            *trajectory << '\n';
          }
        }
        const double ms = (trajectory ? total : elapsed(start)) / steps;
        if (trial < 0) {
          continue;
        }
        long long count = 0, iterations = 0;
        if (solver == "aba") {
          for (const auto &report : batch.articulated_reports()) {
            count += report.solve.contacts;
            iterations += report.solve.iterations;
          }
        } else {
          for (const auto &report : batch.contact_reports()) {
            count += report.contacts;
            iterations += report.iterations;
          }
        }
        if (!trajectory &&
            count != static_cast<long long>(worlds * feet.spheres.size())) {
          throw std::runtime_error("Unexpected final contact count");
        }
        const auto states = batch.states();
        double gap = 1;
        for (int w = 0; w < worlds; ++w) {
          for (const auto &f : feet.spheres) {
            gap = std::min(gap,
                           world_point(model, states[w], f.body, f.center).z() -
                               f.radius);
          }
          if (w >= 8 || trial != 0) {
            continue;
          }
          for (std::size_t i = 1; i < model.bodies.size(); ++i) {
            const auto &s = states[w].bodies[i];
            const auto p = world_point(model, states[w], i, Vec3::Zero());
            const auto &q = s.pose.orientation;
            const auto omega = q * s.omega;
            samples << scenario << ',' << solver << ',' << w << ',' << i << ','
                    << p.x() << ',' << p.y() << ',' << p.z() << ',' << q.x()
                    << ',' << q.y() << ',' << q.z() << ',' << q.w() << ','
                    << s.velocity.x() << ',' << s.velocity.y() << ','
                    << s.velocity.z() << ',' << omega.x() << ',' << omega.y()
                    << ',' << omega.z() << '\n';
          }
        }
        std::cout << scenario << ',' << solver << ',' << trial << ',' << steps
                  << ',' << ms << ',' << double(count) / worlds << ','
                  << double(iterations) / worlds << ',' << gap << std::endl;
      }
    }
  }
}

enum class Run { Standard, Probe, Extended, DistinctHeights };

// Keep both sets of four original G1 corners. Add distinct samples on the
// two long edges of each sole, alternating feet and sides.
void densify(examples::Feet &feet, int points) {
  if (feet.spheres.size() != 8 || points < 8 ||
      points > examples::FootLayout::limit) {
    throw std::invalid_argument("Expected 8 to 32 G1 sole samples");
  }
  const int intervals = 1 + (points - 8 + 3) / 4;
  for (int i = 0; i < points - 8; ++i) {
    const int first = 4 * (i % 2) + (i / 2) % 2;
    auto sphere = feet.spheres[first];
    const double t = double(i / 4 + 1) / intervals;
    sphere.center += t * (feet.spheres[first + 2].center - sphere.center);
    feet.spheres.push_back(sphere);
  }
}

void run(const std::string &name, bool landing, Run mode,
         const examples::BenchmarkSweep &sweep, double penalty,
         std::ostream *poses, int points, int dense_every) {
  const bool probe = mode == Run::Probe;
  const bool distinct = mode == Run::DistinctHeights;
  const bool extended = mode == Run::Extended || distinct;
  const int steps = extended ? 200 : 50;
  const int worlds = probe ? 8 : sweep.worlds;
  const auto model = examples::robot_model(name);
  auto feet = examples::robot_feet(name);
  if (points) {
    densify(feet, points);
  }
  std::vector<State> initial;
  for (int w = 0; w < worlds; ++w) {
    initial.push_back(examples::foot_start(model, feet, landing, w));
    if (distinct) {
      // Subdivide each of the eight 0.2 mm intervals. Preserve the first
      // eight worlds exactly so the standard landings are still present.
      const double offset = .0002 * (w / 8) / (worlds / 8);
      auto &bodies = initial.back().bodies;
      for (std::size_t i = 1; i < bodies.size(); ++i) {
        bodies[i].pose.position.z() += offset;
      }
    }
  }
  Ground ground(model, feet, worlds);
  ground.layout.dense_every = dense_every;
  gpu::ContactSolverOptions options;
  if (!sweep.defaults) {
    options.warm_start = true;
    options.penalty = penalty;
  }
  if (sweep.relaxed) {
    options.tolerance = options.impulse_tolerance = 1e-5;
  }
  if (extended) {
    // Limit positional drift as the unsupported bodies fall under gravity.
    options.joint_baumgarte = .2;
  }
  gpu::JointSolverOptions config;
  std::array<double, 3> wall{};
  if (!probe) {
    gpu::BatchSimulator batch(model, worlds);
    batch.set_states(initial);
    for (int k = 0; k < 10; ++k) {
      batch.step_with_contacts(dt, ground.detect(batch), options);
    }
    for (auto &ms : wall) {
      batch.set_states(initial);
      const auto start = Clock::now();
      for (int k = 0; k < steps; ++k) {
        batch.step_with_contacts(dt, ground.detect(batch), options);
      }
      ms = elapsed(start);
    }
  }
  config.profile = true;
  gpu::BatchSimulator profile(model, worlds, 0, config);
  profile.set_states(initial);
  std::array<double, 6> stages{};
  double mixed = 0, retries = 0;
  double iterations = 0, peak = 0, residual = 0, contacts = 0, normal = 0;
  for (int k = 0; k < steps; ++k) {
    const auto start = Clock::now();
    const auto input = ground.detect(profile);
    stages[0] += elapsed(start);
    try {
      profile.step_with_contacts(dt, input, options);
    } catch (const std::exception &e) {
      throw std::runtime_error("step " + std::to_string(k) + " " + e.what());
    }
    const auto t = profile.timings();
    stages[1] += t.rows_ms;
    stages[2] += t.matrix_ms;
    stages[3] += t.decomposition_ms;
    stages[4] += t.reconstruction_ms;
    stages[5] += t.integration_ms;
    contacts = normal = 0;
    for (const auto &r : profile.contact_reports()) {
      if (!r.eliminated_joints || r.status ||
          r.rows != model.joints.size() * 5 + 3 * r.contacts) {
        throw std::runtime_error("Unexpected solver or contact row count");
      }
      mixed += r.used_mixed_precision;
      retries += r.used_fallback;
      iterations += r.iterations;
      peak = std::max(peak, double(r.iterations));
      residual = std::max({residual, r.feasibility_error, r.friction_error,
                           r.complementarity_error});
      contacts += r.contacts;
      for (int row = r.rows - 3 * r.contacts; row < r.rows; row += 3) {
        normal += r.impulses[row];
      }
    }
  }
  const auto states = profile.states();
  double gap = 1, dz = 0, x = 0, closure = 0;
  for (int w = 0; w < worlds; ++w) {
    const auto &s = states[w];
    const auto count = w % dense_every ? 8 : feet.spheres.size();
    for (std::size_t i = 0; i < count; ++i) {
      const auto &f = feet.spheres[i];
      gap =
          std::min(gap, world_point(model, s, f.body, f.center).z() - f.radius);
    }
    const auto root = world_point(model, s, 1, Vec3::Zero());
    dz += root.z() - feet.height;
    x += root.x();
    if (poses && w < 8) {
      for (std::size_t i = 1; i < s.bodies.size(); ++i) {
        const auto origin = world_point(model, s, i, Vec3::Zero());
        const auto &q = s.bodies[i].pose.orientation;
        *poses << name << ',' << (landing ? "landing" : "support") << ','
               << worlds << ',' << w << ',' << i << ',' << origin.x() << ','
               << origin.y() << ',' << origin.z() << ',' << q.x() << ','
               << q.y() << ',' << q.z() << ',' << q.w() << '\n';
      }
    }
    if (distinct || w < 8) {
      const auto joints = maximal::assemble_constraints(model, s);
      closure = std::max(closure, joints.position_error());
    }
  }
  if (!(normal > 0 && contacts > 0 && residual <= options.tolerance &&
        closure < 1e-4 && gap > -1e-4 && std::isfinite(x) &&
        std::isfinite(dz))) {
    throw std::runtime_error("Invalid final contact state");
  }
  const char *scenario =
      distinct ? "landing_distinct" : (landing ? "landing" : "support");
  for (int i = 0; i < (probe ? 1 : 3); ++i) {
    std::cout << name << ',' << scenario << ','
              << worlds << ',' << options.penalty << ',' << i << ',' << steps << ','
              << wall[i] << ','
              << (wall[i] ? worlds * steps * 1000. / wall[i] : 0) << ','
              << contacts / worlds << ',' << gap << ',' << dz / worlds << ','
              << x / worlds << ',' << normal / worlds << ',' << closure << ','
              << residual << ',' << iterations / worlds / steps << ',' << peak;
    for (double t : stages) {
      std::cout << ',' << t / steps;
    }
    std::cout << ',' << mixed / worlds / steps << ',' << retries / worlds / steps
              << std::endl;
  }
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--humanoid-pgs") {
    humanoid_contacts();
    return 0;
  }
  if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--anymal") {
    std::ofstream samples;
    samples.exceptions(std::ios::failbit | std::ios::badbit);
    samples.open(argv[2]);
    std::ofstream trajectory;
    if (argc == 4) {
      trajectory.exceptions(std::ios::failbit | std::ios::badbit);
      trajectory.open(argv[3]);
    }
    anymal_comparison(samples, argc == 4 ? &trajectory : nullptr);
    return 0;
  }
  Run mode = Run::Standard;
  const bool manifold = argc == 5 && std::string_view(argv[1]) == "--manifold";
  const bool paired = argc == 4 && std::string_view(argv[1]) != "--manifold";
  const int points = manifold ? std::stoi(argv[2]) : 0;
  const int dense_every = manifold ? std::stoi(argv[3]) : 1;
  const examples::BenchmarkSweep sweep(
      manifold ? argv[4] : (paired ? argv[2] : "4096"),
      manifold ? "default" : (paired ? argv[3] : "tuned"));
  std::ofstream poses;
  if (argc == 3 && std::string(argv[1]) == "--probe") {
    mode = Run::Probe;
  } else if ((argc == 2 || argc == 3) &&
             std::string_view(argv[1]) == "--extended") {
    mode = Run::Extended;
  } else if ((argc == 2 || argc == 3) &&
             std::string_view(argv[1]) == "--distinct-heights") {
    mode = Run::DistinctHeights;
  } else if (manifold) {
    if (dense_every < 1 || points < 8 || points > examples::FootLayout::limit) {
      throw std::invalid_argument(
          "Expected 8..32 points and a positive interval");
    }
  } else if (paired) {
    poses.exceptions(std::ios::failbit | std::ios::badbit);
    poses.open(argv[1]);
    poses << std::setprecision(16)
          << "model,case,worlds,world,body,x,y,z,qx,qy,qz,qw\n";
  } else if (argc != 1) {
    std::cerr << "Usage: gpu_foot_benchmark [--humanoid-pgs | --anymal samples.csv "
                 "[trajectory.csv] | --probe penalty "
                 "| --extended [penalty] | --distinct-heights [penalty] "
                 "| poses.csv worlds preset "
                 "| --manifold points every_n_worlds worlds]\n";
    return 2;
  }
  std::cout
      << std::setprecision(12)
      << "model,case,worlds,penalty,trial,steps,wall_ms,world_steps_per_second,"
         "final_contacts,min_gap_m,root_dz_m,root_x_m,normal_Ns,joint_gap_m,"
         "max_residual,mean_iterations,max_iterations,detection_ms,assembly_ms,"
         "eliminate_ms,admm_ms,recover_ms,integrate_ms,mixed_fraction,retry_"
         "fraction\n";
  int failures = 0;
  for (auto name : {"g1", "anymal_c", "h1"}) {
    if (manifold && std::string_view(name) != "g1") {
      continue;
    }
    for (bool landing : {false, true}) {
      if (mode == Run::DistinctHeights &&
          (!landing || std::string(name) != "h1")) {
        continue;
      }
      try {
        run(name, landing, mode, sweep,
            argc == 3 ? std::stod(argv[2]) : .03,
            paired ? &poses : nullptr, points, dense_every);
      } catch (const std::exception &e) {
        std::cerr << name << ' ' << landing << ' ' << e.what() << std::endl;
        ++failures;
      }
    }
  }
  return failures != 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
