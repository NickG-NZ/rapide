#include "examples/benchmark_sweep.hpp"
#include "examples/foot_ground.hpp"
#include "examples/models/feet.hpp"
#include "examples/models/policy.hpp"
#include "rapide/gpu/batch.hpp"
#include "rapide/maximal/constraints.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string_view>

using namespace rapide;
using Clock = std::chrono::steady_clock;
constexpr double dt = .001;

namespace {
using examples::Ground;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

enum class Run { Standard, Probe, Extended, DistinctHeights, Diagnose };

// Smallest foot clearance and fastest approach to the ground over all worlds.
std::array<double, 2> foot_motion(const Model &model, const examples::Feet &feet,
                                  const std::vector<State> &states) {
  std::array<double, 2> result{1, 0};
  for (const auto &s : states) {
    for (const auto &f : feet.spheres) {
      result[0] = std::min(
          result[0], world_point(model, s, f.body, f.center).z() - f.radius);
      result[1] = std::max(
          result[1], -point_velocity(model, s, f.body, f.center).z());
    }
  }
  return result;
}

// A refused step leaves the batch unchanged. Retry it from the same states
// with one option changed at a time, then save the first eight worlds.
void report_stall(gpu::BatchSimulator &batch, const Model &model,
                  const examples::Feet &feet, const std::vector<State> &before,
                  gpu::ContactSolverOptions options, const std::string &label,
                  Ground &ground, std::ostream &out) {
  struct Variant {
    const char *name;
    void (*change)(gpu::ContactSolverOptions &);
  };
  const Variant variants[] = {
      {"same", [](auto &) {}},
      {"iterations_20000", [](auto &o) { o.max_iterations = 20000; }},
      {"iterations_200000", [](auto &o) { o.max_iterations = 200000; }},
      {"tolerance_1e-6", [](auto &o) { o.tolerance = o.impulse_tolerance = 1e-6; }},
      {"tolerance_1e-5", [](auto &o) { o.tolerance = o.impulse_tolerance = 1e-5; }},
      {"cold", [](auto &o) { o.warm_start = false; }},
      {"fp64_elimination", [](auto &o) { o.mixed_elimination = false; }},
      {"no_elimination", [](auto &o) { o.eliminate_joints = false; }},
      {"penalty_0.03", [](auto &o) { o.penalty = .03; }},
      {"penalty_0.1", [](auto &o) { o.penalty = .1; }},
      {"penalty_10", [](auto &o) { o.penalty = 10; }},
      {"cone", [](auto &o) {
         o.friction_model = gpu::ContactFrictionModel::ConvexCone;
       }},
      {"joint_baumgarte_0.01", [](auto &o) { o.joint_baumgarte = .01; }},
  };
  for (const auto &v : variants) {
    auto trial = options;
    v.change(trial);
    batch.set_states(before);
    out << label << " retry " << v.name << ": ";
    try {
      batch.step_with_contacts(dt, ground.detect(batch), trial);
      int peak = 0;
      double residual = 0;
      for (const auto &r : batch.contact_reports()) {
        peak = std::max(peak, r.iterations);
        residual = std::max({residual, r.feasibility_error, r.friction_error,
                             r.complementarity_error});
      }
      out << "converged, max_iterations=" << peak << ", residual=" << residual
          << '\n';
    } catch (const std::exception &e) {
      out << e.what() << '\n';
    }
  }
  for (std::size_t w = 0; w < 8 && w < before.size(); ++w) {
    const auto &s = before[w];
    const auto joints = maximal::assemble_constraints(model, s);
    out << label << " world " << w << " closure=" << joints.position_error()
        << " rotation=" << joints.orientation_error() << " feet(gap,vz):";
    for (const auto &f : feet.spheres) {
      out << ' ' << world_point(model, s, f.body, f.center).z() - f.radius
          << ',' << point_velocity(model, s, f.body, f.center).z();
    }
    out << '\n';
    for (std::size_t i = 1; i < s.bodies.size(); ++i) {
      const auto &b = s.bodies[i];
      const auto &q = b.pose.orientation;
      out << label << " state " << w << ' ' << i << ' '
          << b.pose.position.transpose() << ' ' << q.w() << ' ' << q.x() << ' '
          << q.y() << ' ' << q.z() << ' ' << b.omega.transpose() << ' '
          << b.velocity.transpose() << '\n';
    }
  }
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
         std::ostream *poses, int points, int dense_every,
         int paired_steps = 50, std::ostream *trace = nullptr) {
  const bool probe = mode == Run::Probe || mode == Run::Diagnose;
  const bool distinct = mode == Run::DistinctHeights;
  const bool extended = mode == Run::Extended || distinct;
  const int steps = extended ? 200 : paired_steps;
  const int worlds = mode == Run::Probe ? 8 : sweep.worlds;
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
  if (steps > 50) {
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
  const std::string label = name + (landing ? " landing" : " support");
  auto before = trace ? initial : std::vector<State>{};
  for (int k = 0; k < steps; ++k) {
    const auto start = Clock::now();
    const auto input = ground.detect(profile);
    stages[0] += elapsed(start);
    try {
      profile.step_with_contacts(dt, input, options);
    } catch (const std::exception &e) {
      if (trace) {
        *trace << label << " stalled at step " << k << ": " << e.what() << '\n';
        report_stall(profile, model, feet, before, options, label, ground,
                     *trace);
      }
      throw std::runtime_error("step " + std::to_string(k) + " " + e.what());
    }
    if (trace) {
      before = profile.states();
      int count = 0, top = 0, slow = 0;
      double worst = 0, sum = 0, closure = 0;
      for (const auto &r : profile.contact_reports()) {
        count += r.contacts;
        top = std::max(top, r.iterations);
        sum += r.iterations;
        slow += r.used_fallback;
        worst = std::max({worst, r.feasibility_error, r.friction_error,
                          r.complementarity_error});
      }
      for (int w = 0; w < 8; ++w) {
        closure = std::max(closure, maximal::assemble_constraints(model, before[w])
                                        .position_error());
      }
      const auto motion = foot_motion(model, feet, before);
      *trace << "trace," << name << ',' << (landing ? "landing" : "support")
             << ',' << k << ',' << count << ',' << sum / worlds << ',' << top
             << ',' << slow << ',' << worst << ',' << motion[0] << ','
             << motion[1] << ',' << closure << ','
             << world_point(model, before[0], 1, Vec3::Zero()).z() << '\n';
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
  // Without a controller the robots fold within a second, so the feet can
  // leave the ground before a long paired run ends. Record that outcome.
  const bool grounded = steps > 200 || (normal > 0 && contacts > 0);
  if (!(grounded && residual <= options.tolerance &&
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

// Repeat one saved step with increasing iteration limits. Each refused
// attempt reports its final residuals, which traces the ADMM history.
// Input lines: "<model> <case> state <world> <body> p q(wxyz) omega v".
void replay(const std::string &path, std::string_view preset) {
  std::ifstream input(path);
  std::map<std::string, std::vector<State>> cases;
  std::string name, kind, tag;
  int w, i;
  while (input >> name >> kind >> tag >> w >> i) {
    auto &states = cases[name + ' ' + kind];
    if (states.empty()) {
      states.assign(8, examples::robot_model(name).initial_state);
    }
    auto &b = states.at(w).bodies.at(i);
    auto &q = b.pose.orientation;
    auto &p = b.pose.position;
    input >> p.x() >> p.y() >> p.z() >> q.w() >> q.x() >> q.y() >> q.z() >>
        b.omega.x() >> b.omega.y() >> b.omega.z() >> b.velocity.x() >>
        b.velocity.y() >> b.velocity.z();
  }
  if (!input.eof() || cases.empty()) {
    throw std::runtime_error("Invalid replay states");
  }
  std::cout << "model,case,limit,outcome\n";
  for (const auto &[label, states] : cases) {
    name = label.substr(0, label.find(' '));
    const auto model = examples::robot_model(name);
    const auto feet = examples::robot_feet(name);
    Ground ground(model, feet, 8);
    gpu::ContactSolverOptions options;
    if (preset != "default") {
      options.penalty = .03;
    }
    options.joint_baumgarte = .2;
    gpu::BatchSimulator batch(model, 8);
    for (int limit = 5; limit <= 3000; limit += limit < 300 ? 5 : 25) {
      options.max_iterations = limit;
      batch.set_states(states);
      std::cout << name << ',' << label.substr(name.size() + 1) << ',' << limit
                << ',';
      try {
        batch.step_with_contacts(dt, ground.detect(batch), options);
        int peak = 0;
        for (const auto &r : batch.contact_reports()) {
          peak = std::max(peak, r.iterations);
        }
        std::cout << "converged, iterations=" << peak << std::endl;
        break;
      } catch (const std::exception &e) {
        std::cout << e.what() << std::endl;
      }
    }
  }
}

// ANYmal C walking under the velocity policy from Newton's walking example.
// The policy runs on the host at 50 Hz. World w is commanded to walk at
// 0.4 + 0.1 * (w % 8) m/s. Prints batch statistics every 100 ms.
void walk(double seconds, int worlds, double limit, bool profile,
          bool mixed, double limit_penalty) {
  using Walk = examples::AnymalWalk;
  const auto model = examples::robot_model("anymal_c");
  const auto feet = examples::robot_feet("anymal_c");
  const auto policy = examples::robot_policy("anymal_c");
  auto start = examples::posed(model, Walk::stance);
  double lowest = 1;
  for (const auto &f : feet.spheres) {
    lowest = std::min(lowest,
                      world_point(model, start, f.body, f.center).z() - f.radius);
  }
  for (std::size_t i = 1; i < start.bodies.size(); ++i) {
    start.bodies[i].pose.position.z() -= lowest;
  }
  Ground ground(model, feet, worlds);
  ground.layout.margin = .005;
  ground.layout.friction = .75;
  // Profiling adds CUDA events and stage columns. Use it for the split
  // between stages, not for the rate.
  gpu::JointSolverOptions config;
  config.profile = profile;
  gpu::BatchSimulator batch(model, worlds, 0, config);
  batch.set_states(std::vector<State>(worlds, start));
  std::array<double, 5> stages{};
  std::vector<JointDrive> drives;
  for (int j = 0; j < Walk::joints; ++j) {
    drives.push_back({j, Walk::stiffness, Walk::damping, Walk::stance[j], 0,
                      Walk::armature, limit});
  }
  batch.set_joint_drives(drives);
  gpu::ContactSolverOptions options;
  options.joint_baumgarte = options.contact_baumgarte = .2;
  options.mixed_elimination = mixed;
  options.drive_limit_penalty = limit_penalty;
  const int steps = static_cast<int>(std::lround(seconds / dt));
  const int hold = static_cast<int>(std::lround(Walk::period / dt));
  std::vector<Eigen::VectorXf> actions(worlds,
                                       Eigen::VectorXf::Zero(Walk::joints));
  std::vector<double> targets(std::size_t(worlds) * Walk::joints);
  std::cout << "time,mean_x,mean_speed_error,min_up,fallen,mean_iterations,"
               "max_iterations,step_ms,policy_ms,world_steps_per_second,"
               "assembly_ms,eliminate_ms,admm_ms,recover_ms,integrate_ms,"
               "mixed_fraction,retry_fraction,saturated_fraction,mean_solves\n";
  // Step time and rate cover the last 100 steps.
  double step_ms = 0, policy_ms = 0, last_ms = 0;
  int solves = 0;
  for (int k = 0; k < steps; ++k) {
    if (k % hold == 0) {
      const auto begin = Clock::now();
      const auto states = batch.states();
      for (int w = 0; w < worlds; ++w) {
        const Vec3 command{.4 + .1 * (w % 8), 0, 0};
        actions[w] = policy(Walk::observe(model, states[w], command, actions[w]));
        const auto target = Walk::targets(actions[w]);
        std::copy(target.begin(), target.end(),
                  targets.begin() + std::size_t(w) * Walk::joints);
      }
      batch.set_joint_targets(targets);
      policy_ms += elapsed(begin);
    }
    const auto begin = Clock::now();
    try {
      batch.step_with_contacts(dt, ground.detect(batch), options);
    } catch (const std::exception &e) {
      // A refused step leaves the committed states in place.
      std::cerr << "walk stalled at step " << k << ": " << e.what() << '\n';
      report_stall(batch, model, feet, batch.states(), options, "walk", ground,
                   std::cerr);
      throw std::runtime_error("step " + std::to_string(k) + " " + e.what());
    }
    step_ms += elapsed(begin);
    solves += batch.drive_limit_solves();
    if (profile) {
      const auto t = batch.timings();
      const float values[] = {t.rows_ms, t.matrix_ms, t.decomposition_ms,
                              t.reconstruction_ms, t.integration_ms};
      for (int i = 0; i < 5; ++i) {
        stages[i] += values[i];
      }
    }
    if ((k + 1) % 100 == 0) {
      const auto states = batch.states();
      double x = 0, error = 0, up = 1, iterations = 0;
      int fallen = 0, peak = 0;
      for (int w = 0; w < worlds; ++w) {
        const auto &base = states[w].bodies[1];
        const double tilt = (base.pose.orientation * Vec3::UnitZ()).z();
        x += base.pose.position.x() / worlds;
        error += ((base.pose.orientation.conjugate() * base.velocity).x() -
                  (.4 + .1 * (w % 8))) /
                 worlds;
        up = std::min(up, tilt);
        fallen += tilt < .7 || base.pose.position.z() < .3;
      }
      double accepted = 0, retried = 0, saturated = 0;
      for (const auto &r : batch.contact_reports()) {
        iterations += double(r.iterations) / worlds;
        peak = std::max(peak, r.iterations);
        accepted += double(r.used_mixed_precision) / worlds;
        retried += double(r.used_fallback) / worlds;
        saturated += double(r.saturated_drives) / worlds;
      }
      std::cout << (k + 1) * dt << ',' << x << ',' << error << ',' << up << ','
                << fallen << ',' << iterations << ',' << peak << ','
                << (step_ms - last_ms) / 100 << ',' << policy_ms / (k + 1) << ','
                << worlds * 100 * 1000. / (step_ms - last_ms);
      for (double &stage : stages) {
        std::cout << ',' << stage / 100;
        stage = 0;
      }
      std::cout << ',' << accepted << ',' << retried << ',' << saturated << ','
                << solves / 100. << std::endl;
      solves = 0;
      last_ms = step_ms;
    }
  }
}
} // namespace

int main(int argc, char **argv) try {
  if (argc >= 4 && argc <= 7 && std::string_view(argv[1]) == "--walk") {
    // Seconds, worlds, an optional servo torque limit [N m], then
    // "profile" for stage times or "fp64" to skip the FP32 elimination,
    // then the starting penalty of a saturated world's bounded solve.
    std::cout << std::setprecision(6);
    const std::string_view mode = argc >= 6 ? argv[5] : "";
    walk(std::stod(argv[2]), std::stoi(argv[3]),
         argc >= 5 ? std::stod(argv[4])
                   : std::numeric_limits<double>::infinity(),
         mode == "profile", mode != "fp64",
         argc == 7 ? std::stod(argv[6])
                   : gpu::ContactSolverOptions{}.drive_limit_penalty);
    return 0;
  }
  if (argc == 4 && std::string_view(argv[1]) == "--replay") {
    std::cout << std::setprecision(12);
    replay(argv[2], argv[3]);
    return 0;
  }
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
  const std::string_view arg = argc > 1 ? argv[1] : "";
  const bool manifold = argc == 5 && arg == "--manifold";
  const bool extended = arg == "--extended" || arg == "--distinct-heights";
  const bool diagnose = argc == 5 && arg == "--diagnose";
  const bool paired = (argc == 4 || argc == 5) && !extended && !diagnose &&
                      arg != "--manifold" && arg != "--probe";
  const int paired_steps =
      diagnose ? std::stoi(argv[2]) : (paired && argc == 5 ? std::stoi(argv[4]) : 50);
  if (paired_steps < 50 || paired_steps % 2) {
    throw std::invalid_argument("Expected an even step count of at least 50");
  }
  const int points = manifold ? std::stoi(argv[2]) : 0;
  const int dense_every = manifold ? std::stoi(argv[3]) : 1;
  const char *size = extended && argc == 4 ? argv[3] : "4096";
  const examples::BenchmarkSweep sweep(
      manifold ? argv[4] : (diagnose ? argv[3] : (paired ? argv[2] : size)),
      manifold ? "default" : (diagnose ? argv[4] : (paired ? argv[3] : "tuned")));
  std::ofstream poses;
  if (argc == 3 && arg == "--probe") {
    mode = Run::Probe;
  } else if (diagnose) {
    // Per-step trace on stderr, with retries of the first refused step.
    mode = Run::Diagnose;
    std::cerr << std::setprecision(17)
              << "trace,model,case,step,contacts,mean_iterations,"
                 "max_iterations,retries,residual,min_gap_m,max_approach_m_s,"
                 "joint_gap_m,root_z_m\n";
  } else if (extended && argc <= 4) {
    mode = arg == "--extended" ? Run::Extended : Run::DistinctHeights;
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
                 "| --extended [penalty [worlds]] "
                 "| --distinct-heights [penalty [worlds]] "
                 "| poses.csv worlds preset [steps] "
                 "| --diagnose steps worlds preset "
                 "| --walk seconds worlds [limit [mode [penalty]]] | --replay path preset "
                 "| --manifold points every_n_worlds worlds]\n";
    return 2;
  }
  const double penalty =
      (extended || mode == Run::Probe) && argc >= 3 ? std::stod(argv[2]) : .03;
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
        run(name, landing, mode, sweep, penalty,
            paired ? &poses : nullptr, points, dense_every, paired_steps,
            diagnose ? &std::cerr : nullptr);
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
