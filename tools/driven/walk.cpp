// Same policy, command distribution, body frames and tracking metrics for all engines.
#include "examples/models/feet.hpp"
#include "examples/models/policy.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#ifndef NEWTON_ADAPTER
#include "examples/foot_ground.hpp"
#endif

using namespace rapide;
using Walk = examples::AnymalWalk;

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct WalkTest {
  Model model = examples::robot_model("anymal_c");
  examples::Feet feet = examples::robot_feet("anymal_c");
  examples::Policy policy = examples::robot_policy("anymal_c");
  State start = examples::posed(model, Walk::stance);
  std::vector<Eigen::VectorXf> actions;
  std::vector<double> targets;
  double height = 0;
  bool profile = std::getenv("WALK_PROFILE") != nullptr;
  bool geometry = std::getenv("WALK_GEOMETRY") != nullptr;
  double observations = 0, network = 0, read = 0, upload = 0;

  explicit WalkTest(int n)
      : actions(n, Eigen::VectorXf::Zero(12)), targets(n * 12) {
    double lowest = 1;
    for (const auto &f : feet.spheres) {
      lowest = std::min(lowest, world_point(model, start, f.body, f.center).z() - f.radius);
    }
    height = -lowest;
    for (int i = 1; i <= 13; ++i) start.bodies[i].pose.position.z() += height;
    std::cout << std::setprecision(12)
              << "step,mean_x,mean_abs_speed_error,min_up,fallen,max_depth,physics_s,control_s"
              << std::endl;
  }

  void control(const std::vector<State> &states, int step) {
    for (int w = 0; w < int(states.size()); ++w) {
      const Vec3 cmd{.4 + .1 * (w % 8), 0, 0};
      if (profile) {
        auto t = Clock::now();
        auto obs = Walk::observe(model, states[w], cmd, actions[w]);
        observations += elapsed(t);
        t = Clock::now();
        actions[w] = policy(std::move(obs));
        network += elapsed(t);
      } else {
        actions[w] = policy(Walk::observe(model, states[w], cmd, actions[w]));
      }
      if (!actions[w].allFinite()) throw std::runtime_error("Nonfinite action");
      const auto q = Walk::targets(actions[w]);
      std::copy(q.begin(), q.end(), targets.begin() + 12 * w);
    }
    if (!step) {
      std::cerr << std::setprecision(10) << "height " << height << " first targets";
      for (int i = 0; i < 96; ++i) std::cerr << ' ' << targets[i];
      std::cerr << '\n';
    }
  }

  void sample(const std::vector<State> &states, int step, double physics, double control) {
    if (geometry) {
      std::cout << "gap," << step;
      for (const auto &s : states) {
        double gap = 1e9;
        for (const auto &f : feet.spheres) {
          double d = world_point(model, s, f.body, f.center).z() - f.radius;
          if (!std::isfinite(d)) throw std::runtime_error("Nonfinite foot height");
          gap = std::min(gap, d);
        }
        std::cout << ',' << gap;
      }
      std::cout << '\n';
      if (step % 100) return;
    }
    if (profile) {
      std::cout << "stages," << step << ',' << observations << ',' << network << '\n';
    }
    double x = 0, err = 0, up = 1, depth = 0;
    int fallen = 0;
    for (int w = 0; w < int(states.size()); ++w) {
      const auto &s = states[w];
      const auto &base = s.bodies[1];
      for (const auto &b : s.bodies) {
        if (!b.pose.position.allFinite() || !b.pose.orientation.coeffs().allFinite()
            || !b.velocity.allFinite() || !b.omega.allFinite()) {
          throw std::runtime_error("Nonfinite state");
        }
      }
      const double tilt = (base.pose.orientation * Vec3::UnitZ()).z();
      x += world_point(model, s, 1, Vec3::Zero()).x();
      err += std::abs(Walk::observe(model, s, {.4 + .1 * (w % 8), 0, 0}, actions[w])(0)
                      - (.4 + .1 * (w % 8)));
      up = std::min(up, tilt);
      fallen += tilt < .7 || base.pose.position.z() < .3;
      for (const auto &f : feet.spheres) {
        depth = std::max(depth, f.radius - world_point(model, s, f.body, f.center).z());
      }
    }
    std::cout << "sample," << step << ',' << x / states.size() << ',' << err / states.size()
              << ',' << up << ',' << fallen << ',' << depth << ',' << physics << ','
              << control << std::endl;
  }
};
} // namespace

#ifdef NEWTON_ADAPTER
// One process per engine. Newton uses origin poses and world-frame COM twists.
static std::unique_ptr<WalkTest> test;
static std::vector<State> states;
extern "C" double init_walk(int n, float *stance) {
  test = std::make_unique<WalkTest>(n);
  states.assign(n, test->start);
  std::copy(Walk::stance.begin(), Walk::stance.end(), stance);
  return test->height;
}

extern "C" int observe_walk(int step, const float *q, const float *v,
                            float *out, double physics, double control) {
  try {
    const auto before = Clock::now();
    for (auto &state : states) {
      for (int i = 1; i <= 13; ++i, q += 7, v += 6) {
        auto &b = state.bodies[i];
        auto &r = b.pose.orientation;
        r = Eigen::Quaterniond(q[6], q[3], q[4], q[5]).normalized();
        b.pose.position = Vec3(q[0], q[1], q[2]) + r * test->model.bodies[i].com;
        b.velocity = Vec3(v[0], v[1], v[2]);
        b.omega = r.conjugate() * Vec3(v[3], v[4], v[5]);
      }
    }
    if (out) {
      if (test->profile) test->read += elapsed(before);
      test->control(states, step);
      std::copy(test->targets.begin(), test->targets.end(), out);
    } else {
      if (test->profile) std::cout << "conversion," << step << ',' << test->read << '\n';
      test->sample(states, step, physics, control);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
#else
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  const int n = std::stoi(argv[1]), steps = std::stoi(argv[2]);
  if (n < 8 || n % 8 || steps < 100 || steps % 100) return 2;
  WalkTest walk(n);
  examples::Ground ground(walk.model, walk.feet, n);
  ground.layout.margin = .005;
  ground.layout.friction = .75;
  gpu::JointSolverOptions config;
  config.solver = gpu::JointSolver::Articulated;
  gpu::BatchSimulator batch(walk.model, n, 0, config);
  batch.set_states(std::vector<State>(n, walk.start));
  std::vector<JointDrive> drives;
  for (int j = 0; j < 12; ++j) {
    drives.push_back({j, Walk::stiffness, Walk::damping, Walk::stance[j], 0, Walk::armature});
  }
  batch.set_joint_drives(drives);
  gpu::ContactSolverOptions opts;
  opts.joint_baumgarte = opts.contact_baumgarte = .2;
  double physics = 0, control = 0;
  for (int k = 0; k < steps; ++k) {
    if (k % 20 == 0) {
      auto t = Clock::now();
      if (walk.profile) {
        {
          auto states = batch.states();
          walk.read += elapsed(t);
          walk.control(states, k);
        }
        auto u = Clock::now();
        batch.set_joint_targets(walk.targets);
        walk.upload += elapsed(u);
      } else {
        walk.control(batch.states(), k);
        batch.set_joint_targets(walk.targets);
      }
      control += std::chrono::duration<double>(Clock::now() - t).count();
    }
    auto t = Clock::now();
    try {
      batch.step_with_contacts(.001, ground.detect(batch), opts);
    } catch (const std::exception &e) {
      std::cerr << "Refused step " << k + 1 << ": " << e.what() << '\n';
      return 1;
    }
    physics += std::chrono::duration<double>(Clock::now() - t).count();
    if (walk.geometry || (k + 1) % 100 == 0) {
      if (walk.profile) {
        std::cout << "transfer," << k + 1 << ',' << walk.read << ',' << walk.upload << '\n';
      }
      walk.sample(batch.states(), k + 1, physics, control);
    }
  }
}
#endif
