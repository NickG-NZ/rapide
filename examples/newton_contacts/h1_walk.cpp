// Unitree H1 walking on the CUDA batch under the velocity policy published
// with unitree_rl_gym. Every URDF collision shape can touch the ground,
// through Newton's narrow phase. The policy runs on the host at 50 Hz.
//
// Worlds differ in groups of eight: world w walks at
// 0.3 + 0.1 * ((w / 8) % 4) m/s and is shoved sideways on the torso with
// 100 * (w % 8) N for 0.2 s, so the first world of each group is left alone
// and the last ones are knocked over. Prints batch statistics every 100 ms.
// A fifth argument names a file that receives every body pose at 25 Hz, for
// tools/viewer/render_h1_walk.py; "-" records nothing. A sixth argument
// "limited" bounds each leg servo torque by its URDF effort limit.
#include "examples/models/policy.hpp"
#include "examples/models/shapes.hpp"
#include "rapide/collision/newton/shapes.hpp"
#include "rapide/gpu/batch.hpp"
#include <chrono>
#include <fstream>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using namespace rapide;
using namespace rapide::collision::newton;

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(e));
  }
}
} // namespace

int main(int argc, char **argv) try {
  using Walk = examples::H1Walk;
  using Clock = std::chrono::steady_clock;
  const double seconds = argc > 1 ? std::stod(argv[1]) : 10;
  const int worlds = argc > 2 ? std::stoi(argv[2]) : 64;
  const double shove_time = argc > 3 ? std::stod(argv[3]) : 3;
  const int capacity = argc > 4 ? std::stoi(argv[4]) : 64;
  std::ofstream recording;
  const bool limited = argc > 6 && std::string(argv[6]) == "limited";
  if (argc > 5 && std::string(argv[5]) != "-") {
    recording.open(argv[5]);
    recording << std::setprecision(6);
  }
  constexpr double dt = .001, margin = .005, friction = .8;
  constexpr int torso = 12;
  const auto model = examples::robot_model("h1");
  const auto links = examples::robot_shapes("h1");
  const auto policy = examples::robot_policy("h1");
  auto start = examples::posed(model, Walk::stance);
  double lowest = 1e9;
  for (const auto &c : examples::ground_contacts(model, start, links, 1e9, 0)) {
    lowest = std::min(lowest, c.gap);
  }
  for (std::size_t i = 1; i < start.bodies.size(); ++i) {
    start.bodies[i].pose.position.z() -= lowest;
  }
  // The batch exports centre-of-mass poses, so place each shape from there.
  std::vector<Shape> shapes{{ShapeType::Plane, 0}};
  std::vector<ShapePair> pairs;
  for (const auto &s : links) {
    const ShapeType type = s.kind == examples::LinkShape::Sphere
                               ? ShapeType::Sphere
                               : s.kind == examples::LinkShape::Box
                                     ? ShapeType::Box
                                     : ShapeType::Cylinder;
    pairs.push_back({0, int(shapes.size()), friction});
    shapes.push_back({type, s.body,
                      {s.pose.position - model.bodies[s.body].com,
                       s.pose.orientation},
                      s.size});
  }
  const std::size_t bodies = model.bodies.size();
  gpu::BatchSimulator batch(model, worlds);
  batch.set_states(std::vector<State>(worlds, start));
  std::vector<JointDrive> drives;
  for (int j = 0; j < Walk::joints; ++j) {
    drives.push_back({j, Walk::stiffness[j], Walk::damping[j], Walk::stance[j],
                      0, Walk::armature,
                      // Limited arms as well would exceed the joint rows.
                      limited && j < Walk::legs
                          ? Walk::effort[j]
                          : std::numeric_limits<double>::infinity()});
  }
  batch.set_joint_drives(drives);
  ShapeContacts query(shapes, pairs, bodies, worlds, capacity, margin);
  double *poses = nullptr;
  check(cudaMalloc(reinterpret_cast<void **>(&poses),
                   worlds * bodies * 7 * sizeof(double)));
  gpu::ContactSolverOptions options;
  options.joint_baumgarte = options.contact_baumgarte = .2;
  const int steps = static_cast<int>(std::lround(seconds / dt));
  const int hold = static_cast<int>(std::lround(Walk::period / dt));
  std::vector<Eigen::VectorXf> actions(worlds,
                                       Eigen::VectorXf::Zero(Walk::legs));
  std::vector<examples::Policy::Memory> memory(worlds, policy.memory());
  std::vector<double> targets(std::size_t(worlds) * Walk::joints);
  const auto shove = [&](int w, double time) {
    const bool on = time >= shove_time && time < shove_time + .2;
    return on ? 100. * (w % 8) * ((w / 32) % 2 ? -1 : 1) : 0.;
  };
  std::cout << "time,walking,fallen,mean_x_walking,min_up_walking,"
               "min_base_height,max_contacts,mean_contacts,mean_iterations,"
               "max_iterations,dense_worlds,deepest,max_speed,step_ms,"
               "policy_ms,world_steps_per_second,retries,saturated_worlds,mean_solves\n";
  double step_ms = 0, policy_ms = 0;
  int solves = 0;
  const auto elapsed = [](Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin)
        .count();
  };
  bool shoving = false;
  int retries = 0;
  // One line per frame: time, then position and quaternion (x y z w) of every
  // moving body of every world.
  const auto record = [&](double time) {
    recording << time;
    for (const auto &state : batch.states()) {
      for (std::size_t i = 1; i < state.bodies.size(); ++i) {
        const auto &pose = state.bodies[i].pose;
        recording << ' ' << pose.position.transpose() << ' '
                  << pose.orientation.coeffs().transpose();
      }
    }
    recording << '\n';
  };
  if (recording.is_open()) {
    recording << "h1 " << worlds << ' ' << bodies - 1 << " 25 " << shove_time
              << '\n';
  }
  for (int k = 0; k < steps; ++k) {
    const double time = k * dt;
    if (recording.is_open() && k % 40 == 0) {
      record(time);
    }
    if (k % hold == 0) {
      const auto begin = Clock::now();
      const auto states = batch.states();
      for (int w = 0; w < worlds; ++w) {
        const Vec3 command{.3 + .1 * ((w / 8) % 4), 0, 0};
        actions[w] = policy(
            Walk::observe(model, states[w], command, actions[w], time),
            memory[w]);
        const auto target = Walk::targets(actions[w]);
        std::copy(target.begin(), target.end(),
                  targets.begin() + std::size_t(w) * Walk::joints);
      }
      batch.set_joint_targets(targets);
      policy_ms += elapsed(begin);
    }
    const bool now = time >= shove_time && time < shove_time + .2;
    if (now != shoving) {
      shoving = now;
      std::vector<Forces> forces(worlds, zero_forces(model));
      for (int w = 0; w < worlds; ++w) {
        forces[w][torso].force.y() = shove(w, time);
      }
      batch.set_forces(forces);
    }
    const auto begin = Clock::now();
    batch.copy_poses_to_device(poses, worlds * bodies * 7);
    query.collide(poses);
    check(cudaDeviceSynchronize());
    // A refused step leaves the committed states in place. Retry it with a
    // larger iteration budget to tell a slow solve from one that cannot end.
    for (int budget = options.max_iterations;; budget *= 10) {
      auto retry = options;
      retry.max_iterations = budget;
      try {
        batch.step_with_contacts(dt, query.contacts(), retry);
        break;
      } catch (const std::exception &e) {
        int failed = 0;
        for (const auto &r : batch.contact_reports()) {
          failed += r.status != 0;
        }
        std::cerr << "step " << k << " budget " << budget << " failed in "
                  << failed << " worlds: " << e.what() << '\n';
        if (budget >= 200000) {
          // Save the refused world for analysis on the CPU.
          const std::string what = e.what();
          const int w = std::stoi(what.substr(what.find("world=") + 6));
          const auto state = batch.states()[w];
          std::cerr << std::setprecision(17);
          for (std::size_t i = 1; i < state.bodies.size(); ++i) {
            const auto &b = state.bodies[i];
            const auto &q = b.pose.orientation;
            std::cerr << "h1 stall state " << w << ' ' << i << ' '
                      << b.pose.position.transpose() << ' ' << q.w() << ' '
                      << q.x() << ' ' << q.y() << ' ' << q.z() << ' '
                      << b.omega.transpose() << ' ' << b.velocity.transpose()
                      << '\n';
          }
          const auto found = query.contacts();
          int count = 0;
          check(cudaMemcpy(&count, found.counts + w, sizeof(int),
                           cudaMemcpyDeviceToHost));
          std::vector<gpu::DeviceContact> points(count);
          check(cudaMemcpy(points.data(),
                           found.contacts + std::size_t(w) * found.capacity,
                           count * sizeof(gpu::DeviceContact),
                           cudaMemcpyDeviceToHost));
          for (const auto &c : points) {
            std::cerr << "contact " << c.a << ' ' << c.b << ' ' << c.point.x
                      << ' ' << c.point.y << ' ' << c.point.z << ' '
                      << c.normal.x << ' ' << c.normal.y << ' ' << c.normal.z
                      << ' ' << c.gap << '\n';
          }
          std::cerr << "targets";
          for (int j = 0; j < Walk::joints; ++j) {
            std::cerr << ' ' << targets[std::size_t(w) * Walk::joints + j];
          }
          std::cerr << '\n';
          return 1;
        }
        ++retries;
      }
    }
    step_ms += elapsed(begin);
    solves += batch.drive_limit_solves();
    if ((k + 1) % 100 == 0) {
      const auto states = batch.states();
      const auto reports = batch.contact_reports();
      double x = 0, up = 1, height = 1e9, deepest = 0, speed = 0;
      double contacts = 0, iterations = 0;
      int walking = 0, most = 0, peak = 0, dense = 0, saturated = 0;
      for (int w = 0; w < worlds; ++w) {
        const auto &base = states[w].bodies[1];
        const double tilt = (base.pose.orientation * Vec3::UnitZ()).z();
        height = std::min(height, base.pose.position.z());
        if (tilt > .7 && base.pose.position.z() > .6) {
          ++walking;
          x += base.pose.position.x();
          up = std::min(up, tilt);
        }
        for (const auto &c :
             examples::ground_contacts(model, states[w], links, 0, 0)) {
          deepest = std::min(deepest, c.gap);
        }
        for (const auto &b : states[w].bodies) {
          speed = std::max(speed, b.velocity.norm());
        }
        const auto &r = reports[w];
        most = std::max(most, r.contacts);
        peak = std::max(peak, r.iterations);
        contacts += double(r.contacts) / worlds;
        iterations += double(r.iterations) / worlds;
        dense += !r.eliminated_joints;
        saturated += r.saturated_drives;
      }
      std::cout << (k + 1) * dt << ',' << walking << ',' << worlds - walking
                << ',' << (walking ? x / walking : 0) << ',' << up << ','
                << height << ',' << most << ',' << contacts << ','
                << iterations << ',' << peak << ',' << dense << ',' << deepest
                << ',' << speed << ',' << step_ms / 100 << ','
                << policy_ms / 100 << ',' << worlds * 100e3 / step_ms << ','
                << retries << ',' << saturated << ',' << solves / 100.
                << std::endl;
      step_ms = policy_ms = 0;
      solves = 0;
    }
  }
  cudaFree(poses);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
