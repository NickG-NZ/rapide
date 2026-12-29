// Same fixtures, targets and timer for the five/six-row and ABA builds.
#include "examples/foot_ground.hpp"
#include "rapide/maximal/constraints.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace rapide;

namespace {
constexpr double dt = .001;
constexpr double kp = 200, kd = 4;
constexpr int trials = 3;
bool fp32 = false;
double tolerance = 1e-8;

double target(int w, int j) {
  return ((5 * j + 3 * (w % 8)) % 17 - 8) / 1024.;
}

gpu::JointSolverOptions config() {
  gpu::JointSolverOptions options;
#ifdef ENGINE_aba
  options.solver = fp32 ? gpu::JointSolver::ArticulatedFP32
                        : gpu::JointSolver::Articulated;
#endif
  return options;
}

// Check the actual drive upload, angular sign and rotor term on every build.
void reference() {
  ModelBuilder b;
  int id = b.add_body("rotor", 1., Mat3::Identity() * .02);
  b.add_joint(JointType::Revolute, 0, id);
  const auto m = b.build();
  gpu::BatchSimulator batch(m, 8, 0, config());
  examples::Ground empty(m, {}, 8);
  std::vector<State> initial(8, m.initial_state);
  std::vector<double> targets;
  for (int w = 0; w < 8; ++w) {
    initial[w].bodies[id].omega.z() = .25;
    targets.push_back(target(w, 0));
  }
  for (double armature : {0., .005}) {
    batch.set_joint_drives(std::array{JointDrive{0, kp, kd, 0, 0, armature}});
    batch.set_joint_targets(targets);
    batch.set_states(initial);
    batch.step_with_contacts(dt, empty.detect(batch), {}, Vec3::Zero());
    auto states = batch.states();
    for (int w = 0; w < 8; ++w) {
      const double expected = ((.02 + armature) * .25 + dt * kp * targets[w]) /
                              (.02 + armature + dt * (kd + dt * kp));
      const double error = std::abs(states[w].bodies[id].omega.z() - expected);
      if (!(error < (fp32 ? 1e-6 : 1e-8))) {
        throw std::runtime_error("rotor error " + std::to_string(error));
      }
    }
  }
}

void run(const std::string &name, int n, int steps, bool driven,
         double penalty, std::ostream &poses) {
  const auto m = examples::robot_model(name);
  const auto feet = name == "fr3" ? examples::Feet{} : examples::robot_feet(name);
  examples::Ground ground(m, feet, n);
  gpu::BatchSimulator batch(m, n, 0, config());
  std::vector<State> initial;
  initial.reserve(n);
  for (int w = 0; w < n; ++w) {
    initial.push_back(examples::foot_start(m, feet, false, w));
  }
  if (driven) {
    std::vector<JointDrive> drives;
    std::vector<double> targets;
    for (int j = 0; j < int(m.joints.size()); ++j) {
      drives.push_back({j, kp, kd});
    }
    for (int w = 0; w < n; ++w) {
      for (int j = 0; j < int(drives.size()); ++j) {
        targets.push_back(target(w, j));
      }
    }
    batch.set_joint_drives(drives);
    batch.set_joint_targets(targets);
  }
  gpu::ContactSolverOptions opts;
  opts.penalty = penalty;
  opts.tolerance = tolerance;
  auto step = [&] { batch.step_with_contacts(dt, ground.detect(batch), opts); };
  std::array<double, trials> rates{};
  for (auto &rate : rates) {
    batch.set_states(initial);
    for (int k = 0; k < 10; ++k) step();
    batch.set_states(initial);
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < steps; ++k) step();
    double sec = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start).count();
    rate = double(steps) * n / sec;
  }
  const auto states = batch.states();
  double gap = 0, anchor = 0, tracking = 0, nc = 0, it = 0;
#ifdef ENGINE_aba
  const auto reports = batch.articulated_reports();
  for (const auto &r : reports) {
    nc += r.solve.contacts;
    it += r.solve.iterations;
  }
#else
  const auto reports = batch.contact_reports();
  for (const auto &r : reports) {
    nc += r.contacts;
    it += r.iterations;
    if (r.status) throw std::runtime_error("contact failure");
  }
#endif
  for (int w = 0; w < n; ++w) {
    const auto &s = states[w];
    for (const auto &f : feet.spheres) {
      gap = std::min(gap, world_point(m, s, f.body, f.center).z() - f.radius);
    }
    for (std::size_t j = 0; j < m.joints.size(); ++j) {
      const auto &joint = m.joints[j];
      const auto a = world_point(m, s, joint.a, joint.frame_a.position);
      const auto b = world_point(m, s, joint.b, joint.frame_b.position);
      anchor = std::max(anchor, (a - b).norm());
      if (driven) tracking += std::pow(joint_position(m, s, j) - target(w, j), 2);
    }
    if (w >= 8) continue;
    for (int i = 1; i < int(m.bodies.size()); ++i) {
      const auto p = world_point(m, s, i, Vec3::Zero());
      const auto &q = s.bodies[i].pose.orientation;
      poses << name << ',' << n << ',' << driven << ',' << penalty << ',' << w
            << ',' << i << ',' << p.x() << ',' << p.y() << ',' << p.z() << ','
            << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }
  }
  std::cout << name << ',' << n << ',' << driven << ',' << penalty;
  for (double rate : rates) std::cout << ',' << rate;
  std::cout << ',' << -gap << ',' << anchor << ',' << nc / n << ','
            << std::sqrt(tracking / (n * m.joints.size())) << ',' << it / n
            << ",ok\n" << std::flush;
}
} // namespace

int main(int argc, char **argv) {
#ifdef ENGINE_aba
  if (argc == 6) {
    const std::string precision = argv[4];
    if (precision != "fp32" && precision != "fp64") return 2;
    fp32 = precision == "fp32";
    tolerance = std::stod(argv[5]);
  } else
#endif
  if (argc != 4) return 2;
  std::cout << std::setprecision(14);
  std::ofstream poses(argv[3]);
  poses << std::setprecision(17);
  try {
    reference();
    std::cerr << "Rotor check passed at armature 0 and 0.005\n";
  } catch (const std::exception &e) {
    std::cerr << "Rotor check failed: " << e.what() << '\n';
    return 1;
  }
  const int n = std::stoi(argv[1]), steps = std::stoi(argv[2]);
  for (const std::string name : {"fr3", "anymal_c", "h1", "g1"}) {
    for (bool driven : {false, true}) {
      for (double penalty : {1., .03}) {
#ifdef ENGINE_aba
        if (penalty != 1.) continue;
#else
        if (name == "fr3" && penalty != 1.) continue;
#endif
        try {
          run(name, n, steps, driven, penalty, poses);
        } catch (const std::exception &e) {
          std::cerr << name << ',' << n << ',' << driven << ',' << penalty
                    << ": " << e.what() << '\n';
          std::cout << name << ',' << n << ',' << driven << ',' << penalty
                    << ",,,,,,,,,failed\n";
          if (name == "g1" && driven) break;
        }
      }
    }
  }
}
