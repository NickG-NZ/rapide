// Roll out an engine-neutral accuracy scenario (benchmarks/accuracy/scenarios.py)
// and record every link's pose and twist for comparison with Newton solvers.
// Built for the CPU maximal backend by default and for the batched CUDA
// backend when RAPIDE_ACCURACY_CUDA is defined.
#include "rapide/maximal/constraints.hpp"
#include "rapide/simulator.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <sstream>
#ifdef RAPIDE_ACCURACY_CUDA
#include "rapide/gpu/batch.hpp"
#include <cuda_runtime_api.h>
#endif

using namespace rapide;

namespace {
struct Link {
  std::string name;
  int parent;
  double mass;
  Vec3 com;
  Mat3 inertia;
  Pose a, b;
};

struct Sphere {
  int body;
  Vec3 center;
  double radius;
};

struct Drive {
  int body;
  double q0, qd0, kp, kd, amplitude, frequency, phase, limit;
};

struct World {
  Vec3 position;
  Eigen::Quaterniond orientation;
  Vec3 velocity, spin;
  int push_body;
  Vec3 push;
  double push_start, push_end;
};

struct Scenario {
  std::string name;
  double dt = .001, mu = .6, ramp = 0;
  int steps = 0, record = 1, worlds = 0;
  Vec3 gravity{0, 0, -9.81};
  std::vector<Link> links;
  std::vector<Sphere> spheres;
  std::vector<Drive> drives;
  std::vector<World> world;
};

Eigen::Quaterniond read_quaternion(std::istream &in) {
  double x, y, z, w;
  in >> x >> y >> z >> w;
  return {w, x, y, z};
}

Scenario load(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Cannot open " + path);
  }
  Scenario s;
  for (std::string line; std::getline(file, line);) {
    std::istringstream in(line);
    std::string key;
    in >> key;
    if (key == "name") {
      in >> s.name;
    } else if (key == "dt") {
      in >> s.dt;
    } else if (key == "steps") {
      in >> s.steps;
    } else if (key == "record") {
      in >> s.record;
    } else if (key == "worlds") {
      in >> s.worlds;
    } else if (key == "mu") {
      in >> s.mu;
    } else if (key == "ramp") {
      in >> s.ramp;
    } else if (key == "gravity") {
      in >> s.gravity.x() >> s.gravity.y() >> s.gravity.z();
    } else if (key == "link") {
      Link l;
      double xx, xy, xz, yy, yz, zz;
      in >> l.name >> l.parent >> l.mass >> l.com.x() >> l.com.y() >>
          l.com.z() >> xx >> xy >> xz >> yy >> yz >> zz >> l.a.position.x() >>
          l.a.position.y() >> l.a.position.z();
      l.a.orientation = read_quaternion(in);
      l.b.orientation = read_quaternion(in);
      l.inertia << xx, xy, xz, xy, yy, yz, xz, yz, zz;
      s.links.push_back(l);
    } else if (key == "sphere") {
      Sphere p;
      in >> p.body >> p.center.x() >> p.center.y() >> p.center.z() >> p.radius;
      s.spheres.push_back(p);
    } else if (key == "joint") {
      Drive d;
      in >> d.body >> d.q0 >> d.qd0 >> d.kp >> d.kd >> d.amplitude >>
          d.frequency >> d.phase >> d.limit;
      s.drives.push_back(d);
    } else if (key == "world") {
      World w;
      in >> w.position.x() >> w.position.y() >> w.position.z();
      w.orientation = read_quaternion(in);
      in >> w.velocity.x() >> w.velocity.y() >> w.velocity.z() >> w.spin.x() >>
          w.spin.y() >> w.spin.z() >> w.push_body >> w.push.x() >> w.push.y() >>
          w.push.z() >> w.push_start >> w.push_end;
      s.world.push_back(w);
    }
    if (!in && !key.empty() && key != "robot") {
      throw std::runtime_error("Malformed scenario line: " + line);
    }
  }
  if (s.links.empty() || int(s.world.size()) != s.worlds ||
      s.drives.size() + 1 != s.links.size()) {
    throw std::runtime_error("Incomplete scenario " + path);
  }
  return s;
}

// Body i + 1 is link i; joint j drives link j + 1 (the root is floating).
Model build(const Scenario &s) {
  ModelBuilder builder;
  std::vector<Pose> poses(1);
  for (const auto &l : s.links) {
    const auto &base = poses.at(l.parent == -1 ? 0 : l.parent);
    const Pose pose{base.position + base.orientation * l.a.position,
                    base.orientation * l.a.orientation *
                        l.b.orientation.conjugate()};
    const int id = builder.add_body(l.name, l.mass, l.inertia, pose, l.com);
    poses.push_back(pose);
    if (l.parent != -1) {
      builder.add_joint(JointType::Revolute, l.parent, id, l.a, l.b);
    }
  }
  return builder.build();
}

State initial(const Model &model, const Scenario &s, int w) {
  const auto &root = s.world[w];
  State state = model.initial_state;
  std::vector<Pose> origin(s.links.size() + 1);
  std::vector<Vec3> velocity(origin.size(), Vec3::Zero()),
      spin(origin.size(), Vec3::Zero());
  for (std::size_t i = 1; i < origin.size(); ++i) {
    const auto &l = s.links[i - 1];
    if (l.parent == -1) {
      origin[i] = {root.position, root.orientation};
      velocity[i] = root.velocity;
      spin[i] = root.spin;
    } else {
      const auto &d = s.drives.at(i - 2);
      const auto &p = origin[l.parent];
      const Eigen::Quaterniond frame = p.orientation * l.a.orientation;
      origin[i] = {p.position + p.orientation * l.a.position,
                   frame * Eigen::AngleAxisd(d.q0, Vec3::UnitZ()) *
                       l.b.orientation.conjugate()};
      spin[i] = spin[l.parent] + d.qd0 * (frame * Vec3::UnitZ());
      velocity[i] = velocity[l.parent] +
                    spin[l.parent].cross(origin[i].position - p.position);
    }
    auto &body = state.bodies[i];
    const Vec3 arm = origin[i].orientation * l.com;
    body.pose = {origin[i].position + arm, origin[i].orientation};
    body.velocity = velocity[i] + spin[i].cross(arm);
    body.omega = origin[i].orientation.conjugate() * spin[i];
  }
  return state;
}

Forces loads(const Model &model, const Scenario &s, const State &state, int w,
             double t) {
  auto forces = zero_forces(model);
  const double gain = s.ramp > 0 ? std::min(1., t / s.ramp) : 1.;
  for (std::size_t j = 0; j < s.drives.size(); ++j) {
    const auto &d = s.drives[j];
    if (d.kp == 0 && d.kd == 0) {
      continue;
    }
    const double target =
        d.q0 + gain * d.amplitude *
                   std::sin(2 * std::numbers::pi * d.frequency * t + d.phase);
    const int joint = static_cast<int>(j);
    add_joint_effort(
        model, state, forces, joint,
        std::clamp(d.kp * (target - joint_position(model, state, joint)) -
                       d.kd * joint_velocity(model, state, joint),
                   -d.limit, d.limit));
  }
  const auto &root = s.world[w];
  if (t >= root.push_start && t < root.push_end) {
    forces.at(root.push_body).force += root.push;
  }
  return forces;
}

constexpr double margin = .01;

std::vector<HardContact> detect(const Model &model, const Scenario &s,
                                const State &state, double reach) {
  std::vector<HardContact> contacts;
  for (const auto &p : s.spheres) {
    Vec3 point = world_point(model, state, p.body, p.center);
    point.z() -= p.radius;
    if (point.z() <= reach) {
      contacts.push_back({0, p.body, point, Vec3::UnitZ(), point.z(), s.mu});
    }
  }
  return contacts;
}

struct Options {
  double joint_baumgarte = .2, contact_baumgarte = .2, penalty = .03;
  double tolerance = 1e-8;
  int iterations = 2000;
  // Per-world bounded fallback tolerance on CUDA (0 disables fallback).
  double fallback = 1e-3;
  bool convex = false; // Convex-cone friction instead of the Coulomb NCP.
};

struct Recorder {
  std::ofstream frames, steps, relaxed;
  int count = 0;

  Recorder(const std::string &prefix)
      : frames(prefix + ".bin", std::ios::binary), steps(prefix + ".csv"),
        relaxed(prefix + ".relaxed.csv") {
    steps << std::setprecision(10)
          << "step,world,contacts,normal_Ns,iterations,residual,joint_gap_m\n";
    relaxed << "step,tolerance\n";
  }

  void frame(const Model &model, const std::vector<State> &states) {
    for (const auto &s : states) {
      for (std::size_t i = 1; i < s.bodies.size(); ++i) {
        const auto &b = s.bodies[i];
        const Vec3 origin = world_point(model, s, i, Vec3::Zero());
        const Vec3 spin = b.pose.orientation * b.omega;
        const auto &q = b.pose.orientation;
        const double row[13] = {origin.x(),     origin.y(),     origin.z(),
                                q.x(),          q.y(),          q.z(),
                                q.w(),          b.velocity.x(), b.velocity.y(),
                                b.velocity.z(), spin.x(),       spin.y(),
                                spin.z()};
        frames.write(reinterpret_cast<const char *>(row), sizeof row);
      }
    }
    ++count;
  }
};

void write_meta(const std::string &prefix, const Scenario &s, int frames,
                double wall, const std::string &backend,
                const std::string &failure, const Options &o) {
  std::ofstream meta(prefix + ".meta");
  meta << std::setprecision(17) << "frames " << frames << "\nworlds "
       << s.worlds << "\nbodies " << s.links.size() << "\ndt " << s.dt
       << "\nrecord " << s.record << "\nwall " << wall << "\nbackend "
       << backend << "\njoint_baumgarte " << o.joint_baumgarte
       << "\ncontact_baumgarte " << o.contact_baumgarte << "\npenalty "
       << o.penalty << "\ntolerance " << o.tolerance << "\niterations "
       << o.iterations << "\nfallback " << o.fallback << "\nfriction "
       << (o.convex ? "convex" : "coulomb") << "\nfailure "
       << (failure.empty() ? "none" : failure) << '\n';
}

#ifndef RAPIDE_ACCURACY_CUDA
std::string run(const Scenario &s, const Model &model, Recorder &out,
                const Options &o) {
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = o.joint_baumgarte;
  options.baumgarte_contact_factor = o.contact_baumgarte;
  options.contact_margin = margin;
  options.contact_admm_penalty = o.penalty;
  options.velocity_tolerance = o.tolerance;
  options.max_contact_iterations = o.iterations;
  options.friction_model =
      o.convex ? FrictionModel::ConvexCone : FrictionModel::Coulomb;
  options.contact_tolerance = options.friction_tolerance = o.tolerance;
  options.position_tolerance = 1e-8; // The GPU's position_slop.
  std::vector<std::unique_ptr<Simulator>> sims;
  std::vector<State> states;
  for (int w = 0; w < s.worlds; ++w) {
    // Start from the scenario's exact state. Joint rows are consistent by
    // construction, so the backend's initial projection is a no-op.
    Model copy = model;
    copy.initial_state = initial(model, s, w);
    sims.push_back(std::make_unique<Simulator>(copy, Backend::Maximal, options));
    sims.back()->gravity = s.gravity;
    if (!s.spheres.empty()) {
      sims.back()->set_contact_callback(
          [&s](const Model &m, const State &state, double reach) {
            return detect(m, s, state, reach);
          });
    }
    states.push_back(sims.back()->state());
  }
  for (int k = 0; k <= s.steps; ++k) {
    if (k % s.record == 0) {
      out.frame(model, states);
    }
    if (k == s.steps) {
      break;
    }
    for (int w = 0; w < s.worlds; ++w) {
      auto &sim = *sims[w];
      try {
        const auto report =
            sim.step(s.dt, loads(model, s, sim.state(), w, k * s.dt));
        if (k % s.record == 0) {
          out.steps << k << ',' << w << ',' << report.contact.contacts.size()
                    << ',' << report.contact.impulses.sum() << ','
                    << report.contact.iterations << ','
                    << report.stabilization_error << ','
                    << report.position_error << '\n';
        }
      } catch (const std::exception &e) {
        return "step " + std::to_string(k) + " world " + std::to_string(w) +
               ": " + e.what();
      }
      states[w] = sim.state();
    }
  }
  return {};
}
const char *backend = "cpu-maximal";
#else
template <class T> struct Device {
  T *data = nullptr;
  std::size_t size;

  explicit Device(std::size_t n) : size(n) {
    if (const auto code =
            cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T));
        code != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(code));
    }
  }

  ~Device() { cudaFree(data); }

  void upload(const std::vector<T> &host) {
    if (const auto code = cudaMemcpy(data, host.data(), size * sizeof(T),
                                     cudaMemcpyHostToDevice);
        code != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(code));
    }
  }
};

std::string run(const Scenario &s, const Model &model, Recorder &out,
                const Options &o) {
  gpu::JointSolverOptions joints;
  joints.baumgarte_factor = o.joint_baumgarte;
  gpu::ContactSolverOptions options;
  options.joint_baumgarte = o.joint_baumgarte;
  options.contact_baumgarte = o.contact_baumgarte;
  options.penalty = o.penalty;
  options.tolerance = options.impulse_tolerance = o.tolerance;
  options.max_iterations = o.iterations;
  options.friction_model = o.convex ? gpu::ContactFrictionModel::ConvexCone
                                    : gpu::ContactFrictionModel::Coulomb;
  options.fallback_tolerance = o.fallback;
  gpu::BatchSimulator batch(model, s.worlds, 0, joints);
  std::vector<State> states;
  for (int w = 0; w < s.worlds; ++w) {
    states.push_back(initial(model, s, w));
  }
  batch.set_states(states);
  const int capacity = std::max<int>(1, s.spheres.size());
  Device<gpu::DeviceContact> contacts(std::size_t(capacity) * s.worlds);
  Device<int> counts(s.worlds), status(s.worlds);
  std::vector<gpu::DeviceContact> host(contacts.size);
  std::vector<int> count(s.worlds), ok(s.worlds, 0);
  status.upload(ok);
  std::vector<Forces> forces(s.worlds);
  const int joint_rows = 5 * static_cast<int>(model.joints.size());
  int per_world_fallbacks = 0;
  double worst_fallback_residual = 0;
  for (int k = 0; k <= s.steps; ++k) {
    if (k % s.record == 0) {
      out.frame(model, states);
    }
    if (k == s.steps) {
      break;
    }
    for (int w = 0; w < s.worlds; ++w) {
      forces[w] = loads(model, s, states[w], w, k * s.dt);
      const auto found = detect(model, s, states[w], margin);
      count[w] = static_cast<int>(found.size());
      for (int i = 0; i < count[w]; ++i) {
        const auto &c = found[i];
        host[std::size_t(w) * capacity + i] = {
            c.body_a,
            c.body_b,
            {c.point.x(), c.point.y(), c.point.z()},
            {c.normal.x(), c.normal.y(), c.normal.z()},
            c.gap,
            c.friction};
      }
    }
    try {
      batch.set_forces(forces);
      if (s.spheres.empty()) {
        batch.step(s.dt, s.gravity);
      } else {
        contacts.upload(host);
        counts.upload(count);
        batch.step_with_contacts(
            s.dt, {contacts.data, counts.data, status.data, capacity}, options,
            s.gravity);
      }
    } catch (const std::exception &e) {
      return "step " + std::to_string(k) + ": " + e.what();
    }
    states = batch.states();
    const bool need_reports =
        !s.spheres.empty() && (k % s.record == 0 || o.fallback > 0);
    const auto reports = need_reports ? batch.contact_reports()
                                      : std::vector<gpu::ContactSolveReport>();
    if (o.fallback > 0 && !reports.empty()) {
      for (int w = 0; w < s.worlds; ++w) {
        if (reports[w].accepted_fallback) {
          ++per_world_fallbacks;
          const double res = std::max({reports[w].feasibility_error,
                                       reports[w].friction_error,
                                       reports[w].complementarity_error});
          worst_fallback_residual = std::max(worst_fallback_residual, res);
          out.relaxed << k << ',' << res << '\n';
        }
      }
    }
    if (k % s.record == 0) {
      for (int w = 0; w < s.worlds; ++w) {
        double normal = 0, residual = 0;
        int iterations = 0;
        if (!reports.empty()) {
          const auto &r = reports[w];
          for (int row = joint_rows; row < r.rows; row += 3) {
            normal += r.impulses[row];
          }
          iterations = r.iterations;
          residual = std::max({r.feasibility_error, r.friction_error,
                               r.complementarity_error});
        }
        out.steps << k << ',' << w << ',' << count[w] << ',' << normal << ','
                  << iterations << ',' << residual << ','
                  << maximal::assemble_constraints(model, states[w])
                         .position_error()
                  << '\n';
      }
    }
  }
  if (o.fallback > 0 && per_world_fallbacks > 0) {
    std::cout << "[fb=" << per_world_fallbacks
              << " worst=" << worst_fallback_residual << "] ";
  }
  return {};
}
const char *backend = "cuda-batch";
#endif
} // namespace

int main(int argc, char **argv) try {
  if (argc < 3) {
    std::cerr << "Usage: accuracy_rollout scenario.txt output-prefix "
                 "[joint_baumgarte contact_baumgarte penalty tolerance "
                 "iterations fallback_tolerance coulomb|convex]\n";
    return 2;
  }
  Options o;
  if (argc > 3) {
    o.joint_baumgarte = std::stod(argv[3]);
  }
  if (argc > 4) {
    o.contact_baumgarte = std::stod(argv[4]);
  }
  if (argc > 5) {
    o.penalty = std::stod(argv[5]);
  }
  if (argc > 6) {
    o.tolerance = std::stod(argv[6]);
  }
  if (argc > 7) {
    o.iterations = std::stoi(argv[7]);
  }
  if (argc > 8) {
    o.fallback = std::stod(argv[8]);
  }
  if (argc > 9) {
    o.convex = std::string(argv[9]) == "convex";
  }
  const auto scenario = load(argv[1]);
  const auto model = build(scenario);
  Recorder out(argv[2]);
  const auto start = std::chrono::steady_clock::now();
  const auto failure = run(scenario, model, out, o);
  const double wall = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start)
                          .count();
  write_meta(argv[2], scenario, out.count, wall, backend, failure, o);
  std::cout << scenario.name << ' ' << backend << ' ' << wall << "s "
            << (failure.empty() ? "ok" : failure) << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
