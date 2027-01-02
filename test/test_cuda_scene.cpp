#include "examples/models/feet.hpp"
#include "rapide/gpu/scene.hpp"
#include "rapide/maximal/constraints.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/maximal/state.hpp"
#include <catch2/catch_test_macros.hpp>
#include <cuda_runtime_api.h>
#include <catch2/generators/catch_generators.hpp>
#include <functional>
#include <numbers>

using namespace rapide;

namespace {
struct Points {
  int worlds, capacity;
  std::vector<gpu::DeviceContact> host;
  std::vector<int> counts, status;
  gpu::DeviceContact *data = nullptr;
  int *device_counts = nullptr, *device_status = nullptr;

  Points(int w, int c)
      : worlds(w), capacity(c), host(w * c), counts(w), status(w) {
    REQUIRE(cudaMalloc((void **)&data, w * c * sizeof(*data)) == cudaSuccess);
    REQUIRE(cudaMalloc((void **)&device_counts, w * sizeof(int)) == cudaSuccess);
    REQUIRE(cudaMalloc((void **)&device_status, w * sizeof(int)) == cudaSuccess);
  }
  ~Points() {
    cudaFree(data);
    cudaFree(device_counts);
    cudaFree(device_status);
  }
  void add(int w, int a, int b, Vec3 p, Vec3 n, double gap, double mu) {
    host.at(w * capacity + counts[w]++) = {
        a, b, {p.x(), p.y(), p.z()}, {n.x(), n.y(), n.z()}, gap, mu};
  }
  gpu::DeviceContactBatch upload() {
    REQUIRE(cudaMemcpy(data, host.data(), host.size() * sizeof(*data),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(device_counts, counts.data(), worlds * sizeof(int),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(device_status, status.data(), worlds * sizeof(int),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    return {data, device_counts, device_status, capacity};
  }
};

Model box(double mass, Vec3 half) {
  ModelBuilder b;
  const double k = mass / 3;
  const Vec3 s = half.cwiseProduct(half);
  b.add_body("box", mass,
             Vec3(k * (s.y() + s.z()), k * (s.x() + s.z()), k * (s.x() + s.y()))
                 .asDiagonal());
  return b.build();
}

// All parts in one model, in the scene's body order.
Model merge(const std::vector<Model> &parts) {
  Model out = parts[0];
  out.bodies.resize(1);
  out.joints.clear();
  out.initial_state.bodies.resize(1);
  out.nv = 0;
  for (const auto &m : parts) {
    const int first = int(out.bodies.size()) - 1;
    for (std::size_t i = 1; i < m.bodies.size(); ++i) {
      auto body = m.bodies[i];
      body.velocity_offset = out.nv;
      out.nv += 6;
      out.bodies.push_back(body);
      out.initial_state.bodies.push_back(m.initial_state.bodies[i]);
    }
    for (auto joint : m.joints) {
      joint.a += joint.a ? first : 0;
      joint.b += joint.b ? first : 0;
      out.joints.push_back(joint);
    }
  }
  out.validate();
  return out;
}

State shifted(const Model &m, State s, Vec3 offset) {
  for (std::size_t i = 1; i < m.bodies.size(); ++i) {
    s.bodies[i].pose.position += offset;
  }
  return s;
}

State join(const std::vector<State> &parts) {
  State out = parts[0];
  out.bodies.resize(1);
  for (const auto &s : parts) {
    out.bodies.insert(out.bodies.end(), s.bodies.begin() + 1, s.bodies.end());
  }
  return out;
}

double distance(const State &a, const State &b, std::size_t first = 1) {
  double d = 0;
  for (std::size_t i = 1; i < a.bodies.size(); ++i) {
    const auto &x = a.bodies[i], &y = b.bodies[first + i - 1];
    d = std::max({d, (x.pose.position - y.pose.position).norm(),
                  (x.velocity - y.velocity).norm(), (x.omega - y.omega).norm()});
  }
  return d;
}

void feet(Points &points, int w, const Model &m, const State &s,
          const examples::Feet &f, int first) {
  for (const auto &c : f.spheres) {
    Vec3 p = world_point(m, s, c.body, c.center);
    p.z() -= c.radius;
    points.add(w, 0, first + c.body - 1, p, Vec3::UnitZ(), p.z(), .8);
  }
}
} // namespace

TEST_CASE("Scene: robots of several types that do not touch match separate batches",
          "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  constexpr int worlds = 4;
  const char *names[] = {"g1", "anymal_c", "h1", "fr3"};
  const int copies[] = {3, 2, 1, 2};
  std::vector<gpu::SceneRobot> robots;
  std::vector<examples::Feet> soles;
  for (int t = 0; t < 4; ++t) {
    soles.push_back(t < 3 ? examples::robot_feet(names[t]) : examples::Feet{});
    robots.push_back({examples::robot_model(names[t]), copies[t],
                      std::max<int>(1, soles[t].spheres.size())});
  }
  gpu::SceneSimulator scene(robots, worlds);
  std::vector<std::unique_ptr<gpu::BatchSimulator>> alone;
  gpu::ContactSolverOptions options;
  options.precision = gpu::ContactPrecision::FP64;
  for (int t = 0; t < 4; ++t) {
    alone.push_back(std::make_unique<gpu::BatchSimulator>(robots[t].model, copies[t] * worlds));
    std::vector<State> start;
    for (int i = 0; i < copies[t] * worlds; ++i) {
      start.push_back(t < 3 ? examples::foot_start(robots[t].model, soles[t], true, i)
                            : robots[t].model.initial_state);
    }
    scene.set_states(t, start);
    alone[t]->set_states(start);
  }
  for (int k = 0; k < 20; ++k) {
    Points all(worlds, 64);
    for (int t = 0; t < 4; ++t) {
      const auto s = scene.states(t);
      Points own(copies[t] * worlds, robots[t].contacts);
      for (int i = 0; i < copies[t] * worlds; ++i) {
        feet(all, i % worlds, robots[t].model, s[i], soles[t],
             scene.body(t, i / worlds, 1));
        feet(own, i, robots[t].model, s[i], soles[t], 1);
      }
      alone[t]->step_with_contacts(.001, own.upload(), options);
    }
    scene.step(.001, all.upload(), options);
  }
  for (int t = 0; t < 4; ++t) {
    const auto a = scene.states(t), b = alone[t]->states();
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(distance(a[i], b[i]) < 1e-9);
    }
  }
}

TEST_CASE("Scene: two robots holding a box match one joined model", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  constexpr int worlds = 6;
  const auto robot = examples::robot_model("anymal_c");
  const auto soles = examples::robot_feet("anymal_c");
  const auto load = box(4, {.2, .2, .1});
  gpu::SceneSimulator scene({{robot, 2, 8}, {load, 1, 8}}, worlds);
  const auto joined = merge({robot, robot, load});
  gpu::BatchSimulator whole(joined, worlds);
  const auto stand = examples::foot_start(robot, soles, false, 0);
  const State left = shifted(robot, stand, {-.7, 0, 0}),
              right = shifted(robot, stand, {.7, 0, 0});
  const double height = stand.bodies[1].pose.position.z();
  const State held = shifted(load, load.initial_state, {0, 0, height});
  std::vector<State> robots(2 * worlds), boxes(worlds), all(worlds);
  for (int w = 0; w < worlds; ++w) {
    auto a = left, b = right;
    // World 0 stays apart. The others close on the box at rising speed.
    const double speed = .1 * w;
    for (std::size_t i = 1; i < robot.bodies.size(); ++i) {
      a.bodies[i].velocity.x() += speed;
      b.bodies[i].velocity.x() -= .5 * speed;
    }
    robots[w] = a;
    robots[worlds + w] = b;
    boxes[w] = held;
    all[w] = join({a, b, held});
  }
  scene.set_states(0, robots);
  scene.set_states(1, boxes);
  whole.set_states(all);
  gpu::ContactSolverOptions options;
  options.precision = gpu::ContactPrecision::FP64;
  double worst = 0;
  for (int k = 0; k < 10; ++k) {
    const auto s = scene.states(0);
    const auto h = scene.states(1);
    Points points(worlds, 16);
    for (int w = 0; w < worlds; ++w) {
      feet(points, w, robot, s[w], soles, scene.body(0, 0, 1));
      feet(points, w, robot, s[worlds + w], soles, scene.body(0, 1, 1));
      if (w) {
        // One point per side and one more off center, on the trunks.
        const Vec3 p = h[w].bodies[1].pose.position;
        points.add(w, scene.body(0, 0, 1), scene.body(1, 0, 1),
                   p + Vec3(-.2, .02, .01), Vec3::UnitX(), 0, .6);
        points.add(w, scene.body(1, 0, 1), scene.body(0, 1, 1),
                   p + Vec3(.2, -.03, 0), Vec3::UnitX(), 0, .6);
        points.add(w, scene.body(0, 1, 1), scene.body(1, 0, 1),
                   p + Vec3(.2, .08, -.02), -Vec3::UnitX(), 0, .6);
      }
    }
    const auto input = points.upload();
    scene.step(.001, input, options);
    whole.step_with_contacts(.001, input, options);
    const auto a = scene.states(0), b = scene.states(1), c = whole.states();
    const auto reports = scene.world_reports();
    for (int w = 0; w < worlds; ++w) {
      worst = std::max({worst, distance(a[w], c[w], scene.body(0, 0, 1)),
                        distance(a[worlds + w], c[w], scene.body(0, 1, 1)),
                        distance(b[w], c[w], scene.body(1, 0, 1))});
      if (w) {
        CHECK(reports[w].contacts == 11);
        // The box is held only by the robots, so contact must be loaded.
        if (!k) CHECK(b[w].bodies[1].velocity.x() != 0);
      }
    }
  }
  CAPTURE(worst);
  CHECK(worst < 1e-5);
}

TEST_CASE("Scene: three linked G1s conserve momentum", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  constexpr int worlds = 3, copies = 3;
  const auto robot = examples::robot_model("g1");
  gpu::SceneSimulator scene({{robot, copies, 8}}, worlds);
  std::vector<State> start;
  for (int k = 0; k < copies; ++k) {
    for (int w = 0; w < worlds; ++w) {
      auto s = shifted(robot, robot.initial_state, {.6 * k, 0, 0});
      for (std::size_t i = 1; i < robot.bodies.size(); ++i) {
        s.bodies[i].velocity.x() = (1 - k) * .2 * (w + 1);
      }
      start.push_back(s);
    }
  }
  scene.set_states(0, start);
  Points points(worlds, 32);
  for (int w = 0; w < worlds; ++w) {
    for (int k = 0; k + 1 < copies; ++k) {
      const Vec3 p = start[k * worlds + w].bodies[1].pose.position + Vec3(.3, 0, 0);
      for (int i = 0; i < 4; ++i) {
        points.add(w, scene.body(0, k, 1), scene.body(0, k + 1, 1),
                   p + Vec3(0, i % 2 ? .05 : -.05, i / 2 ? .05 : -.05),
                   Vec3::UnitX(), 0, .5);
      }
    }
  }
  const bool fast = GENERATE(false, true);
  gpu::ContactSolverOptions options;
  if (fast) {
    options = gpu::SceneSimulator::default_options();
  }
  scene.step(.001, points.upload(), options, Vec3::Zero());
  const auto after = scene.states(0);
  for (int w = 0; w < worlds; ++w) {
    Vec3 change = Vec3::Zero();
    double moved = 0;
    for (int k = 0; k < copies; ++k) {
      for (std::size_t i = 1; i < robot.bodies.size(); ++i) {
        const Vec3 d = robot.bodies[i].mass *
                       (after[k * worlds + w].bodies[i].velocity -
                        start[k * worlds + w].bodies[i].velocity);
        change += d;
        moved += d.norm();
      }
    }
    CHECK(moved > .1);
    CHECK(change.norm() < 1e-8);
    for (int k = 0; k + 1 < copies; ++k) {
      const auto speed = [&](int c, const Vec3 &p) {
        const auto &b = after[c * worlds + w].bodies[1];
        const auto &q = start[c * worlds + w].bodies[1].pose;
        return (b.velocity + (q.orientation * b.omega).cross(p - q.position)).x();
      };
      for (int i = 0; i < 4; ++i) {
        const auto &c = points.host[w * 32 + 4 * k + i].point;
        const Vec3 p(c.x, c.y, c.z);
        CHECK(speed(k + 1, p) - speed(k, p) > (fast ? -1e-4 : -1e-6));
      }
    }
  }
}

namespace {
struct Part {
  Model model;
  State start;
  std::vector<JointDrive> drives;
  Vec3 spread = Vec3::Zero(); // extra velocity per world
};

struct Errors {
  double momentum = 0, joints = 0, servos = 0, contacts = 0;
  bool saturated = false;
};

// Check a step against the equations of motion on the host, from nothing but
// the states, the reported impulses and the contacts. One copy per type.
Errors certify(const gpu::SceneSimulator &scene, const std::vector<Part> &parts,
               const std::vector<std::vector<State>> &before, const Points &points, int w,
               double dt, const gpu::ContactSolverOptions &o, const Vec3 &gravity) {
  Errors out;
  const auto world = scene.world_reports()[w];
  const int n = points.counts[w];
  REQUIRE(world.contacts == n);
  std::vector<Vec3> rate(n, Vec3::Zero());
  const auto frame = [&](int k) {
    const auto &c = points.host[w * points.capacity + k];
    Mat3 f;
    f.col(0) = Vec3(c.normal.x, c.normal.y, c.normal.z).normalized();
    f.col(1) = (std::abs(f(2, 0)) < .9 ? Vec3{0, 0, 1} : Vec3{0, 1, 0}).cross(f.col(0)).normalized();
    f.col(2) = f.col(0).cross(f.col(1));
    return f;
  };
  for (std::size_t t = 0; t < parts.size(); ++t) {
    const auto &m = parts[t].model;
    const auto &s = before[t][w];
    const auto after = scene.states(int(t))[w];
    const auto report = scene.contact_reports(int(t))[w];
    const auto hard = maximal::assemble_constraints(m, s);
    const Eigen::VectorXd v = maximal::velocities(m, after), v0 = maximal::velocities(m, s);
    Eigen::VectorXd momentum = v - v0;
    for (const auto &b : m.bodies) {
      if (b.dynamic()) {
        const int i = b.velocity_offset;
        const Vec3 omega = v0.segment<3>(i);
        momentum.segment<3>(i) = b.inertia * momentum.segment<3>(i) +
                                 dt * omega.cross(b.inertia * omega);
        momentum.segment<3>(i + 3) = b.mass * (momentum.segment<3>(i + 3) - dt * gravity);
      }
    }
    int row = 0, from = 0;
    const Eigen::VectorXd gap = hard.jacobian * v + o.joint_baumgarte / dt * hard.residual;
    for (std::size_t j = 0; j < m.joints.size(); ++j) {
      const auto &joint = m.joints[j];
      const int rows = maximal::JointConstraints(joint.type).rows();
      momentum -= hard.jacobian.middleRows(from, rows).transpose() *
                  Eigen::Map<const Eigen::VectorXd>(report.impulses + row, rows);
      out.joints = std::max(out.joints, gap.segment(from, rows).lpNorm<Eigen::Infinity>());
      from += rows;
      row += rows;
      for (const auto &d : parts[t].drives) {
        if (d.joint != int(j)) continue;
        const double p = report.impulses[row++];
        const auto &a = s.bodies[joint.a], &b = s.bodies[joint.b];
        const Eigen::Quaterniond qa = a.pose.orientation * joint.frame_a.orientation;
        const Eigen::Quaterniond qb = b.pose.orientation * joint.frame_b.orientation;
        const Vec3 axis = qa * Vec3::UnitZ();
        Eigen::RowVectorXd jac = Eigen::RowVectorXd::Zero(m.nv);
        const int ia = m.bodies[joint.a].velocity_offset, ib = m.bodies[joint.b].velocity_offset;
        double q;
        if (joint.type == JointType::Revolute) {
          const Eigen::Quaterniond turn = qa.conjugate() * qb;
          q = 2 * std::atan2(turn.z(), turn.w());
          if (ia >= 0) jac.segment<3>(ia) = -(a.pose.orientation.conjugate() * axis).transpose();
          if (ib >= 0) jac.segment<3>(ib) = (b.pose.orientation.conjugate() * axis).transpose();
        } else {
          const Vec3 pa = a.pose.position + a.pose.orientation * (joint.frame_a.position - m.bodies[joint.a].com);
          const Vec3 arm = b.pose.orientation * (joint.frame_b.position - m.bodies[joint.b].com);
          const Vec3 pb = b.pose.position + arm;
          q = axis.dot(pb - pa);
          if (ia >= 0) {
            jac.segment<3>(ia + 3) = -axis.transpose();
            jac.segment<3>(ia) = (a.pose.orientation.conjugate() * axis.cross(pb - a.pose.position)).transpose();
          }
          if (ib >= 0) {
            jac.segment<3>(ib + 3) = axis.transpose();
            jac.segment<3>(ib) = (b.pose.orientation.conjugate() * arm.cross(axis)).transpose();
          }
        }
        momentum -= jac.transpose() * p;
        const double qd = jac.dot(v), limit = dt * d.effort_limit;
        double error = q + dt * qd - d.target;
        if (joint.type == JointType::Revolute) error = std::remainder(error, 2 * std::numbers::pi);
        const double asked = -dt * (d.stiffness * error + d.damping * qd);
        const double given = std::clamp(asked, -limit, limit) - d.armature * (qd - jac.dot(v0));
        out.saturated |= std::abs(asked) > limit;
        // In units of joint speed, like the solver's residual.
        const double stiff = std::abs(asked) > limit ? std::max(d.armature, 1e-9)
                                 : dt * (dt * d.stiffness + d.damping) + d.armature;
        out.servos = std::max(out.servos, std::abs(p - given) / std::max(stiff, 1e-3));
      }
    }
    for (int k = 0; k < n; ++k) {
      const auto &c = points.host[w * points.capacity + k];
      const Vec3 at(c.point.x, c.point.y, c.point.z);
      const Vec3 p = frame(k) * Eigen::Map<const Vec3>(world.impulses + 3 * k);
      const int first = scene.body(int(t), 0, 1);
      for (const auto &[id, sign] : {std::pair{c.a, -1.}, std::pair{c.b, 1.}}) {
        const int b = id - first + 1;
        if (b < 1 || b >= int(m.bodies.size())) continue;
        const auto &pose = s.bodies[b].pose;
        const int i = m.bodies[b].velocity_offset;
        const Vec3 arm = at - pose.position;
        momentum.segment<3>(i + 3) -= sign * p;
        momentum.segment<3>(i) -= sign * (pose.orientation.conjugate() * arm.cross(p));
        rate[k] += sign * (v.segment<3>(i + 3) +
                           (pose.orientation * v.segment<3>(i)).cross(arm));
      }
    }
    out.momentum = std::max(out.momentum, momentum.lpNorm<Eigen::Infinity>());
  }
  for (int k = 0; k < n; ++k) {
    const auto &c = points.host[w * points.capacity + k];
    Vec3 u = frame(k).transpose() * rate[k];
    u.x() += (o.contact_baumgarte * std::min(c.gap + o.position_slop, 0.) +
              std::max(c.gap - o.position_slop, 0.)) / dt;
    const Eigen::Map<const Vec3> f(world.impulses + 3 * k);
    out.contacts = std::max(out.contacts, -u.x());
    u.x() += c.friction * u.tail<2>().norm();
    out.contacts = std::max({out.contacts, std::abs(f.dot(u)),
                             f.tail<2>().norm() - c.friction * f.x(), -f.x()});
    if (f.x() > 1e-3 && u.tail<2>().norm() > 1e-3) { // sliding: friction opposes motion
      const Eigen::Vector2d back = -c.friction * f.x() * u.tail<2>().normalized();
      out.contacts = std::max(out.contacts, .1 * (f.tail<2>() - back).norm());
    }
  }
  return out;
}

Mat3 solid(double mass, Vec3 half) {
  const Vec3 s = half.cwiseProduct(half);
  return (mass / 3 * Vec3(s.y() + s.z(), s.x() + s.z(), s.x() + s.y())).asDiagonal();
}

const Eigen::Quaterniond along_x{Eigen::AngleAxisd(std::numbers::pi / 2, Vec3::UnitY())};
const Eigen::Quaterniond along_y{Eigen::AngleAxisd(-std::numbers::pi / 2, Vec3::UnitX())};

// Two sliding fingers on a hanging palm, driven shut around x = 0. The palm
// itself slides up and down.
Part slider_gripper(double finger = .2, double limit = std::numeric_limits<double>::infinity()) {
  ModelBuilder b;
  const int palm = b.add_body("palm", 1, solid(1, {.1, .05, .03}), {Vec3(0, 0, .3)});
  b.add_joint(JointType::Prismatic, 0, palm, {Vec3(0, 0, .3)}, {});
  Part out;
  out.drives.push_back({0, 4000, 200});
  for (int side : {-1, 1}) {
    const int f = b.add_body("finger", finger, solid(finger, {.01, .02, .06}), {Vec3(side * .06, 0, .2)});
    const Eigen::Quaterniond inward{Eigen::AngleAxisd(-side * std::numbers::pi / 2, Vec3::UnitY())};
    b.add_joint(JointType::Prismatic, palm, f, {Vec3(side * .06, 0, -.1), inward}, {Vec3::Zero(), inward});
    out.drives.push_back({side < 0 ? 1 : 2, 2000, 40, .02, 0, 0, limit});
  }
  out.model = b.build();
  out.start = out.model.initial_state;
  return out;
}

// Each finger pad hangs from two parallel cranks: a planar loop of four
// hinges, whose equations repeat each other. One crank of each is driven.
Part parallel_gripper(JointType tip = JointType::Revolute) {
  ModelBuilder b;
  const int palm = b.add_body("palm", 1, solid(1, {.1, .05, .03}), {Vec3(0, 0, .4)});
  b.add_joint(JointType::Fixed, 0, palm, {Vec3(0, 0, .4)}, {});
  Part out;
  int joint = 1;
  for (int side : {-1, 1}) {
    const int pad = b.add_body("pad", .1, solid(.1, {.01, .02, .04}), {Vec3(side * .06, 0, .2)});
    for (int k = 0; k < 2; ++k) {
      const double x = side * (.06 + .03 * k);
      const int crank = b.add_body("crank", .05, solid(.05, {.005, .005, .08}), {Vec3(x, 0, .3)});
      b.add_joint(JointType::Revolute, palm, crank, {Vec3(x, 0, -.02), along_y}, {Vec3(0, 0, .08), along_y});
      b.add_joint(k ? tip : JointType::Revolute, crank, pad, {Vec3(0, 0, -.08), along_y},
                  {Vec3(x - side * .06, 0, .02), along_y});
      if (!k) out.drives.push_back({joint, 200, 4, side * .1});
      joint += 2;
    }
  }
  out.model = b.build();
  out.start = out.model.initial_state;
  return out;
}

// Three legs, each with a hinge, a ball and a ball, carry a floating plate.
Part tripod() {
  ModelBuilder b;
  Part out;
  const int plate = b.add_body("plate", .5, solid(.5, {.1, .1, .01}), {Vec3(0, 0, .3)});
  for (int k = 0; k < 3; ++k) {
    const double angle = 2 * std::numbers::pi * k / 3;
    const Eigen::Quaterniond turn{Eigen::AngleAxisd(angle, Vec3::UnitZ())};
    const int lower = b.add_body("lower", .1, solid(.1, {.01, .01, .08}), {turn * Vec3(.15, 0, .08), turn});
    const int upper = b.add_body("upper", .1, solid(.1, {.01, .01, .07}), {turn * Vec3(.15, 0, .23), turn});
    b.add_joint(JointType::Revolute, 0, lower, {turn * Vec3(.15, 0, 0), turn * along_y}, {Vec3(0, 0, -.08), along_y});
    b.add_joint(JointType::Ball, lower, upper, {Vec3(0, 0, .08)}, {Vec3(0, 0, -.07)});
    b.add_joint(JointType::Ball, upper, plate, {Vec3(0, 0, .07)}, {turn * Vec3(.15, 0, 0)});
    out.drives.push_back({3 * k, 300, 6});
  }
  out.model = b.build();
  out.start = out.model.initial_state;
  return out;
}

Part load(double mass, Vec3 half, Vec3 at) {
  Part out{box(mass, half), {}, {}, {0, 0, -.01}};
  out.start = shifted(out.model, out.model.initial_state, at);
  return out;
}

using Touching = std::function<void(Points &, int, const gpu::SceneSimulator &,
                                    const std::vector<std::vector<State>> &)>;

// Run a scene of one copy per type and certify every step.
void rollout(const std::vector<Part> &parts, const Touching &touch, int steps, double tolerance,
             int exact_most = 0) {
  constexpr int worlds = 4;
  constexpr double dt = .002;
  std::vector<gpu::SceneRobot> robots;
  for (const auto &p : parts) robots.push_back({p.model, 1, 16});
  gpu::SceneSimulator scene(robots, worlds);
  for (std::size_t t = 0; t < parts.size(); ++t) {
    std::vector<State> start(worlds, parts[t].start);
    for (int w = 0; w < worlds; ++w) {
      for (std::size_t b = 1; b < start[w].bodies.size(); ++b) {
        start[w].bodies[b].velocity += w * parts[t].spread;
      }
    }
    scene.set_states(int(t), start);
    if (!parts[t].drives.empty()) scene.set_joint_drives(int(t), parts[t].drives);
  }
  auto options = gpu::SceneSimulator::default_options();
  options.tolerance = options.impulse_tolerance = tolerance;
  const Vec3 gravity{0, 0, -9.81};
  double momentum = 0, joints = 0, servos = 0, contacts = 0;
  int exact = 0, loose = 0;
  for (int k = 0; k < steps; ++k) {
    std::vector<std::vector<State>> before;
    for (std::size_t t = 0; t < parts.size(); ++t) before.push_back(scene.states(int(t)));
    Points points(worlds, 48);
    for (int w = 0; w < worlds; ++w) touch(points, w, scene, before);
    scene.step(dt, points.upload(), options, gravity);
    exact += scene.exact_worlds();
    for (int w = 0; w < worlds; ++w) {
      const auto e = certify(scene, parts, before, points, w, dt, options, gravity);
      momentum = std::max(momentum, e.momentum);
      joints = std::max(joints, e.joints);
      servos = std::max(servos, e.servos);
      // Worlds accepted at the looser tolerance say so.
      if (scene.world_reports()[w].accepted_fallback) {
        ++loose;
        CHECK(e.contacts < 2 * options.fallback_tolerance);
      } else {
        contacts = std::max(contacts, e.contacts);
      }
    }
  }
  CAPTURE(momentum, joints, servos, contacts, exact, loose);
  CHECK(momentum < 1e-7);
  CHECK(joints <= 1.01 * tolerance);
  CHECK(servos < 20 * tolerance);
  CHECK(contacts <= 1.01 * tolerance);
  CHECK(exact <= exact_most);
  CHECK(loose <= steps * worlds / 10);
}

// The corners of a pad on the sides of a box that it faces.
void pinch(Points &points, int w, const gpu::SceneSimulator &scene, int hand, int finger,
           const State &a, int load, const State &b, double half, double side, double reach) {
  const auto &pad = a.bodies[finger].pose;
  const auto &box = b.bodies[1].pose;
  const Vec3 normal = box.orientation * Vec3(-side, 0, 0);
  for (int i = 0; i < 4; ++i) {
    const Vec3 p = pad.position + pad.orientation * Vec3(-side * .01, i % 2 ? .015 : -.015, i / 2 ? reach : -reach);
    const double gap = (box.orientation.conjugate() * (p - box.position)).x() * side - half;
    if (gap < .01) {
      points.add(w, scene.body(hand, 0, finger), scene.body(load, 0, 1), p, normal, gap, .8);
    }
  }
}
} // namespace

TEST_CASE("Scene: mechanisms with sliders, loops and ball joints satisfy the equations of motion",
          "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double tolerance = GENERATE(1e-4, 1e-5, 1e-8);
  const Touching grasp = [](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
    const int left = 2, right = int(s[0][w].bodies.size()) == 4 ? 3 : 5;
    pinch(p, w, scene, 0, left, s[0][w], 1, s[1][w], .05, -1, .03);
    pinch(p, w, scene, 0, right, s[0][w], 1, s[1][w], .05, 1, .03);
  };
  const Touching rest = [](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
    const auto &plate = s[0][w].bodies[1].pose, &box = s[1][w].bodies[1].pose;
    for (int i = 0; i < 4; ++i) {
      const Vec3 at = box.position + box.orientation * Vec3(i % 2 ? .04 : -.04, i / 2 ? .04 : -.04, -.03);
      const Vec3 up = plate.orientation * Vec3::UnitZ();
      p.add(w, scene.body(0, 0, 1), scene.body(1, 0, 1), at, up, up.dot(at - plate.position) - .01, .6);
    }
  };
  SECTION("sliding fingers") {
    rollout({slider_gripper(), load(.5, {.05, .05, .05}, {0, 0, .2})}, grasp, 60, tolerance, 1000);
  }
  SECTION("planar loops with repeated equations") {
    rollout({parallel_gripper(), load(.2, {.05, .05, .05}, {0, 0, .2})}, grasp, 60, tolerance, 1000);
  }
  SECTION("loops closed by ball joints") {
    rollout({parallel_gripper(JointType::Ball), load(.2, {.05, .05, .05}, {0, 0, .2})}, grasp, 60, tolerance, 1000);
  }
  SECTION("parallel platform") {
    rollout({tripod(), load(1, {.05, .05, .03}, {0, 0, .34})}, rest, 60, tolerance, 1000);
  }
}

// Full Gauss-Seidel steps cycle here without end.
TEST_CASE("Scene: robots with limp legs squeeze a sliding box", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double tolerance = GENERATE(1e-4, 1e-5, 1e-8);
  const auto robot = examples::robot_model("anymal_c");
  const auto soles = examples::robot_feet("anymal_c");
  const auto stand = examples::foot_start(robot, soles, false, 0);
  const Touching touch = [&](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
    feet(p, w, robot, s[0][w], soles, scene.body(0, 0, 1));
    feet(p, w, robot, s[1][w], soles, scene.body(1, 0, 1));
    const int left = scene.body(0, 0, 1), right = scene.body(1, 0, 1), box = scene.body(2, 0, 1);
    const Vec3 at = s[2][w].bodies[1].pose.position;
    p.add(w, left, box, at + Vec3(-.2, .02, .01), Vec3::UnitX(), 0, .6);
    p.add(w, box, right, at + Vec3(.2, -.03, 0), Vec3::UnitX(), 0, .6);
    p.add(w, right, box, at + Vec3(.2, .08, -.02), -Vec3::UnitX(), 0, .6);
  };
  Part a{robot, shifted(robot, stand, {-.7, 0, 0}), {}, {.15, 0, 0}};
  Part b{robot, shifted(robot, stand, {.7, 0, 0}), {}, {-.075, 0, 0}};
  auto crate = load(4, {.2, .2, .1}, {0, 0, stand.bodies[1].pose.position.z()});
  rollout({a, b, crate}, touch, 10, tolerance, tolerance < 1e-6 ? 1000 : 0);
}

// Flat patches leave the split of the load open. A pivot about one corner
// also satisfies every equation but would let the load turn.
TEST_CASE("Scene: a light gripper does not let a load turn", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double mass = GENERATE(.1, 1., 10., 100.);
  auto hand = slider_gripper(.01);
  hand.drives[0].stiffness = 1e6 * std::max(1., mass);
  hand.drives[0].damping = 1e4 * std::max(1., mass);
  for (int i : {1, 2}) {
    hand.drives[i].target = .01;
    hand.drives[i].stiffness = 1000 * mass;
    hand.drives[i].damping = 20 * mass;
  }
  const auto box = load(mass, {.05, .05, .05}, {0, 0, .2});
  gpu::SceneSimulator scene({{hand.model, 1, 16}, {box.model, 1, 16}}, 1);
  scene.set_joint_drives(0, hand.drives);
  scene.set_states(1, std::vector{box.start});
  for (int k = 0; k < 250; ++k) {
    const auto h = scene.states(0), b = scene.states(1);
    Points points(1, 16);
    pinch(points, 0, scene, 0, 2, h[0], 1, b[0], .05, -1, .01);
    pinch(points, 0, scene, 0, 3, h[0], 1, b[0], .05, 1, .01);
    scene.step(.002, points.upload());
  }
  const auto end = scene.states(1)[0].bodies[1].pose;
  CAPTURE(mass);
  CHECK(std::abs(end.position.z() - .2) < 2e-4);
  CHECK(end.orientation.angularDistance(Eigen::Quaterniond::Identity()) < 2e-3);
}

TEST_CASE("Scene: large mass ratios", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double ratio = GENERATE(1e1, 1e2, 1e3, 1e4);
  const double tolerance = GENERATE(1e-4, 1e-5);
  CAPTURE(ratio, tolerance);
  SECTION("light fingers hold a heavy box") {
    auto hand = slider_gripper(.01);
    hand.drives[0].stiffness = 1e6;
    hand.drives[0].damping = 1e4;
    for (int i : {1, 2}) hand.drives[i].target = .01 * ratio / 1e2;
    const Touching grasp = [](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
      pinch(p, w, scene, 0, 2, s[0][w], 1, s[1][w], .05, -1, .03);
      pinch(p, w, scene, 0, 3, s[0][w], 1, s[1][w], .05, 1, .03);
    };
    rollout({hand, load(.01 * ratio, {.05, .05, .05}, {0, 0, .2})}, grasp, 40, tolerance, 1000);
  }
  SECTION("a heavy load hangs from a light chain") {
    ModelBuilder b;
    int last = 0;
    for (int i = 0; i < 8; ++i) {
      const int link = b.add_body("link", .01, solid(.01, {.005, .005, .05}), {Vec3(0, 0, 2 - .1 * i - .05)});
      b.add_joint(i % 2 ? JointType::Ball : JointType::Revolute, last, link,
                  {last ? Vec3(0, 0, -.05) : Vec3(0, 0, 2), along_y}, {Vec3(0, 0, .05), along_y});
      last = link;
    }
    const int weight = b.add_body("weight", .01 * ratio, solid(.01 * ratio, {.1, .1, .1}), {Vec3(0, 0, 1.1)});
    b.add_joint(JointType::Ball, last, weight, {Vec3(0, 0, -.05)}, {Vec3(0, 0, .1)});
    Part chain{b.build(), {}, {}};
    chain.start = chain.model.initial_state;
    chain.start.bodies[weight].velocity.x() = .2;
    const Touching side = [=](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
      const auto &a = s[0][w].bodies[weight].pose, &c = s[1][w].bodies[1].pose;
      for (double z : {-.02, .02}) {
        const Vec3 at = a.position + a.orientation * Vec3(.1, 0, z);
        p.add(w, scene.body(0, 0, weight), scene.body(1, 0, 1), at, Vec3::UnitX(), c.position.x() - .05 - at.x(), .5);
      }
    };
    rollout({chain, load(1, {.05, .05, .05}, {.1501, 0, 1.1})}, side, 40, tolerance, 1000);
  }
}

TEST_CASE("Scene: servo effort limits", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double tolerance = GENERATE(1e-4, 1e-8);
  const Touching grasp = [](Points &p, int w, const gpu::SceneSimulator &scene, const auto &s) {
    pinch(p, w, scene, 0, 2, s[0][w], 1, s[1][w], .05, -1, .03);
    pinch(p, w, scene, 0, 3, s[0][w], 1, s[1][w], .05, 1, .03);
  };
  rollout({slider_gripper(.2, 15), load(.5, {.05, .05, .05}, {0, 0, .2})}, grasp, 60, tolerance, 1000);
}

// No velocity leaves both walls. The step must still go ahead.
TEST_CASE("Scene: a part wedged between walls it penetrates stays put", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const double tolerance = GENERATE(1e-3, 1e-4, 1e-5);
  const auto part = load(.05, {.005, .005, .01}, {0, 0, 0});
  gpu::SceneSimulator scene({{part.model, 1, 16}}, 2);
  auto free = part.start;
  free.bodies[1].pose.position.x() = 1;
  scene.set_states(0, std::vector{part.start, free});
  auto options = gpu::SceneSimulator::default_options();
  options.tolerance = options.impulse_tolerance = tolerance;
  options.contact_baumgarte = .2;
  for (int k = 0; k < 50; ++k) {
    Points points(2, 16);
    const Vec3 at = scene.states(0)[0].bodies[1].pose.position;
    for (int side : {-1, 1}) {
      for (int y : {-1, 1}) {
        for (int z : {-1, 1}) {
          points.add(0, 0, 1, at + Vec3(.005 * side, .004 * y, .009 * z), -side * Vec3::UnitX(),
                     side * at.x() * -1 - 1e-4, .5);
        }
      }
    }
    scene.step(.002, points.upload(), options);
    const auto reports = scene.world_reports();
    CHECK(reports[0].accepted_fallback);
    CHECK(!reports[1].accepted_fallback);
  }
  CAPTURE(tolerance);
  CHECK(scene.exact_worlds() == 0);
  CHECK(scene.states(0)[0].bodies[1].pose.position.norm() < 1e-4);
  CHECK(scene.states(0)[0].bodies[1].velocity.norm() < 1e-2);
}

TEST_CASE("Scene: loads, invalid contacts and reports", "[scene]") {
  if (!gpu::cuda_available()) SKIP("No CUDA device");
  const auto part = load(2, {.1, .1, .1}, {0, 0, 1});
  gpu::SceneSimulator scene({{part.model, 2, 4}}, 3);
  scene.set_states(0, std::vector<State>(6, part.start));
  std::vector<Forces> forces(6, Forces(2));
  forces[4][1].force = {4, 0, 0};
  scene.set_forces(0, forces);
  Points none(3, 1);
  scene.step(.01, none.upload(), gpu::SceneSimulator::default_options(), Vec3::Zero());
  const auto moved = scene.states(0);
  CHECK(std::abs(moved[4].bodies[1].velocity.x() - .02) < 1e-12);
  CHECK(moved[3].bodies[1].velocity.norm() == 0);
  Points bad(3, 1);
  bad.add(1, 0, 7, Vec3::Zero(), Vec3::UnitZ(), 0, .5);
  CHECK_THROWS(scene.step(.01, bad.upload()));
  const auto kept = scene.states(0);
  for (int i = 0; i < 6; ++i) CHECK(distance(kept[i], moved[i]) == 0);
}
