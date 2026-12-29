// Contact-driven manipulation replays. Write CSV poses to stdout.
// Usage: manipulation pan > pan.csv  or  manipulation plug > plug.csv
#include "examples/models/policy.hpp"
#include "rapide/simulator.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace rapide;

namespace {
constexpr double pi = std::numbers::pi;

double ramp(double t, double begin, double end) {
  double u = std::clamp((t - begin) / (end - begin), 0., 1.);
  return u * u * u * (10 + u * (-15 + 6 * u));
}

void record(const Simulator &sim) {
  if (sim.time() == 0) {
    std::cout << "time";
    for (size_t i = 1; i < sim.model().bodies.size(); ++i) {
      for (auto suffix : {"x", "y", "z", "qx", "qy", "qz", "qw"}) {
        std::cout << ',' << sim.model().bodies[i].name << '_' << suffix;
      }
    }
    std::cout << '\n';
  }
  std::cout << sim.time();
  for (size_t i = 1; i < sim.model().bodies.size(); ++i) {
    const auto &q = sim.state().bodies[i].pose.orientation;
    const auto p = world_point(sim.model(), sim.state(), i, Vec3::Zero());
    std::cout << ',' << p.x() << ',' << p.y() << ',' << p.z() << ',' << q.x()
              << ',' << q.y() << ',' << q.z() << ',' << q.w();
  }
  std::cout << '\n';
}

SolverOptions options() {
  SolverOptions o;
  o.stabilization = ConstraintStabilization::Baumgarte;
  o.baumgarte_contact_factor = .2;
  o.contact_margin = .0006;
  o.contact_tolerance = 1e-8;
  o.friction_tolerance = 1e-6;
  return o;
}

constexpr double handleX = .485, handleZ = .062, halfWidth = .017;

// Planar inverse kinematics for a downward-facing FR3 hand. The fixture
// includes a -1.5 rad offset at joint four. The last .10365 m is the
// distance from the palm to the center of the two fingertip pads.
std::array<double, 7> reach(double x, double z) {
  x -= .088;
  z -= .333 - .107 - .10365;
  const double a = std::hypot(.316, .0825), b = std::hypot(.384, .0825);
  const double bend = std::acos((x * x + z * z - a * a - b * b) / (2 * a * b));
  const double q2 = std::atan2(x, z) -
                    std::atan2(b * std::sin(bend), a + b * std::cos(bend)) -
                    std::atan2(.0825, .316);
  const double q4 = -bend - std::atan2(.0825, .316) - std::atan2(.0825, .384);
  return {0, q2, 0, q4 + 1.5, 0, q2 - q4, pi / 4};
}

void pan() {
  constexpr double dt = .001;
  const auto arm = examples::robot_model("fr3");
  const auto start = examples::posed(arm, reach(handleX, .22));
  ModelBuilder builder;
  for (size_t i = 1; i < arm.bodies.size(); ++i) {
    const auto &b = arm.bodies[i];
    builder.add_body(b.name, b.mass, b.inertia,
                     {world_point(arm, start, i, Vec3::Zero()),
                      start.bodies[i].pose.orientation},
                     b.com);
  }
  for (const auto &j : arm.joints) {
    builder.add_joint(j.type, j.a, j.b, j.frame_a, j.frame_b);
  }
  // Joint 7 ends at the wrist. Include the palm's mass in the arm solve.
  const auto handQ = rotation_increment(Vec3{pi, 0, 0});
  const Vec3 palm{handleX, 0, .22 + .10365};
  const int hand =
      builder.add_body("hand", .6544, Vec3{.00186, .0003, .00174}.asDiagonal(),
                       {palm, handQ}, {0, .012, .021});
  builder.add_joint(JointType::Fixed, 7, hand,
                    {{0, 0, .107}, rotation_increment(Vec3{0, 0, -pi / 4})});
  // Split each compliant finger pad into two sliding halves so the
  // normal load is distributed along the handle.
  std::array<int, 4> jaws, drives;
  for (int i = 0; i < 4; ++i) {
    const double side = i < 2 ? 1. : -1.;
    const auto axis = rotation_increment(Vec3{side * pi / 2, 0, 0});
    jaws[i] = builder.add_body("pad" + std::to_string(i), .01455,
                               Vec3{4.25e-6, 4.27e-6, .89e-6}.asDiagonal(),
                               {palm + Vec3{0, side * .04, -.0584}, handQ},
                               {0, -side * .015, .022});
    drives[i] = builder.add_joint(JointType::Prismatic, hand, jaws[i],
                                  {{0, 0, .0584}, axis}, {Vec3::Zero(), axis});
  }
  // A small skillet with its local origin on the handle. It has no joint
  // to the hand. Only friction at the opposing pads can lift its weight.
  const int load =
      builder.add_body("pan", .32, Vec3{.001, .0029, .0037}.asDiagonal(),
                       {{handleX, 0, handleZ}}, {.138, 0, -.033});
  Simulator sim(builder.build(), Backend::ABA, options());
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> contacts;
    for (double x : {.115, .235}) {
      for (double y : {-.06, .06}) {
        Vec3 p = world_point(m, s, load, {x, y, -handleZ});
        if (p.z() <= margin) {
          contacts.push_back({0, load, p, Vec3::UnitZ(), p.z(), .55});
        }
      }
    }
    const auto &q = s.bodies[load].pose.orientation;
    const Vec3 origin = world_point(m, s, load, Vec3::Zero());
    for (int i = 0; i < 4; ++i) {
      double side = i < 2 ? 1. : -1.;
      double x = i % 2 == 0 ? -.008 : .008;
      const Vec3 p = world_point(m, s, jaws[i], {x, 0, .04525});
      const Vec3 local = q.conjugate() * (p - origin);
      const double gap = side * local.y() - halfWidth;
      if (std::abs(local.x()) < .06 && std::abs(local.z()) < .012 &&
          gap <= margin) {
        contacts.push_back({load, jaws[i], p, q * Vec3{0, side, 0}, gap, 1.});
      }
    }
    return contacts;
  });
  auto forces = zero_forces(sim.model());
  // Feed forward the weight of the arm and gripper only.
  for (int i = 1; i < load; i++) {
    forces[i].force = -sim.model().bodies[i].mass * sim.gravity;
  }
  double height = 0;
  const Vec3 sole{.175, 0, -handleZ};
  for (int k = 0; k < 3600; ++k) {
    double t = k * dt;
    const double lifted = ramp(t, .92, 1.68) - ramp(t, 1.98, 2.74);
    const double lowered = ramp(t, 0, .54) - ramp(t, 3.06, 3.6);
    const auto q = reach(handleX - .05 * lifted,
                         .22 + (handleZ - .22) * lowered + .237 * lifted);
    const double grip = ramp(t, .56, .89) - ramp(t, 2.76, 3.04);
    for (int j = 0; j < 7; ++j) {
      sim.set_joint_drive(j, 16000, 200, q[j], 0, .03);
    }
    for (auto j : drives) {
      sim.set_joint_drive(j, 2100, 9, .04 - .038 * grip, 0, .002);
    }
    if (k % 10 == 0) {
      record(sim);
    }
    sim.step(dt, forces);
    const Vec3 bottom = world_point(sim.model(), sim.state(), load, sole);
    height = std::max(height, bottom.z());
    if (t > 1.70 && t < 1.98 && std::abs(bottom.z() - .237) > .005) {
      throw std::runtime_error("Lost grip");
    }
  }
  const Vec3 rest = world_point(sim.model(), sim.state(), load, sole);
  if ((rest - Vec3{handleX + sole.x(), 0, 0}).norm() > .002) {
    throw std::runtime_error("Pan did not settle back on the work surface");
  }
  std::cerr << "Peak lift (m) " << height << '\n';
}

// A simplified Ethernet plug guided into a chamfered socket. The origin is
// the center of the plug's leading face. The cable and latch are excluded
// from the contact model. Distances are in meters.
void plug() {
  constexpr double dt = .00025;
  constexpr double depth = .012, clearance = .00015, lead = .0018, slope = .55;
  constexpr double width = .0058, height = .00325;
  constexpr double offset = .0006;
  const Vec3 com{-.013, 0, 0};
  const auto target = [](double t) {
    const double aligned = ramp(t, 0, .66) - ramp(t, 2.54, 3.2);
    const double push = ramp(t, .55, 1.57) - ramp(t, 1.90, 2.65);
    return Vec3{-.019 + .006 * aligned + .026 * push,
                offset + .005 * (1 - aligned), .005 * (1 - aligned)};
  };
  ModelBuilder builder;
  const int id = builder.add_body(
      "plug", .024, Vec3{.6e-6, 2.2e-6, 2.2e-6}.asDiagonal(), {target(0)}, com);
  auto o = options();
  o.contact_margin = .0001;
  Simulator sim(builder.build(), Backend::ABA, o);
  // Each side has a sloped lead-in, then a parallel wall. The back of
  // the port stops the nose even though the drive commands 1 mm overtravel.
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> contacts;
    for (double x : {0., -.010}) {
      for (double y : {-width, width}) {
        for (double z : {-height, height}) {
          const Vec3 p = world_point(m, s, id, {x, y, z});
          if (p.x() < -margin) {
            continue;
          }
          auto add = [&](Vec3 normal, double gap) {
            double length = normal.norm();
            if (gap <= margin * length) {
              contacts.push_back(
                  {0, id, p, normal / length, gap / length, .18});
            }
          };
          add(-Vec3::UnitX(), depth - p.x());
          double bevel = p.x() < lead ? slope : 0.;
          double extra = bevel * (lead - p.x()) + clearance;
          add({-bevel, y > 0 ? -1. : 1., 0},
              width + extra - std::copysign(1., y) * p.y());
          add({-bevel, 0, z > 0 ? -1. : 1.},
              height + extra - std::copysign(1., z) * p.z());
        }
      }
    }
    return contacts;
  });
  double travel = 0;
  bool guided = false;
  for (int k = 0; k < 12800; k++) {
    double t = k * dt;
    const auto &b = sim.state().bodies[id];
    const auto &q = b.pose.orientation;
    // Compliant insertion drive with gravity compensation. All six
    // degrees of freedom can deflect under the contact impulses.
    auto forces = zero_forces(sim.model());
    forces[id].force = 1000 * (target(t) + com - b.pose.position) -
                       8 * b.velocity - .024 * sim.gravity;
    forces[id].torque = q * (-1.4 * q.vec() - .0014 * b.omega);
    if (k % 40 == 0) {
      record(sim);
    }
    sim.step(dt, forces);
    const Vec3 tip = world_point(sim.model(), sim.state(), id, Vec3::Zero());
    if (tip.x() > 0 && tip.x() < lead &&
        sim.report().contact.impulses.squaredNorm() > 0) {
      guided = true;
    }
    travel = std::max(travel, tip.x());
    if (t > 1.6 && t < 1.9 &&
        (std::abs(tip.x() - depth) > .00005 ||
         std::abs(tip.y()) > clearance + .00001)) {
      throw std::runtime_error("Plug failed to stay seated");
    }
  }
  const Vec3 end = world_point(sim.model(), sim.state(), id, Vec3::Zero());
  if (!guided || travel > depth + .00005 || (end - target(0)).norm() > .0001) {
    throw std::runtime_error("Plug failed to follow the guide and withdraw");
  }
  std::cerr << "Insertion depth (m) " << travel << '\n';
}
} // namespace

int main(int argc, char **argv) try {
  std::cout << std::setprecision(11);
  if (argc == 2 && std::string_view(argv[1]) == "pan") {
    pan();
  } else if (argc == 2 && std::string_view(argv[1]) == "plug") {
    plug();
  } else {
    std::cerr << "Usage: manipulation pan|plug\n";
    return 2;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
