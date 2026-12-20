#include "examples/models/robots.hpp"
#include "rapide/aba/dynamics.hpp"
#include "rapide/aba/kinematics.hpp"
#include <array>
#include <fstream>

using namespace rapide;
using Coordinates = aba::JointState<double>;
using X = SE3<double>;

Coordinates add(const Coordinates &a, const Coordinates &b, double h) {
  return {a.q + h * b.q, a.v + h * b.v};
}

int main() {
  const auto model = examples::robot_model("fr3");
  const auto transform = [](const Pose &p) -> X {
    return {p.orientation.toRotationMatrix(), p.position};
  };
  aba::TreeBuilder<double> builder;
  std::vector<X> frames{X::Identity()};
  for (const auto &j : model.joints) {
    const auto &b = model.bodies[j.b];
    const auto child = transform(j.frame_b);
    const auto mount = frames.at(j.a).inverse() * transform(j.frame_a);
    const Vec3 com = child.R.transpose() * (b.com - child.p);
    const Mat3 inertia = child.R.transpose() * b.inertia * child.R;
    builder.add_body(aba::SpatialBody<double>::with_inertia(b.name, b.mass, com, inertia),
                     RevoluteJoint<double>{Vec3::UnitZ()}, j.a, mount);
    frames.push_back(child);
  }
  const auto tree = builder.build();
  const Eigen::VectorXd torques = Eigen::VectorXd::Zero(7);
  const std::vector<Wrench<double>> forces(8, Wrench<double>::Zero());
  auto derivative = [&](const Coordinates &q) -> Coordinates {
    return {q.v, aba::forward_dynamics(tree, q, torques, forces)};
  };
  for (int n : {4, 8, 16}) {
    std::ofstream out("rk" + std::to_string(n) + ".bin", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const double h = .001 / n;
    std::array<Coordinates, 8> states;
    for (int w = 0; w < 8; ++w) {
      auto &s = states[w];
      s = tree.zero_state();
      for (int j = 1; j <= 7; ++j) {
        s.v[j - 1] = .12 * ((j * 3 + w) % 9 - 4);
      }
    }
    for (int ms = 0; ms <= 1000; ++ms) {
      for (auto &s : states) {
        for (int k = 0; ms && k < n; ++k) {
          const auto a = derivative(s);
          const auto b = derivative(add(s, a, h / 2));
          const auto c = derivative(add(s, b, h / 2));
          const auto d = derivative(add(s, c, h));
          s.q += (h / 6) * (a.q + 2 * (b.q + c.q) + d.q);
          s.v += (h / 6) * (a.v + 2 * (b.v + c.v) + d.v);
        }
        const auto fk = aba::forward_kinematics(tree, s);
        for (int i = 1; i <= 7; ++i) {
          const auto pose = fk.X_world[i] * frames[i].inverse();
          const auto &p = pose.p;
          const Eigen::Quaterniond q(pose.R);
          const double x[] = {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()};
          out.write(reinterpret_cast<const char *>(x), sizeof(x));
        }
      }
    }
  }
}
