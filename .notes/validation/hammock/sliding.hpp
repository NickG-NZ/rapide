#pragma once
#include "../gripper/fixture.hpp"

namespace rapide::deformable {
// Freeze material points, tangent plane and normal barrier force for one
// timestep. Reuse the gripper's smooth Coulomb potential on relative slip.
class Sliding {
  struct Pair {
    std::array<int, 4> v;
    Eigen::Vector4d weights;
    Eigen::Matrix<double, 3, 2> tangent;
    double limit;
  };

  std::vector<Pair> lag;
  double eps = 0;

public:
  void prepare(const SelfContact &contact, const Q &x, double dt, double gap,
               double stiffness, double mu) {
    lag.clear();
    eps = .01 * dt;
    if (mu == 0) {
      return;
    }
    for (const auto &p : contact.candidates(x, x, gap)) {
      const auto pos = SelfContact::gather(x, p);
      if (squared_distance(p.kind, pos) >= gap * gap) {
        continue;
      }
      const Jet d2 = squared_distance_jet(p.kind, pos);
      const double d = std::sqrt(d2.v);
      // Each 3-vector in the distance gradient is the normal times
      // the signed barycentric weight of the vertex on its primitive.
      const Eigen::Matrix<double, 3, 4> g =
          Eigen::Map<const Eigen::Matrix<double, 3, 4>>(d2.g.data()) / (2 * d);
      Eigen::Index i;
      g.colwise().squaredNorm().maxCoeff(&i);
      const Vec3 normal = g.col(i).normalized();
      Pair f;
      f.v = p.vertices;
      f.weights = g.transpose() * normal;
      if (std::abs(f.weights.sum()) > 1e-8 ||
          std::abs(f.weights.lpNorm<1>() - 2) > 1e-8 ||
          (g - normal * f.weights.transpose()).norm() > 1e-8) {
        throw std::runtime_error("Invalid barycentric friction weights");
      }
      f.tangent.col(0) = normal.unitOrthogonal();
      f.tangent.col(1) = normal.cross(f.tangent.col(0));
      f.limit = -mu * 2 * d * stiffness / (gap * gap) *
                barrier(d2.v, gap * gap).first;
      lag.push_back(f);
    }
  }

  double eval(const Q &x, const Q &y, Q *grad = nullptr,
              Triplets *H = nullptr) const {
    double energy = 0;
    for (const Pair &p : lag) {
      Vec3 du = Vec3::Zero();
      for (int i = 0; i < 4; ++i) {
        du += p.weights[i] * (y.col(p.v[i]) - x.col(p.v[i]));
      }
      const Friction f(p.tangent.transpose() * du, p.limit, eps);
      energy += f.e;
      if (!grad) {
        continue;
      }
      const Vec3 g = p.tangent * f.g;
      for (int i = 0; i < 4; ++i) {
        grad->col(p.v[i]) += p.weights[i] * g;
      }
      if (!H) {
        continue;
      }
      const Mat3 k = p.tangent * f.h * p.tangent.transpose();
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          double w = p.weights[i] * p.weights[j];
          if (w == 0) {
            continue;
          }
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              H->emplace_back(3 * p.v[i] + a, 3 * p.v[j] + b, w * k(a, b));
            }
          }
        }
      }
    }
    return energy;
  }
};
} // namespace rapide::deformable
