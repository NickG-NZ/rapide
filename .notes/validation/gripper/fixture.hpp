#pragma once
#include "rapide/deformable/contact.hpp"
#include "rapide/deformable/shell.hpp"
#include "rapide/maximal/backend.hpp"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::deformable;
using V = Eigen::Vector2d;
using M = Eigen::Matrix2d;
using Q = Eigen::Matrix3Xd;
using Triplets = std::vector<Eigen::Triplet<double>>;
using Sparse = Eigen::SparseMatrix<double>;
constexpr double center = .08, half = .005, skin = .001, initial = .0001,
                 mass = .05;

static Model sliders() {
  ModelBuilder b;
  Vec3 l{.03, .05, .01};
  Mat3 inertia = (mass / 12) * (l.squaredNorm() * Mat3::Identity() -
                                l.cwiseProduct(l).asDiagonal().toDenseMatrix());
  for (int s : {1, -1}) {
    Pose mount{{center, 0, s * (half + skin + initial)}};
    auto j = b.add_body(s == 1 ? "top" : "bottom", mass, inertia, mount);
    b.add_joint(JointType::Prismatic, 0, j, mount);
  }
  return b.build();
}

// C2 regularized Coulomb dissipation. Below eps the magnitude is
// mu*N*(2*r/eps-(r/eps)^2). Above eps the magnitude is exactly mu*N.
struct Friction {
  double e;
  V g;
  M h;

  Friction(V d, double limit, double eps) {
    double r = d.norm();
    if (r < eps) {
      e = limit * r * r / eps * (1 - r / (3 * eps));
      double a = limit * (2 - r / eps) / eps;
      g = a * d;
      h = a * M::Identity();
      if (r > 0) {
        h -= limit / (eps * eps * r) * (d * d.transpose());
      }
    } else {
      e = limit * (r - eps / 3);
      g = limit * d / r;
      h = limit / r * (M::Identity() - d * d.transpose() / (r * r));
    }
  }
};

static TriangleMesh grid(int r) {
  auto m = rectangle_sheet(.12, .04, 12 * r, 4 * r);
  m.vertices.row(1).array() -= .02;
  return m;
}

static ShellMaterial material(bool oxford) {
  if (!oxford) {
    return {.9, 0, 0, 0};
  }
  constexpr double E = 2904.55425, nu = .3;
  return ShellMaterial{1.76818, E / (2 * (1 + nu)), E * nu / (1 - nu * nu),
                       4.77659e-5}
      .with_shear_modulus(E);
}
