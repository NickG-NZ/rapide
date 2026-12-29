// Replay one or two measured rod edges. No measured cloth positions enter the
// solver. See run.py for the GAUGE geometry, mapping and error metrics.
#include "rapide/deformable/simulator.hpp"
#include <array>
#include <iomanip>
#include <iostream>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

namespace {

// Each pair runs across the sheet in increasing material y.
using Boundary = std::array<Vec3, 4>;

Boundary read_boundary(int sides) {
  Boundary rods{Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero()};
  for (int i = 0; i < 2 * sides; ++i) {
    auto &p = rods[i];
    if (!(std::cin >> p.x() >> p.y() >> p.z()) || !p.allFinite()) {
      throw std::runtime_error("Invalid rod coordinates");
    }
  }
  return rods;
}

Vec3 edge(const Boundary &rods, int side, double v) {
  return (1 - v) * rods[2 * side] + v * rods[2 * side + 1];
}

void replay(int sides, int n, int substeps, int frames, double fps,
            ShellMaterial material, const AirDrag &air) {
  const bool bending = sides == 2;
  const int nx = bending ? n : 10 * (n / 8);
  const auto mesh = rectangle_sheet(bending ? .4 : .5, .4, nx, n);
  const auto index = [nx](int i, int j) { return j * (nx + 1) + i; };
  auto rods = read_boundary(sides);
  Eigen::Matrix3Xd initial = mesh.vertices;
  for (int j = 0; j <= n; ++j) {
    const Vec3 left = edge(rods, 0, double(j) / n);
    const Vec3 right = bending ? edge(rods, 1, double(j) / n)
                               : left - Vec3{0, 0, .5};
    for (int i = 0; i <= nx; ++i) {
      const double u = double(i) / nx;
      initial.col(index(i, j)) = (1 - u) * left + u * right;
      // Seed the downward branch of the static solve when the span is slack.
      if (bending) {
        initial(2, index(i, j)) -= .08 * u * (1 - u);
      }
    }
  }
  ShellOptions options;
  options.max_newton_iterations = 300;
  options.air_drag = air;
  // In the flat pattern x runs along the sheet and y along each rod.
  ShellSimulator sim(material.orthotropic ? Shell(mesh, material, Vec3::UnitX())
                                          : Shell(mesh, material),
                     initial, options);
  for (int j = 0; j <= n; ++j) {
    sim.pin(index(0, j));
    if (bending) {
      sim.pin(index(nx, j));
    }
  }
  sim.solve_static();
  std::cout << std::setprecision(16);
  for (int frame = 0; frame < frames; ++frame) {
    if (frame > 0) {
      const auto next = read_boundary(sides);
      for (int k = 1; k <= substeps; ++k) {
        const double t = double(k) / substeps;
        for (int j = 0; j <= n; ++j) {
          const double v = double(j) / n;
          for (int side = 0; side < sides; ++side) {
            const Vec3 target = (1 - t) * edge(rods, side, v) +
                                t * edge(next, side, v);
            sim.pin(index(side * nx, j), target);
          }
        }
        sim.step(1 / (fps * substeps));
      }
      rods = next;
    }
    // The marker pitch is 50 mm in both experiments.
    const auto emit = [&](int i, int j) {
      const Vec3 p = sim.positions().col(index(i * (n / 8), j * (n / 8)));
      std::cout << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
    };
    if (bending) {
      for (int j : {0, 8}) {
        for (int i = 1; i < 8; ++i) {
          emit(i, j);
        }
      }
    } else {
      for (int i = 1; i < 10; ++i) {
        for (int j = 1; j < 8; ++j) {
          emit(i, j);
        }
      }
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    int sides, n, substeps, frames;
    double fps;
    AirDrag air;
    ShellMaterial material;
    if (argc >= 3 && argc <= 5) {
      air.added_mass_ratio = std::stod(argv[1]);
      air.normal_damping_rate = std::stod(argv[2]);
      if (argc >= 4) {
        material.membrane_damping_time = std::stod(argv[3]);
      }
    } else if (argc != 1) {
      throw std::invalid_argument(
          "Usage: gauge_cloth [added_mass_ratio normal_damping_rate "
          "[membrane_damping_time [shear_modulus]]]");
    }
    if (!(std::cin >> sides >> n >> substeps >> frames >> fps >>
          material.area_density >> material.stretch_mu >>
          material.stretch_lambda >> material.bending_stiffness >>
          air.coefficient) ||
        (sides != 1 && sides != 2) || n < 8 || n > 256 || n % 8 ||
        substeps < 1 || frames < 1 || !(fps > 0)) {
      throw std::runtime_error("Invalid GAUGE replay parameters");
    }
    if (argc == 5) {
      material = material.with_shear_modulus(std::stod(argv[4]));
    }
    replay(sides, n, substeps, frames, fps, material, air);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
