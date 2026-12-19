// Frictionless Oxford probe replay, using the existing shell contact solver.
// Inputs are the nominal frame and marker coordinates and recorded probe poses.
#include "rapide/deformable/simulator.hpp"
#include <array>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace rapide;
using namespace rapide::deformable;

namespace {
constexpr int cells = 8;
constexpr int rim = 8;
using Tip = std::array<Vec3, rim + 1>;

Vec3 read_point() {
  Vec3 p;
  if (!(std::cin >> p.x() >> p.y() >> p.z()) || !p.allFinite()) {
    throw std::runtime_error("Invalid input point");
  }
  return p;
}

Tip read_tip() {
  Tip points;
  for (auto &p : points) {
    p = read_point();
  }
  return points;
}

void replay(int argc, char **argv) {
  int frames, substeps;
  ShellMaterial mat;
  ShellOptions options;
  if (!(std::cin >> frames >> substeps >> mat.area_density >> mat.stretch_mu >>
        mat.stretch_lambda >> mat.bending_stiffness >>
        options.air_drag.added_mass_ratio >>
        options.air_drag.normal_damping_rate >> mat.membrane_damping_time) ||
      frames < 1 || substeps < 1) {
    throw std::runtime_error("Invalid settings");
  }
  const Vec3 center = read_point();
  auto tip = read_tip();
  auto mesh = rectangle_sheet(.4, .4, cells, cells);
  const int first = mesh.vertex_count();
  for (int i = 0; i < first; ++i) {
    const Vec3 v = mesh.vertices.col(i);
    mesh.vertices.col(i) = center + Vec3(0, v.x() - .2, v.y() - .2);
  }
  // The tool end is a separate rigidly prescribed disk. The side wall
  // extends away from the cloth and is omitted.
  mesh.vertices.conservativeResize(3, first + rim + 1);
  for (int i = 0; i <= rim; ++i) {
    mesh.vertices.col(first + i) = tip[i];
  }
  for (int i = 0; i < rim; ++i) {
    mesh.triangles.push_back({first, first + 1 + i, first + 1 + (i + 1) % rim});
  }
  auto x = mesh.vertices;
  // Start clear of the tip even when the recording starts under load.
  // Only the static equilibrium is used for the first scored frame.
  for (int j = 1; j < cells; ++j) {
    for (int i = 1; i < cells; ++i) {
      const int a = j * (cells + 1) + i;
      x(0, a) += .005 * (1 - std::abs(i - 4) / 4.) * (1 - std::abs(j - 4) / 4.);
    }
  }
  options.air_drag.coefficient = 4.8;
  options.max_newton_iterations = 300;
  options.contact_distance = .0006;
  options.contact_stiffness = 1000;
  if (argc == 2) {
    mat = mat.with_shear_modulus(std::stod(argv[1]));
  } else if (argc != 1) {
    throw std::invalid_argument("Usage: probe [shear_modulus]");
  }
  ShellSimulator sim(mat.orthotropic ? Shell(mesh, mat, Vec3::UnitY())
                                     : Shell(mesh, mat),
                     x, options);
  for (int j = 0; j <= cells; ++j) {
    for (int i = 0; i <= cells; ++i) {
      if (!i || !j || i == cells || j == cells) {
        sim.pin(j * (cells + 1) + i);
      }
    }
  }
  for (int i = 0; i <= rim; ++i) {
    sim.pin(first + i);
  }
  sim.solve_static();
  std::cout << std::setprecision(16);
  int splits = 0;
  for (int t = 0; t < frames; ++t) {
    if (t > 0) {
      const auto next = read_tip();
      auto advance = [&](auto &self, double a, double b, int depth) -> void {
        for (int i = 0; i <= rim; ++i) {
          sim.pin(first + i, (1 - b) * tip[i] + b * next[i]);
        }
        try {
          sim.step((b - a) / 30);
        } catch (const std::runtime_error &e) {
          // The pin-only CCD check precedes the Newton solve. Subdivide
          // that time interval if the probe would cross the current sheet.
          if (std::string(e.what()) != "Pin motion would cause self-intersection" ||
              depth >= 8) {
            throw;
          }
          ++splits;
          const double mid = (a + b) / 2;
          self(self, a, mid, depth + 1);
          self(self, mid, b, depth + 1);
        }
      };
      for (int s = 0; s < substeps; ++s) {
        advance(advance, double(s) / substeps, double(s + 1) / substeps, 0);
      }
      tip = next;
    }
    const auto &p = sim.positions();
    for (int j = 1; j < cells; ++j) {
      for (int i = 1; i < cells; ++i) {
        if (i % 2 == j % 2) {
          const Vec3 v = p.col(j * (cells + 1) + i);
          std::cout << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
        }
      }
    }
  }
  std::cerr << splits << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    replay(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
