// Sweeps and time for patch block descent to reach a residual force, from
// one state on the converged Newton trajectory of a sheet hanging from two
// corners (released flat, state after 1 s, dt 1/60).
// Usage: cloth_patches spacing radius overlap rho [tolerance=1e-5]
//                      [max_sweeps=5000] [newton_iterations=1]
//   radius 0 is per-vertex block descent.
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <cstdio>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: cloth_patches spacing radius overlap rho "
                         "[tolerance] [max_sweeps] [newton_iterations]\n");
    return 2;
  }
  const double spacing = std::stod(argv[1]);
  const int radius = std::stoi(argv[2]), overlap = std::stoi(argv[3]);
  const double rho = std::stod(argv[4]);
  const double tolerance = argc > 5 ? std::stod(argv[5]) : 1e-5;
  const int max_sweeps = argc > 6 ? std::stoi(argv[6]) : 5000;
  const int newton_iterations = argc > 7 ? std::stoi(argv[7]) : 1;
  const double dt = 1. / 60;
  const auto mesh = equilateral_sheet(.6, .6, spacing);
  const ShellMaterial cloth{.15, 2000, 500, 2e-5};
  const double top = mesh.vertices.row(1).maxCoeff();
  int a = -1, b = -1;
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    if (mesh.vertices(1, i) == top) {
      if (a < 0 || mesh.vertices(0, i) < mesh.vertices(0, a)) a = i;
      if (b < 0 || mesh.vertices(0, i) > mesh.vertices(0, b)) b = i;
    }
  }
  ShellOptions reference;
  reference.velocity_tolerance = 1e-5;
  reference.require_convergence = false;
  ShellSimulator newton(Shell(mesh, cloth), mesh.vertices, reference);
  newton.pin(a);
  newton.pin(b);
  for (int k = 0; k < 60; ++k) {
    newton.step(dt);
  }
  ShellOptions options;
  options.solver = ShellSolver::BlockDescent;
  options.patch_radius = radius;
  options.patch_overlap = overlap;
  options.patch_newton_iterations = newton_iterations;
  options.chebyshev_rho = rho;
  options.force_tolerance = tolerance;
  options.velocity_tolerance = 1e-14;
  options.max_block_iterations = max_sweeps;
  options.require_convergence = false;
  ShellSimulator sim(Shell(mesh, cloth), newton.positions(), options);
  sim.set_velocities(newton.velocities());
  sim.pin(a);
  sim.pin(b);
  int patches = mesh.vertex_count(), colors = 0;
  double mean = 1;
  if (radius > 0) {
    const auto set = make_patches(sim.shell(), radius, overlap);
    patches = static_cast<int>(set.patches.size());
    colors = static_cast<int>(set.colors.size());
    double sum = 0;
    for (const auto &p : set.patches) {
      sum += static_cast<double>(p.vertices.size());
    }
    mean = sum / patches;
  } else {
    colors = static_cast<int>(sim.shell().colors().size());
  }
  const auto start = std::chrono::steady_clock::now();
  const auto report = sim.step(dt);
  const double ms = 1e3 * std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - start)
                              .count();
  std::printf("%5d verts  r%d o%d rho %-6g | %4d patches (%5.1f verts, %2d "
              "colors) | sweeps %5d%s residual %.1e N | %8.1f ms\n",
              mesh.vertex_count(), radius, overlap, rho, patches, mean, colors,
              report.iterations, report.converged ? " " : "+",
              report.force_residual, ms);
}
