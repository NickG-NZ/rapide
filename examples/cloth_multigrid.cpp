// Newton-CG with different preconditioners on one timestep, from a state on
// the converged Newton trajectory of a sheet hanging from two corners
// (released flat, state after 1 s, dt 1/60). Reports Newton iterations, total
// CG iterations and time, against the direct-solve Newton reference.
// Usage: cloth_multigrid spacing <jacobi|mg|mg-patch|direct>
//                        [patch_radius=2] [patch_overlap=1]
//                        [aggregate_radius=1] [smoothing_steps=1]
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <cstdio>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: cloth_multigrid spacing "
                         "<jacobi|mg|mg-patch|direct> [patch_radius] "
                         "[patch_overlap] [aggregate_radius] [smoothing]\n");
    return 2;
  }
  const double spacing = std::stod(argv[1]);
  const std::string method = argv[2];
  const int patch_radius = argc > 3 ? std::stoi(argv[3]) : 2;
  const int patch_overlap = argc > 4 ? std::stoi(argv[4]) : 1;
  const int aggregate_radius = argc > 5 ? std::stoi(argv[5]) : 1;
  const int smoothing = argc > 6 ? std::stoi(argv[6]) : 1;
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
  ShellOptions options = reference;
  if (method != "direct") {
    options.solver = ShellSolver::NewtonCG;
    options.cg_relative_tolerance = 1e-3;
    options.max_cg_iterations = 5000;
    options.multigrid = method != "jacobi";
    options.multigrid_options.aggregate_radius = aggregate_radius;
    options.multigrid_options.smoothing_steps = smoothing;
    options.multigrid_options.patch_smoother = method == "mg-patch";
    options.patch_radius = patch_radius;
    options.patch_overlap = patch_overlap;
  }
  ShellSimulator sim(Shell(mesh, cloth), newton.positions(), options);
  sim.set_velocities(newton.velocities());
  sim.pin(a);
  sim.pin(b);
  const auto start = std::chrono::steady_clock::now();
  const auto report = sim.step(dt);
  const double ms = 1e3 * std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - start)
                              .count();
  std::printf("%5d verts  %-8s", mesh.vertex_count(), method.c_str());
  if (method == "mg-patch") {
    std::printf(" r%d o%d", patch_radius, patch_overlap);
  }
  std::printf(" | Newton %2d  CG %5d (%.0f per Newton)  neg %d | residual "
              "%.1e N | %8.1f ms\n",
              report.iterations, report.cg_iterations,
              double(report.cg_iterations) / std::max(1, report.iterations),
              report.negative_curvature, report.force_residual, ms);
}
