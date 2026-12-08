// Newton-CG with different preconditioners on one timestep, from a state on
// the converged Newton trajectory of a sheet hanging from two corners
// (released flat, state after 1 s, dt 1/60). Reports Newton iterations, total
// CG iterations and time, against the direct-solve Newton reference.
// Usage: cloth_multigrid spacing <jacobi|mg|mg-patch|direct>
//                        [patch_radius=2] [patch_overlap=1]
//                        [aggregate_radius=1] [smoothing_steps=1]
//                        [steps=1] [reuse=1]
// With steps > 1, runs that many consecutive timesteps and reports totals;
// reuse 0 rebuilds the multigrid hierarchy every Newton iteration.
// CLOTH_STATE_CACHE=dir caches the warm-up state (it is slow on fine meshes).
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: cloth_multigrid spacing "
                         "<jacobi|mg|mg-patch|direct> [patch_radius] "
                         "[patch_overlap] [aggregate_radius] [smoothing] "
                         "[steps] [reuse]\n");
    return 2;
  }
  const double spacing = std::stod(argv[1]);
  const std::string method = argv[2];
  const int patch_radius = argc > 3 ? std::stoi(argv[3]) : 2;
  const int patch_overlap = argc > 4 ? std::stoi(argv[4]) : 1;
  const int aggregate_radius = argc > 5 ? std::stoi(argv[5]) : 1;
  const int smoothing = argc > 6 ? std::stoi(argv[6]) : 1;
  const int steps = argc > 7 ? std::stoi(argv[7]) : 1;
  const bool reuse = argc > 8 ? std::stoi(argv[8]) != 0 : true;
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
  Eigen::Matrix3Xd positions(3, mesh.vertex_count()), velocities = positions;
  const char *cache = std::getenv("CLOTH_STATE_CACHE");
  const std::string path =
      cache ? std::string(cache) + "/hang_" + std::to_string(spacing) + ".bin"
            : "";
  const auto bytes = std::streamsize(sizeof(double) * positions.size());
  std::ifstream in(path, std::ios::binary);
  if (cache && in) {
    in.read(reinterpret_cast<char *>(positions.data()), bytes);
    in.read(reinterpret_cast<char *>(velocities.data()), bytes);
  } else {
    ShellSimulator newton(Shell(mesh, cloth), mesh.vertices, reference);
    newton.pin(a);
    newton.pin(b);
    for (int k = 0; k < 60; ++k) {
      newton.step(dt);
    }
    positions = newton.positions();
    velocities = newton.velocities();
    if (cache) {
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char *>(positions.data()), bytes);
      out.write(reinterpret_cast<const char *>(velocities.data()), bytes);
    }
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
    options.multigrid_options.reuse_prolongators = reuse;
    options.patch_radius = patch_radius;
    options.patch_overlap = patch_overlap;
  }
  ShellSimulator sim(Shell(mesh, cloth), positions, options);
  sim.set_velocities(velocities);
  sim.pin(a);
  sim.pin(b);
  const auto start = std::chrono::steady_clock::now();
  int iterations = 0, cg = 0, negative = 0, builds = 0;
  double residual = 0;
  for (int k = 0; k < steps; ++k) {
    const auto report = sim.step(dt);
    iterations += report.iterations;
    cg += report.cg_iterations;
    negative += report.negative_curvature;
    builds += report.multigrid_builds;
    residual = std::max(residual, report.force_residual);
  }
  const double ms = 1e3 * std::chrono::duration<double>(
                              std::chrono::steady_clock::now() - start)
                              .count();
  std::printf("%5d verts  %-8s", mesh.vertex_count(), method.c_str());
  if (method == "mg-patch") {
    std::printf(" r%d o%d", patch_radius, patch_overlap);
  }
  if (options.multigrid) {
    std::printf(" %s", reuse ? "reuse  " : "rebuild");
  }
  std::printf(" | %d steps  Newton %3d  CG %5d (%.1f per Newton)  neg %d  "
              "builds %3d | max residual %.1e N | %8.1f ms (%.1f per "
              "Newton)\n",
              steps, iterations, cg, double(cg) / std::max(1, iterations),
              negative, builds, residual, ms, ms / std::max(1, iterations));
}
