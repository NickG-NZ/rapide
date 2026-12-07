// Residual force against sweep count for one block-descent step, started
// from a state on the converged Newton trajectory (hanging sheet, two
// corners pinned). Shows how fast block descent converges per sweep at
// different timesteps and Chebyshev settings.
// Usage: cloth_convergence [state_step=60] [spacing=0.03]
#include "rapide/deformable/simulator.hpp"
#include <cstdio>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  const int state_step = argc > 1 ? std::stoi(argv[1]) : 60;
  const double spacing = argc > 2 ? std::stod(argv[2]) : .03;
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
  for (int k = 0; k < state_step; ++k) newton.step(1. / 60);
  std::printf("state after %d Newton steps\n", state_step);
  for (double dt : {1. / 60, 1. / 600}) {
    for (double rho : {0., .99, .999}) {
      std::printf("dt 1/%-4.0f rho %-6g residual N after sweeps:", 1 / dt, rho);
      for (int sweeps : {1, 10, 30, 100, 300, 1000, 3000}) {
        ShellOptions options;
        options.solver = ShellSolver::BlockDescent;
        options.chebyshev_rho = rho;
        options.max_block_iterations = sweeps;
        options.velocity_tolerance = 1e-12;
        options.require_convergence = false;
        ShellSimulator sim(Shell(mesh, cloth), newton.positions(), options);
        sim.set_velocities(newton.velocities());
        sim.pin(a);
        sim.pin(b);
        std::printf(" %d:%.1e", sweeps, sim.step(dt).force_residual);
      }
      std::printf("\n");
    }
  }
  for (double dt : {1. / 60, 1. / 600}) {
    for (double eta : {1e-1, 1e-2, 1e-3}) {
      ShellOptions options = reference;
      options.solver = ShellSolver::NewtonCG;
      options.cg_relative_tolerance = eta;
      ShellSimulator sim(Shell(mesh, cloth), newton.positions(), options);
      sim.set_velocities(newton.velocities());
      sim.pin(a);
      sim.pin(b);
      const auto r = sim.step(dt);
      std::printf("newton-cg dt 1/%.0f eta %g: %d Newton iterations, %d CG "
                  "iterations (%d negative curvature), residual %.1e\n",
                  1 / dt, eta, r.iterations, r.cg_iterations,
                  r.negative_curvature, r.force_residual);
    }
  }
  // Newton itself for comparison.
  for (double dt : {1. / 60, 1. / 600}) {
    ShellSimulator sim(Shell(mesh, cloth), newton.positions(), reference);
    sim.set_velocities(newton.velocities());
    sim.pin(a);
    sim.pin(b);
    const auto r = sim.step(dt);
    std::printf("newton dt 1/%.0f: %d iterations, residual %.1e\n", 1 / dt,
                r.iterations, r.force_residual);
  }
}
