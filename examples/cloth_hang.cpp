// Hang a cloth from two corners and compare the Newton reference with block
// descent at a fixed sweep budget per step: iterations, residuals, wall time,
// and distance between the trajectories.
// Usage: cloth_hang [spacing=0.02] [steps=120] [block_sweeps=200]
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <iostream>

using namespace rapide;
using namespace rapide::deformable;

int main(int argc, char **argv) {
  const double spacing = argc > 1 ? std::stod(argv[1]) : .02;
  const int steps = argc > 2 ? std::stoi(argv[2]) : 120;
  const int sweeps = argc > 3 ? std::stoi(argv[3]) : 200;
  const double dt = 1. / 60;
  const auto mesh = equilateral_sheet(.5, .5, spacing);
  const ShellMaterial cloth{.15, 2000, 500, 2e-5};
  const double top = mesh.vertices.row(1).maxCoeff();
  double left = 1e9, right = -1e9;
  int a = -1, b = -1;
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    if (mesh.vertices(1, i) == top) {
      if (mesh.vertices(0, i) < left) {
        left = mesh.vertices(0, i);
        a = i;
      }
      if (mesh.vertices(0, i) > right) {
        right = mesh.vertices(0, i);
        b = i;
      }
    }
  }
  std::cout << "vertices " << mesh.vertex_count() << ", dt " << dt << ", "
            << steps << " steps\n";
  Eigen::Matrix3Xd final[2];
  for (auto solver : {ShellSolver::Newton, ShellSolver::BlockDescent}) {
    ShellOptions options;
    options.solver = solver;
    options.velocity_tolerance = 1e-4;
    options.max_block_iterations = sweeps;
    options.require_convergence = false;
    ShellSimulator sim(Shell(mesh, cloth), mesh.vertices, options);
    sim.pin(a);
    sim.pin(b);
    long iterations = 0;
    int worst = 0, unconverged = 0, projected = 0;
    double residual = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < steps; ++k) {
      const auto report = sim.step(dt);
      iterations += report.iterations;
      worst = std::max(worst, report.iterations);
      unconverged += !report.converged;
      projected += report.projected_iterations;
      residual = std::max(residual, report.force_residual);
    }
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - start)
                               .count();
    std::cout << (solver == ShellSolver::Newton ? "newton" : "block ")
              << ": mean iterations " << double(iterations) / steps
              << ", worst " << worst << ", unconverged " << unconverged
              << ", projected " << projected << ", max residual " << residual
              << " N, " << 1e3 * seconds / steps << " ms/step\n";
    final[solver == ShellSolver::Newton ? 0 : 1] = sim.positions();
  }
  std::cout << "max distance between solvers "
            << (final[0] - final[1]).cwiseAbs().maxCoeff() << " m\n";
}
