// Energy stability of truncated block descent. A sheet is released flat
// while held at two corners; the pins are fixed, so the total energy
// (kinetic + elastic + gravitational) of the exact implicit Euler solution can
// only decrease. For each initial guess and Chebyshev setting at a fixed
// sweep budget this reports the energy the solver injected (sum of step-wise
// increases), the final energy, the worst residual force, and the largest
// distance from the converged Newton trajectory.
// Usage: cloth_stability sweeps spacing seconds [guess:rho:substeps ...]
#include "rapide/deformable/simulator.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::deformable;

namespace {

struct Run {
  std::vector<Eigen::Matrix3Xd> frames;
  double injected = 0, final_energy = 0, residual = 0;
};

double total_energy(const ShellSimulator &sim) {
  const auto &m = sim.shell().masses();
  double kinetic = 0, height = 0;
  for (int i = 0; i < m.size(); ++i) {
    kinetic += .5 * m(i) * sim.velocities().col(i).squaredNorm();
    height -= m(i) * sim.gravity.dot(sim.positions().col(i));
  }
  return kinetic + sim.shell().energy(sim.positions()) + height;
}

Run simulate(const TriangleMesh &mesh, const ShellOptions &options,
             const std::vector<int> &pins, int steps, double dt,
             int substeps = 1) {
  ShellSimulator sim(Shell(mesh, {.15, 2000, 500, 2e-5}), mesh.vertices,
                     options);
  for (int pin : pins) {
    sim.pin(pin);
  }
  Run run;
  double energy = total_energy(sim);
  for (int k = 0; k < steps; ++k) {
    for (int j = 0; j < substeps; ++j) {
      const auto report = sim.step(dt / substeps);
      const double next = total_energy(sim);
      run.injected += std::max(0., next - energy);
      energy = next;
      run.residual = std::max(run.residual, report.force_residual);
    }
    run.frames.push_back(sim.positions());
  }
  run.final_energy = energy;
  return run;
}

} // namespace

int main(int argc, char **argv) {
  const int sweeps = argc > 1 ? std::stoi(argv[1]) : 100;
  const double spacing = argc > 2 ? std::stod(argv[2]) : .03;
  const double seconds = argc > 3 ? std::stod(argv[3]) : 4;
  const double dt = 1. / 60;
  const int steps = static_cast<int>(std::round(seconds / dt));
  const auto mesh = equilateral_sheet(.6, .6, spacing);
  const double top = mesh.vertices.row(1).maxCoeff();
  int a = -1, b = -1;
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    if (mesh.vertices(1, i) == top) {
      if (a < 0 || mesh.vertices(0, i) < mesh.vertices(0, a)) {
        a = i;
      }
      if (b < 0 || mesh.vertices(0, i) > mesh.vertices(0, b)) {
        b = i;
      }
    }
  }
  const std::vector<int> pins{a, b};

  ShellOptions reference;
  reference.velocity_tolerance = 1e-5;
  reference.require_convergence = false;
  const Run newton = simulate(mesh, reference, pins, steps, dt);
  std::printf("%d vertices, %d steps, %d sweeps/step\n", mesh.vertex_count(),
              steps, sweeps);
  std::printf("%-10s %-6s %-4s %12s %12s %12s %12s\n", "guess", "rho", "sub",
              "injected J", "final J", "residual N", "max dev m");
  std::printf("%-10s %-6s %-4s %12.3e %12.5f %12.3e %12s\n", "newton", "-", "-",
              newton.injected, newton.final_energy, newton.residual, "0");
  // Each further argument is guess:rho:substeps, e.g. previous:0.99:10;
  // the sweep budget per frame is split evenly over the substeps.
  for (int arg = 4; arg < argc; ++arg) {
    const std::string spec = argv[arg];
    const auto c1 = spec.find(':'), c2 = spec.find(':', c1 + 1);
    const std::string name = spec.substr(0, c1);
    const double rho = std::stod(spec.substr(c1 + 1, c2 - c1 - 1));
    const int substeps = std::stoi(spec.substr(c2 + 1));
    ShellOptions options;
    if (name.rfind("newtoncg", 0) == 0) {
      if (name == "newtoncg-previous") {
        options.initial_guess = InitialGuess::Previous;
      }
      // rho field = CG iterations per Newton iteration; substeps field =
      // Newton iterations per step (budget = their product).
      options.solver = ShellSolver::NewtonCG;
      options.max_cg_iterations = static_cast<int>(rho);
      options.max_newton_iterations = std::stoi(spec.substr(c2 + 1));
      options.cg_relative_tolerance = 1e-6;
      options.velocity_tolerance = 1e-6;
      options.require_convergence = false;
      const Run run = simulate(mesh, options, pins, steps, dt);
      double deviation = 0;
      for (int k = 0; k < steps; ++k) {
        deviation = std::max(
            deviation,
            (run.frames[k] - newton.frames[k]).colwise().norm().maxCoeff());
      }
      std::printf("%-10s %-6g n%-3d %12.3e %12.5f %12.3e %12.3e\n",
                  name.c_str(), rho, options.max_newton_iterations,
                  run.injected, run.final_energy, run.residual, deviation);
      continue;
    }
    options.solver = ShellSolver::BlockDescent;
    options.initial_guess = name == "previous"   ? InitialGuess::Previous
                            : name == "adaptive" ? InitialGuess::Adaptive
                                                 : InitialGuess::Inertial;
    options.chebyshev_rho = rho;
    options.chebyshev_delay = std::min(10, std::max(1, sweeps / substeps / 4));
    options.max_block_iterations = std::max(1, sweeps / substeps);
    options.velocity_tolerance = 1e-6;
    options.require_convergence = false;
    const Run run = simulate(mesh, options, pins, steps, dt, substeps);
    double deviation = 0;
    for (int k = 0; k < steps; ++k) {
      deviation = std::max(
          deviation,
          (run.frames[k] - newton.frames[k]).colwise().norm().maxCoeff());
    }
    std::printf("%-10s %-6g x%-3d %12.3e %12.5f %12.3e %12.3e\n",
                name.c_str(), rho, substeps, run.injected, run.final_energy,
                run.residual, deviation);
  }
}
