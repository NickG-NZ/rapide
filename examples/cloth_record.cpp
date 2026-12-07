// Record a cloth scenario with one solver for tools/viewer/render_cloth.py.
// Usage: cloth_record <scenario> <newton|contact|block> <sweeps> <output.json>
//                     [rho]
//   contact: Newton with intersection-free self-contact (3 mm barrier)
//   rho: Chebyshev spectral-radius estimate for block descent (default 0)
//   scenario: hang  - cloth released flat from two corners, which then move
//                     together to 40% of the width so the cloth sags and folds
//             shake - one corner held, the other swept in a vertical circle
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace rapide;
using namespace rapide::deformable;

namespace {

int nearest(const Eigen::Matrix3Xd &x, const Vec3 &point) {
  int best = 0;
  for (int i = 1; i < x.cols(); ++i) {
    if ((x.col(i) - point).squaredNorm() <
        (x.col(best) - point).squaredNorm()) {
      best = i;
    }
  }
  return best;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: cloth_record <hang|shake> <newton|contact|block> "
                 "<sweeps> <output.json> [rho]\n";
    return 2;
  }
  const std::string scenario = argv[1], solver = argv[2];
  const int sweeps = std::stoi(argv[3]);
  const double rho = argc == 6 ? std::stod(argv[5]) : 0;
  if ((scenario != "hang" && scenario != "shake") ||
      (solver != "newton" && solver != "contact" && solver != "block") ||
      sweeps < 1) {
    std::cerr << "invalid arguments\n";
    return 2;
  }
  const double dt = 1. / 60, duration = 4;
  const double size = .6;
  // Horizontal sheet at z = 0, centered on the origin.
  auto mesh = equilateral_sheet(size, size, .03);
  const Vec3 center = mesh.vertices.rowwise().mean();
  mesh.vertices.colwise() -= Vec3{center.x(), center.y(), 0};
  const ShellMaterial cloth{.15, 2000, 500, 2e-5};

  ShellOptions options;
  options.solver =
      solver == "block" ? ShellSolver::BlockDescent : ShellSolver::Newton;
  options.contact_distance = solver == "contact" ? 3e-3 : 0;
  options.velocity_tolerance = 1e-4;
  options.max_block_iterations = sweeps;
  options.chebyshev_rho = rho;
  options.require_convergence = false;
  ShellSimulator sim(Shell(mesh, cloth), mesh.vertices, options);

  const double half = size / 2;
  const int a = nearest(mesh.vertices, {-half, half, 0});
  const int b = nearest(mesh.vertices, {half, half, 0});
  const Vec3 left = mesh.vertices.col(a), anchor = mesh.vertices.col(b);
  sim.pin(a);
  sim.pin(b);

  std::ofstream out(argv[4]);
  if (!out) {
    std::cerr << "cannot open " << argv[4] << "\n";
    return 1;
  }
  out << std::setprecision(6) << "{\"version\":1,\"scenario\":\"" << scenario
      << "\",\"solver\":\"" << solver << "\",\"sweeps\":" << sweeps
      << ",\"chebyshev\":" << rho
      << ",\"fps\":" << 1 / dt << ",\"triangles\":[";
  for (size_t t = 0; t < mesh.triangles.size(); ++t) {
    const auto &tri = mesh.triangles[t];
    out << (t ? "," : "") << '[' << tri[0] << ',' << tri[1] << ',' << tri[2]
        << ']';
  }
  out << "],\"pins\":[" << a << ',' << b << "],\"frames\":[";
  const auto frame = [&](int k, const ShellStepReport &report, double ms) {
    out << (k ? "," : "") << "{\"time\":" << k * dt
        << ",\"iterations\":" << report.iterations
        << ",\"residual\":" << report.force_residual << ",\"ms\":" << ms
        << ",\"contacts\":" << report.contact_pairs
        << ",\"energy\":" << report.elastic_energy << ",\"x\":[";
    const auto &x = sim.positions();
    for (int i = 0; i < x.size(); ++i) {
      out << (i ? "," : "") << x.data()[i];
    }
    out << "]}";
  };
  frame(0, {}, 0);
  const int steps = static_cast<int>(std::round(duration / dt));
  double total = 0;
  long iterations = 0;
  for (int k = 1; k <= steps; ++k) {
    if (scenario == "hang") {
      // Smoothly bring the corners to 40% of their separation over 1 s.
      const double t = std::min(1., k * dt), blend = t * t * (3 - 2 * t);
      const Vec3 middle = .5 * (left + anchor);
      sim.pin(a, left + .6 * blend * (middle - left));
      sim.pin(b, anchor + .6 * blend * (middle - anchor));
    } else {
      // After a short hold, sweep the right corner around a vertical circle
      // perpendicular to the line between the pins (no yanking past the
      // cloth's rest width).
      const double t = k * dt, phase = std::max(0., t - .5) * 2 * M_PI * .8;
      const double radius = .15 * std::min(1., std::max(0., t - .5) / .5);
      sim.pin(b, anchor + radius * Vec3{0, std::sin(phase),
                                        1 - std::cos(phase)});
    }
    const auto start = std::chrono::steady_clock::now();
    const auto report = sim.step(dt);
    const double ms = 1e3 * std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count();
    total += ms;
    iterations += report.iterations;
    frame(k, report, ms);
  }
  out << "]}\n";
  std::cout << scenario << ' ' << solver << " (" << sweeps << " sweeps): "
            << sim.shell().vertex_count() << " vertices, mean iterations "
            << double(iterations) / steps << ", " << total / steps
            << " ms/step\n";
}
