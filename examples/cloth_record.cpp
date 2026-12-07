// Record a cloth scenario with one solver for tools/viewer/render_cloth.py.
// Usage: cloth_record <scenario> <newton|contact|block> <sweeps> <output.json>
//                     [rho]
//   contact: Newton with intersection-free self-contact (3 mm barrier)
//   rho: Chebyshev spectral-radius estimate for block descent (default 0)
//   scenario: hang  - cloth released flat from two corners, which then move
//                     together to 40% of the width so the cloth sags and folds
//             shake - one corner held, the other swept in a vertical circle
//             drop  - a small sheet falls onto a hammock pinned at its four
//                     corners, so the two layers must touch
//             twist - both short edges clamped; one edge turns two full
//                     revolutions while the edges approach, wringing the
//                     sheet into a rope that wraps onto itself
#include "rapide/deformable/simulator.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

/** Append b's vertices and triangles to a, as a separate component. */
void append(TriangleMesh &a, const TriangleMesh &b) {
  const int offset = a.vertex_count();
  a.vertices.conservativeResize(3, offset + b.vertex_count());
  a.vertices.rightCols(b.vertex_count()) = b.vertices;
  for (auto t : b.triangles) {
    a.triangles.push_back({t[0] + offset, t[1] + offset, t[2] + offset});
  }
}

void center(TriangleMesh &mesh) {
  const Vec3 c = mesh.vertices.rowwise().mean();
  mesh.vertices.colwise() -= Vec3{c.x(), c.y(), 0};
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: cloth_record <hang|shake|drop|twist> <newton|contact|block> "
                 "<sweeps> <output.json> [rho]\n";
    return 2;
  }
  const std::string scenario = argv[1], solver = argv[2];
  const int sweeps = std::stoi(argv[3]);
  const double rho = argc == 6 ? std::stod(argv[5]) : 0;
  if ((scenario != "hang" && scenario != "shake" && scenario != "drop" &&
       scenario != "twist") ||
      (solver != "newton" && solver != "contact" && solver != "block") ||
      sweeps < 1) {
    std::cerr << "invalid arguments\n";
    return 2;
  }
  const bool drop = scenario == "drop", twist = scenario == "twist";
  const double dt = 1. / 60, duration = 4;
  // Experiment overrides: CLOTH_DROP_SPACING (falling sheet's edge length)
  // and CLOTH_STRETCH (scales both membrane Lame parameters).
  const auto env = [](const char *name, double fallback) {
    const char *value = std::getenv(name);
    return value ? std::stod(value) : fallback;
  };
  const double drop_spacing = env("CLOTH_DROP_SPACING", .015);
  const double stretch = env("CLOTH_STRETCH", 1);
  const double size = .6;
  // Horizontal sheet at z = 0, centered on the origin.
  auto mesh = equilateral_sheet(size, twist ? .3 : size, twist ? .02 : .03);
  center(mesh);
  if (drop) {
    // A smaller sheet held upright (turned 30 degrees about the vertical)
    // and released with its lower edge 3 cm above the hammock, so it
    // crumples onto the hammock and onto itself.
    auto top = equilateral_sheet(.36, .36, drop_spacing);
    center(top);
    const double c = std::cos(M_PI / 6), s = std::sin(M_PI / 6);
    const double bottom = top.vertices.row(1).minCoeff();
    for (int i = 0; i < top.vertex_count(); ++i) {
      const double x = top.vertices(0, i);
      const double z = .03 + top.vertices(1, i) - bottom;
      top.vertices.col(i) = Vec3{c * x, s * x, z};
    }
    append(mesh, top);
  }
  const ShellMaterial cloth{.15, 2000 * stretch, 500 * stretch, 2e-5};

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
  std::vector<int> pins{a, b};
  std::vector<int> turning; // twist: the right edge, which rotates
  if (drop) {
    pins.push_back(nearest(mesh.vertices, {-half, -half, 0}));
    pins.push_back(nearest(mesh.vertices, {half, -half, 0}));
  }
  if (twist) {
    // Clamp both short edges (both rows of the staggered boundary).
    pins.clear();
    const double lo = mesh.vertices.row(0).minCoeff();
    const double hi = mesh.vertices.row(0).maxCoeff();
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      if (mesh.vertices(0, i) < lo + .02) {
        pins.push_back(i);
      } else if (mesh.vertices(0, i) > hi - .02) {
        pins.push_back(i);
        turning.push_back(i);
      }
    }
  }
  for (int pin : pins) {
    sim.pin(pin);
  }
  const Eigen::Matrix3Xd rest = mesh.vertices;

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
  out << "],\"pins\":[";
  for (size_t i = 0; i < pins.size(); ++i) {
    out << (i ? "," : "") << pins[i];
  }
  out << "],\"camera\":";
  if (drop) {
    out << "{\"eye\":[0.95,-1.15,0.55],\"target\":[0,0,-0.05]}";
  } else if (twist) {
    out << "{\"eye\":[0.55,-1.35,0.35],\"target\":[0,0,-0.08]}";
  } else {
    out << "{\"eye\":[1.25,-1.45,0.45],\"target\":[0,0.1,-0.3]}";
  }
  out << ",\"frames\":[";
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
    } else if (twist) {
      // Over 3 s, turn the right edge two revolutions about the sheet's
      // long axis while moving it 30% of the way toward the left edge.
      const double t = std::min(1., k * dt / 3), blend = t * t * (3 - 2 * t);
      const double angle = 4 * M_PI * blend;
      const double c = std::cos(angle), s = std::sin(angle);
      for (int i : turning) {
        const Vec3 p = rest.col(i);
        sim.pin(i, Vec3{p.x() - .3 * size * blend, c * p.y() - s * p.z(),
                        s * p.y() + c * p.z()});
      }
    } else if (scenario == "shake") {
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
