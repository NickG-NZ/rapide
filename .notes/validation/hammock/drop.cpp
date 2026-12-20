// The README scene in examples/cloth_record.cpp with the GAUGE Oxford
// fabric and air response. Both sheets share one self-contact solve.
#include "rapide/deformable/simulator.hpp"
#include "refine.hpp"
#include "sheets.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>

using namespace rapide;
using namespace rapide::deformable;
namespace fs = std::filesystem;

static TriangleMesh sheet(double side, double spacing) {
  auto m = equilateral_sheet(side, side, spacing);
  const Vec3 c = m.vertices.rowwise().mean();
  m.vertices.colwise() -= c;
  return m;
}

int main(int argc, char **argv) {
  try {
    if (argc < 4 || argc > 6) {
      throw std::invalid_argument(
          "drop original|oxford|sliding|soft|light|fine|satin fps "
          "output-directory [steps [previous-directory]]");
    }
    const std::string mode = argv[1];
    const int hz = std::stoi(argv[2]);
    const bool fine = mode == "fine" || mode == "satin";
    const bool study = mode == "soft" || mode == "light" || fine;
    const bool oxford = mode == "oxford" || mode == "sliding" || study;
    if ((!oxford && mode != "original") || hz < 60 || hz % 60 != 0) {
      throw std::invalid_argument(
          "Invalid case or rate. Expected a multiple of 60 Hz");
    }
    const int steps = argc >= 5 ? std::stoi(argv[4]) : 2 * hz;
    if (steps < 1 || steps > 3 * hz) {
      throw std::invalid_argument("Invalid step count");
    }
    auto mesh = sheet(.60, .03);
    auto top = sheet(.36, .015);
    const int pin_candidates = mesh.vertex_count();
    if (fine) {
      mesh = bisect_edges(mesh);
      top = bisect_edges(top);
    }
    const int base = mesh.vertex_count();
    const double bottom = top.vertices.row(1).minCoeff();
    const double angle = std::numbers::pi / 6;
    const Vec3 warp{std::cos(angle), std::sin(angle), 0};
    std::vector<Vec3> axes(mesh.triangles.size(), Vec3::UnitX());
    mesh.vertices.conservativeResize(3, base + top.vertex_count());
    for (int i = 0; i < top.vertex_count(); ++i) {
      mesh.vertices.col(base + i) =
          warp * top.vertices(0, i) +
          Vec3{0, 0, .03 + top.vertices(1, i) - bottom};
    }
    for (auto [a, b, c] : top.triangles) {
      mesh.triangles.push_back({base + a, base + b, base + c});
      axes.push_back(warp);
    }
    ShellMaterial cloth{.15, 2000, 500, 2e-5};
    ShellOptions opt;
    opt.contact_distance = .003;
    if (mode == "sliding" || study) {
      opt.sliding_mu = .3;
    }
    opt.velocity_tolerance = 1e-4;
    opt.max_newton_iterations = 300;
    if (oxford) {
      constexpr double E = 2904.55425, nu = .3;
      cloth = ShellMaterial{1.76818, E / (2 * (1 + nu)), E * nu / (1 - nu * nu),
                            4.77659e-5}
                  .with_shear_modulus(E);
      if (mode == "soft") {
        cloth.bending_stiffness *= .1;
      }
      if (mode == "light") {
        cloth.area_density *= .1;
      }
      opt.air_drag.coefficient = 4.8;
      opt.air_drag.added_mass_ratio = 1;
      opt.air_drag.normal_damping_rate = 3;
    } else {
      axes.clear();
    }
    Shell shell(mesh, cloth, axes);
    if (mode == "satin") {
      // Keep the Oxford hammock and change only the falling sheet.
      constexpr double E = 77.15638, nu = .3;
      const auto satin = ShellMaterial{.07121, E / (2 * (1 + nu)),
                                       E * nu / (1 - nu * nu), 1.47498e-6}
                             .with_shear_modulus(1.00797);
      auto air = opt.air_drag;
      air.added_mass_ratio = 6;
      air.normal_damping_rate = 6;
      TwoSheets::combine(shell, opt.air_drag, Shell(mesh, satin, axes), air,
                         base);
    }
    // Continue an existing run in a new directory. With the default inertial
    // prediction, implicit Euler needs only the last two positions. Always
    // build the elastic rest state and material axes from the release mesh.
    const fs::path path = argv[3];
    const bool resume = argc == 6;
    const fs::path previous = resume ? argv[5] : "";
    int first = 0;
    Eigen::Matrix3Xd start = mesh.vertices, before = start;
    if (resume) {
      if (fs::exists(path) || opt.initial_guess != InitialGuess::Inertial) {
        throw std::invalid_argument(
            "Expected new output and inertial prediction");
      }
      std::ifstream info(previous / "scene.txt");
      int nb, nt, rate;
      if (!(info >> nb >> nt >> rate) || nb != base ||
          nt != top.vertex_count() || rate != hz) {
        throw std::invalid_argument("Incompatible previous trajectory");
      }
      const auto file = previous / "xyz.bin";
      const auto bytes = sizeof(double) * start.size();
      const auto size = fs::file_size(file);
      if (size % bytes || size / bytes < 2 || size / bytes > size_t(steps)) {
        throw std::invalid_argument("Invalid previous frame count");
      }
      first = static_cast<int>(size / bytes);
      std::ifstream input(file, std::ios::binary);
      input.exceptions(std::ios::badbit | std::ios::failbit);
      input.seekg(size - 2 * bytes);
      input.read(reinterpret_cast<char *>(before.data()), bytes);
      input.read(reinterpret_cast<char *>(start.data()), bytes);
    }
    ShellSimulator sim(std::move(shell), start, opt);
    if (resume) {
      sim.set_velocities((start - before) / (1. / hz));
    }
    fs::create_directories(path);
    std::ofstream meta(path / "scene.txt"),
        frames(path / "xyz.bin", std::ios::binary), log(path / "steps.csv");
    for (auto *s : {&meta, &frames, &log}) {
      s->exceptions(std::ios::badbit | std::ios::failbit);
    }
    meta << base << " " << top.vertex_count() << " " << hz << "\n";
    std::vector<int> pins;
    for (double y : {.3, -.3}) {
      for (double x : {-.3, .3}) {
        Eigen::Index idx;
        (mesh.vertices.leftCols(pin_candidates).colwise() - Vec3{x, y, 0})
            .colwise()
            .squaredNorm()
            .minCoeff(&idx);
        pins.push_back(idx);
        sim.pin(idx);
        meta << idx << ' ';
      }
    }
    meta << '\n';
    for (auto [a, b, c] : mesh.triangles) {
      meta << a << " " << b << " " << c << '\n';
    }
    meta.close();
    log << std::setprecision(10);
    if (resume) {
      std::ifstream old_xyz(previous / "xyz.bin", std::ios::binary);
      std::ifstream old_log(previous / "steps.csv");
      frames << old_xyz.rdbuf();
      log << old_log.rdbuf();
    } else {
      log << "step,time_s,iterations,update_m_s,residual_N,contacts,min_"
             "distance_"
             "mm,intersections,hammock_low_mm,top_low_mm,top_high_mm,top_speed_"
             "rms_m_s,elastic_mJ\n";
    }
    const SelfContact topology(mesh.triangles);
    for (int i = first; i <= steps; ++i) {
      if (i) {
        sim.step(1. / hz);
      }
      const auto &r = sim.report();
      const auto &p = sim.positions();
      for (auto v : pins) {
        if (p.col(v) != mesh.vertices.col(v)) {
          throw std::runtime_error("Pin moved");
        }
      }
      const int count = crossings(p, topology, mesh.triangles);
      if (count || (i && (!r.converged || !(r.min_distance > 0)))) {
        throw std::runtime_error("Invalid contact step " + std::to_string(i));
      }
      const auto z = p.row(2).tail(top.vertex_count());
      const double speed = std::sqrt(
          sim.velocities().rightCols(top.vertex_count()).squaredNorm() /
          top.vertex_count());
      log << i << ',' << double(i) / hz << ',' << r.iterations << ','
          << r.update_norm << ',' << r.force_residual << ',' << r.contact_pairs
          << ',';
      if (std::isfinite(r.min_distance)) {
        log << r.min_distance * 1000;
      }
      log << ',' << count << ',' << 1000 * p.row(2).head(base).minCoeff() << ','
          << 1000 * z.minCoeff() << ',' << 1000 * z.maxCoeff() << ',' << speed
          << ',' << 1000 * r.elastic_energy << std::endl;
      frames.write(reinterpret_cast<const char *>(p.data()),
                   p.size() * sizeof(double));
      frames.flush();
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
