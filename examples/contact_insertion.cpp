// Step one free body per world with contacts supplied by another process.
// examples/contact_insertion.py computes the contacts with Newton's mesh/SDF
// collision from the poses returned here. Binary little-endian protocol on
// stdin/stdout, float64 unless noted:
//   start: worlds * 13 state (position, quaternion xyzw, velocity, body omega)
//   step in:  worlds int32 counts, worlds * capacity * 8 contacts (point,
//             normal from the fixture to the body, gap, friction),
//             worlds * 6 wrenches (world force, torque about the COM)
//   step out: int32 ok; if 0, int32 length and an error message, then exit.
//             Otherwise worlds * 13 state, worlds * 7 report (rows, iterations,
//             accepted fallback, feasibility, complementarity and friction
//             errors, normal impulse sum), then the step wall time in ms.
#include "rapide/gpu/batch.hpp"
#include "rapide/model/forces.hpp"
#include <chrono>
#include <cuda_runtime_api.h>
#include <iostream>
#include <string>

using namespace rapide;

namespace {
template <class T> struct Device {
  T *data = nullptr;
  std::size_t size;

  explicit Device(std::size_t n) : size(n) {
    if (cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)) !=
        cudaSuccess) {
      throw std::runtime_error("cudaMalloc failed");
    }
  }

  ~Device() { cudaFree(data); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  void upload(const std::vector<T> &host) {
    if (cudaMemcpy(data, host.data(), size * sizeof(T),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      throw std::runtime_error("cudaMemcpy failed");
    }
  }
};

template <class T> bool read(std::vector<T> &out) {
  return bool(std::cin.read(reinterpret_cast<char *>(out.data()),
                            std::streamsize(out.size() * sizeof(T))));
}

template <class T> void write(const T *data, std::size_t n) {
  std::cout.write(reinterpret_cast<const char *>(data),
                  std::streamsize(n * sizeof(T)));
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 13) {
    std::cerr << "Usage: contact_insertion worlds capacity dt mass ixx iyy izz "
                 "tolerance iterations fallback penalty contact_baumgarte\n";
    return 2;
  }
  std::ios::sync_with_stdio(false);
  const std::size_t worlds = std::stoul(argv[1]);
  const int capacity = std::stoi(argv[2]);
  const double dt = std::stod(argv[3]);
  ModelBuilder builder;
  const Mat3 inertia =
      Vec3{std::stod(argv[5]), std::stod(argv[6]), std::stod(argv[7])}
          .asDiagonal();
  const int body = int(builder.add_body("plug", std::stod(argv[4]), inertia));
  const auto model = builder.build();
  gpu::ContactSolverOptions options;
  options.tolerance = options.impulse_tolerance = std::stod(argv[8]);
  options.max_iterations = std::stoi(argv[9]);
  options.fallback_tolerance = std::stod(argv[10]);
  options.penalty = std::stod(argv[11]);
  options.contact_baumgarte = std::stod(argv[12]);

  gpu::BatchSimulator batch(model, worlds);
  std::vector<State> states(worlds, model.initial_state);
  std::vector<double> buffer(worlds * 13), wrench(worlds * 6);
  std::vector<double> geometry(worlds * capacity * 8), report(worlds * 7);
  std::vector<int> counts(worlds), zero(worlds, 0);
  std::vector<gpu::DeviceContact> host(worlds * capacity);
  std::vector<Forces> forces(worlds, zero_forces(model));
  Device<gpu::DeviceContact> contacts(host.size());
  Device<int> count(worlds), status(worlds);
  status.upload(zero);
  if (!read(buffer)) {
    return 1;
  }
  for (std::size_t w = 0; w < worlds; ++w) {
    const double *s = &buffer[w * 13];
    auto &b = states[w].bodies[body];
    b.pose.position = {s[0], s[1], s[2]};
    b.pose.orientation = Eigen::Quaterniond(s[6], s[3], s[4], s[5]).normalized();
    b.velocity = {s[7], s[8], s[9]};
    b.omega = {s[10], s[11], s[12]};
  }
  batch.set_states(states);
  while (read(counts) && read(geometry) && read(wrench)) {
    for (std::size_t w = 0; w < worlds; ++w) {
      for (int i = 0; i < counts[w]; ++i) {
        const double *c = &geometry[(w * capacity + i) * 8];
        host[w * capacity + i] = {0,    body, {c[0], c[1], c[2]},
                                  {c[3], c[4], c[5]}, c[6], c[7]};
      }
      const double *f = &wrench[w * 6];
      forces[w][body].force = {f[0], f[1], f[2]};
      forces[w][body].torque = {f[3], f[4], f[5]};
    }
    batch.set_forces(forces);
    contacts.upload(host);
    count.upload(counts);
    double elapsed = 0;
    try {
      const auto start = std::chrono::steady_clock::now();
      batch.step_with_contacts(
          dt, {contacts.data, count.data, status.data, capacity}, options,
          Vec3::Zero());
      elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start)
                    .count();
    } catch (const std::exception &e) {
      const std::string message = e.what();
      const int header[2] = {0, int(message.size())};
      write(header, 2);
      write(message.data(), message.size());
      std::cout.flush();
      return 0;
    }
    states = batch.states();
    const auto reports = batch.contact_reports();
    for (std::size_t w = 0; w < worlds; ++w) {
      const auto &b = states[w].bodies[body];
      const auto &p = b.pose.position;
      const auto &q = b.pose.orientation;
      const double s[13] = {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w(),
                            b.velocity.x(), b.velocity.y(), b.velocity.z(),
                            b.omega.x(), b.omega.y(), b.omega.z()};
      std::copy(s, s + 13, &buffer[w * 13]);
      const auto &r = reports[w];
      double normal = 0;
      for (int row = 0; row < r.rows; row += 3) {
        normal += r.impulses[row];
      }
      const double v[7] = {double(r.rows), double(r.iterations),
                           double(r.accepted_fallback), r.feasibility_error,
                           r.complementarity_error, r.friction_error, normal};
      std::copy(v, v + 7, &report[w * 7]);
    }
    const int ok = 1;
    write(&ok, 1);
    write(buffer.data(), buffer.size());
    write(report.data(), report.size());
    write(&elapsed, 1);
    std::cout.flush();
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
