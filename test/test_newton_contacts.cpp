#include "rapide/collision/newton/bridge.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

void require(bool value, const std::string &message) {
  if (!value) {
    throw std::runtime_error(message);
  }
}

void near(double actual, double expected, const std::string &what) {
  require(std::isfinite(actual) && std::abs(actual - expected) < 2.e-5,
          what + ": actual=" + std::to_string(actual) +
              " expected=" + std::to_string(expected));
}

template <class T> struct DeviceBuffer {
  T *data = nullptr;

  explicit DeviceBuffer(size_t size) {
    check(cudaMalloc(reinterpret_cast<void **>(&data), size * sizeof(T)));
  }

  ~DeviceBuffer() { cudaFree(data); }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};

void validate(const std::vector<int> &kinds,
              const std::vector<double> &geometry,
              const std::vector<int> &counts,
              const std::vector<double> &contacts, double margin) {
  for (size_t i = 0; i < kinds.size(); ++i) {
    const double *g = geometry.data() + i * 16;
    std::array<double, 3> n{g[6], g[7], g[8]};
    double gap = 0;
    std::array<double, 3> point{};
    if (kinds[i] == 1) {
      double length = 0;
      for (int a = 0; a < 3; ++a) {
        n[a] = g[3 + a] - g[a];
        length += n[a] * n[a];
      }
      length = std::sqrt(length);
      if (length == 0) {
        n = {1, 0, 0};
      } else {
        for (double &v : n) {
          v /= length;
        }
      }
      gap = length - g[6] - g[9];
      for (int a = 0; a < 3; ++a) {
        point[a] = g[a] + n[a] * (g[6] + .5 * gap);
      }
    } else {
      for (int a = 0; a < 3; ++a) {
        gap += (g[3 + a] - g[a]) * n[a];
      }
      gap -= kinds[i] == 0 ? g[9] : g[11];
      for (int a = 0; a < 3; ++a) {
        point[a] = g[3 + a] - n[a] * (g[9] + .5 * gap);
      }
    }
    const int expected = gap <= margin ? (kinds[i] == 2 ? 4 : 1) : 0;
    require(counts[i] == expected,
            "Contact count at pair " + std::to_string(i));
    int corner_mask = 0;
    for (int slot = 0; slot < 4; ++slot) {
      const double *c = contacts.data() + i * 28 + slot * 7;
      if (slot >= counts[i]) {
        for (int field = 0; field < 7; ++field) {
          near(c[field], 0, "Inactive slot");
        }
        continue;
      }
      near(c[0], gap, "Signed gap");
      for (int a = 0; a < 3; ++a) {
        near(c[4 + a], n[a], "A-to-B normal");
        if (kinds[i] != 2) {
          near(c[1 + a], point[a], "Contact midpoint");
        }
      }
      if (kinds[i] == 2) {
        // Independently recover the four bottom-face corners of a yawed box.
        const double angle = 2 * std::atan2(g[14], g[15]);
        const double x = c[1] - g[3], y = c[2] - g[4];
        const double local_x = std::cos(angle) * x + std::sin(angle) * y;
        const double local_y = -std::sin(angle) * x + std::cos(angle) * y;
        near(std::abs(local_x), g[9], "Box corner x");
        near(std::abs(local_y), g[10], "Box corner y");
        near(c[3], g[5] - g[11] - .5 * gap, "Box midpoint z");
        corner_mask |= 1 << ((local_x > 0 ? 1 : 0) + (local_y > 0 ? 2 : 0));
      }
    }
    if (kinds[i] == 2 && expected) {
      require(corner_mask == 15, "Box manifold has duplicate corners");
    }
  }
}
} // namespace

int main() {
  try {
    constexpr int worlds = 257, pairs = worlds * 3;
    constexpr double margin = .01;
    std::vector<int> kinds(pairs), counts(pairs);
    std::vector<double> geometry(pairs * 16), contacts(pairs * 28);
    for (int i = 0; i < pairs; ++i) {
      const int world = i / 3;
      kinds[i] = i % 3;
      double *g = geometry.data() + i * 16;
      const double gap = std::array{-.125, 0., .005, .125}[world % 4];
      g[0] = .125 * (world % 13);
      g[1] = -.25;
      g[2] = .5;
      g[3] = g[0];
      g[4] = g[1];
      g[5] = g[2];
      g[9] = .5;
      g[15] = 1;
      if (kinds[i] == 0) {
        const int axis = world % 3;
        g[6 + axis] = 1;
        g[3 + axis] += g[9] + gap;
      } else if (kinds[i] == 1) {
        g[6] = .25;
        const double length = world % 7 == 0 ? 0 : g[6] + g[9] + gap;
        g[3] += .6 * length;
        g[4] += .8 * length;
      } else {
        g[8] = 1;
        g[10] = .375;
        g[11] = .25;
        g[5] += g[11] + gap;
        g[14] = std::sin(.15);
        g[15] = std::cos(.15);
      }
    }
    DeviceBuffer<int> d_kinds(pairs), d_counts(pairs);
    DeviceBuffer<double> d_geometry(geometry.size()),
        d_contacts(contacts.size());
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    check(cudaMemcpy(d_kinds.data, kinds.data(), kinds.size() * sizeof(int),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_geometry.data, geometry.data(),
                     geometry.size() * sizeof(double), cudaMemcpyHostToDevice));
    const auto launch = [&] {
      rapide::collision::newton::newton_contacts(
          pairs, d_kinds.data, d_geometry.data, margin, d_counts.data,
          d_contacts.data, stream);
      check(cudaGetLastError());
    };
    const auto download_and_validate = [&] {
      check(cudaStreamSynchronize(stream));
      check(cudaMemcpy(counts.data(), d_counts.data,
                       counts.size() * sizeof(int), cudaMemcpyDeviceToHost));
      check(cudaMemcpy(contacts.data(), d_contacts.data,
                       contacts.size() * sizeof(double),
                       cudaMemcpyDeviceToHost));
      validate(kinds, geometry, counts, contacts, margin);
    };
    launch();
    download_and_validate();
    // Capture and replay the native launch with the same caller-owned buffers.
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    download_and_validate();
    // Move all pairs apart, replay, and verify stale contacts are cleared.
    for (int i = 0; i < pairs; ++i) {
      double *g = geometry.data() + i * 16;
      if (kinds[i] == 0) {
        for (int axis = 0; axis < 3; ++axis) {
          g[3 + axis] += 4 * g[6 + axis];
        }
      } else {
        g[5] += 4;
      }
    }
    check(cudaMemcpyAsync(d_geometry.data, geometry.data(),
                          geometry.size() * sizeof(double),
                          cudaMemcpyHostToDevice, stream));
    check(cudaGraphLaunch(executable, stream));
    download_and_validate();
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    rapide::collision::newton::newton_contacts(0, nullptr, nullptr, 0, nullptr,
                                               nullptr);
    std::cout
        << "PASS: " << worlds << " worlds, " << pairs
        << " pairs; sphere-plane, sphere-sphere, box-plane; analytic geometry, "
           "four-point manifolds, graph replay, stale-contact clearing.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
