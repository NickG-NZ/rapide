#pragma once
#include "examples/foot_collision.hpp"
#include "examples/models/feet.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <cuda_runtime_api.h>

namespace rapide::examples {
template <class T> struct Device {
  T *data = nullptr;

  explicit Device(std::size_t n) {
    if (const auto code =
            cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T));
        code != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(code));
    }
  }

  ~Device() { cudaFree(data); }

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};

struct Ground {
  examples::FootLayout layout{};
  std::vector<int> links;
  int worlds;
  Device<double> poses;
  Device<gpu::DeviceContact> contacts;
  Device<int> counts, status;

  Ground(const Model &model, const examples::Feet &feet, int n)
      : worlds(n), poses(28 * n), contacts(n * std::max<std::size_t>(1, feet.spheres.size())), counts(n),
        status(n) {
    if (feet.spheres.empty()) {
      if (cudaMemset(counts.data, 0, n * sizeof(int)) != cudaSuccess ||
          cudaMemset(status.data, 0, n * sizeof(int)) != cudaSuccess) {
        throw std::runtime_error("Initialize empty contact batch");
      }
    }
    for (const auto &s : feet.spheres) {
      if (std::find(links.begin(), links.end(), s.body) == links.end()) {
        links.push_back(s.body);
      }
      const int slot =
          std::find(links.begin(), links.end(), s.body) - links.begin();
      const Vec3 d = s.center - model.bodies.at(s.body).com;
      if (layout.count == examples::FootLayout::limit || slot >= 4) {
        throw std::runtime_error("Foot layout overflow");
      }
      layout.spheres[layout.count++] = {
          s.body, slot, {d.x(), d.y(), d.z()}, s.radius};
    }
    if (links.size() % 2) {
      links.push_back(0);
    }
  }

  gpu::DeviceContactBatch detect(gpu::BatchSimulator &batch) {
    for (int i = 0; i < links.size(); i += 2) {
      batch.copy_pair_poses_to_device(links[i], links[i + 1],
                                      poses.data + 7 * i * worlds, 14 * worlds);
    }
    if (layout.count) {
      examples::detect_feet(layout, poses.data, worlds, contacts.data,
                            counts.data, status.data);
    }
    return {contacts.data, counts.data, status.data, layout.count};
  }
};
} // namespace rapide::examples
