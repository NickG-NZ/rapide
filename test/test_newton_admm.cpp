#include "rapide/collision/newton/complex.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace rapide;
using namespace rapide::gpu;
using namespace rapide::collision::newton;

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(e));
  }
}

void require(bool b, const char *message) {
  if (!b) {
    throw std::runtime_error(message);
  }
}

template <class T> struct Buffer {
  T *data = nullptr;

  explicit Buffer(std::size_t n) {
    check(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)));
  }

  ~Buffer() { cudaFree(data); }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};
} // namespace

int main() {
  try {
    constexpr int worlds = 17, capacity = 32, steps = 200;
    ModelBuilder builder;
    const auto box =
        builder.add_body("box", 1, Mat3::Identity() / 6, {{0, 0, .6}});
    const auto model = builder.build();
    std::vector<float> vertices;
    for (int i = 0; i < 8; ++i) {
      for (int a = 0; a < 3; ++a) {
        vertices.push_back(i & (1 << a) ? .5f : -.5f);
      }
    }
    const std::vector<int> cube_indices = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6,
                                           0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
                                           0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
    const std::vector<float> plane = {-4, -4, 0, 4, -4, 0, 4, 4, 0, -4, 4, 0};
    const std::vector<int> plane_indices = {0, 1, 2, 0, 2, 3};
    NewtonMesh terrain(plane, plane_indices), hull(vertices, cube_indices);
    Buffer<double> poses(worlds * 14), geometry(worlds * capacity * 7);
    Buffer<int> counts(worlds), status(worlds);
    Buffer<DeviceContact> contacts(worlds * capacity);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    for (double friction : {0., .6}) {
      BatchSimulator batch(model, worlds);
      auto initial = std::vector<State>(worlds, model.initial_state);
      for (int w = 0; w < worlds; ++w) {
        initial[w].bodies[box].pose.position.z() += .001 * w;
        initial[w].bodies[box].velocity.x() = .2;
      }
      batch.set_states(initial);
      ContactSolverOptions options;
      options.contact_baumgarte = .2;
      options.position_slop = 1e-5;
      options.tolerance = options.impulse_tolerance = 1e-7;
      options.max_iterations = 10000;
      int max_iterations = 0;
      for (int step = 0; step < steps; ++step) {
        batch.copy_pair_poses_to_device(0, box, poses.data, worlds * 14);
        newton_complex_contacts(worlds, terrain, hull, true, poses.data, .01,
                                capacity, counts.data, status.data,
                                geometry.data, stream);
        pack_newton_contacts(worlds, capacity, 0, box, friction, counts.data,
                             geometry.data, contacts.data, stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        batch.step_with_contacts(
            .005, {contacts.data, counts.data, status.data, capacity}, options);
        for (const auto &r : batch.contact_reports()) {
          max_iterations = std::max(max_iterations, r.iterations);
          require(r.feasibility_error <= options.tolerance,
                  "Contact residual exceeded tolerance");
          require(r.complementarity_error <= options.tolerance,
                  "Contact complementarity exceeded tolerance");
        }
      }
      const auto final = batch.states();
      double max_height_error = 0, max_normal_speed = 0, max_slide = 0;
      for (const auto &state : final) {
        const auto &body = state.bodies[box];
        max_height_error =
            std::max(max_height_error, std::abs(body.pose.position.z() - .5));
        max_normal_speed =
            std::max(max_normal_speed, std::abs(body.velocity.z()));
        max_slide = std::max(max_slide, std::abs(body.velocity.x()));
        require(std::abs(body.pose.position.z() - .5) < 3e-4,
                "Box did not rest on the mesh");
        require(std::abs(body.velocity.z()) < 2e-4,
                "Box has residual normal motion");
        if (friction > 0) {
          require(std::abs(body.velocity.x()) < 2e-4,
                  "Friction did not stop sliding");
        } else {
          require(std::abs(body.velocity.x() - .2) < 2e-4,
                  "Frictionless contact changed tangential speed");
        }
      }
      std::cout << "mu=" << friction << ",worlds=" << worlds
                << ",steps=" << steps
                << ",max_height_error=" << max_height_error
                << ",max_normal_speed=" << max_normal_speed
                << ",max_slide=" << max_slide
                << ",max_admm_iterations=" << max_iterations << '\n';
    }
    check(cudaStreamDestroy(stream));
    std::cout << "PASS: Newton GPU mesh contacts -> coupled GPU ADMM/Baumgarte "
                 "-> resting/sliding box trajectories.\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
