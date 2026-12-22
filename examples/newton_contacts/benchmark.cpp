#include "rapide/collision/newton/complex.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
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

int main(int argc, char **argv) {
  try {
    const bool warm_start =
        argc == 2 && std::string_view(argv[1]) == "--warm-start";
    require(argc == 1 || warm_start,
            "Usage: gpu_contact_benchmark [--warm-start]");
    constexpr int capacity = 32, warmup = 20, steps = 200;
    using Clock = std::chrono::steady_clock;
    const auto milliseconds = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::cout << std::setprecision(10)
              << "worlds,mu,trial,warmup_steps,measured_steps,dt,wall_ms,pose_"
                 "ms,collision_pack_ms,solve_integrate_ms,world_steps_per_"
                 "second,last_mean_iterations,last_max_iterations,last_mean_"
                 "contacts,max_height_error,max_normal_speed,max_slide,"
                 "warm_start\n";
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
    for (int worlds : {1, 64, 256, 1024, 4096}) {
      Buffer<double> poses(worlds * 14), geometry(worlds * capacity * 7);
      Buffer<int> counts(worlds), status(worlds);
      Buffer<DeviceContact> contacts(worlds * capacity);
      cudaStream_t stream;
      check(cudaStreamCreate(&stream));
      for (double friction : {0., .6}) {
        for (int trial = 0; trial < 3; ++trial) {
          BatchSimulator batch(model, worlds);
          auto initial = std::vector<State>(worlds, model.initial_state);
          for (int w = 0; w < worlds; ++w) {
            initial[w].bodies[box].pose.position.z() += .001 * (w % 17);
            initial[w].bodies[box].velocity.x() = .2;
          }
          batch.set_states(initial);
          ContactSolverOptions options;
          options.sticking_predictor = true;
          options.warm_start = warm_start;
          options.contact_baumgarte = .2;
          options.position_slop = 1e-5;
          options.tolerance = options.impulse_tolerance = 1e-7;
          options.max_iterations = 10000;
          double wall_ms = 0, pose_ms = 0, collision_ms = 0, solve_ms = 0;
          for (int step = -warmup; step < steps; ++step) {
            const auto begin = Clock::now();
            batch.copy_pair_poses_to_device(0, box, poses.data, worlds * 14);
            const auto after_pose = Clock::now();
            newton_complex_contacts(worlds, terrain, hull, true, poses.data,
                                    .01, capacity, counts.data, status.data,
                                    geometry.data, stream);
            pack_newton_contacts(worlds, capacity, 0, box, friction,
                                 counts.data, geometry.data, contacts.data,
                                 stream);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            const auto after_collision = Clock::now();
            batch.step_with_contacts(
                .005, {contacts.data, counts.data, status.data, capacity},
                options);
            const auto end = Clock::now();
            if (step >= 0) {
              wall_ms += milliseconds(begin, end);
              pose_ms += milliseconds(begin, after_pose);
              collision_ms += milliseconds(after_pose, after_collision);
              solve_ms += milliseconds(after_collision, end);
            }
          }
          int max_iterations = 0;
          double mean_iterations = 0, mean_contacts = 0;
          for (const auto &r : batch.contact_reports()) {
            max_iterations = std::max(max_iterations, r.iterations);
            mean_iterations += double(r.iterations) / worlds;
            mean_contacts += double(r.contacts) / worlds;
            require(r.feasibility_error <= options.tolerance &&
                        r.complementarity_error <= options.tolerance &&
                        r.friction_error <= options.tolerance,
                    "Final residual exceeded tolerance");
          }
          const auto final = batch.states();
          double max_height_error = 0, max_normal_speed = 0, max_slide = 0;
          for (const auto &state : final) {
            const auto &body = state.bodies[box];
            max_height_error = std::max(max_height_error,
                                        std::abs(body.pose.position.z() - .5));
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
          std::cout << worlds << ',' << friction << ',' << trial << ','
                    << warmup << ',' << steps << ',' << .005 << ',' << wall_ms
                    << ',' << pose_ms << ',' << collision_ms << ',' << solve_ms
                    << ',' << double(worlds) * steps * 1000 / wall_ms << ','
                    << mean_iterations << ',' << max_iterations << ','
                    << mean_contacts << ',' << max_height_error << ','
                    << max_normal_speed << ',' << max_slide << ',' << warm_start
                    << std::endl;
        }
      }
      check(cudaStreamDestroy(stream));
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
