// Contact solves near the row limit of this build: unit boxes in stacks on
// the ground, four frictional contacts under each box. Prints one CSV row per
// case. A case that cannot complete reports the step it failed at and why.
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime_api.h>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::gpu;

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(e));
  }
}

template <class T> struct Buffer {
  T *data = nullptr;
  std::size_t size;

  explicit Buffer(std::size_t n) : size(n) {
    check(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)));
  }

  ~Buffer() { cudaFree(data); }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;

  void upload(const std::vector<T> &host) {
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice));
  }
};

constexpr double margin = .01, friction = .5, dt = .005, drop = .002;

// Corners of each box's lower face against the ground or the box beneath.
int detect(const State &state, int boxes, int height, DeviceContact *out) {
  int count = 0;
  for (int box = 0; box < boxes; ++box) {
    const int body = box + 1, below = box % height ? body - 1 : 0;
    const auto &pose = state.bodies[body].pose;
    const double surface =
        below ? state.bodies[below].pose.position.z() + .5 : 0.;
    for (int corner = 0; corner < 4; ++corner) {
      const Vec3 p = pose.position +
                     pose.orientation *
                         Vec3(corner & 1 ? .5 : -.5, corner & 2 ? .5 : -.5, -.5);
      const double gap = p.z() - surface;
      if (gap <= margin) {
        out[count++] = {below,       body, {p.x(), p.y(), surface + gap / 2},
                        {0, 0, 1}, gap,  friction};
      }
    }
  }
  return count;
}

void run(int boxes, int height, int worlds, int steps) {
  ModelBuilder builder;
  for (int box = 0; box < boxes; ++box) {
    const int stack = box / height, level = box % height;
    builder.add_body("box" + std::to_string(box), 1, Mat3::Identity() / 6,
                     {{2. * (stack % 16), 2. * (stack / 16),
                       .5 + level + drop * (level + 1)}});
  }
  const auto model = builder.build();
  BatchSimulator batch(model, worlds);
  auto states = std::vector<State>(worlds, model.initial_state);
  for (int w = 0; w < worlds; ++w) {
    for (int box = 0; box < boxes; ++box) {
      auto &body = states[w].bodies[box + 1];
      body.pose.position.z() += 1e-5 * (w % 7);
      body.velocity.x() = .2;
    }
  }
  batch.set_states(states);
  const int capacity = 4 * boxes;
  Buffer<DeviceContact> contacts(std::size_t(worlds) * capacity);
  Buffer<int> counts(worlds), status(worlds);
  std::vector<DeviceContact> host(contacts.size);
  std::vector<int> count(worlds);
  status.upload(std::vector<int>(worlds, 0));
  ContactSolverOptions options;
  options.contact_baumgarte = .2;
  options.position_slop = 1e-5;
  options.tolerance = options.impulse_tolerance = 1e-7;
  options.max_iterations = 10000;
  using Clock = std::chrono::steady_clock;
  double solve_ms = 0, mean_iterations = 0;
  int max_iterations = 0, max_contacts = 0, done = 0;
  std::string failure;
  for (; done < steps; ++done) {
    for (int w = 0; w < worlds; ++w) {
      count[w] = detect(states[w], boxes, height,
                        host.data() + std::size_t(w) * capacity);
    }
    contacts.upload(host);
    counts.upload(count);
    const auto begin = Clock::now();
    try {
      batch.step_with_contacts(
          dt, {contacts.data, counts.data, status.data, capacity}, options);
    } catch (const std::runtime_error &e) {
      failure = e.what();
      break;
    }
    solve_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    for (const auto &r : batch.contact_reports()) {
      max_iterations = std::max(max_iterations, r.iterations);
      max_contacts = std::max(max_contacts, r.contacts);
      mean_iterations += double(r.iterations) / worlds;
    }
    states = batch.states();
  }
  double height_error = 0, speed = 0;
  for (const auto &state : states) {
    for (int box = 0; box < boxes; ++box) {
      const auto &body = state.bodies[box + 1];
      height_error = std::max(
          height_error, std::abs(body.pose.position.z() - .5 - box % height));
      speed = std::max(speed, body.velocity.norm());
    }
  }
  std::replace(failure.begin(), failure.end(), ',', ';');
  std::cout << max_contact_solver_rows << ',' << boxes << ',' << height << ','
            << 12 * boxes << ',' << worlds << ',' << done << ',' << steps << ','
            << max_contacts << ',' << (done ? solve_ms / done : 0.) << ','
            << (done ? mean_iterations / done : 0.) << ',' << max_iterations
            << ',' << height_error << ',' << speed << ',' << failure
            << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    // Usage: gpu_contact_capacity [steps [most_worlds]]
    const int steps = argc > 1 ? std::stoi(argv[1]) : 200;
    const int most_worlds = argc > 2 ? std::stoi(argv[2]) : 256;
    std::cout << std::setprecision(6)
              << "row_limit,boxes,stack_height,rows,worlds,steps_done,steps,"
                 "max_contacts,ms_per_step,mean_iterations,max_iterations,"
                 "max_height_error,max_speed,failure\n";
    const int most = max_contact_solver_rows / 12;
    for (int height : {1, 2, 4}) {
      std::set<int> sizes;
      for (int boxes : {4, 8, 16, 32, 64, most}) {
        if (boxes <= most) {
          sizes.insert(boxes / height * height);
        }
      }
      for (int boxes : sizes) {
        for (int worlds : {1, 64, 256}) {
          if (worlds <= most_worlds) {
            run(boxes, height, worlds, steps);
          }
        }
      }
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
