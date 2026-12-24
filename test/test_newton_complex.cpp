#include "rapide/collision/newton/complex.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using rapide::collision::newton::newton_complex_contacts;
using rapide::collision::newton::NewtonMesh;

namespace {
void checked(cudaError_t error) {
  if (error != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(error));
  }
}

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class T> struct Buffer {
  T *data = nullptr;

  explicit Buffer(size_t count) {
    checked(cudaMalloc(reinterpret_cast<void **>(&data), count * sizeof(T)));
  }

  ~Buffer() { cudaFree(data); }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

struct Stream {
  cudaStream_t value;

  Stream() { checked(cudaStreamCreate(&value)); }

  ~Stream() { cudaStreamDestroy(value); }
};

const std::vector<int> cube_triangles = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6,
                                         0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
                                         0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};

std::vector<float> cube_points(double scale) {
  std::vector<float> result;
  for (int i = 0; i < 8; ++i) {
    for (int axis = 0; axis < 3; ++axis) {
      result.push_back(float((i & (1 << axis) ? .5 : -.5) * scale));
    }
  }
  return result;
}

// Transform a local vector by a rotation around X (independent of Warp).
std::array<double, 3> rotate(std::array<double, 3> p, double angle) {
  return {p[0], std::cos(angle) * p[1] - std::sin(angle) * p[2],
          std::sin(angle) * p[1] + std::cos(angle) * p[2]};
}

double run(double scale, bool terrain, bool tetrahedron) {
  const auto cube = cube_points(scale);
  std::vector<float> floor = {float(-2 * scale),
                              float(-2 * scale),
                              0,
                              float(2 * scale),
                              float(-2 * scale),
                              0,
                              float(2 * scale),
                              float(2 * scale),
                              0,
                              float(-2 * scale),
                              float(2 * scale),
                              0,
                              float(100 * scale),
                              0,
                              0,
                              float(101 * scale),
                              0,
                              0,
                              float(100 * scale),
                              float(scale),
                              0};
  const std::vector<int> floor_triangles{0, 1, 2, 0, 2, 3, 4, 5, 6};
  std::vector<float> tetra{-.5f, -.5f, -.25f, .5f, -.5f, -.25f,
                           0,    .5f,  -.25f, .1f, 0,    .75f};
  for (float &v : tetra) {
    v *= scale;
  }
  const std::vector<int> tetra_triangles{0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3};
  NewtonMesh a(terrain ? floor : cube,
               terrain ? floor_triangles : cube_triangles);
  NewtonMesh b(tetrahedron ? tetra : cube,
               tetrahedron ? tetra_triangles : cube_triangles);
  constexpr int queries = 129, capacity = 32;
  const double margin = .01 * scale;
  const double tolerance = 2.e-5 * std::max(1., scale);
  std::vector<double> poses(queries * 14), contacts(queries * capacity * 7);
  std::vector<int> counts(queries), status(queries);
  std::vector<double> gaps(queries), angles(queries);
  std::vector<bool> missed(queries);
  for (int i = 0; i < queries; ++i) {
    double *p = poses.data() + i * 14;
    // A large shared world translation must not destroy local contact accuracy.
    const double origin = std::array{0., 1.e3, 1.e6, 1.e9}[i % 4];
    p[0] = origin;
    p[1] = -origin;
    p[2] = origin;
    angles[i] = (i % 3) * .2;
    p[3] = std::sin(angles[i] / 2);
    p[6] = std::cos(angles[i] / 2);
    p[10] = p[3];
    p[13] = p[6];
    gaps[i] = std::array{-.125, 0., .005, .125}[(i / 4) % 4] * scale;
    const double height = (terrain ? 0. : .5) + (tetrahedron ? .25 : .5);
    // A finite terrain miss is geometrically different from an infinite plane.
    missed[i] = terrain && i % 11 == 0;
    auto delta = rotate({(missed[i] ? 4. : .125) * scale, .125 * scale,
                         height * scale + gaps[i]},
                        angles[i]);
    for (int axis = 0; axis < 3; ++axis) {
      p[7 + axis] = p[axis] + delta[axis];
    }
  }
  Buffer<double> d_poses(poses.size()), d_contacts(contacts.size());
  Buffer<int> d_counts(queries), d_status(queries);
  Stream stream;
  checked(cudaMemcpy(d_poses.data, poses.data(), poses.size() * sizeof(double),
                     cudaMemcpyHostToDevice));
  auto launch = [&](int cap) {
    newton_complex_contacts(queries, a, b, terrain, d_poses.data, margin, cap,
                            d_counts.data, d_status.data, d_contacts.data,
                            stream.value);
    checked(cudaGetLastError());
  };
  double max_error = 0;
  auto validate = [&](bool separated) {
    checked(cudaStreamSynchronize(stream.value));
    checked(cudaMemcpy(counts.data(), d_counts.data,
                       counts.size() * sizeof(int), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(status.data(), d_status.data,
                       status.size() * sizeof(int), cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(contacts.data(), d_contacts.data,
                       contacts.size() * sizeof(double),
                       cudaMemcpyDeviceToHost));
    for (int i = 0; i < queries; ++i) {
      const std::string label = " query=" + std::to_string(i) +
                                " scale=" + std::to_string(scale) +
                                " mesh=" + std::to_string(terrain) +
                                " tetra=" + std::to_string(tetrahedron);
      require(status[i] == 0,
              "Query status=" + std::to_string(status[i]) + label);
      const bool active = !separated && !missed[i] && gaps[i] <= margin;
      require((counts[i] > 0) == active,
              "Unexpected contact count=" + std::to_string(counts[i]) + label);
      require(counts[i] <= capacity, "Invalid count" + label);
      // Broad supporting faces should produce a manifold, not one unstable
      // point.
      if (active && !tetrahedron) {
        require(counts[i] >= 3, "Missing face manifold" + label);
      }
      const auto normal = rotate({0, 0, 1}, angles[i]);
      for (int slot = 0; slot < capacity; ++slot) {
        const double *c = contacts.data() + (i * capacity + slot) * 7;
        if (slot >= counts[i]) {
          for (int field = 0; field < 7; ++field) {
            require(c[field] == 0., "Stale slot" + label);
          }
          continue;
        }
        for (int field = 0; field < 7; ++field) {
          require(std::isfinite(c[field]), "Nonfinite contact" + label);
        }
        const double error = std::abs(c[0] - gaps[i]);
        max_error = std::max(max_error, error);
        require(error < tolerance,
                "Gap error=" + std::to_string(error) + label);
        for (int axis = 0; axis < 3; ++axis) {
          require(std::abs(c[4 + axis] - normal[axis]) < 1.e-3,
                  "Normal error" + label);
        }
        const double *p = poses.data() + i * 14;
        const auto local =
            rotate({c[1] - p[0], c[2] - p[1], c[3] - p[2]}, -angles[i]);
        require(std::abs(local[2] - ((terrain ? 0 : .5 * scale) +
                                     .5 * gaps[i])) < tolerance,
                "Midpoint plane error" + label);
        require(std::abs(local[0]) < 2 * scale &&
                    std::abs(local[1]) < 2 * scale,
                "Contact outside patch" + label);
      }
    }
  };
  launch(capacity);
  validate(false);
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  checked(
      cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
  launch(capacity);
  checked(cudaStreamEndCapture(stream.value, &graph));
  checked(cudaGraphInstantiate(&executable, graph, 0));
  checked(cudaGraphLaunch(executable, stream.value));
  validate(false);
  // Capacity exhaustion must be reported, never mistaken for a complete
  // manifold.
  launch(1);
  checked(cudaStreamSynchronize(stream.value));
  checked(cudaMemcpy(status.data(), d_status.data, status.size() * sizeof(int),
                     cudaMemcpyDeviceToHost));
  require(std::find(status.begin(), status.end(), 1) != status.end(),
          "Missing overflow report");
  for (int i = 0; i < queries; ++i) {
    const auto delta = rotate({0, 0, 8 * scale}, angles[i]);
    for (int axis = 0; axis < 3; ++axis) {
      poses[i * 14 + 7 + axis] += delta[axis];
    }
  }
  checked(cudaMemcpyAsync(d_poses.data, poses.data(),
                          poses.size() * sizeof(double), cudaMemcpyHostToDevice,
                          stream.value));
  checked(cudaGraphLaunch(executable, stream.value));
  validate(true);
  checked(cudaGraphExecDestroy(executable));
  checked(cudaGraphDestroy(graph));
  return max_error;
}
} // namespace

void validate_batch_connection() {
  constexpr int worlds = 67, capacity = 32;
  rapide::ModelBuilder builder;
  const auto body =
      builder.add_body("cube", 1, rapide::Mat3::Identity(), {{.125, .125, .6}});
  const auto model = builder.build();
  rapide::gpu::BatchSimulator batch(model, worlds);
  std::vector<rapide::State> states(worlds, model.initial_state);
  for (int i = 0; i < worlds; ++i) {
    states[i].bodies[body].pose.position.z() += .002 * (i % 10);
    states[i].bodies[body].pose.orientation = Eigen::Quaterniond(
        Eigen::AngleAxisd(.15 * (i % 4), rapide::Vec3::UnitZ()));
  }
  batch.set_states(states);
  const auto points = cube_points(1);
  const std::vector<float> floor{-2, -2, 0, 2, -2, 0, 2, 2, 0, -2, 2, 0};
  const std::vector<int> indices{0, 1, 2, 0, 2, 3};
  NewtonMesh a(floor, indices), b(points, cube_triangles);
  Buffer<double> poses(worlds * 14), contacts(worlds * capacity * 7);
  Buffer<int> counts(worlds), status(worlds);
  Stream stream;
  std::vector<double> host_contacts(worlds * capacity * 7);
  std::vector<int> host_counts(worlds), host_status(worlds);
  // Check host-side validation before any kernel can use an invalid
  // body/buffer.
  bool rejected = false;
  try {
    batch.copy_pair_poses_to_device(-1, body, poses.data, worlds * 14);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Pose export accepted an invalid body");
  rejected = false;
  try {
    batch.copy_pair_poses_to_device(0, body, poses.data, worlds * 14 - 1);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Pose export accepted a short buffer");
  for (int step = 0; step < 10; ++step) {
    // Device-to-device: no states() download or host pose upload in this path.
    batch.copy_pair_poses_to_device(0, body, poses.data, worlds * 14);
    newton_complex_contacts(worlds, a, b, true, poses.data, .01, capacity,
                            counts.data, status.data, contacts.data,
                            stream.value);
    checked(cudaGetLastError());
    checked(cudaStreamSynchronize(stream.value));
    checked(cudaMemcpy(host_counts.data(), counts.data, worlds * sizeof(int),
                       cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(host_status.data(), status.data, worlds * sizeof(int),
                       cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(host_contacts.data(), contacts.data,
                       host_contacts.size() * sizeof(double),
                       cudaMemcpyDeviceToHost));
    for (int world = 0; world < worlds; ++world) {
      const double z =
          .6 + .002 * (world % 10) - 9.81 * .02 * .02 * step * (step + 1) / 2;
      const double gap = z - .5;
      require(host_status[world] == 0, "Batch contact query failed");
      require((host_counts[world] > 0) == (gap <= .01),
              "Batch contact activation disagrees with free fall");
      for (int slot = 0; slot < host_counts[world]; ++slot) {
        const auto c = host_contacts.data() + (world * capacity + slot) * 7;
        require(std::abs(c[0] - gap) < 2.e-5,
                "Batch contact gap disagrees with free fall");
      }
    }
    batch.step(.02);
  }
  std::cout << "PASS: 67 Rapide GPU worlds, 10 pose exports/contact queries "
               "during free fall; no host pose round-trip.\n";
}

int main() {
  try {
    std::cout << "scale,triangle_mesh,tetrahedron,queries,max_gap_error\n";
    for (double scale : {.01, 1., 100.}) {
      for (bool mesh : {false, true}) {
        for (bool tetra : {false, true}) {
          const double error = run(scale, mesh, tetra);
          std::cout << scale << ',' << mesh << ',' << tetra << ",129," << error
                    << '\n';
        }
      }
    }
    validate_batch_connection();
    std::cout << "PASS: convex hulls, mesh BVH queries, asymmetric tetrahedra, "
                 "rotated manifolds, "
                 "large world offsets, graph replay, overflow reporting, and "
                 "stale-contact clearing.\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
