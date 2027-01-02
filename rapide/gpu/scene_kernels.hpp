#pragma once
#include "rapide/gpu/contact_kernels.hpp"

namespace rapide::gpu::detail {
inline constexpr int max_robot_types = 8;
inline constexpr int max_scene_robots = 32;

// One robot type. Its batch holds every copy: entry copy * worlds + world.
struct RobotView {
  int copies = 0, moving = 0; // moving bodies per copy, world body excluded
  int first_body = 0;         // scene ID of the first moving body of copy 0
  int first_robot = 0;        // index of copy 0 among all robots of a world
  int joint_rows = 0, capacity = 0;
  int joints = 0; // per copy
  DeviceContact *contacts = nullptr; // [copy, world, capacity]
  int *counts = nullptr, *status = nullptr;
  int *slots = nullptr;   // contact's index in the linked solve
  int *coupled = nullptr; // nonzero when this copy touches another robot
  const double *state = nullptr;
  ContactWorkspace ws;
};

struct SceneView {
  int types = 0, robots = 0, worlds = 0;
  RobotView robot[max_robot_types];
  // Contacts of the linked robots of each world, in input order.
  int capacity = 0;
  DeviceContact *contacts = nullptr;
  int *counts = nullptr, *status = nullptr;
  int *sides = nullptr; // moving robots at each linked contact
  int *pending = nullptr; // worlds left to the dense contact solve
  ContactWorkspace ws;
  double dt = 0;
};

void split_contacts(const SceneView &scene, DeviceContactBatch input,
                    int *failure, int *coupled, cudaStream_t stream);
void gather_scene(const SceneView &scene, ContactSolverOptions options,
                  int *failure, cudaStream_t stream);
// Solve the gathered systems robot by robot. Worlds it cannot finish stay
// marked in pending.
cudaError_t solve_scene(const SceneView &scene, ContactSolverOptions options,
                        cudaStream_t stream);
void scatter_scene(const SceneView &scene, cudaStream_t stream);

namespace hinge5 {
// Solve contact systems that already have no joints.
void launch_reduced_contacts(std::size_t worlds, DeviceContactBatch contacts,
                             ContactSolverOptions options, ContactWorkspace ws,
                             int *failure, cudaStream_t stream);
} // namespace hinge5
} // namespace rapide::gpu::detail
