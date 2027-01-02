#pragma once
#include "rapide/gpu/scene.hpp"
#include "rapide/gpu/scene_fast.hpp"

namespace rapide::gpu {
/** FP64 solve of a few whole scenes, for worlds and tolerances beyond the
 *  fast one. Each robot's joints are eliminated densely and linked robots
 *  get one Newton or ADMM solve. Its memory grows with the square of the
 *  rows, and CMake's row limits apply. */
class ExactScene {
public:
  ExactScene(std::vector<SceneRobot> robots, std::size_t worlds, int linked, int device);
  ~ExactScene();
  void set_drives(int type, std::span<const JointDrive> drives);
  /** Current device buffers. A step swaps them. */
  detail::ExactPart part(int type) const;
  void forget(); // the next step does not follow the last one
  void step(double dt, DeviceContactBatch contacts, ContactSolverOptions options,
            detail::Vector gravity);
  std::size_t workspace_bytes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rapide::gpu
