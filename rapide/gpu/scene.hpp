#pragma once
#include "rapide/gpu/batch.hpp"

namespace rapide::gpu {
/** A robot, mechanism or loose object, repeated in every world of a scene. */
struct SceneRobot {
  Model model;
  int copies = 1;
  // Most contacts of one copy at a time.
  int contacts = 8;
};

/** Many worlds that each hold several robots, mechanisms and objects, which
 *  may touch each other. Joints can be of any type and form closed loops.
 *
 *  Contacts use scene body IDs: 0 is the fixed world, followed by the
 *  moving bodies of each copy in the order given, without its body 0.
 *  Each model must have body 0 as its only fixed body.
 *
 *  Tolerances of 1e-6 and above use an FP32 solve that is checked and
 *  corrected in FP64. If bodies are wedged so that no impulses undo every
 *  penetration, their world keeps the penetration for that step and reports
 *  accepted_fallback. Worlds it cannot finish, tighter tolerances and
 *  ContactPrecision::FP64 use a dense FP64 solve, to which the row limits
 *  of the build apply. */
class SceneSimulator {
public:
  SceneSimulator(std::vector<SceneRobot> robots, std::size_t worlds, int device = 0);
  ~SceneSimulator();
  SceneSimulator(const SceneSimulator &) = delete;
  SceneSimulator &operator=(const SceneSimulator &) = delete;

  /** Defaults for reinforcement learning. */
  static ContactSolverOptions default_options();

  std::size_t world_count() const;
  int body_count() const; // including the fixed world
  /** Scene ID of a model's body. */
  int body(int type, int copy, int body) const;
  /** Entry copy * world_count() + world of this type. */
  std::vector<State> states(int type) const;
  void set_states(int type, std::span<const State> states);
  /** One set of loads per entry, held until replaced. */
  void set_forces(int type, std::span<const Forces> forces);
  void set_joint_drives(int type, std::span<const JointDrive> drives);
  /** One target per drive for each entry. */
  void set_joint_targets(int type, std::span<const double> targets);
  /** As BatchSimulator::copy_poses_to_device, with scene body IDs. */
  void copy_poses_to_device(double *destination, std::size_t entries) const;
  void step(double dt, DeviceContactBatch contacts,
            ContactSolverOptions options = default_options(),
            const Vec3 &gravity = Vec3{0, 0, -9.81});
  /** Worlds that needed the dense FP64 solve in the last step. */
  int exact_worlds() const;
  /** Reports by type, ordered as states(): joint rows, then contacts. */
  std::vector<ContactSolveReport> contact_reports(int type) const;
  /** One per world: normal and two tangent impulses of every contact in
   *  input order, and the largest errors of its robots. */
  std::vector<ContactSolveReport> world_reports() const;
  std::size_t workspace_bytes() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rapide::gpu
