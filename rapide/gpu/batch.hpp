#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/joints.hpp"
#include "rapide/model/forces.hpp"
#include <memory>
#include <span>

namespace rapide::gpu {

/** Optional CUDA-event stage durations for the last successful step, in ms.
 *  For step_with_contacts these are assembly, joint elimination, ADMM,
 *  recovery and residual checks, and integration, in that order.
 *  For concurrent groups, stage times sum each group's elapsed time and
 *  include overlap across streams. Use unprofiled wall time for throughput. */
struct StepTimings {
  float rows_ms = 0, matrix_ms = 0, decomposition_ms = 0;
  float reconstruction_ms = 0, integration_ms = 0;
};

/** Runtime probe; false if no usable CUDA device/driver is available. */
bool cuda_available() noexcept;

/** Many independent free-body or joint-constrained worlds sharing one model.
 * Link rapide_cuda. Model properties, state, and forces remain on the selected
 * CUDA device. Host transfers are explicit except for a status read per
 * attempt. Calls are synchronous and an instance is not safe for concurrent
 * use. Up to 128 bilateral joint rows; velocity-level Baumgarte stabilization.
 *  Uploads do not project poses or velocities. step_with_contacts accepts
 *  device contact buffers for a coupled ADMM solve with Baumgarte correction. */
class BatchSimulator {
public:
  BatchSimulator(Model model, std::size_t worlds, int device = 0,
                 JointSolverOptions options = {});
  ~BatchSimulator();
  BatchSimulator(const BatchSimulator &) = delete;
  BatchSimulator &operator=(const BatchSimulator &) = delete;
  BatchSimulator(BatchSimulator &&) = delete;
  BatchSimulator &operator=(BatchSimulator &&) = delete;

  const Model &model() const;
  std::size_t world_count() const;
  std::size_t joint_row_count() const;
  /** Total device workspace bytes allocated by this simulator (including
   *  states, forces, joint/contact workspaces, retry buffers and reports). */
  std::size_t workspace_bytes() const;
  double time() const;
  StepTimings timings() const;
  /** Solves the last step_with_contacts ran: one, plus each pass that
   *  settled which servos hold an effort limit. */
  int drive_limit_solves() const;
  /** Explicit download of the last committed solve diagnostics, one per world.
   *  Zero before the first step and after state replacement. */
  std::vector<JointSolveReport> joint_reports() const;
  /** Explicit download of all committed joint impulses in world-major,
   *  model row order (world_count() * joint_row_count() entries). Works for
   *  arbitrary row counts beyond max_joint_rows. Zero before first step and
   *  after state replacement. */
  std::vector<double> joint_impulses() const;
  /** Upload a full batch. Does not change time or applied forces. */
  void set_states(std::span<const State> states);
  /** Download a full batch; step() does not download body states. */
  std::vector<State> states() const;
  /** Copy two body poses per world directly into caller-owned CUDA memory.
   *  destination_entries must equal 14 * world_count(). Layout per world:
   *  A position xyz, quaternion xyzw, then B position xyz, quaternion xyzw.
   *  Copies committed state without a host state transfer. Synchronous on the
   *  simulator stream; the destination must be idle, on this simulator's
   * device, and large enough. Poses are body frames (no shape-local transform
   * applied).
   */
  void copy_pair_poses_to_device(BodyId a, BodyId b, double *destination,
                                 std::size_t destination_entries) const;
  /** Copy every body pose into caller-owned CUDA memory, world-major:
   *  entry (world * body_count + body) * 7 holds position xyz then quaternion
   *  xyzw. destination_entries must equal 7 * body_count * world_count().
   *  Otherwise as copy_pair_poses_to_device. */
  void copy_poses_to_device(double *destination,
                            std::size_t destination_entries) const;
  /** Persistent world forces and COM torques; initially zero. */
  void set_forces(std::span<const Forces> forces);
  /** Implicit PD servos on revolute joints, with the same gains and
   *  armature in every world; see JointDrive. Each world starts at the
   *  drive's target and target velocities are zero. Replaces all drives.
   *  Only step_with_contacts applies them. Hard joint rows plus drive
   *  rows must fit 128, where a servo with both an effort limit and
   *  armature counts two. A servo at its effort limit applies that
   *  limit as a constant torque. Each step checks which servos do against
   *  the solved rates and solves again when that changed in any world;
   *  see ContactSolverOptions::drive_limit_passes and
   *  ContactSolveReport::saturated_drives. This call rebuilds the device
   *  plan and resets solve reports. */
  void set_joint_drives(std::span<const JointDrive> drives);
  /** One position target per world and drive: targets[world * drives + i]. */
  void set_joint_targets(std::span<const double> targets);
  /** Advance all worlds with a shared timestep and world gravity.
   *  Numerical failure in any world leaves the entire batch and time unchanged.
   */
  void step(double dt, const Vec3 &gravity = Vec3{0, 0, -9.81});
  /** Coupled joint/contact ADMM velocity solve, then pose integration with no
   *  position projection. Contacts must describe current committed poses.
   *  All contact buffers must be complete/idle on this simulator's CUDA device.
   *  The total active row count must fit max_contact_solver_rows per world.
   *  Each active point uses one row if all are frictionless, three otherwise.
   *  Excess rows, bad input status, malformed contacts, nonconvergence or
   *  integration failure roll back the batch, time, and committed reports.
   *  First use or growth allocates workspace. Subsequent calls reuse it. */
  void step_with_contacts(double dt, DeviceContactBatch contacts,
                          ContactSolverOptions options = {},
                          const Vec3 &gravity = Vec3{0, 0, -9.81});
  /** Download diagnostics of the last successful contact step. Zero after
   *  construction/set_states; ordinary step() does not overwrite this history.
   */
  std::vector<ContactSolveReport> contact_reports() const;
  /** Complete variable-length impulse download of the last successful contact
   *  step in model order (joint rows first, then contact rows). Supports
   *  arbitrary active row counts beyond max_contact_solver_rows. */
  ContactImpulseBatch contact_impulses() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rapide::gpu
