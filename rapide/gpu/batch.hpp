#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/joints.hpp"
#include "rapide/model/forces.hpp"
#include <memory>
#include <span>

struct CUstream_st;

namespace rapide::gpu {

/** Optional CUDA-event stage durations for the last successful step, in ms.
 *  For step_with_contacts these are assembly, joint elimination, ADMM,
 *  recovery and residual checks, and integration, in that order.
 *  Articulated records all solver kernels together in decomposition_ms.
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
 * use. Maximal solvers support up to 128 bilateral joint rows.
 * Uploads do not project poses or velocities. All solvers support velocity-
 * level Baumgarte stabilization.
 * Articulated and ArticulatedFP32 bypass the maximal row limits for fixed, revolute
 * and prismatic forests with Standard integration. Use articulated_reports()
 * in place of joint_reports() and contact_reports() for this solver. */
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
  double time() const;
  StepTimings timings() const;
  /** Explicit download of the last committed solve diagnostics, one per world.
   *  Zero before the first step and after state replacement. */
  std::vector<JointSolveReport> joint_reports() const;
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
  /** Persistent world forces and COM torques; initially zero. */
  void set_forces(std::span<const Forces> forces);
  /** Both articulated solvers. Replace all unbounded implicit revolute drives.
   * Zero target velocity is required. An empty span restores passive joints.
   * Both step variants use the resident targets. */
  void set_joint_drives(std::span<const JointDrive> drives);
  /** One angle per world and drive, world-major in set_joint_drives order. */
  void set_joint_targets(std::span<const double> targets);
  /** Both articulated solvers. Write a committed snapshot to caller-owned FP32
   * CUDA buffers in authored order. Contiguous [world, body, 13] contains
   * origin xyz, quaternion xyzw, origin velocity xyz and angular velocity
   * xyz, all in world axes, including static body 0. Contiguous
   * [world, joint, 2] contains position and speed (zero for fixed joints).
   * Either buffer can be empty. Synchronous on the supplied CUDA stream. */
  void observe_device(std::span<float> bodies, std::span<float> joints,
                      CUstream_st *stream = nullptr) const;
  /** Both articulated solvers. Read contiguous FP32 CUDA [world, drive] targets
   * in set_joint_drives order on the producer's stream. Synchronous.
   * A nonfinite entry rejects the whole update and preserves old targets. */
  void set_joint_targets_device(std::span<const float> targets,
                                CUstream_st *stream = nullptr);
  /** Advance all worlds with a shared timestep and world gravity.
   *  Numerical failure in any world leaves the entire batch and time unchanged.
   */
  void step(double dt, const Vec3 &gravity = Vec3{0, 0, -9.81});
  /** Coupled joint/contact velocity solve, then pose integration with no
   *  position projection. Contacts must describe current committed poses.
   *  All contact buffers must be complete/idle on this simulator's CUDA device.
   *  ADMM requires at most max_contact_solver_rows active rows per world.
   *  Each active point uses one row if all are frictionless, three otherwise.
   *  Excess rows, bad input status, malformed contacts, nonconvergence or
   *  integration failure roll back the batch, time, and committed reports.
   *  Workspace grows as needed and is reused across steps. */
  void step_with_contacts(double dt, DeviceContactBatch contacts,
                          ContactSolverOptions options = {},
                          const Vec3 &gravity = Vec3{0, 0, -9.81});
  /** Articulated uses Coulomb PGS. The Baumgarte factors, position_slop,
   *  tolerance and max_iterations apply. Small cached systems can also
   *  use warm_start and a simultaneous sticking predictor.
   *  Reports cover the last successful step of either kind. Impulses are
   *  (normal, tangent 1, tangent 2) per active point in input order.
   *  ABA eliminates tree joints without computing their impulses. */
  struct ArticulatedReport {
    ArticulatedSolveReport solve;
    std::vector<Vec3> impulses;
  };
  std::vector<ArticulatedReport> articulated_reports() const;

  /** Download diagnostics of the last successful contact step. Zero after
   *  construction/set_states; ordinary step() does not overwrite this history.
   */
  std::vector<ContactSolveReport> contact_reports() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace rapide::gpu
