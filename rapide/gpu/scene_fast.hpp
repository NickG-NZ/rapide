#pragma once
#include "rapide/gpu/block_plan.hpp"
#include "rapide/gpu/scene_kernels.hpp"

namespace rapide::gpu::detail {
// The fast solve of a scene. Joints of any type are eliminated in FP32 from
// the six directions of each touched body, contacts are swept in FP32, and
// residuals of the original equations in FP64 correct both. It needs no
// dense matrix over contacts or joints. Worlds it cannot finish to tolerance
// go to the exact solvers.
inline constexpr int max_touched = 32;

struct BlockView {
  const JointRow *rows = nullptr;
  const DriveGain *gains = nullptr;
  const int *gain_of_row = nullptr, *joint_of_row = nullptr;
  const JointBlock *joints = nullptr;
  const BlockLevel *levels = nullptr;
  const int *row_order = nullptr;
  const FactorRow *factor_rows = nullptr;
  const FactorTerm *factor_terms = nullptr;
  const MatrixRow *matrix_rows = nullptr;
  const Coupling *couplings = nullptr;
  const int *path_begin = nullptr, *path = nullptr, *place = nullptr;
  const int *path_rows = nullptr;
  const int *incident_begin = nullptr, *incident = nullptr;
  int row_count = 0, joint_count = 0, level_count = 0, matrix_count = 0;
  int size = 0, longest = 0, drive_count = 0;
  bool loops = false, bounded = false;
};

// An entry is one copy in one world: copy * worlds + world.
struct FastRobot {
  BlockView plan;
  const BodyProperties *bodies = nullptr;
  const double *state = nullptr, *forces = nullptr, *targets = nullptr;
  double *next = nullptr;
  ContactSolveReport *reports = nullptr;
  int copies = 0, moving = 0, first_body = 0, first_robot = 0;
  int capacity = 0, touch = 0; // contact sides and touched bodies per entry
  // Per entry. Jacobian rows hold both angular axes and B's linear one.
  double *jacobian = nullptr, *bias = nullptr, *softness = nullptr;
  double *impulse = nullptr, *free = nullptr, *twist = nullptr;
  double *error = nullptr;
  float *scale = nullptr, *factor = nullptr, *response = nullptr;
  int *sides = nullptr, *side_count = nullptr; // 2 * contact + (body is B)
  int *touched = nullptr, *touched_count = nullptr;
  int *changed = nullptr; // the joint matrix must be built again
  signed char *clamp = nullptr;
};

struct TouchSide {
  short robot, slot; // slot among the robot's touched bodies, or -1
};
struct ContactKey {
  int a, b;
};

// The largest of what one world holds.
struct SceneSize {
  int contacts, pairs; // pairs of bodies that touch
  int touched[max_robot_types]; // bodies with contacts on one robot
};

struct SceneStatus {
  int invalid; // world + 1
  int pending, changed, exact; // numbers of worlds
  SceneSize size;
};

// What judge does with worlds above the tolerance. Retry keeps them for the
// next pass. Settle first accepts those below the fallback tolerance. Hold
// also marks all it accepts as fallbacks and leaves the rest to the exact
// solver.
enum class FastPass { Retry, Settle, Hold };

struct FastScene {
  int types = 0, robots = 0, worlds = 0, capacity = 0;
  FastRobot robot[max_robot_types];
  DeviceContactBatch input;
  double *impulse = nullptr; // [world, contact, normal and two tangents]
  TouchSide *sides = nullptr;
  ContactKey *keys = nullptr;
  int *counts = nullptr;
  int *pending = nullptr; // worlds still to solve
  int *exact = nullptr;   // steps left to the exact solvers
  int *sweeps = nullptr;
  ContactSolveReport *reports = nullptr;
  SceneStatus *status = nullptr;
  Vector gravity{};
  double dt = 0;
  bool warm = false;
};

void fast_sort(const FastScene &scene, cudaStream_t stream);
void fast_joints(const FastScene &scene, ContactSolverOptions options, cudaStream_t stream);
// solved: contacts are final for this pass, so servo limits may switch.
void fast_settle(const FastScene &scene, ContactSolverOptions options, bool solved,
                 cudaStream_t stream);
void fast_respond(const FastScene &scene, const SceneSize &size, cudaStream_t stream);
// relax in (0, 1] scales every step, for worlds where full ones cycle.
void fast_sweep(const FastScene &scene, ContactSolverOptions options, int most, float relax,
                const SceneSize &size, cudaStream_t stream);
void fast_judge(const FastScene &scene, ContactSolverOptions options, FastPass pass,
                cudaStream_t stream);
void fast_finish(const FastScene &scene, cudaStream_t stream);
void fast_poses(const FastScene &scene, double *out, int body_count, cudaStream_t stream);

// One robot type of an exact scene, which holds size worlds.
struct ExactPart {
  double *state, *forces, *targets;
  const ContactSolveReport *reports;
  int rows;
};
void fast_export(const FastScene &scene, const int *list, int used, int size,
                 const ExactPart *parts, DeviceContact *contacts, int *counts, int *status,
                 cudaStream_t stream);
void fast_import(const FastScene &scene, const int *list, int used, int size,
                 const ExactPart *parts, cudaStream_t stream);
} // namespace rapide::gpu::detail
