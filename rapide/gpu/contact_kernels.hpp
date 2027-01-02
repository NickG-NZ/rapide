#pragma once
#include "rapide/gpu/contacts.hpp"
#include "rapide/gpu/kernels.hpp"

namespace rapide::gpu::detail {
// Only the body IDs survive assembly. For contact rows, [first,end)
// bounds all joint rows incident on either moving endpoint.
struct ContactEndpoints {
  int a, b;
  int first, end;
};

struct ContactWorkspace {
  int stride = 0;
  bool prefer_deferred = false;
  // One conservative 32-bit set of contact endpoints per scratch world.
  unsigned *body_mask = nullptr;
  ContactEndpoints *ids = nullptr;
  RowValues *rows = nullptr;
  double *matrix = nullptr, *factor = nullptr, *rhs = nullptr;
  double *scale = nullptr, *impulses = nullptr;
  ContactSolveReport *reports = nullptr;
  const ContactSolveReport *previous = nullptr; // non-owning, per step
  // On entry, reports can still contain the step before previous.
  bool older_valid = false;
  // When set, solve only worlds with a nonzero entry and leave the
  // candidate states and reports of all others untouched.
  const int *only = nullptr;
  // Scenes of several robots stop after elimination, solve the contacts of
  // linked robots together and resume at recovery.
  enum class Stage { Full, Reduce, Recover } stage = Stage::Full;
  // Worlds with a nonzero entry leave their contacts to the linked solve.
  const int *coupled = nullptr;
  // The system in matrix has already had its joints eliminated.
  bool reduced = false;
};

// Six timestamps for a normal step. The optional predictor records
// another elimination, ADMM and recovery before the regular pass.
inline constexpr int max_contact_events = 9;

#define RAPIDE_CONTACT_LAUNCHER                                                \
  cudaError_t launch_contact_step(                                             \
      const BodyProperties *bodies, int body_count, const JointRow *joints,    \
      int joint_rows, const double *state, const double *forces, double *next, \
      std::size_t worlds, Vector gravity, double dt,                           \
      DeviceContactBatch contacts, ContactSolverOptions options,               \
      ContactWorkspace ws, JointWorkspace jw, int *failure,                    \
      cudaStream_t stream, cudaEvent_t *events, int &event_count);             \
  cudaError_t launch_drive_limits(                                             \
      const JointRow *rows, int count, DriveInput drives, int body_count,      \
      const double *state, const double *next, std::size_t worlds,             \
      std::size_t active, ContactWorkspace ws, int *flags, int *saturated,     \
      cudaStream_t stream);                                                    \
  cudaError_t launch_drive_layout(const int *map, int bounded, int fast,       \
                                  std::size_t active, ContactWorkspace ws,     \
                                  cudaStream_t stream)
namespace hinge5 {
RAPIDE_CONTACT_LAUNCHER;
} // namespace hinge5
namespace hinge6 {
RAPIDE_CONTACT_LAUNCHER;
} // namespace hinge6
#undef RAPIDE_CONTACT_LAUNCHER
} // namespace rapide::gpu::detail
