#pragma once
#include "rapide/model/model.hpp"
#include <functional>

namespace rapide {

/** Contact at a world-space point. Normal points A to B and gap
 *  is negative in penetration. Positive impulse pushes B along the normal.
 *  friction is the dimensionless Coulomb coefficient; zero disables friction.
 */
struct HardContact {
  BodyId body_a, body_b;
  Vec3 point, normal;
  double gap;
  double friction = 0;
};

/** Return contacts within the requested positive gap margin. Queries may be
 *  repeated at trial poses during assembly and must not advance simulation. */
using ContactCallback = std::function<std::vector<HardContact>(
    const Model &, const State &, double margin)>;

/** CPU velocity solve. Work counts include rejected trials. */
struct ContactSolveStats {
  bool eliminated_joints = false;
  bool warm_started = false;
  bool sticking_prediction = false;
  bool dense_fallback = false;
  int newton_attempts = 0, newton_corrections = 0;
  int restarts = 0, drive_solves = 0, saturated_drives = 0;
  double penalty = 0;
  // CPU ABA uses block PGS, with a coupled solve on stalled supports.
  int pgs_sweeps = 0, coupled_iterations = 0;
};

struct ContactReport {
  std::vector<HardContact> contacts;
  Eigen::VectorXd impulses;
  int iterations = 0;
  double primal_error = 0;
  double dual_error = 0;
  double complementarity_error = 0;
  /** World-space tangential impulse on B, one column per contact. */
  Eigen::Matrix<double, 3, Eigen::Dynamic> tangent_impulses;
  double friction_error = 0;
  ContactSolveStats solver{};
};

} // namespace rapide
