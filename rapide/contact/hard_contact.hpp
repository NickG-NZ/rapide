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
};

} // namespace rapide
