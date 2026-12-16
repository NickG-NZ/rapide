#pragma once
#include "rapide/maximal/admm.hpp"
#include "rapide/model/forces.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <numbers>

namespace rapide {

/** A local terrain constraint on the undeformed ring. angle is a MATERIAL
 * coordinate: local radial direction (cos(angle), 0, sin(angle)). normal points
 * out of terrain, gap is signed clearance of that undeformed point. Contacts
 * may lie between nodes. Geometry must be refreshed for each wheel pose.
 */
struct RingTireContact {
  double angle = 0;
  Vec3 normal = Vec3::UnitZ();
  double gap = 0;
  Vec3 surface_velocity = Vec3::Zero();
  // Segment contacts interpolate endpoint positions, not just radial scalars.
  bool segment = false;
  Vec3 offset = Vec3::Zero(); // frozen world offset, e.g. collision skin
};

/** Store one state per wheel. Nodes rotate with the wheel, not the terrain. */
struct RingTireState {
  Eigen::VectorXd compression; // signed inward displacement; negative = outward
};

struct RingTireResponse {
  BodyForce wrench;
  RingTireState state;
  std::vector<Vec3> points;
  std::vector<double> normal_forces;
  double elastic_energy = 0;
  double damping_power = 0;
};

/** Small-deformation, massless radial ring; NOT a shell or pneumatic solver.
 * E = 1/2 integral (radial_stiffness*u^2 + tension*(du/dtheta)^2) dtheta.
 * Rayleigh damping has the same form. Coefficients are per radian, independent
 * of node count; pressure and sidewalls are lumped into radial_stiffness.
 * A backward-Euler variational update solves unilateral linearized contact.
 * No state mutation: commit response.state once per accepted timestep, never
 * inside a force callback that might be evaluated more than once.
 */
struct RingTire {
  int nodes = 64;
  double radius = .35;
  double max_compression = .08;
  double radial_stiffness = 20000;
  double tension = 200;
  double radial_damping = 200;
  double tension_damping = 0;
  double friction = .8;
  double slip_stiffness = 300;
  double tolerance = 1e-6;      // gap and complementarity residual tolerance
  double force_tolerance = .01; // ADMM multiplier splitting residual [N]
  int max_iterations = 10000;

  RingTireResponse compute(const BodyState &wheel,
                           const RingTireState &previous,
                           const std::vector<RingTireContact> &contacts,
                           double dt) const {
    validate();
    if (!std::isfinite(dt) || dt <= 0 || !wheel.pose.position.allFinite() ||
        !wheel.velocity.allFinite() || !wheel.omega.allFinite() ||
        !wheel.pose.orientation.coeffs().allFinite() ||
        std::abs(wheel.pose.orientation.norm() - 1) > 1e-8) {
      throw std::invalid_argument("Invalid ring tire timestep or wheel state");
    }
    Eigen::VectorXd old = Eigen::VectorXd::Zero(nodes);
    if (previous.compression.size()) {
      if (previous.compression.size() != nodes ||
          !previous.compression.allFinite() ||
          previous.compression.cwiseAbs().maxCoeff() > max_compression) {
        throw std::invalid_argument("Invalid ring tire history");
      }
      old = previous.compression;
    }
    const double h = 2 * std::numbers::pi / nodes;
    const auto matrix = [&](double radial, double neighbor) {
      Eigen::MatrixXd m =
          Eigen::MatrixXd::Identity(nodes, nodes) * (radial * h);
      for (int i = 0; i < nodes; ++i) {
        const int j = (i + 1) % nodes;
        m(i, i) += neighbor / h;
        m(j, j) += neighbor / h;
        m(i, j) -= neighbor / h;
        m(j, i) -= neighbor / h;
      }
      return m;
    };
    const Eigen::MatrixXd k = matrix(radial_stiffness, tension);
    const Eigen::MatrixXd c = matrix(radial_damping, tension_damping);
    const Eigen::MatrixXd system = k + c / dt;
    const Eigen::LDLT<Eigen::MatrixXd> factor(system);
    Eigen::VectorXd u = factor.solve(c * old / dt);
    const int count = static_cast<int>(contacts.size());
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(count, nodes);
    std::vector<Vec3> radial_a, radial_b;
    std::vector<int> indices;
    std::vector<double> weights;
    for (int p = 0; p < count; ++p) {
      const auto &contact = contacts[p];
      if (!std::isfinite(contact.angle) || !std::isfinite(contact.gap) ||
          !contact.normal.allFinite() ||
          std::abs(contact.normal.norm() - 1) > 1e-8 ||
          !contact.surface_velocity.allFinite() ||
          !contact.offset.allFinite()) {
        throw std::invalid_argument("Invalid ring tire contact");
      }
      double phase = std::fmod(contact.angle, 2 * std::numbers::pi);
      if (phase < 0) {
        phase += 2 * std::numbers::pi;
      }
      const double sample = phase / h;
      const int i = std::min(nodes - 1, static_cast<int>(sample));
      const double w = sample - i;
      const auto direction = [&](double angle) -> Vec3 {
        return wheel.pose.orientation *
               Vec3{std::cos(angle), 0, std::sin(angle)};
      };
      const Vec3 ra = direction(contact.segment ? i * h : phase);
      const Vec3 rb = direction(contact.segment ? (i + 1) * h : phase);
      a(p, i) = -contact.normal.dot(ra) * (1 - w);
      a(p, (i + 1) % nodes) = -contact.normal.dot(rb) * w;
      if (a.row(p).norm() <= 1e-8) {
        throw std::invalid_argument(
            "Contact has no radial deformation direction");
      }
      radial_a.push_back(ra);
      radial_b.push_back(rb);
      indices.push_back(i);
      weights.push_back(w);
    }
    // Reuse the simulator's nonnegative QP solver. Here its multipliers
    // have force units rather than impulse units; the algebra is identical.
    const Eigen::MatrixXd influence = factor.solve(a.transpose());
    Eigen::VectorXd lambda = Eigen::VectorXd::Zero(count);
    if (count) {
      const Eigen::MatrixXd gram = a * influence;
      Eigen::VectorXd free_gap = a * u;
      for (int p = 0; p < count; ++p) {
        free_gap[p] += contacts[p].gap;
      }
      SolverOptions options;
      options.max_contact_iterations = max_iterations;
      options.contact_tolerance = tolerance;
      options.position_tolerance = options.orientation_tolerance =
          options.velocity_tolerance = 10 * tolerance;
      if (free_gap.minCoeff() < -tolerance) {
        lambda = maximal::solve_contact_admm(gram, -free_gap, 0, options, {},
                                             force_tolerance)
                     .impulses;
      }
    }
    u += influence * lambda;
    if (!u.allFinite() || u.cwiseAbs().maxCoeff() > max_compression) {
      throw std::runtime_error(
          "Ring tire exceeded its small-deformation range: " +
          std::to_string(u.minCoeff()) + " to " + std::to_string(u.maxCoeff()));
    }
    RingTireResponse result;
    result.state.compression = u;
    result.elastic_energy = .5 * u.dot(k * u);
    const Eigen::VectorXd rate = (u - old) / dt;
    result.damping_power = rate.dot(c * rate);
    for (int p = 0; p < count; ++p) {
      const int i = indices[p];
      const int j = (i + 1) % nodes;
      const double w = weights[p];
      const Vec3 arm = (1 - w) * (radius - u[i]) * radial_a[p] +
                       w * (radius - u[j]) * radial_b[p] + contacts[p].offset;
      const Vec3 deformation_velocity =
          -(1 - w) * rate[i] * radial_a[p] - w * rate[j] * radial_b[p];
      Vec3 velocity = wheel.velocity +
                      (wheel.pose.orientation * wheel.omega).cross(arm) +
                      deformation_velocity - contacts[p].surface_velocity;
      velocity -= contacts[p].normal.dot(velocity) * contacts[p].normal;
      Vec3 tangential = -slip_stiffness * velocity;
      if (tangential.norm() > friction * lambda[p]) {
        tangential *= friction * lambda[p] / tangential.norm();
      }
      const Vec3 force = lambda[p] * contacts[p].normal + tangential;
      result.wrench.force += force;
      result.wrench.torque += arm.cross(force);
      result.points.push_back(wheel.pose.position + arm);
      result.normal_forces.push_back(lambda[p]);
    }
    return result;
  }

  /** World-space nodes of the piecewise-linear collision profile. */
  std::vector<Vec3> vertices(const BodyState &wheel,
                             const RingTireState &state) const {
    validate();
    rapide::validate_pose(wheel.pose);
    if (state.compression.size() &&
        (state.compression.size() != nodes || !state.compression.allFinite() ||
         state.compression.cwiseAbs().maxCoeff() > max_compression)) {
      throw std::invalid_argument("Invalid ring tire shape");
    }
    std::vector<Vec3> result;
    for (int i = 0; i < nodes; ++i) {
      const double angle = 2 * std::numbers::pi * i / nodes;
      const double u = state.compression.size() ? state.compression[i] : 0;
      result.push_back(wheel.pose.position +
                       wheel.pose.orientation *
                           Vec3{(radius - u) * std::cos(angle), 0,
                                (radius - u) * std::sin(angle)});
    }
    return result;
  }

  /** Sample an infinite static plane n.dot(x) = offset. Finite edges require
   * additional contacts (including between nodes); this is not a mesh detector.
   */
  std::vector<RingTireContact>
  plane_contacts(const BodyState &wheel, const Vec3 &normal = Vec3::UnitZ(),
                 double offset = 0) const {
    validate();
    if (!normal.allFinite() || std::abs(normal.norm() - 1) > 1e-8 ||
        !std::isfinite(offset)) {
      throw std::invalid_argument("Invalid ring tire plane");
    }
    std::vector<RingTireContact> result;
    for (int i = 0; i < nodes; ++i) {
      const double angle = 2 * std::numbers::pi * i / nodes;
      const Vec3 r =
          wheel.pose.orientation * Vec3{std::cos(angle), 0, std::sin(angle)};
      if (-normal.dot(r) <= 1e-6) {
        continue;
      }
      const double gap = normal.dot(wheel.pose.position + radius * r) - offset;
      if (gap <= 0) {
        result.push_back({angle, normal, gap});
      }
    }
    return result;
  }

private:
  void validate() const {
    for (double x : {radius, max_compression, radial_stiffness, tolerance,
                     force_tolerance}) {
      if (!std::isfinite(x) || x <= 0) {
        throw std::invalid_argument("Invalid ring tire parameters");
      }
    }
    for (double x :
         {tension, radial_damping, tension_damping, friction, slip_stiffness}) {
      if (!std::isfinite(x) || x < 0) {
        throw std::invalid_argument("Invalid ring tire parameters");
      }
    }
    if (nodes < 8 || nodes > 512 || max_iterations <= 0 ||
        max_compression >= radius) {
      throw std::invalid_argument(
          "Invalid ring tire resolution or compression limit");
    }
  }
};

} // namespace rapide
