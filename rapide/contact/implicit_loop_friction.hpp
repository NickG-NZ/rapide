#pragma once
#include "rapide/contact/loop_tire.hpp"
#include <Eigen/Cholesky>

namespace rapide {
struct ImplicitLoopFrictionResponse {
  BodyForce wrench; // Total tire load: replaces response.wrench, never add both.
  std::vector<Vec3> impulses;
  Vec3 velocity = Vec3::Zero(), omega = Vec3::Zero(); // World linear, body angular.
  int iterations = 0;
  double residual = 0; // Projected optimality residual, in m/s.
};

/** Implicit capped viscous friction for ONE FREE rigid body. Normal loads,
 * contact geometry and tire deformation velocities remain frozen. External
 * loads exclude the tire and gravity. The predictor matches MaximalBackend.
 * Joints/other simultaneous contacts require a constrained mass response and
 * must not use this independent-body approximation as a coupled bike solve.
 */
inline ImplicitLoopFrictionResponse implicit_loop_friction(
    const LoopTire &tire, const Body &body, const BodyState &wheel,
    const LoopTireResponse &normal_response,
    const std::vector<LoopTireContact> &contacts, double dt,
    const BodyForce &external = {}, const Vec3 &gravity = Vec3{0, 0, -9.81}) {
  const int count = static_cast<int>(contacts.size());
  if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(body.mass) || body.mass <= 0 ||
      !body.inertia.allFinite() || !body.inverse_inertia.allFinite() ||
      !wheel.velocity.allFinite() || !wheel.omega.allFinite() ||
      !external.force.allFinite() || !external.torque.allFinite() ||
      !gravity.allFinite() || !std::isfinite(tire.friction) || tire.friction < 0 ||
      !std::isfinite(tire.slip_stiffness) || tire.slip_stiffness < 0 ||
      normal_response.points.size() != contacts.size() ||
      normal_response.normal_forces.size() != contacts.size() ||
      normal_response.deformation_velocities.size() != contacts.size()) {
    throw std::invalid_argument("Invalid implicit loop friction inputs");
  }
  validate_pose(wheel.pose);
  ImplicitLoopFrictionResponse out;
  out.impulses.resize(count, Vec3::Zero());
  std::vector<int> active;
  for (int i = 0; i < count; ++i) {
    const double load = normal_response.normal_forces[i];
    if (!std::isfinite(load) || load < 0 || !contacts[i].normal.allFinite() ||
        std::abs(contacts[i].normal.norm() - 1) > 1e-8 ||
        !normal_response.points[i].allFinite() ||
        !normal_response.deformation_velocities[i].allFinite() ||
        !contacts[i].surface_velocity.allFinite()) {
      throw std::invalid_argument("Invalid implicit loop friction contact");
    }
    const Vec3 force = load * contacts[i].normal;
    out.wrench.force += force;
    out.wrench.torque += (normal_response.points[i] - wheel.pose.position).cross(force);
    if (load > 0 && tire.friction > 0 && tire.slip_stiffness > 0) {
      active.push_back(i);
    }
  }
  const auto rotation = wheel.pose.orientation;
  out.velocity = wheel.velocity + dt *
      (gravity + (external.force + out.wrench.force) / body.mass);
  out.omega = wheel.omega + dt * body.inverse_inertia *
      (rotation.conjugate() * (external.torque + out.wrench.torque) -
       wheel.omega.cross(body.inertia * wheel.omega));
  if (active.empty()) {
    return out;
  }
  const int rows = 2 * static_cast<int>(active.size());
  Eigen::MatrixXd j = Eigen::MatrixXd::Zero(rows, 6);
  Eigen::VectorXd slip(rows), caps(active.size());
  std::vector<Eigen::Matrix<double, 3, 2>> frames;
  for (int k = 0; k < static_cast<int>(active.size()); ++k) {
    const int i = active[k];
    const Vec3 normal = contacts[i].normal;
    Eigen::Matrix<double, 3, 2> frame;
    frame.col(0) = normal.unitOrthogonal();
    frame.col(1) = normal.cross(frame.col(0));
    frames.push_back(frame);
    const Vec3 arm = normal_response.points[i] - wheel.pose.position;
    for (int t = 0; t < 2; ++t) {
      j.block<1, 3>(2*k+t, 0) =
          (rotation.conjugate() * arm.cross(frame.col(t))).transpose();
      j.block<1, 3>(2*k+t, 3) = frame.col(t).transpose();
    }
    slip.segment<2>(2*k) = frame.transpose() *
        (out.velocity + (rotation * out.omega).cross(arm) +
         normal_response.deformation_velocities[i] - contacts[i].surface_velocity);
    caps[k] = dt * tire.friction * normal_response.normal_forces[i];
  }
  Eigen::Matrix<double, 6, 6> inverse_mass = Eigen::Matrix<double, 6, 6>::Zero();
  inverse_mass.topLeftCorner<3, 3>() = body.inverse_inertia;
  inverse_mass.bottomRightCorner<3, 3>() = Mat3::Identity() / body.mass;
  // min 1/2 p' (J M^-1 J' + I/(dt*c)) p + slip_free' p,
  // subject to each pair of tangential impulses lying in its Coulomb disk.
  Eigen::MatrixXd h = j * inverse_mass * j.transpose();
  h.diagonal().array() += 1. / (dt * tire.slip_stiffness);
  const double rho = h.diagonal().maxCoeff();
  Eigen::MatrixXd regularized = h;
  regularized.diagonal().array() += rho;
  Eigen::LLT<Eigen::MatrixXd> factor(regularized);
  if (factor.info() != Eigen::Success) {
    throw std::runtime_error("Implicit friction factorization failed");
  }
  const auto project = [&](Eigen::VectorXd p) {
    for (int k = 0; k < caps.size(); ++k) {
      const double length = p.segment<2>(2*k).norm();
      if (length > caps[k]) p.segment<2>(2*k) *= caps[k] / length;
    }
    return p;
  };
  Eigen::VectorXd p = Eigen::VectorXd::Zero(rows), dual = p;
  bool converged = false;
  for (int iteration = 1; iteration <= 10000; ++iteration) {
    const Eigen::VectorXd x = factor.solve(rho * (p - dual) - slip);
    p = project(x + dual);
    dual += x - p;
    out.iterations = iteration;
    out.residual = rho * (p - project(p - (h * p + slip) / rho))
                                .lpNorm<Eigen::Infinity>();
    if (out.residual <= 1e-8) {
      converged = true;
      break;
    }
  }
  if (!converged || !p.allFinite()) {
    throw std::runtime_error("Implicit loop friction did not converge");
  }
  const Eigen::VectorXd delta = inverse_mass * j.transpose() * p;
  out.omega += delta.head<3>();
  out.velocity += delta.tail<3>();
  for (int k = 0; k < static_cast<int>(active.size()); ++k) {
    const int i = active[k];
    out.impulses[i] = frames[k] * p.segment<2>(2*k);
    const Vec3 force = out.impulses[i] / dt;
    out.wrench.force += force;
    out.wrench.torque += (normal_response.points[i] - wheel.pose.position).cross(force);
  }
  return out;
}
} // namespace rapide
