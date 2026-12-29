#pragma once
#include "rapide/contact/hard_contact.hpp"

namespace rapide::maximal {

struct ContactConstraints {
  std::vector<HardContact> contacts;
  Eigen::MatrixXd jacobian;
  Eigen::VectorXd gaps;
  Eigen::MatrixXd tangent_jacobian;
  std::vector<Mat3> frames;

  double penetration() const {
    return gaps.size() ? std::max(0., -gaps.minCoeff()) : 0.;
  }
};

/** Shared geometry validation and frames. ABA forms its own Jacobian in
 *  joint coordinates, without allocating a maximal constraint matrix. */
inline ContactConstraints query_contacts(const Model &model, const State &state,
                                          const ContactCallback &callback,
                                          double margin) {
  std::vector<HardContact> contacts;
  if (callback) {
    for (const auto &c : callback(model, state, margin)) {
      const int count = static_cast<int>(model.bodies.size());
      if (c.body_a < 0 || c.body_b < 0 || c.body_a >= count ||
          c.body_b >= count || c.body_a == c.body_b ||
          (!model.bodies[c.body_a].dynamic() &&
           !model.bodies[c.body_b].dynamic()) ||
          !c.point.allFinite() || !c.normal.allFinite() ||
          std::abs(c.normal.norm() - 1.) > 1e-8 || !std::isfinite(c.gap) ||
          !std::isfinite(c.friction) || c.friction < 0) {
        throw std::invalid_argument("Invalid hard contact");
      }
      if (c.gap <= margin) {
        contacts.push_back(c);
      }
    }
  }
  ContactConstraints out;
  out.contacts = std::move(contacts);
  out.gaps.resize(out.contacts.size());
  for (int row = 0; row < static_cast<int>(out.contacts.size()); ++row) {
    const auto &c = out.contacts[row];
    out.gaps(row) = c.gap;
    Mat3 frame;
    frame.col(0) = c.normal;
    frame.col(1) = c.normal.unitOrthogonal();
    frame.col(2) = c.normal.cross(frame.col(1));
    out.frames.push_back(frame);
  }
  return out;
}

/** Contact-point normal velocity is J*v in mixed body-angular/world-linear
 *  coordinates. Both bodies use the same point so impulses conserve momentum.
 */
inline ContactConstraints assemble_contacts(const Model &model,
                                            const State &state,
                                            const ContactCallback &callback,
                                            double margin) {
  auto out = query_contacts(model, state, callback, margin);
  out.jacobian.setZero(out.contacts.size(), model.nv);
  out.tangent_jacobian.setZero(2 * out.contacts.size(), model.nv);
  for (int row = 0; row < static_cast<int>(out.contacts.size()); ++row) {
    const auto &c = out.contacts[row];
    const auto &frame = out.frames[row];
    for (int side = 0; side < 2; ++side) {
      const int body = side == 0 ? c.body_a : c.body_b;
      const int offset = model.bodies[body].velocity_offset;
      if (offset < 0) {
        continue;
      }
      const double sign = side == 0 ? -1. : 1.;
      const auto &s = state.bodies[body];
      const Vec3 torque = s.pose.orientation.conjugate() *
                          (c.point - s.pose.position).cross(sign * c.normal);
      out.jacobian.block<1, 3>(row, offset) = torque.transpose();
      out.jacobian.block<1, 3>(row, offset + 3) = sign * c.normal.transpose();
      for (int tangent = 0; tangent < 2; ++tangent) {
        const Vec3 direction = sign * frame.col(tangent + 1);
        out.tangent_jacobian.block<1, 3>(2 * row + tangent, offset) =
            (s.pose.orientation.conjugate() *
             (c.point - s.pose.position).cross(direction))
                .transpose();
        out.tangent_jacobian.block<1, 3>(2 * row + tangent, offset + 3) =
            direction.transpose();
      }
    }
  }
  return out;
}

} // namespace rapide::maximal
