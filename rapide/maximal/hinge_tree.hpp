#pragma once
#include "rapide/model/model.hpp"

namespace rapide::maximal {

struct HingeEdge {
  int joint;
  int parent_edge; // -1 for a static parent
  bool reversed;
};

// Orient every hinge away from a static root. A loop, a second attachment
// to ground, a floating component or a different joint type disables the
// whole pass. Never close a spanning tree at the expense of another joint.
inline std::vector<HingeEdge> grounded_hinges(const Model &model) {
  std::vector<std::vector<int>> incident(model.bodies.size());
  for (int i = 0; i < int(model.joints.size()); ++i) {
    const auto &j = model.joints[i];
    if (j.type != JointType::Revolute) {
      return {};
    }
    incident[j.a].push_back(i);
    incident[j.b].push_back(i);
  }
  std::vector<int> incoming(model.bodies.size(), -2), queue;
  for (int i = 0; i < int(model.bodies.size()); ++i) {
    if (!model.bodies[i].dynamic()) {
      incoming[i] = -1;
      queue.push_back(i);
    }
  }
  std::vector<HingeEdge> edges;
  for (size_t k = 0; k < queue.size(); ++k) {
    const int parent = queue[k], prev = incoming[parent];
    for (int i : incident[parent]) {
      if (prev >= 0 && edges[prev].joint == i) {
        continue;
      }
      const auto &j = model.joints[i];
      const int child = j.a == parent ? j.b : j.a;
      if (incoming[child] != -2) {
        return {};
      }
      incoming[child] = int(edges.size());
      edges.push_back({i, prev, j.b == parent});
      queue.push_back(child);
    }
  }
  if (edges.size() != model.joints.size()) {
    return {};
  }
  return edges;
}

// Closing the poses eliminates the drift that normally contributes to
// the next Baumgarte bias. Instead target the chord of a hinge's arc.
// For constant incoming world angular velocities the quadratic terms
// are the difference of centripetal accelerations and the commutator in
// log(exp(-wa dt) exp(wb dt)). The latter is mapped into log coordinates.
inline Eigen::VectorXd hinge_curvature_bias(const Model &model,
                                           const State &state, double dt) {
  Eigen::VectorXd bias(5 * model.joints.size());
  for (int i = 0; i < int(model.joints.size()); ++i) {
    const auto &j = model.joints[i];
    const auto &a = state.bodies[j.a], &b = state.bodies[j.b];
    const Vec3 wa = a.pose.orientation * a.omega;
    const Vec3 wb = b.pose.orientation * b.omega;
    const Vec3 ra = a.pose.orientation * (j.frame_a.position - model.bodies[j.a].com);
    const Vec3 rb = b.pose.orientation * (j.frame_b.position - model.bodies[j.b].com);
    const auto qa = a.pose.orientation * j.frame_a.orientation;
    const auto qb = b.pose.orientation * j.frame_b.orientation;
    const Vec3 bend = inverse_left_jacobian(rotation_log(qa.conjugate() * qb)) *
                      (qa.conjugate() * wb.cross(wa));
    bias.segment<3>(5 * i) =
        (.5 * dt) * (wb.cross(wb.cross(rb)) - wa.cross(wa.cross(ra)));
    bias.segment<2>(5 * i + 3) = (.5 * dt) * bend.head<2>();
  }
  return bias;
}

// Keep the free twist from the independently integrated poses. Read each
// original parent before replacing it, then rebuild poses from the roots.
// Only the coordinates of omega change, preserving world angular velocity.
inline void project_hinges(const Model &model, State &state,
                           const std::vector<HingeEdge> &edges) {
  for (auto it = edges.rbegin(); it != edges.rend(); ++it) {
    const auto &j = model.joints[it->joint];
    const auto &a = state.bodies[j.a].pose.orientation;
    const auto &b = state.bodies[j.b].pose.orientation;
    const auto relative = (a * j.frame_a.orientation).conjugate() *
                          (b * j.frame_b.orientation);
    Eigen::Quaterniond twist(relative.w(), 0, 0, relative.z());
    if (!(twist.squaredNorm() > 1e-24)) {
      throw std::runtime_error("Undefined hinge twist at antiparallel axes");
    }
    const auto rotation = j.frame_a.orientation * twist.normalized() *
                          j.frame_b.orientation.conjugate();
    auto &body = state.bodies[it->reversed ? j.a : j.b];
    body.omega = body.pose.orientation * body.omega;
    body.pose.orientation = it->reversed ? rotation.conjugate() : rotation;
  }
  for (const auto &edge : edges) {
    const auto &j = model.joints[edge.joint];
    const int a = edge.reversed ? j.b : j.a, b = edge.reversed ? j.a : j.b;
    const auto &fa = edge.reversed ? j.frame_b : j.frame_a;
    const auto &fb = edge.reversed ? j.frame_a : j.frame_b;
    const auto &parent = state.bodies[a].pose;
    auto &body = state.bodies[b];
    auto &pose = body.pose;
    pose.orientation = (parent.orientation * pose.orientation).normalized();
    pose.position = parent.position +
                    parent.orientation * (fa.position - model.bodies[a].com) -
                    pose.orientation * (fb.position - model.bodies[b].com);
    body.omega = pose.orientation.conjugate() * body.omega;
  }
}

} // namespace rapide::maximal
