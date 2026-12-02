#pragma once
#include "rapide/maximal/admm.hpp"
#include "rapide/model/forces.hpp"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <numbers>
#include <memory>

namespace rapide {

struct LoopTireState {
  // Material coordinates: circumference-major, section-minor. Positive =
  // inward. Includes the fixed inner seam entries, which must remain zero.
  Eigen::VectorXd compression;
};

/** Barycentric contact on the reference triangulated surface. The outward
 * terrain normal and gap are world-expressed; offset includes collision skin.
 */
struct LoopTireContact {
  std::array<int, 3> nodes{0, 0, 0};
  Vec3 weights{1, 0, 0};
  Vec3 normal = Vec3::UnitZ();
  double gap = 0;
  Vec3 offset = Vec3::Zero();
  Vec3 surface_velocity = Vec3::Zero();
};

struct LoopTireResponse {
  BodyForce wrench;
  LoopTireState state;
  std::vector<Vec3> points;
  std::vector<Vec3> deformation_velocities;
  std::vector<double> normal_forces;
  double elastic_energy = 0, damping_power = 0;
};

/** Reduced 3D tire: elliptical cross-section loops coupled around a torus.
 * One normal displacement per node; the inner seam is fixed to the rigid rim.
 * Quadratic foundation, two-direction coupling and linearized section-area
 * preservation replace a full membrane/air solve. No bending or tire inertia.
 */
struct LoopTire {
  int circumference_nodes = 32, section_nodes = 12;
  double radius = .35, rim_radius = .23, width = .14;
  double max_deformation = .025;
  double foundation_stiffness = 200000;
  double circumference_tension = 1200, section_tension = 400;
  double section_area_stiffness = 800000;
  double damping = 2000, circumference_damping = 0, section_damping = 0;
  double friction = .8, slip_stiffness = 300;
  double tolerance = 1e-6, force_tolerance = .01;
  int max_iterations = 10000;

  int node_count() const { return circumference_nodes * section_nodes; }

  int dof_count() const { return circumference_nodes * (section_nodes - 1); }

  bool pinned(int node) const {
    return node % section_nodes == section_nodes / 2;
  }

  std::vector<std::array<int, 3>> triangles() const {
    validate();
    std::vector<std::array<int, 3>> result;
    for (int i = 0; i < circumference_nodes; ++i) {
      for (int j = 0; j < section_nodes; ++j) {
        const int a = i * section_nodes + j;
        const int b = ((i + 1) % circumference_nodes) * section_nodes + j;
        const int c = ((i + 1) % circumference_nodes) * section_nodes +
                      (j + 1) % section_nodes;
        const int d = i * section_nodes + (j + 1) % section_nodes;
        result.push_back({a, c, b});
        result.push_back({a, d, c});
      }
    }
    return result;
  }

  std::vector<Vec3> directions(const BodyState &wheel) const {
    validate();
    rapide::validate_pose(wheel.pose);
    std::vector<Vec3> result;
    const double a = (radius - rim_radius) / 2, b = width / 2;
    for (int i = 0; i < circumference_nodes; ++i) {
      const double theta = 2 * std::numbers::pi * i / circumference_nodes;
      const Vec3 radial{std::cos(theta), 0, std::sin(theta)};
      for (int j = 0; j < section_nodes; ++j) {
        const double phi = 2 * std::numbers::pi * j / section_nodes;
        const Vec3 normal =
            (std::cos(phi) / a * radial + std::sin(phi) / b * Vec3::UnitY())
                .normalized();
        result.push_back(wheel.pose.orientation * normal);
      }
    }
    return result;
  }

  std::vector<Vec3> vertices(const BodyState &wheel,
                             const LoopTireState &state = {}) const {
    const auto normals = directions(wheel);
    validate_state(state);
    const double major = (radius + rim_radius) / 2,
                 minor = (radius - rim_radius) / 2;
    std::vector<Vec3> result;
    for (int i = 0; i < circumference_nodes; ++i) {
      const double theta = 2 * std::numbers::pi * i / circumference_nodes;
      const Vec3 radial{std::cos(theta), 0, std::sin(theta)};
      for (int j = 0; j < section_nodes; ++j) {
        const int node = i * section_nodes + j;
        const double phi = 2 * std::numbers::pi * j / section_nodes;
        const Vec3 reference = (major + minor * std::cos(phi)) * radial +
                               width / 2 * std::sin(phi) * Vec3::UnitY();
        const double u = state.compression.size() ? state.compression[node] : 0;
        result.push_back(wheel.pose.position +
                         wheel.pose.orientation * reference -
                         u * normals[node]);
      }
    }
    return result;
  }

  LoopTireResponse compute(const BodyState &wheel,
                           const LoopTireState &previous,
                           const std::vector<LoopTireContact> &contacts,
                           double dt) const {
    const auto normals = directions(wheel);
    const auto rest = vertices(wheel);
    validate_state(previous);
    if (!std::isfinite(dt) || dt <= 0 || !wheel.velocity.allFinite() ||
        !wheel.omega.allFinite()) {
      throw std::invalid_argument("Invalid loop tire timestep or velocity");
    }
    const auto &system = prepared_system(dt);
    const auto &index = system.index;
    const auto &k = system.k;
    const auto &c = system.c;
    const auto &factor = system.factor;
    const int free = dof_count();
    Eigen::VectorXd old = Eigen::VectorXd::Zero(free);
    if (previous.compression.size()) {
      for (int i = 0; i < node_count(); ++i) {
        if (index[i] >= 0) {
          old[index[i]] = previous.compression[i];
        }
      }
    }
    Eigen::VectorXd u = factor.solve(c * old / dt);
    const int count = static_cast<int>(contacts.size());
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(count, free);
    Eigen::VectorXd gaps(count);
    for (int p = 0; p < count; ++p) {
      const auto &contact = contacts[p];
      if (!contact.weights.allFinite() || contact.weights.minCoeff() < 0 ||
          std::abs(contact.weights.sum() - 1) > 1e-8 ||
          !contact.normal.allFinite() ||
          std::abs(contact.normal.norm() - 1) > 1e-8 ||
          !std::isfinite(contact.gap) || !contact.offset.allFinite() ||
          !contact.surface_velocity.allFinite()) {
        throw std::invalid_argument("Invalid loop tire contact");
      }
      for (int j = 0; j < 3; ++j) {
        const int node = contact.nodes[j];
        if (node < 0 || node >= node_count()) {
          throw std::invalid_argument("Invalid loop tire contact node");
        }
        if (index[node] >= 0) {
          a(p, index[node]) -=
              contact.weights[j] * contact.normal.dot(normals[node]);
        }
      }
      gaps[p] = contact.gap;
      const double reachable_gap_change =
          max_deformation * a.row(p).lpNorm<1>();
      if (reachable_gap_change <= tolerance) {
        if (gaps[p] < -tolerance) {
          throw std::runtime_error(
              "Contact cannot be resolved by loop tire deformation");
        }
        a.row(p).setZero();
        gaps[p] = 0;
      } else if (gaps[p] - reachable_gap_change > tolerance) {
        // This constraint cannot activate anywhere inside the allowed range.
        // Removing it also avoids scaling nearly tangential inactive rows.
        a.row(p).setZero();
        gaps[p] = 0;
      }
    }
    const Eigen::MatrixXd influence =
        factor.solve(Eigen::MatrixXd(a.transpose()));
    Eigen::VectorXd lambda = Eigen::VectorXd::Zero(count);
    if (count) {
      const Eigen::VectorXd free_gap = gaps + a * u;
      if (free_gap.minCoeff() < -tolerance) {
        SolverOptions options;
        options.max_contact_iterations = max_iterations;
        options.contact_tolerance = tolerance;
        options.position_tolerance = options.orientation_tolerance =
            options.velocity_tolerance = 10 * tolerance;
        lambda = maximal::solve_contact_admm(a * influence, -free_gap, 0,
                                             options, {}, force_tolerance)
                     .impulses;
      }
    }
    u += influence * lambda;
    if (!u.allFinite() || u.cwiseAbs().maxCoeff() > max_deformation) {
      throw std::runtime_error("Loop tire exceeded its deformation range");
    }
    LoopTireResponse result;
    result.state.compression = Eigen::VectorXd::Zero(node_count());
    for (int i = 0; i < node_count(); ++i) {
      if (index[i] >= 0) {
        result.state.compression[i] = u[index[i]];
      }
    }
    result.elastic_energy = .5 * u.dot(k * u);
    const Eigen::VectorXd rate = (u - old) / dt;
    result.damping_power = rate.dot(c * rate);
    const Vec3 omega = wheel.pose.orientation * wheel.omega;
    for (int p = 0; p < count; ++p) {
      const auto &contact = contacts[p];
      Vec3 point = contact.offset, deformation_velocity = Vec3::Zero();
      for (int j = 0; j < 3; ++j) {
        const int node = contact.nodes[j];
        point += contact.weights[j] *
                 (rest[node] - result.state.compression[node] * normals[node]);
        if (index[node] >= 0) {
          deformation_velocity -=
              contact.weights[j] * rate[index[node]] * normals[node];
        }
      }
      const Vec3 arm = point - wheel.pose.position;
      Vec3 slip = wheel.velocity + omega.cross(arm) + deformation_velocity -
                  contact.surface_velocity;
      slip -= contact.normal.dot(slip) * contact.normal;
      Vec3 friction_force = -slip_stiffness * slip;
      if (friction_force.norm() > friction * lambda[p]) {
        friction_force *= friction * lambda[p] / friction_force.norm();
      }
      const Vec3 force = lambda[p] * contact.normal + friction_force;
      result.wrench.force += force;
      result.wrench.torque += arm.cross(force);
      result.points.push_back(point);
      result.deformation_velocities.push_back(deformation_velocity);
      result.normal_forces.push_back(lambda[p]);
    }
    return result;
  }

private:
  // Copies share an immutable prepared system. Parameter edits replace only
  // this instance's cache; world pose, history and contacts are never cached.
  struct System {
    std::array<double, 13> key;
    std::vector<int> index;
    Eigen::SparseMatrix<double> k, c;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> factor;
  };

  mutable std::shared_ptr<const System> system_;

  const System &prepared_system(double dt) const {
    const std::array<double, 13> key{
        double(circumference_nodes), double(section_nodes), radius, rim_radius,
        width, foundation_stiffness, circumference_tension, section_tension,
        section_area_stiffness, damping, circumference_damping, section_damping,
        dt};
    if (system_ && system_->key == key) {
      return *system_;
    }
    auto system = std::make_shared<System>();
    system->key = key;
    auto &index = system->index;
    index.assign(node_count(), -1);
    int free = 0;
    for (int i = 0; i < node_count(); ++i) {
      if (!pinned(i)) {
        index[i] = free++;
      }
    }
    const double ht = 2 * std::numbers::pi / circumference_nodes;
    const double hp = 2 * std::numbers::pi / section_nodes;
    const double normalization = 1 / (2 * std::numbers::pi);
    // First-order polygon area gradients, normalized to a mean displacement.
    Eigen::VectorXd area_weights(section_nodes);
    const double minor = (radius - rim_radius) / 2, half_width = width / 2;
    for (int j = 0; j < section_nodes; ++j) {
      const double phi = j * hp;
      const Eigen::Vector2d n =
          Eigen::Vector2d(std::cos(phi) / minor, std::sin(phi) / half_width)
              .normalized();
      const Eigen::Vector2d gradient{half_width * std::cos(phi) * std::sin(hp),
                                     minor * std::sin(phi) * std::sin(hp)};
      area_weights[j] = n.dot(gradient);
    }
    area_weights /= area_weights.sum();
    const auto assemble = [&](double foundation, double circumferential,
                              double section, double area) {
      std::vector<Eigen::Triplet<double>> entries;
      const auto add = [&](int a, int b, double value) {
        if (index[a] >= 0 && index[b] >= 0) {
          entries.emplace_back(index[a], index[b], value);
        }
      };
      const auto edge = [&](int a, int b, double value) {
        add(a, a, value);
        add(b, b, value);
        add(a, b, -value);
        add(b, a, -value);
      };
      for (int i = 0; i < circumference_nodes; ++i) {
        for (int j = 0; j < section_nodes; ++j) {
          const int node = i * section_nodes + j;
          add(node, node, foundation * ht * hp * normalization);
          edge(node, ((i + 1) % circumference_nodes) * section_nodes + j,
               circumferential * hp / ht * normalization);
          edge(node, i * section_nodes + (j + 1) % section_nodes,
               section * ht / hp * normalization);
          if (area > 0) {
            for (int k = 0; k < section_nodes; ++k) {
              add(node, i * section_nodes + k,
                  area * ht * area_weights[j] * area_weights[k]);
            }
          }
        }
      }
      Eigen::SparseMatrix<double> result(free, free);
      result.setFromTriplets(entries.begin(), entries.end());
      return result;
    };
    system->k = assemble(foundation_stiffness, circumference_tension,
                            section_tension, section_area_stiffness);
    system->c = assemble(damping, circumference_damping, section_damping, 0);
    const Eigen::SparseMatrix<double> h = system->k + system->c / dt;
    system->factor.compute(h);
    if (system->factor.info() != Eigen::Success) {
      throw std::runtime_error("Loop tire factorization failed");
    }
    system_ = std::move(system);
    return *system_;
  }

  void validate() const {
    if (circumference_nodes < 8 || circumference_nodes > 128 ||
        section_nodes < 8 || section_nodes > 32 || section_nodes % 2 ||
        max_iterations <= 0) {
      throw std::invalid_argument("Invalid loop tire resolution");
    }
    for (double value : {radius, rim_radius, width, max_deformation,
                         foundation_stiffness, tolerance, force_tolerance}) {
      if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument("Invalid loop tire parameters");
      }
    }
    if (rim_radius >= radius ||
        max_deformation >=
            .75 * std::min((radius - rim_radius) / 2, width / 2)) {
      throw std::invalid_argument(
          "Invalid loop tire dimensions or deformation limit");
    }
    for (double value : {circumference_tension, section_tension,
                         section_area_stiffness, damping, circumference_damping,
                         section_damping, friction, slip_stiffness}) {
      if (!std::isfinite(value) || value < 0) {
        throw std::invalid_argument("Invalid loop tire material");
      }
    }
  }

  void validate_state(const LoopTireState &state) const {
    if (!state.compression.size()) {
      return;
    }
    if (state.compression.size() != node_count() ||
        !state.compression.allFinite() ||
        state.compression.cwiseAbs().maxCoeff() > max_deformation) {
      throw std::invalid_argument("Invalid loop tire state");
    }
    for (int i = 0; i < node_count(); ++i) {
      if (pinned(i) && std::abs(state.compression[i]) > 1e-12) {
        throw std::invalid_argument("Loop tire inner seam must remain fixed");
      }
    }
  }
};
} // namespace rapide
