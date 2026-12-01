#pragma once
#include "rapide/contact/ring_tire.hpp"
#include <coal/distance.h>
#include <coal/shape/geometric_shapes.h>
#include <memory>

namespace rapide::collision {

struct RingTerrainResult {
  RingTireResponse tire;
  std::vector<RingTireContact> contacts;
  int iterations = 0;
  double penetration = 0;
};

/** Static convex Coal terrain queried against the deforming ring profile.
 * Each segment is a swept sphere. Minimize sphere-to-terrain signed distance
 * along the segment, using Coal normals as distance derivatives. This avoids
 * thin-capsule EPA degeneracy while retaining contacts between tire nodes.
 * Terrain meshes must first be decomposed into convex pieces. No CCD.
 */
class RingTerrain {
public:
  double skin = .001;
  double margin = .003;
  double query_padding = 1e-5; // removed from returned gaps

  double shape_tolerance = 5e-5;
  int max_iterations = 40;

  void add(std::shared_ptr<coal::CollisionGeometry> geometry,
           const Pose &pose = {}) {
    if (!geometry) {
      throw std::invalid_argument("Null ring terrain geometry");
    }
    switch (geometry->getNodeType()) {
    case coal::GEOM_BOX:
    case coal::GEOM_SPHERE:
    case coal::GEOM_ELLIPSOID:
    case coal::GEOM_CAPSULE:
    case coal::GEOM_CYLINDER:
    case coal::GEOM_CONE:
    case coal::GEOM_CONVEX:
    case coal::GEOM_HALFSPACE:
    case coal::GEOM_PLANE:
      break;
    default:
      throw std::invalid_argument(
          "Ring terrain requires convex shapes or planes");
    }
    rapide::validate_pose(pose);
    auto object = std::make_shared<coal::CollisionObject>(std::move(geometry));
    object->setTransform(
        coal::Transform3s(pose.orientation.toRotationMatrix(), pose.position));
    object->computeAABB();
    objects_.push_back(std::move(object));
  }

  std::vector<RingTireContact>
  contacts(const RingTire &tire, const BodyState &wheel,
           const RingTireState &shape,
           const std::vector<double> &seeds = {}) const {
    validate();
    const double query_margin = margin + 2 * tire.max_compression;
    const auto points = tire.vertices(wheel, shape);
    const auto reference = tire.vertices(wheel, {});
    for (double angle : seeds) {
      if (!std::isfinite(angle) || angle < 0 || angle > 2 * std::numbers::pi) {
        throw std::invalid_argument("Invalid ring contact seed");
      }
    }
    std::vector<RingTireContact> result;
    coal::Sphere sphere(skin + query_padding);
    sphere.computeLocalAABB();
    coal::DistanceRequest request;
    request.enable_signed_distance = true;
    const auto append = [&](int i, double w, const coal::DistanceResult &hit) {
      if (hit.min_distance + query_padding > query_margin) {
        return;
      }
      const int j = (i + 1) % tire.nodes;
      RingTireContact contact;
      contact.angle = (i + w) * 2 * std::numbers::pi / tire.nodes;
      contact.normal = -hit.normal.normalized();
      const Vec3 current = (1 - w) * points[i] + w * points[j];
      const Vec3 rest = (1 - w) * reference[i] + w * reference[j];
      contact.gap =
          hit.min_distance + query_padding + contact.normal.dot(rest - current);
      contact.segment = true;
      contact.offset = -skin * contact.normal;
      for (const auto &existing : result) {
        if (std::abs(std::remainder(existing.angle - contact.angle,
                                    2 * std::numbers::pi)) < 1e-7 &&
            (existing.normal - contact.normal).norm() < 1e-6 &&
            std::abs(existing.gap - contact.gap) < 1e-7) {
          return;
        }
      }
      result.push_back(contact);
    };
    for (int i = 0; i < tire.nodes; ++i) {
      const int j = (i + 1) % tire.nodes;
      const Vec3 edge = points[j] - points[i];
      const double length = edge.norm();
      if (length < 1e-10) {
        throw std::runtime_error("Degenerate tire segment");
      }
      const coal::AABB bounds(
          points[i].cwiseMin(points[j]) - Vec3::Constant(skin),
          points[i].cwiseMax(points[j]) + Vec3::Constant(skin));
      for (const auto &object : objects_) {
        if (bounds.distance(object->getAABB()) > query_margin) {
          continue;
        }
        coal::ComputeDistance query(&sphere, object->collisionGeometry().get());
        const auto sample = [&](double w) {
          coal::DistanceResult hit;
          query(coal::Transform3s(Mat3::Identity(),
                                  (1 - w) * points[i] + w * points[j]),
                object->getTransform(), request, hit);
          if (!std::isfinite(hit.min_distance) || !hit.normal.allFinite() ||
              hit.normal.norm() < 1e-10) {
            throw std::runtime_error("Invalid Coal ring distance query");
          }
          return hit;
        };
        const auto left = sample(0), right = sample(1);
        append(i, 0, left);
        append(i, 1, right);
        // For a convex obstacle, signed clearance restricted to a segment is
        // convex. Its directional derivative is the outward normal dot edge.
        // A sign change brackets an interior minimum, including a sharp edge.
        if (-left.normal.dot(edge) < -1e-10 * length &&
            -right.normal.dot(edge) > 1e-10 * length) {
          double lo = 0, hi = 1;
          for (int iteration = 0; iteration < 20; ++iteration) {
            const double w = .5 * (lo + hi);
            const auto hit = sample(w);
            if (hi - lo < 1e-6 ||
                std::abs(hit.normal.dot(edge)) < 1e-10 * length) {
              append(i, w, hit);
              break;
            }
            if (-hit.normal.dot(edge) < 0) {
              lo = w;
            } else {
              hi = w;
            }
            if (iteration == 19) {
              append(i, w, hit);
            }
          }
        }
        // Preserve interior witnesses through flat-patch feature changes.
        for (double angle : seeds) {
          const double w = angle * tire.nodes / (2 * std::numbers::pi) - i;
          if (w > 1e-5 && w < 1 - 1e-5) {
            append(i, w, sample(w));
          }
        }
      }
    }
    return result;
  }

  /** Sequential fixed-geometry QPs. The damping history stays fixed throughout
   * the outer iterations. Failure to converge is explicit, never a silent pass.
   */
  RingTerrainResult compute(const RingTire &tire, const BodyState &wheel,
                            const RingTireState &previous, double dt) const {
    validate();
    RingTerrainResult result;
    auto shape = tire.compute(wheel, previous, {}, dt).state;
    // Retract the predictor only as far as needed to start outside terrain.
    // Starting deep inside a corner can select an inaccessible exit face;
    // starting at the rim unnecessarily gives poor linearizations as well.
    const auto predictor = shape;
    const auto rest = tire.vertices(wheel, {});
    bool exterior = false;
    for (double fraction : {0., .01, .02, .04, .08, .16, .32, .64, 1.}) {
      shape.compression = (1 - fraction) * predictor.compression.array() +
                          fraction * tire.max_compression;
      const auto current = tire.vertices(wheel, shape);
      exterior = true;
      for (const auto &contact : contacts(tire, wheel, shape)) {
        const double sample = std::fmod(
            contact.angle * tire.nodes / (2 * std::numbers::pi), tire.nodes);
        const int i = static_cast<int>(sample), j = (i + 1) % tire.nodes;
        const double w = sample - i;
        const double gap =
            contact.gap + contact.normal.dot((1 - w) * (current[i] - rest[i]) +
                                             w * (current[j] - rest[j]));
        if (gap < 1e-5) {
          exterior = false;
          break;
        }
      }
      if (exterior) {
        break;
      }
    }
    if (!exterior) {
      throw std::runtime_error(
          "Ring tire contracted profile cannot clear terrain");
    }
    std::vector<double> seeds;
    Eigen::VectorXd last_change = Eigen::VectorXd::Zero(tire.nodes);
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
      result.contacts = contacts(tire, wheel, shape, seeds);
      for (const auto &contact : result.contacts) {
        if (std::none_of(seeds.begin(), seeds.end(), [&](double angle) {
              return std::abs(std::remainder(angle - contact.angle,
                                             2 * std::numbers::pi)) < 1e-5;
            })) {
          seeds.push_back(contact.angle);
        }
      }
      result.tire = tire.compute(wheel, previous, result.contacts, dt);
      const Eigen::VectorXd delta =
          result.tire.state.compression - shape.compression;
      const double change = delta.lpNorm<Eigen::Infinity>();
      const bool alternating = delta.dot(last_change) < 0;
      last_change = delta;
      if (alternating && change > shape_tolerance) {
        shape.compression += .5 * delta;
      } else {
        shape = result.tire.state;
      }
      result.iterations = iteration;
      if (change <= shape_tolerance) {
        const auto updated = contacts(tire, wheel, shape, seeds);
        const auto reference = tire.vertices(wheel, {});
        const auto current = tire.vertices(wheel, shape);
        result.penetration = 0;
        for (const auto &contact : updated) {
          double sample = std::fmod(
              contact.angle * tire.nodes / (2 * std::numbers::pi), tire.nodes);
          const int i = static_cast<int>(sample);
          const int j = (i + 1) % tire.nodes;
          const double w = sample - i;
          const double gap =
              contact.gap +
              contact.normal.dot((1 - w) * (current[i] - reference[i]) +
                                 w * (current[j] - reference[j]));
          result.penetration = std::max(result.penetration, -gap);
        }
        if (result.penetration <= shape_tolerance) {
          return result;
        }
      }
    }
    throw std::runtime_error(
        "Ring terrain geometry iterations did not converge");
  }

private:
  std::vector<std::shared_ptr<coal::CollisionObject>> objects_;
  void validate() const {
    if (!std::isfinite(skin) || skin <= 0 || !std::isfinite(margin) ||
        margin <= 0 || !std::isfinite(query_padding) || query_padding <= 0 ||
        !std::isfinite(shape_tolerance) || shape_tolerance <= 0 ||
        max_iterations <= 0) {
      throw std::invalid_argument("Invalid ring terrain settings");
    }
  }
};
} // namespace rapide::collision
