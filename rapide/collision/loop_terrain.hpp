#pragma once
#include "rapide/contact/loop_tire.hpp"
#include <coal/distance.h>
#include <coal/shape/geometric_shapes.h>
#include <limits>
#include <memory>

namespace rapide::collision {

struct LoopSurfaceQuery {
  std::vector<LoopTireContact> contacts;
  double minimum_clearance = std::numeric_limits<double>::infinity();
};

struct LoopTerrainResult {
  LoopTireResponse tire;
  std::vector<LoopTireContact> contacts;
  int iterations = 0;
  double penetration = 0;
};

/** Coal signed-distance contact over complete tire triangles, not a wire cage.
 * A small sphere swept over each face supplies skin thickness. Convex terrain
 * lets us minimize signed distance over a triangle with pairwise simplex steps.
 * Normals come from Coal and constraints use three material-node weights.
 */
class LoopTerrain {
public:
  double skin = .0005, margin = .002, query_padding = 1e-5;
  double search_tolerance = 1e-6, shape_tolerance = 5e-5;
  int search_iterations = 512, max_iterations = 40;

  void add(std::shared_ptr<coal::CollisionGeometry> geometry,
           const Pose &pose = {}) {
    if (!geometry) {
      throw std::invalid_argument("Null loop terrain geometry");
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
          "Loop terrain requires convex shapes or planes");
    }
    rapide::validate_pose(pose);
    auto object = std::make_shared<coal::CollisionObject>(std::move(geometry));
    object->setTransform(
        coal::Transform3s(pose.orientation.toRotationMatrix(), pose.position));
    object->computeAABB();
    objects_.push_back(std::move(object));
  }

  LoopSurfaceQuery query(const LoopTire &tire, const BodyState &wheel,
                         const LoopTireState &state,
                         const std::vector<LoopTireContact> &seeds = {}) const {
    validate();
    const auto points = tire.vertices(wheel, state),
               reference = tire.vertices(wheel);
    const auto faces = tire.triangles();
    for (const auto &seed : seeds) {
      if (!seed.weights.allFinite() || seed.weights.minCoeff() < 0 ||
          std::abs(seed.weights.sum() - 1) > 1e-8) {
        throw std::invalid_argument("Invalid loop terrain contact seed");
      }
      for (int node : seed.nodes) {
        if (node < 0 || node >= tire.node_count()) {
          throw std::invalid_argument("Invalid loop terrain seed node");
        }
      }
    }

    const double query_margin = margin + 2 * tire.max_deformation;
    coal::Sphere sphere(skin + query_padding);
    sphere.computeLocalAABB();
    coal::DistanceRequest request;
    request.enable_signed_distance = true;
    LoopSurfaceQuery result;
    std::vector<Vec3> locations;
    for (const auto &face : faces) {
      const Vec3 p0 = points[face[0]], p1 = points[face[1]],
                 p2 = points[face[2]];
      if ((p1 - p0).cross(p2 - p0).norm() < 1e-12) {
        throw std::runtime_error("Degenerate loop tire triangle");
      }
      const coal::AABB bounds(
          p0.cwiseMin(p1).cwiseMin(p2) - Vec3::Constant(skin),
          p0.cwiseMax(p1).cwiseMax(p2) + Vec3::Constant(skin));
      for (const auto &object : objects_) {
        if (bounds.distance(object->getAABB()) > query_margin) {
          continue;
        }
        coal::ComputeDistance distance(&sphere,
                                       object->collisionGeometry().get());
        const auto position = [&](const Vec3 &weights) -> Vec3 {
          return weights[0] * p0 + weights[1] * p1 + weights[2] * p2;
        };
        const auto sample = [&](const Vec3 &weights) {
          coal::DistanceResult hit;
          distance(coal::Transform3s(Mat3::Identity(), position(weights)),
                   object->getTransform(), request, hit);
          if (!std::isfinite(hit.min_distance) || !hit.normal.allFinite() ||
              hit.normal.norm() < 1e-10) {
            throw std::runtime_error("Invalid Coal loop tire distance");
          }
          return hit;
        };
        const auto append = [&](const Vec3 &weights,
                                const coal::DistanceResult &hit) {
          if (hit.min_distance + query_padding > query_margin) {
            return;
          }
          const Vec3 current = position(weights);
          const Vec3 normal = -hit.normal.normalized();
          for (size_t k = 0; k < locations.size(); ++k) {
            if ((locations[k] - current).norm() < 1e-7 &&
                (result.contacts[k].normal - normal).norm() < 1e-6) {
              return;
            }
          }
          const Vec3 rest = weights[0] * reference[face[0]] +
                            weights[1] * reference[face[1]] +
                            weights[2] * reference[face[2]];
          result.contacts.push_back(
              {face, weights, normal,
               hit.min_distance + query_padding + normal.dot(rest - current),
               -skin * normal});
          locations.push_back(current);
        };
        // Vertices protect a flat contact patch when the minimizer is
        // nonunique.
        for (int j = 0; j < 3; ++j) {
          append(Vec3::Unit(j), sample(Vec3::Unit(j)));
        }
        Vec3 weights = Vec3::Constant(1. / 3);
        auto hit = sample(weights);
        bool converged = false;
        for (int iteration = 0; iteration < search_iterations; ++iteration) {
          const Vec3 normal = -hit.normal.normalized();
          const Vec3 gradient{normal.dot(p0), normal.dot(p1), normal.dot(p2)};
          Eigen::Index enter;
          const double lower = gradient.minCoeff(&enter);
          const double error = std::max(0., gradient.dot(weights) - lower);
          if (error <= search_tolerance ||
              hit.min_distance + query_padding < -search_tolerance) {
            // Convexity gives a certified lower bound, including search error.
            result.minimum_clearance =
                std::min(result.minimum_clearance,
                         hit.min_distance + query_padding - error);
            append(weights, hit);
            converged = true;
            break;
          }
          int leave = -1;
          for (int j = 0; j < 3; ++j) {
            if (weights[j] > 1e-12 &&
                (leave < 0 || gradient[j] > gradient[leave])) {
              leave = j;
            }
          }
          if (leave < 0 || leave == enter) {
            break;
          }
          const Vec3 direction = Vec3::Unit(enter) - Vec3::Unit(leave);
          const Vec3 movement = points[face[enter]] - points[face[leave]];
          double lo = 0, hi = weights[leave];
          auto end = sample(weights + hi * direction);
          if (-end.normal.dot(movement) <= 0) {
            weights += hi * direction;
            weights[leave] = 0;
            hit = end;
          } else {
            for (int line = 0; line < 22; ++line) {
              const double mid = .5 * (lo + hi);
              auto trial = sample(weights + mid * direction);
              if (-trial.normal.dot(movement) < 0) {
                lo = mid;
              } else {
                hi = mid;
              }
            }
            weights += .5 * (lo + hi) * direction;
            hit = sample(weights);
          }
        }
        if (!converged) {
          // An inexact minimizer is usable if its conservative clearance bound
          // is retained. The outer solve checks this bound, never just the
          // sampled point, so exhausting the search cannot hide penetration.
          const Vec3 normal = -hit.normal.normalized();
          const Vec3 gradient{normal.dot(p0), normal.dot(p1), normal.dot(p2)};
          const double error =
              std::max(0., gradient.dot(weights) - gradient.minCoeff());
          result.minimum_clearance =
              std::min(result.minimum_clearance,
                       hit.min_distance + query_padding - error);
          append(weights, hit);
        }
        for (const auto &seed : seeds) {
          if (seed.nodes == face) {
            append(seed.weights, sample(seed.weights));
          }
        }
      }
    }
    return result;
  }

  LoopTerrainResult compute(const LoopTire &tire, const BodyState &wheel,
                            const LoopTireState &previous, double dt) const {
    validate();
    auto shape = tire.compute(wheel, previous, {}, dt).state;
    const auto predictor = shape;
    bool exterior = false;
    for (double fraction : {0., .01, .02, .04, .08, .16, .32, .64, 1.}) {
      shape.compression = (1 - fraction) * predictor.compression.array() +
                          fraction * tire.max_deformation;
      for (int i = 0; i < tire.node_count(); ++i) {
        if (tire.pinned(i)) {
          shape.compression[i] = 0;
        }
      }
      if (query(tire, wheel, shape).minimum_clearance >= 1e-5) {
        exterior = true;
        break;
      }
    }
    if (!exterior) {
      throw std::runtime_error("Loop tire cannot retract clear of terrain");
    }
    LoopTerrainResult result;
    std::vector<LoopTireContact> seeds;
    Eigen::VectorXd last_change = Eigen::VectorXd::Zero(tire.node_count());
    for (int iteration = 1; iteration <= max_iterations; ++iteration) {
      result.contacts = query(tire, wheel, shape, seeds).contacts;
      result.tire = tire.compute(wheel, previous, result.contacts, dt);
      for (size_t k = 0; k < result.contacts.size(); ++k) {
        const auto &contact = result.contacts[k];
        if (result.tire.normal_forces[k] > tire.force_tolerance &&
            std::none_of(seeds.begin(), seeds.end(),
                         [&](const LoopTireContact &s) {
                           return s.nodes == contact.nodes &&
                                  (s.weights - contact.weights).norm() < 1e-5;
                         })) {
          seeds.push_back(contact);
        }
      }
      const Eigen::VectorXd delta =
          result.tire.state.compression - shape.compression;
      const double change = delta.lpNorm<Eigen::Infinity>();
      const bool alternating = delta.dot(last_change) < 0;
      last_change = delta;
      result.iterations = iteration;
      if (alternating && change > shape_tolerance) {
        shape.compression += .5 * delta;
      } else {
        shape = result.tire.state;
      }
      if (change <= shape_tolerance) {
        const auto updated = query(tire, wheel, shape, seeds);
        result.penetration = std::max(0., -updated.minimum_clearance);
        if (result.penetration <= shape_tolerance) {
          return result;
        }
      }
    }
    throw std::runtime_error("Loop tire geometry iterations did not converge");
  }

private:
  std::vector<std::shared_ptr<coal::CollisionObject>> objects_;

  void validate() const {
    for (double x :
         {skin, margin, query_padding, search_tolerance, shape_tolerance}) {
      if (!std::isfinite(x) || x <= 0) {
        throw std::invalid_argument("Invalid loop terrain settings");
      }
    }
    if (search_iterations <= 0 || max_iterations <= 0 ||
        search_tolerance >= shape_tolerance) {
      throw std::invalid_argument("Invalid loop terrain iteration settings");
    }
  }
};
} // namespace rapide::collision
