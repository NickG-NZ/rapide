#include "rapide/collision/newton/shapes.hpp"
#include "rapide/gpu/batch.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapide;
using namespace rapide::gpu;
using namespace rapide::collision::newton;

namespace {
void check(cudaError_t e) {
  if (e != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(e));
  }
}

void require(bool b, const std::string &message) {
  if (!b) {
    throw std::runtime_error(message);
  }
}

template <class T> struct Buffer {
  T *data = nullptr;
  std::size_t size;

  explicit Buffer(std::size_t n) : size(n) {
    check(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)));
  }

  ~Buffer() { cudaFree(data); }

  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

template <class T> std::vector<T> download(const T *device, std::size_t n) {
  std::vector<T> host(n);
  check(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

Pose about_y(double angle, Vec3 position = Vec3::Zero()) {
  return {position, Eigen::Quaterniond(
                        Eigen::AngleAxisd(angle, Vec3::UnitY()))};
}

struct Mesh {
  std::vector<float> points;
  std::vector<int> triangles;
};

Mesh cube() {
  Mesh m;
  for (int i = 0; i < 8; ++i) {
    for (int a = 0; a < 3; ++a) {
      m.points.push_back(i & (1 << a) ? .5f : -.5f);
    }
  }
  m.triangles = {0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
                 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5};
  return m;
}

struct Result {
  std::vector<DeviceContact> contacts;
  std::vector<int> counts, status;
};

// One body per shape besides the world; poses[world][body - 1].
Result collide(const std::vector<Shape> &shapes,
               const std::vector<ShapePair> &pairs, std::size_t bodies,
               const std::vector<std::vector<Pose>> &poses, int capacity,
               double margin = .01) {
  const std::size_t worlds = poses.size();
  std::vector<double> host(worlds * bodies * 7, 0);
  for (std::size_t w = 0; w < worlds; ++w) {
    host[w * bodies * 7 + 6] = 1; // world body at the origin
    for (std::size_t b = 1; b < bodies; ++b) {
      const Pose &p = poses[w][b - 1];
      double *out = host.data() + (w * bodies + b) * 7;
      for (int axis = 0; axis < 3; ++axis) {
        out[axis] = p.position[axis];
      }
      out[3] = p.orientation.x();
      out[4] = p.orientation.y();
      out[5] = p.orientation.z();
      out[6] = p.orientation.w();
    }
  }
  Buffer<double> device(host.size());
  check(cudaMemcpy(device.data, host.data(), host.size() * sizeof(double),
                   cudaMemcpyHostToDevice));
  ShapeContacts query(shapes, pairs, bodies, worlds, capacity, margin);
  query.collide(device.data);
  check(cudaDeviceSynchronize());
  const auto batch = query.contacts();
  return {download(batch.contacts, worlds * capacity),
          download(batch.counts, worlds), download(batch.status, worlds)};
}

// A shape resting 1 mm into the ground plane, at several world offsets.
void resting(const std::string &name, Shape shape, double height, int minimum,
             int maximum) {
  constexpr int capacity = 8;
  const std::vector<double> offsets{0, 1e3, 1e6};
  shape.body = 1;
  std::vector<std::vector<Pose>> poses;
  for (double offset : offsets) {
    poses.push_back({Pose{{offset, -offset, height - .001}}});
  }
  // The plane is listed second to exercise the reordering by shape type.
  const auto r =
      collide({shape, {ShapeType::Plane, 0}}, {{0, 1, .5}}, 2, poses, capacity);
  for (std::size_t w = 0; w < offsets.size(); ++w) {
    require(r.status[w] == 0, name + ": plane query status");
    require(r.counts[w] >= minimum && r.counts[w] <= maximum,
            name + ": plane contact count " + std::to_string(r.counts[w]));
    for (int i = 0; i < r.counts[w]; ++i) {
      const auto &c = r.contacts[w * capacity + i];
      require(c.a == 0 && c.b == 1 && c.friction == .5,
              name + ": plane contact bodies or friction");
      require(std::abs(c.gap + .001) < 2e-5, name + ": plane gap");
      require(std::abs(c.normal.z - 1) < 1e-5 && std::abs(c.normal.x) < 1e-5,
              name + ": plane normal");
      require(std::abs(c.point.z + .0005) < 2e-5, name + ": plane point");
      require(std::abs(c.point.x - offsets[w]) < 1 &&
                  std::abs(c.point.y + offsets[w]) < 1,
              name + ": plane point offset");
    }
  }
  std::cout << "plane-" << name << ": " << r.counts[0] << " contacts\n";
}

// Two shapes on separate bodies overlapping by 1 mm along x.
void facing(const std::string &name, Shape a, double reach_a, Shape b,
            double reach_b, int minimum) {
  constexpr int capacity = 8;
  a.body = 1;
  b.body = 2;
  const std::vector<double> offsets{0, 1e6};
  std::vector<std::vector<Pose>> poses;
  for (double offset : offsets) {
    poses.push_back({Pose{{offset, 5, 1}},
                     Pose{{offset + reach_a + reach_b - .001, 5, 1}}});
  }
  const auto r = collide({a, b}, {{0, 1, .25}}, 3, poses, capacity);
  for (std::size_t w = 0; w < offsets.size(); ++w) {
    require(r.status[w] == 0, name + ": status");
    require(r.counts[w] >= minimum,
            name + ": contact count " + std::to_string(r.counts[w]));
    for (int i = 0; i < r.counts[w]; ++i) {
      const auto &c = r.contacts[w * capacity + i];
      // The query may list the bodies in either order; the normal follows it.
      require((c.a == 1 && c.b == 2) || (c.a == 2 && c.b == 1),
              name + ": bodies");
      const double sign = c.a == 1 ? 1 : -1;
      require(std::abs(c.gap + .001) < 5e-5, name + ": gap");
      require(std::abs(c.normal.x - sign) < 1e-4, name + ": normal");
      require(std::abs(c.point.x - offsets[w] - reach_a + .0005) < 5e-5,
              name + ": point");
    }
  }
  std::cout << name << ": " << r.counts[0] << " contacts\n";
}

void geometry() {
  const Mesh mesh = cube();
  NewtonMesh hull(mesh.points, mesh.triangles);
  const Shape sphere{ShapeType::Sphere, 0, {}, {.2, 0, 0}};
  const Shape box{ShapeType::Box, 0, {}, {.3, .2, .1}};
  const Shape capsule{ShapeType::Capsule, 0, {}, {.1, .3, 0}};
  const Shape cylinder{ShapeType::Cylinder, 0, {}, {.2, .3, 0}};
  const Shape ellipsoid{ShapeType::Ellipsoid, 0, {}, {.3, .2, .1}};
  const Shape cone{ShapeType::Cone, 0, {}, {.2, .3, 0}};
  const Shape cube_hull{ShapeType::ConvexHull, 0, {}, Vec3::Zero(), &hull};
  Shape lying = capsule;
  lying.pose = about_y(std::numbers::pi / 2);
  Shape tipped = cone;
  tipped.pose = about_y(std::numbers::pi / 2); // base towards -x

  resting("sphere", sphere, .2, 1, 1);
  resting("box", box, .1, 4, 4);
  resting("capsule", capsule, .4, 1, 1);
  resting("lying capsule", lying, .1, 2, 2);
  resting("cylinder", cylinder, .3, 3, 4);
  resting("ellipsoid", ellipsoid, .1, 1, 1);
  resting("cone", cone, .3, 3, 5);
  resting("hull", cube_hull, .5, 4, 5);

  facing("sphere-sphere", sphere, .2, sphere, .2, 1);
  facing("sphere-box", sphere, .2, box, .3, 1);
  facing("sphere-capsule", sphere, .2, capsule, .1, 1);
  facing("sphere-cylinder", sphere, .2, cylinder, .2, 1);
  facing("capsule-capsule", capsule, .1, capsule, .1, 1);
  facing("capsule-box", capsule, .1, box, .3, 2);
  facing("capsule-cylinder", capsule, .1, cylinder, .2, 1);
  facing("ellipsoid-box", ellipsoid, .3, box, .3, 1);
  facing("cylinder-box", cylinder, .2, box, .3, 2);
  facing("box-box", box, .3, box, .3, 4);
  facing("box-cone", box, .3, tipped, .3, 3);
  facing("box-hull", box, .3, cube_hull, .5, 4);
  facing("hull-hull", cube_hull, .5, cube_hull, .5, 4);
  // Listed with the higher shape type first.
  facing("box-sphere", box, .3, sphere, .2, 1);

  // Beyond the margin there is no contact; within it the gap is positive.
  Shape lifted = box;
  lifted.body = 1;
  const auto apart = collide({{ShapeType::Plane, 0}, lifted}, {{0, 1, 0}}, 2,
                             {{Pose{{0, 0, .2}}}, {Pose{{0, 0, .105}}}}, 8);
  require(apart.counts[0] == 0 && apart.status[0] == 0, "separated box");
  require(apart.counts[1] == 4 && std::abs(apart.contacts[8].gap - .005) < 2e-5,
          "speculative box");

  // More contacts than slots invalidates only that world.
  const auto full = collide({{ShapeType::Plane, 0}, lifted}, {{0, 1, 0}}, 2,
                            {{Pose{{0, 0, .1}}}, {Pose{{0, 0, .5}}}}, 3);
  require(full.status[0] == 1 && full.counts[0] == 0, "capacity overflow");
  require(full.status[1] == 0 && full.counts[1] == 0, "world beside overflow");

  // Deeply overlapping curved shapes: Newton may fail to find a normal. Such a
  // world must be flagged, never returned with a contact lacking a unit normal.
  Shape egg_a = ellipsoid, egg_b = ellipsoid;
  egg_a.body = 1;
  egg_b.body = 2;
  std::vector<std::vector<Pose>> overlapping;
  for (int i = 0; i < 64; ++i) {
    const Eigen::Quaterniond qa(
        Eigen::AngleAxisd(.7 * i, Vec3(1, .3 * i, -.2).normalized()));
    const Eigen::Quaterniond qb(
        Eigen::AngleAxisd(1.3 * i, Vec3(-.4, 1, .1 * i).normalized()));
    overlapping.push_back({Pose{Vec3::Zero(), qa},
                           Pose{{.02 * (i % 8), .015 * (i % 5), .01 * (i % 3)},
                                qb}});
  }
  const auto deep =
      collide({egg_a, egg_b}, {{0, 1, 0}}, 3, overlapping, 8);
  int flagged = 0;
  for (std::size_t w = 0; w < overlapping.size(); ++w) {
    flagged += deep.status[w] == 2;
    require(deep.status[w] == 0 || deep.counts[w] == 0,
            "flagged world kept contacts");
    for (int i = 0; i < deep.counts[w]; ++i) {
      const auto &n = deep.contacts[w * 8 + i].normal;
      require(std::abs(std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z) - 1) < 2e-3,
              "contact without a unit normal");
    }
  }
  std::cout << "deep ellipsoid overlap: " << flagged << " of "
            << overlapping.size() << " worlds flagged\n";

  for (const auto &bad : std::vector<std::vector<ShapePair>>{
           {{0, 0, 0}}, {{0, 2, 0}}, {{0, 1, -1}}}) {
    bool rejected = false;
    try {
      ShapeContacts query(std::vector<Shape>{{ShapeType::Plane, 0}, lifted},
                          bad, 2, 1, 8, .01);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "invalid pair accepted");
  }
}

// Shapes dropped a few millimetres onto a plane, with a box stacked on a box,
// through the coupled contact solve until they rest.
void settle() {
  constexpr int worlds = 17, capacity = 48, steps = 400;
  const Mesh mesh = cube();
  NewtonMesh hull_mesh(mesh.points, mesh.triangles);
  ModelBuilder builder;
  const Mat3 inertia = Mat3::Identity() / 6;
  const double drop = .004;
  const auto box = builder.add_body("box", 1, inertia, {{0, 0, .5 + drop}});
  const auto top = builder.add_body("top", 1, inertia, {{0, 0, 1.5 + 2 * drop}});
  const auto ball = builder.add_body("ball", 1, inertia, {{3, 0, .3 + drop}});
  const auto rod = builder.add_body("rod", 1, inertia, {{6, 0, .2 + drop}});
  const auto drum = builder.add_body("drum", 1, inertia, {{0, 3, .25 + drop}});
  const auto hull = builder.add_body("hull", 1, inertia, {{3, 3, .5 + drop}});
  const auto egg = builder.add_body("egg", 1, inertia, {{6, 3, .2 + drop}});
  const auto model = builder.build();
  const std::vector<Shape> shapes{
      {ShapeType::Plane, 0},
      {ShapeType::Box, box, {}, {.5, .5, .5}},
      {ShapeType::Box, top, {}, {.5, .5, .5}},
      {ShapeType::Sphere, ball, {}, {.3, 0, 0}},
      {ShapeType::Capsule, rod, about_y(std::numbers::pi / 2), {.2, .4, 0}},
      {ShapeType::Cylinder, drum, {}, {.3, .25, 0}},
      {ShapeType::ConvexHull, hull, {}, Vec3::Zero(), &hull_mesh},
      {ShapeType::Ellipsoid, egg, {}, {.4, .3, .2}}};
  const std::vector<double> rest{.5, 1.5, .3, .2, .25, .5, .2};
  for (double friction : {0., .6}) {
    std::vector<ShapePair> pairs;
    for (int shape = 1; shape < int(shapes.size()); ++shape) {
      if (shape != 2) {
        pairs.push_back({0, shape, friction});
      }
    }
    pairs.push_back({1, 2, friction});
    const std::size_t bodies = model.bodies.size();
    BatchSimulator batch(model, worlds);
    auto initial = std::vector<State>(worlds, model.initial_state);
    for (int w = 0; w < worlds; ++w) {
      for (BodyId body : {box, top, hull}) {
        initial[w].bodies[body].pose.position.z() += .0002 * w;
        initial[w].bodies[body].velocity.x() = .2;
      }
    }
    batch.set_states(initial);
    ShapeContacts query(shapes, pairs, bodies, worlds, capacity, .01);
    Buffer<double> poses(worlds * bodies * 7);
    ContactSolverOptions options;
    options.contact_baumgarte = .2;
    options.position_slop = 1e-5;
    options.tolerance = options.impulse_tolerance = 1e-7;
    options.max_iterations = 10000;
    int max_iterations = 0, max_contacts = 0;
    for (int step = 0; step < steps; ++step) {
      batch.copy_poses_to_device(poses.data, poses.size);
      query.collide(poses.data);
      check(cudaDeviceSynchronize());
      batch.step_with_contacts(.005, query.contacts(), options);
      for (const auto &r : batch.contact_reports()) {
        max_iterations = std::max(max_iterations, r.iterations);
        max_contacts = std::max(max_contacts, r.contacts);
      }
    }
    double height_error = 0, normal_speed = 0, slide = 0;
    for (const auto &state : batch.states()) {
      for (std::size_t body = 1; body < bodies; ++body) {
        const auto &s = state.bodies[body];
        height_error = std::max(
            height_error, std::abs(s.pose.position.z() - rest[body - 1]));
        normal_speed = std::max(normal_speed, std::abs(s.velocity.z()));
      }
      for (BodyId body : {box, top, hull}) {
        const double speed = state.bodies[body].velocity.x();
        slide = std::max(slide, std::abs(speed - (friction > 0 ? 0 : .2)));
      }
    }
    std::cout << "mu=" << friction << ",worlds=" << worlds
              << ",steps=" << steps << ",max_contacts=" << max_contacts
              << ",max_height_error=" << height_error
              << ",max_normal_speed=" << normal_speed
              << ",max_slide_error=" << slide
              << ",max_admm_iterations=" << max_iterations << '\n';
    require(height_error < 3e-4, "A shape did not rest at its height");
    require(normal_speed < 2e-4, "A shape has residual normal motion");
    require(slide < 2e-4, friction > 0
                              ? "Friction did not stop sliding"
                              : "Frictionless contact changed sliding speed");
  }
}
} // namespace

int main() {
  try {
    geometry();
    std::cout << "PASS: Newton shape-pair geometry.\n";
    settle();
    std::cout << "PASS: Newton shape contacts -> coupled GPU ADMM/Baumgarte "
                 "-> resting shapes and a two-box stack.\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
