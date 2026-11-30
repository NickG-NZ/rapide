#include "rapide/collision/coal.hpp"
#include "rapide/maximal/contact.hpp"
#include "rapide/simulator.hpp"
#include <Eigen/LU>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <numbers>

using namespace rapide;
using Catch::Approx;
namespace collision = rapide::collision;

static void attach_contacts(Simulator &sim, collision::World &world) {
  sim.set_contact_callback(
      [&world](const Model &, const State &state, double margin) {
        return world.hard_contacts(state, margin);
      });
}

static std::pair<Vec3, Vec3>
contact_wrench(const StepReport &report, const Vec3 &com, double dt,
               const Vec3 &translation = Vec3::Zero()) {
  Vec3 force = Vec3::Zero(), torque = Vec3::Zero();
  for (const auto *phase :
       {&report.contact, &report.contact_impact, &report.contact_projection}) {
    for (int i = 0; i < phase->impulses.size(); ++i) {
      REQUIRE(phase->impulses(i) >= 0);
      const auto &contact = phase->contacts[i];
      const Vec3 f = contact.normal * phase->impulses(i) / dt;
      force += f;
      const Vec3 center = phase == &report.contact ? com - translation : com;
      torque += (contact.point - center).cross(f);
    }
  }
  return {force, torque};
}

TEST_CASE("Box plane manifold spans four corners with rank three") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 1, Mat3::Identity(), {{0, 0, .099}});
  const auto model = builder.build();
  collision::World world(model);
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Box>(.6, .4, .2));
  REQUIRE(world.contacts(model.initial_state).size() == 1);
  const auto contacts = world.hard_contacts(model.initial_state, 1e-6);
  REQUIRE(contacts.size() == 4);
  for (const auto &c : contacts) {
    REQUIRE(c.gap == Approx(-.001));
    REQUIRE(std::abs(c.point.x()) == Approx(.3));
    REQUIRE(std::abs(c.point.y()) == Approx(.2));
    REQUIRE(c.point.z() == Approx(-.0005));
  }
  const auto rows = maximal::assemble_contacts(
      model, model.initial_state,
      [&](const Model &, const State &state, double margin) {
        return world.hard_contacts(state, margin);
      },
      1e-6);
  REQUIRE(rows.jacobian.fullPivLu().rank() == 3);
  auto separated = model.initial_state;
  separated.bodies[body].pose.position.z() = .1005;
  REQUIRE(world.contacts(separated).empty());
  const auto nearby = world.hard_contacts(separated, .001);
  REQUIRE(nearby.size() == 4);
  for (const auto &c : nearby) {
    REQUIRE(c.gap == Approx(.0005));
  }
  REQUIRE(world.hard_contacts(separated, 1e-6).empty());
}

TEST_CASE("Box contacts retain distinct gaps and transition to an edge") {
  const auto q = rotation_increment(Vec3{0, .05, 0});
  const double support = .3 * std::sin(.05) + .1 * std::cos(.05);
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 1, Mat3::Identity(), {{0, 0, support}, q});
  const auto model = builder.build();
  collision::World world(model);
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Box>(.6, .4, .2));
  const auto face = world.hard_contacts(model.initial_state, .04);
  REQUIRE(face.size() == 4);
  double largest_gap = 0;
  for (const auto &c : face) {
    largest_gap = std::max(largest_gap, c.gap);
    REQUIRE(c.point.z() == Approx(c.gap / 2).margin(1e-12));
  }
  REQUIRE(largest_gap == Approx(.6 * std::sin(.05)));
  REQUIRE(world.hard_contacts(model.initial_state, 1e-6).size() == 2);
}

TEST_CASE(
    "Plane manifolds respect collider transforms COM offsets and pair order") {
  for (bool reverse : {false, true}) {
    ModelBuilder builder;
    const Pose mount{{.4, -.2, .7}, rotation_increment(Vec3{.3, -.2, .4})};
    const Pose plane_local{{.2, .1, -.1},
                           rotation_increment(Vec3{-.2, .1, .2})};
    const auto plane_q = mount.orientation * plane_local.orientation;
    const Vec3 plane_origin =
        mount.position + mount.orientation * plane_local.position;
    const Vec3 normal = plane_q * Vec3::UnitZ();
    const Vec3 center = plane_origin + plane_q * Vec3{.15, -.07, .299};
    const Pose shape_local{{.03, -.04, .05},
                           rotation_increment(Vec3{.2, .1, -.3})};
    const auto body_q = plane_q * shape_local.orientation.conjugate();
    const Vec3 authored = center - body_q * shape_local.position;
    const auto ground = builder.add_static("ground", mount);
    const auto body = builder.add_body("box", 1, Mat3::Identity(),
                                       {authored, body_q}, {.04, -.03, .02});
    const auto model = builder.build();
    collision::World world(model);
    const auto add_plane = [&] {
      world.add(ground, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), .2),
                plane_local);
    };
    if (!reverse) {
      add_plane();
    }
    world.add(body, std::make_shared<coal::Box>(.6, .4, .2), shape_local);
    if (reverse) {
      add_plane();
    }
    const auto contacts = world.hard_contacts(model.initial_state, 1e-6);
    REQUIRE(contacts.size() == 4);
    for (const auto &c : contacts) {
      REQUIRE((c.normal - (reverse ? -normal : normal)).norm() < 1e-12);
      REQUIRE(c.body_a == (reverse ? body : ground));
      REQUIRE(c.gap == Approx(-.001).margin(1e-12));
      const Vec3 surface = c.point + .5 * c.gap * normal;
      const Vec3 local = plane_q.conjugate() * (surface - center);
      REQUIRE(std::abs(local.x()) == Approx(.3));
      REQUIRE(std::abs(local.y()) == Approx(.2));
      REQUIRE(local.z() == Approx(-.1));
    }
  }
}

TEST_CASE("Two sided planes generate outward manifolds on either side") {
  for (double side : {-1., 1.}) {
    ModelBuilder builder;
    const auto body =
        builder.add_body("box", 1, Mat3::Identity(), {{0, 0, side * .099}});
    const auto model = builder.build();
    collision::World world(model);
    world.add(0, std::make_shared<coal::Plane>(Vec3::UnitZ(), 0));
    world.add(body, std::make_shared<coal::Box>(.2, .2, .2));
    const auto contacts = world.hard_contacts(model.initial_state, 1e-6);
    REQUIRE(contacts.size() == 4);
    for (const auto &c : contacts) {
      REQUIRE(c.normal.z() == Approx(side));
      REQUIRE(c.gap == Approx(-.001));
    }
  }
}

TEST_CASE("Cylinder side endpoints regenerate as the cylinder rolls") {
  ModelBuilder builder;
  const auto q = rotation_increment(Vec3{0, std::numbers::pi / 2, 0});
  const auto body =
      builder.add_body("cylinder", 1, Mat3::Identity(), {{0, 0, .099}, q});
  const auto model = builder.build();
  collision::World world(model);
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Cylinder>(.1, .6));
  const auto first = world.hard_contacts(model.initial_state, 1e-6);
  REQUIRE(first.size() == 2);
  auto state = model.initial_state;
  state.bodies[body].pose.orientation = q * rotation_increment(Vec3{0, 0, .7});
  const auto rolled = world.hard_contacts(state, 1e-6);
  REQUIRE(rolled.size() == 2);
  for (size_t i = 0; i < 2; ++i) {
    REQUIRE(std::abs(first[i].point.x()) == Approx(.3));
    REQUIRE(first[i].point.y() == Approx(0).margin(1e-12));
    REQUIRE(first[i].gap == Approx(-.001));
    REQUIRE((first[i].point - rolled[i].point).norm() < 1e-12);
  }
}

TEST_CASE("Cylinder cap spans a rim and tilted cylinders keep the true deepest "
          "point") {
  for (double angle : {0., .2, std::numbers::pi / 2 - .01}) {
    const auto q = rotation_increment(Vec3{0, angle, 0});
    const double support =
        .3 * std::abs(std::cos(angle)) + .1 * std::abs(std::sin(angle));
    ModelBuilder builder;
    const auto body = builder.add_body("cylinder", 1, Mat3::Identity(),
                                       {{0, 0, support - .001}, q});
    const auto model = builder.build();
    collision::World world(model);
    world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
    world.add(body, std::make_shared<coal::Cylinder>(.1, .6));
    const auto contacts = world.hard_contacts(model.initial_state, 1e-6);
    REQUIRE(contacts.size() == (angle == 0 ? 8 : 1));
    for (const auto &c : contacts) {
      REQUIRE(c.gap == Approx(-.001).margin(1e-12));
      const Vec3 surface = c.point + .5 * c.gap * Vec3::UnitZ();
      const Vec3 local =
          q.conjugate() *
          (surface - model.initial_state.bodies[body].pose.position);
      REQUIRE(local.head<2>().norm() == Approx(.1));
      REQUIRE(std::abs(local.z()) == Approx(.3));
    }
  }
}

TEST_CASE("Box supports asymmetric load without assuming equal corner forces") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 2, .04 * Mat3::Identity(), {{0, 0, .1}});
  Simulator sim(builder.build());
  sim.gravity = {0, 0, -10};
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Box>(.6, .4, .2));
  attach_contacts(sim, world);
  auto forces = zero_forces(sim.model());
  forces[body].force = {0, 0, -10};
  forces[body].torque = {-.5, 1.5, 0};
  for (int i = 0; i < 50; ++i) {
    sim.step(.001, forces);
  }
  const auto &state = sim.state().bodies[body];
  const auto [force, torque] =
      contact_wrench(sim.report(), state.pose.position, .001);
  REQUIRE((force - Vec3{0, 0, 30}).norm() < 1e-6);
  REQUIRE((torque + forces[body].torque).norm() < 1e-6);
  REQUIRE(state.velocity.norm() < 1e-8);
  REQUIRE(state.omega.norm() < 1e-8);
  REQUIRE(sim.report().contact.contacts.size() == 4);
}

TEST_CASE("Box tips when the load is outside its support face") {
  ModelBuilder builder;
  const auto body =
      builder.add_body("box", 1, .02 * Mat3::Identity(), {{0, 0, .1}});
  Simulator sim(builder.build());
  sim.gravity.setZero();
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Box>(.6, .4, .2));
  attach_contacts(sim, world);
  auto forces = zero_forces(sim.model());
  forces[body].force = {0, 0, -10};
  forces[body].torque = {0, 4.5, 0};
  for (int i = 0; i < 20; ++i) {
    sim.step(.001, forces);
    REQUIRE(sim.report().penetration_error <= 1e-9);
  }
  REQUIRE(sim.state().bodies[body].omega.y() > .01);
  REQUIRE(world.hard_contacts(sim.state(), 1e-6).size() == 2);
}

TEST_CASE(
    "Cylinder line supports an offset COM while rolling without friction") {
  ModelBuilder builder;
  const auto q = rotation_increment(Vec3{0, std::numbers::pi / 2, 0});
  const auto body =
      builder.add_body("cylinder", 2, Vec3{.07, .07, .01}.asDiagonal(),
                       {{0, 0, .1}, q}, {0, 0, .15});
  auto model = builder.build();
  model.initial_state.bodies[body].omega.z() = 2;
  model.initial_state.bodies[body].velocity.y() = -.2;
  Simulator sim(model);
  sim.gravity = {0, 0, -10};
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Cylinder>(.1, .6));
  attach_contacts(sim, world);
  for (int i = 0; i < 200; ++i) {
    sim.step(.001);
  }
  const auto &state = sim.state().bodies[body];
  const auto [force, torque] = contact_wrench(sim.report(), state.pose.position,
                                              .001, .001 * state.velocity);
  REQUIRE((force - Vec3{0, 0, 20}).norm() < 1e-6);
  REQUIRE(torque.norm() < 1e-6);
  REQUIRE(state.pose.position.z() == Approx(.1).margin(1e-9));
  REQUIRE(state.pose.position.y() == Approx(-.04).margin(1e-8));
  REQUIRE((state.omega - Vec3{0, 0, 2}).norm() < 1e-8);
  REQUIRE(sim.report().contact.contacts.size() == 2);
}

TEST_CASE("Cylinder cap supports an eccentric load without resisting spin") {
  ModelBuilder builder;
  const auto body = builder.add_body(
      "cylinder", 1, Vec3{.02, .02, .005}.asDiagonal(), {{0, 0, .2}});
  auto model = builder.build();
  model.initial_state.bodies[body].omega.z() = 2;
  Simulator sim(model);
  sim.gravity = {0, 0, -10};
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Cylinder>(.1, .4));
  attach_contacts(sim, world);
  auto forces = zero_forces(model);
  forces[body].force = {0, 0, -10};
  forces[body].torque = {-.3, .4, 0};
  for (int i = 0; i < 50; ++i) {
    sim.step(.001, forces);
  }
  const auto &state = sim.state().bodies[body];
  const auto [force, torque] =
      contact_wrench(sim.report(), state.pose.position, .001);
  REQUIRE((force - Vec3{0, 0, 20}).norm() < 1e-6);
  REQUIRE((torque + forces[body].torque).norm() < 1e-6);
  REQUIRE(state.velocity.norm() < 1e-8);
  REQUIRE((state.omega - Vec3{0, 0, 2}).norm() < 1e-8);
}

TEST_CASE(
    "A cylinder dropped at a slight angle settles onto its contact line") {
  ModelBuilder builder;
  const auto q = rotation_increment(Vec3{0, std::numbers::pi / 2 - .08, 0});
  const auto body = builder.add_body(
      "cylinder", 1, Vec3{.0325, .0325, .005}.asDiagonal(), {{0, 0, .4}, q});
  Simulator sim(builder.build());
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Cylinder>(.1, .6));
  attach_contacts(sim, world);
  bool saw_impact = false;
  for (int i = 0; i < 1000; ++i) {
    sim.step(.001);
    saw_impact |= sim.report().contact_impact.impulses.sum() +
                      sim.report().contact_projection.impulses.sum() >
                  .01;
    const auto &state = sim.state().bodies[body];
    const double vertical_axis = (state.pose.orientation * Vec3::UnitZ()).z();
    const double support =
        .3 * std::abs(vertical_axis) +
        .1 * std::sqrt(std::max(0., 1 - vertical_axis * vertical_axis));
    REQUIRE(state.pose.position.z() - support >= -1e-9);
  }
  REQUIRE(saw_impact);
  REQUIRE(world.hard_contacts(sim.state(), 1e-6).size() == 2);
  REQUIRE(sim.state().bodies[body].velocity.norm() < 1e-7);
  REQUIRE(sim.state().bodies[body].omega.norm() < 1e-7);
}

TEST_CASE("A tilted cylinder drop settles onto its end cap") {
  ModelBuilder builder;
  const auto q = rotation_increment(Vec3{.04, .08, 0});
  const auto body = builder.add_body(
      "cylinder", 1, Vec3{.016, .016, .005}.asDiagonal(), {{0, 0, .5}, q});
  Simulator sim(builder.build());
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  world.add(body, std::make_shared<coal::Cylinder>(.1, .4));
  attach_contacts(sim, world);
  for (int i = 0; i < 1500; ++i) {
    INFO("End-cap drop step " << i);
    sim.step(.001);
    const auto &state = sim.state().bodies[body];
    const double vertical_axis = (state.pose.orientation * Vec3::UnitZ()).z();
    const double support =
        .2 * std::abs(vertical_axis) +
        .1 * std::sqrt(std::max(0., 1 - vertical_axis * vertical_axis));
    REQUIRE(state.pose.position.z() - support >= -1e-9);
  }
  REQUIRE(sim.state().bodies[body].pose.position.z() ==
          Approx(.2).margin(1e-8));
  REQUIRE(sim.state().bodies[body].velocity.norm() < 1e-7);
  REQUIRE(sim.state().bodies[body].omega.norm() < 1e-7);
  REQUIRE(world.hard_contacts(sim.state(), 1e-6).size() >= 8);
}

TEST_CASE(
    "Compound T prisms support loads and land flat after an angled drop") {
  const bool split_crossbar = GENERATE(false, true);
  CAPTURE(split_crossbar);
  const std::vector<Vec3> centers =
      split_crossbar ? std::vector<Vec3>{{-.2, .2, 0},
                                         {0, .2, 0},
                                         {.2, .2, 0},
                                         {0, -.1, 0}}
                     : std::vector<Vec3>{{0, .2, 0}, {0, -.1, 0}};
  const std::vector<Vec3> sizes =
      split_crossbar ? std::vector<Vec3>{{.2, .2, .2},
                                         {.2, .2, .2},
                                         {.2, .2, .2},
                                         {.2, .4, .2}}
                     : std::vector<Vec3>{{.6, .2, .2}, {.2, .4, .2}};
  const size_t resting_contacts = 4 * centers.size();
  const Vec3 com{0, .08, 0};
  Mat3 inertia = Mat3::Zero();
  for (size_t i = 0; i < centers.size(); ++i) {
    const double mass = 125 * sizes[i].prod();
    const Vec3 squared = sizes[i].array().square().matrix();
    const Vec3 offset = centers[i] - com;
    inertia += mass / 12 *
                   (Vec3::Constant(squared.sum()) - squared)
                       .asDiagonal()
                       .toDenseMatrix() +
               mass * (offset.squaredNorm() * Mat3::Identity() -
                       offset * offset.transpose());
  }
  bool drop = false, push = false, offset_push = false;
  SECTION("Resting T carries an eccentric load across prism seams") {}
  SECTION("Tilted T lands flat") { drop = true; }
  SECTION("Grounded T accelerates under a horizontal COM force") {
    push = true;
  }
  SECTION("Grounded T rotates under a horizontal stem-end force") {
    push = true;
    offset_push = true;
  }
  const auto orientation =
      rotation_increment(drop ? Vec3{.15, -.12, .2} : Vec3::Zero());
  ModelBuilder builder;
  const auto body = builder.add_body(
      "T", 5, inertia, {{0, 0, drop ? .6 : .1}, orientation}, com);
  Simulator sim(builder.build());
  sim.gravity = {0, 0, -10};
  collision::World world(sim.model());
  world.add(0, std::make_shared<coal::Halfspace>(Vec3::UnitZ(), 0));
  for (size_t i = 0; i < centers.size(); ++i) {
    world.add(body, std::make_shared<coal::Box>(sizes[i]), {centers[i]});
  }
  attach_contacts(sim, world);
  auto forces = zero_forces(sim.model());
  if (!drop && !push) {
    forces[body].force = {0, 0, -10};
    forces[body].torque = {.3, -.2, 0};
  }
  double angular_impulse_z = 0;
  bool saw_partial_patch = false, saw_impact = false;
  for (int step = 0; step < (drop || push ? 2000 : 100); ++step) {
    INFO("Compound T step " << step);
    if (push) {
      forces[body] = {};
      if (step >= 200 && step < 700) {
        add_force_at_point(sim.model(), sim.state(), forces, body,
                           offset_push ? Vec3{0, -.3, 0} : com, Vec3{5, 0, 0});
      }
      angular_impulse_z += .001 * forces[body].torque.z();
    }
    sim.step(.001, forces);
    const auto contacts = world.hard_contacts(sim.state(), 1e-6);
    saw_partial_patch |=
        !contacts.empty() && contacts.size() < resting_contacts;
    saw_impact |= sim.report().contact_impact.impulses.sum() > .1;
    for (const auto &contact : contacts) {
      REQUIRE(contact.body_a == 0);
      REQUIRE(contact.body_b == body);
    }
    for (size_t i = 0; i < centers.size(); ++i) {
      for (int x : {-1, 1}) {
        for (int y : {-1, 1}) {
          for (int z : {-1, 1}) {
            const Vec3 vertex =
                centers[i] + .5 * sizes[i].cwiseProduct(Vec3(x, y, z));
            REQUIRE(world_point(sim.model(), sim.state(), body, vertex).z() >=
                    -1e-9);
          }
        }
      }
    }
  }
  const auto &state = sim.state().bodies[body];
  REQUIRE((state.velocity - (push ? Vec3{.5, 0, 0} : Vec3::Zero())).norm() <
          1e-7);
  if (push) {
    REQUIRE(state.pose.position.x() == Approx(.77525).margin(1e-8));
  }
  REQUIRE((state.pose.orientation * state.omega).head<2>().norm() < 1e-7);
  if (offset_push) {
    const Vec3 spin = state.pose.orientation * (inertia * state.omega);
    REQUIRE(spin.z() == Approx(angular_impulse_z).margin(1e-7));
    REQUIRE((state.pose.orientation * state.omega).z() > 1);
  } else {
    REQUIRE(std::abs((state.pose.orientation * state.omega).z()) < 2e-5);
  }
  REQUIRE(state.pose.position.z() == Approx(.1).margin(1e-8));
  const auto contacts = world.hard_contacts(sim.state(), 1e-6);
  REQUIRE(contacts.size() == resting_contacts);
  bool duplicate = false;
  for (size_t i = 0; i < contacts.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      duplicate |= (contacts[i].point - contacts[j].point).norm() < 1e-8;
    }
  }
  REQUIRE(duplicate == split_crossbar);
  const auto rows = maximal::assemble_contacts(
      sim.model(), sim.state(),
      [&](const Model &, const State &state, double margin) {
        return world.hard_contacts(state, margin);
      },
      1e-6);
  REQUIRE(rows.jacobian.fullPivLu().rank() == 3);
  const auto [force, torque] = contact_wrench(sim.report(), state.pose.position,
                                              .001, .001 * state.velocity);
  REQUIRE((force - Vec3{0, 0, (drop || push) ? 50. : 60.}).norm() < 1e-6);
  REQUIRE((torque + forces[body].torque).norm() < 1e-6);
  if (drop) {
    REQUIRE(saw_partial_patch);
    REQUIRE(saw_impact);
  }
}

TEST_CASE("Three dynamic boxes collide without an environment collider") {
  ModelBuilder builder;
  const auto left =
      builder.add_body("left", 1, Mat3::Identity() / 150., {{-.21, 0, 0}});
  const auto middle = builder.add_body("middle", 1, Mat3::Identity() / 150.);
  const auto right =
      builder.add_body("right", 1, Mat3::Identity() / 150., {{.21, 0, 0}});
  auto model = builder.build();
  model.initial_state.bodies[left].velocity.x() = 1;
  model.initial_state.bodies[right].velocity.x() = -1;
  Simulator sim(model);
  sim.gravity.setZero();
  collision::World world(sim.model());
  for (auto body : {left, middle, right}) {
    world.add(body, std::make_shared<coal::Box>(.2, .2, .2));
  }
  attach_contacts(sim, world);
  bool hit_left = false, hit_right = false;
  for (int step = 0; step < 100; ++step) {
    INFO("Three-box collision step " << step);
    sim.step(.001);
    for (const auto *phase :
         {&sim.report().contact, &sim.report().contact_impact,
          &sim.report().contact_projection}) {
      for (size_t i = 0; i < phase->contacts.size(); ++i) {
        const auto &c = phase->contacts[i];
        REQUIRE(c.body_a != 0);
        REQUIRE(c.body_b != 0);
        if (phase->impulses(i) > 1e-5) {
          hit_left |= c.body_a == left && c.body_b == middle;
          hit_right |= c.body_a == middle && c.body_b == right;
        }
      }
    }
    Vec3 momentum = Vec3::Zero(), angular = Vec3::Zero();
    double energy = 0;
    for (auto body : {left, middle, right}) {
      const auto &s = sim.state().bodies[body];
      momentum += s.velocity;
      angular += s.pose.position.cross(s.velocity) +
                 s.pose.orientation * (model.bodies[body].inertia * s.omega);
      energy += .5 * s.velocity.squaredNorm() +
                .5 * s.omega.dot(model.bodies[body].inertia * s.omega);
    }
    REQUIRE(momentum.norm() < 1e-8);
    REQUIRE(angular.norm() < 1e-8);
    REQUIRE(energy <= 1 + 1e-8);
    REQUIRE(sim.state().bodies[middle].pose.position.x() -
                sim.state().bodies[left].pose.position.x() >=
            .2 - 1e-9);
    REQUIRE(sim.state().bodies[right].pose.position.x() -
                sim.state().bodies[middle].pose.position.x() >=
            .2 - 1e-9);
  }
  REQUIRE(hit_left);
  REQUIRE(hit_right);
  for (auto body : {left, middle, right}) {
    REQUIRE(sim.state().bodies[body].velocity.norm() < 1e-8);
    REQUIRE(sim.state().bodies[body].omega.norm() < 1e-8);
  }
}
