#include "rapide/contact/compliant_tire.hpp"
#include "rapide/contact/loop_tire.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using namespace rapide;
using Catch::Approx;

TEST_CASE("Loop tire closes its surface and fixes the inner seam") {
  LoopTire tire;
  BodyState wheel;
  const auto points = tire.vertices(wheel);
  REQUIRE(points.size() == 384);
  REQUIRE(tire.dof_count() == 352);
  REQUIRE(tire.triangles().size() == 768);
  REQUIRE(points[0].x() == Approx(tire.radius));
  REQUIRE(points[3].y() == Approx(tire.width / 2));
  REQUIRE(points[6].x() == Approx(tire.rim_radius));
  auto response = tire.compute(wheel, {}, {}, .001);
  REQUIRE(response.state.compression.norm() == 0);
  REQUIRE(response.wrench.force.norm() == 0);
  REQUIRE(Tire{}.radius == .35);
  auto invalid = response.state;
  invalid.compression[6] = .001;
  REQUIRE_THROWS_AS(tire.compute(wheel, invalid, {}, .001),
                    std::invalid_argument);
}

TEST_CASE("Tread compression spreads around loops and bulges the sidewalls") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  const int bottom_loop = 3 * tire.circumference_nodes / 4;
  const int node = bottom_loop * tire.section_nodes;
  LoopTireContact contact{{node, node, node}, {1, 0, 0}, Vec3::UnitZ(), -.008};
  const auto response = tire.compute(wheel, {}, {contact}, .001);
  REQUIRE(response.state.compression[node] == Approx(.008).margin(1e-7));
  REQUIRE(response.state.compression[node + 3] < 0);
  REQUIRE(response.state.compression[node + 9] ==
          Approx(response.state.compression[node + 3]).margin(1e-8));
  REQUIRE(response.state.compression[node + tire.section_nodes] > 0);
  const auto rest = tire.vertices(wheel),
             deformed = tire.vertices(wheel, response.state);
  REQUIRE(deformed[node + 3].y() > rest[node + 3].y());
  REQUIRE(deformed[node + 9].y() < rest[node + 9].y());
  for (int i = 0; i < tire.circumference_nodes; ++i) {
    REQUIRE(response.state.compression[i * tire.section_nodes +
                                       tire.section_nodes / 2] == 0);
  }
  REQUIRE(response.wrench.force.z() > 0);
  REQUIRE(response.wrench.force.head<2>().norm() < 1e-8);
  tire.section_area_stiffness = 0;
  const auto uncoupled_area = tire.compute(wheel, {}, {contact}, .001);
  REQUIRE(uncoupled_area.state.compression[node + 3] >
          response.state.compression[node + 3]);
}

TEST_CASE("Sidewall contact produces actual lateral displacement and force") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  LoopTireContact contact{{3, 3, 3}, {1, 0, 0}, -Vec3::UnitY(), -.006};
  const auto response = tire.compute(wheel, {}, {contact}, .001);
  const auto points = tire.vertices(wheel, response.state);
  REQUIRE(points[3].y() == Approx(tire.width / 2 - .006).margin(1e-7));
  REQUIRE(response.wrench.force.y() < 0);
  REQUIRE(response.wrench.torque.z() < 0);
  const auto q = rotation_increment(Vec3{.2, .5, -.1});
  wheel.pose.orientation = q;
  contact.normal = q * contact.normal;
  const auto rotated = tire.compute(wheel, {}, {contact}, .001);
  REQUIRE((q * response.wrench.force - rotated.wrench.force).norm() < 1e-5);
  REQUIRE((response.state.compression - rotated.state.compression).norm() <
          1e-8);
}

TEST_CASE("Surface contact force matches elastic energy and includes face "
          "interpolation") {
  LoopTire tire;
  tire.damping = 0;
  tire.friction = 0;
  BodyState wheel;
  const auto face = tire.triangles()[3 * tire.circumference_nodes / 4 *
                                     tire.section_nodes * 2];
  const auto normals = tire.directions(wheel);
  const Vec3 weights{.2, .3, .5};
  const Vec3 normal =
      -(weights[0] * normals[face[0]] + weights[1] * normals[face[1]] +
        weights[2] * normals[face[2]])
           .normalized();
  const auto solve = [&](double depth) {
    return tire.compute(wheel, {}, {{face, weights, normal, -depth}}, .001);
  };
  const auto response = solve(.005);
  const double derivative =
      (solve(.00501).elastic_energy - solve(.00499).elastic_energy) / .00002;
  REQUIRE(derivative == Approx(response.normal_forces[0]).epsilon(1e-4));
  REQUIRE(response.normal_forces[0] > 0);
}

TEST_CASE("Loop damping resists loading and relaxes without terrain adhesion") {
  LoopTire tire;
  BodyState wheel;
  const int node = 3 * tire.circumference_nodes / 4 * tire.section_nodes;
  const std::vector<LoopTireContact> contacts{
      {{node, node, node}, {1, 0, 0}, Vec3::UnitZ(), -.005}};
  const auto loaded = tire.compute(wheel, {}, contacts, .001);
  auto elastic = tire;
  elastic.damping = 0;
  REQUIRE(loaded.normal_forces[0] >
          elastic.compute(wheel, {}, contacts, .001).normal_forces[0]);
  REQUIRE(loaded.damping_power > 0);
  const auto free = tire.compute(wheel, loaded.state, {}, .001);
  REQUIRE(free.wrench.force.norm() == 0);
  REQUIRE(free.elastic_energy < loaded.elastic_energy);
  REQUIRE_THROWS_AS(tire.compute(wheel, {}, {}, 0), std::invalid_argument);
  auto bad = contacts;
  bad[0].weights = Vec3{-1, 1, 1};
  REQUIRE_THROWS_AS(tire.compute(wheel, {}, bad, .001), std::invalid_argument);
  tire.section_nodes = 9;
  REQUIRE_THROWS_AS(tire.vertices(wheel), std::invalid_argument);
}

TEST_CASE(
    "Inactive nearly tangential surface constraints do not pollute the QP") {
  LoopTire tire;
  tire.friction = 0;
  BodyState wheel;
  const int node = 3 * tire.circumference_nodes / 4 * tire.section_nodes;
  const LoopTireContact active{
      {node, node, node}, {1, 0, 0}, Vec3::UnitZ(), -.005};
  const auto baseline = tire.compute(wheel, {}, {active}, .001);
  const LoopTireContact inactive{
      {node, node, node}, {1, 0, 0}, Vec3{0, 1, 1e-5}.normalized(), .01};
  const auto result = tire.compute(wheel, {}, {active, inactive}, .001);
  REQUIRE(result.normal_forces[1] == 0);
  REQUIRE((result.wrench.force - baseline.wrench.force).norm() < 1e-5);
}

TEST_CASE("Prepared loop systems follow material, geometry and timestep edits") {
  BodyState wheel;
  const auto check = [&](LoopTire &cached, const LoopTire &fresh, double dt) {
    const int node = 3 * cached.circumference_nodes / 4 * cached.section_nodes;
    const std::vector<LoopTireContact> contacts{
        {{node, node, node}, {1, 0, 0}, Vec3::UnitZ(), -.005}};
    const auto a = cached.compute(wheel, {}, contacts, dt);
    const auto b = fresh.compute(wheel, {}, contacts, dt);
    REQUIRE((a.state.compression - b.state.compression).norm() < 1e-12);
    REQUIRE((a.wrench.force - b.wrench.force).norm() < 1e-9);
    REQUIRE(a.elastic_energy == Approx(b.elastic_energy));
    REQUIRE(a.damping_power == Approx(b.damping_power));
  };
  for (auto member : {&LoopTire::radius, &LoopTire::rim_radius,
                      &LoopTire::width, &LoopTire::foundation_stiffness,
                      &LoopTire::circumference_tension, &LoopTire::section_tension,
                      &LoopTire::section_area_stiffness, &LoopTire::damping,
                      &LoopTire::circumference_damping, &LoopTire::section_damping}) {
    LoopTire cached, fresh;
    cached.compute(wheel, {}, {}, .001);
    auto copy = cached;
    cached.*member = fresh.*member = (fresh.*member) * 1.1 + .001;
    check(cached, fresh, .001);
    check(copy, LoopTire{}, .001);
  }
  for (auto member : {&LoopTire::circumference_nodes, &LoopTire::section_nodes}) {
    LoopTire cached, fresh;
    cached.compute(wheel, {}, {}, .001);
    cached.*member = fresh.*member = (fresh.*member) + 4;
    check(cached, fresh, .001);
  }
  LoopTire cached;
  cached.compute(wheel, {}, {}, .001);
  check(cached, LoopTire{}, .01);
  check(cached, LoopTire{}, .001);
}
