#include "rapide/contact/compliant_tire.hpp"
#include "rapide/contact/ring_tire.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
using namespace rapide;
using Catch::Approx;

TEST_CASE(
    "Ring tire is separate, unilateral, and spreads a corner indentation") {
  Tire original;
  REQUIRE(original.radius == .35);
  RingTire tire;
  tire.radial_damping = 0;
  BodyState wheel;
  const double angle = -std::numbers::pi / 2 + .037;
  const Vec3 normal{-std::cos(angle), 0, -std::sin(angle)};
  auto response = tire.compute(wheel, {}, {{angle, normal, -.02}}, .001);
  REQUIRE(response.normal_forces[0] > 0);
  REQUIRE(response.state.compression.maxCoeff() >= .02);
  REQUIRE(response.state.compression.minCoeff() > 0);
  REQUIRE(response.wrench.force.cross(normal).norm() < 1e-8);
  REQUIRE(normal.dot(response.points[0] - tire.radius * -normal) ==
          Approx(.02).margin(1e-8));
  auto released = tire.compute(wheel, response.state, {}, .001);
  REQUIRE(released.wrench.force.norm() == 0);
  REQUIRE(released.state.compression.norm() == 0);
}

TEST_CASE("Ring contact force is the derivative of minimized elastic energy") {
  RingTire tire;
  tire.radial_damping = 0;
  tire.friction = 0;
  BodyState wheel;
  auto solve = [&](double indentation) {
    return tire.compute(
        wheel, {},
        {{-1.43, {-std::cos(-1.43), 0, -std::sin(-1.43)}, -indentation}}, .001);
  };
  auto center = solve(.02);
  const double derivative =
      (solve(.020001).elastic_energy - solve(.019999).elastic_energy) / .000002;
  REQUIRE(derivative == Approx(center.normal_forces[0]).epsilon(1e-6));
}

TEST_CASE("Ring damping raises loading force and relaxes without adhesion") {
  RingTire tire;
  BodyState wheel;
  std::vector<RingTireContact> contacts{
      {-std::numbers::pi / 2, Vec3::UnitZ(), -.02}};
  auto loading = tire.compute(wheel, {}, contacts, .001);
  RingTire elastic = tire;
  elastic.radial_damping = 0;
  auto static_response = elastic.compute(wheel, {}, contacts, .001);
  REQUIRE(loading.normal_forces[0] > static_response.normal_forces[0]);
  REQUIRE(loading.damping_power > 0);
  auto relaxed = tire.compute(wheel, loading.state, {}, .001);
  REQUIRE(relaxed.wrench.force.norm() == 0);
  REQUIRE(relaxed.elastic_energy < loading.elastic_energy);
  REQUIRE(relaxed.state.compression.norm() < loading.state.compression.norm());
  contacts[0].gap = .01;
  REQUIRE(tire.compute(wheel, loading.state, contacts, .001).normal_forces[0] ==
          0);
  REQUIRE(loading.state.compression.size() == tire.nodes);
}

TEST_CASE("Ring plane supports load with bounded dissipative friction") {
  RingTire tire;
  tire.radial_damping = 0;
  BodyState wheel;
  wheel.pose.position.z() = .33;
  wheel.velocity.x() = 2;
  auto response = tire.compute(wheel, {}, tire.plane_contacts(wheel), .001);
  REQUIRE(response.wrench.force.z() > 0);
  REQUIRE(response.wrench.force.x() < 0);
  REQUIRE(std::abs(response.wrench.force.x()) <=
          tire.friction * response.wrench.force.z() + 1e-8);
  for (const auto &point : response.points) {
    REQUIRE(point.z() >= -1e-7);
  }
  double coarse = response.wrench.force.z();
  tire.nodes = 128;
  auto fine = tire.compute(wheel, {}, tire.plane_contacts(wheel), .001);
  REQUIRE(fine.wrench.force.z() == Approx(coarse).epsilon(.04));
}

TEST_CASE("Material history and forces rotate with the wheel and terrain") {
  RingTire tire;
  BodyState wheel;
  RingTireContact contact{-1.5, {-std::cos(-1.5), 0, -std::sin(-1.5)}, -.02};
  auto first = tire.compute(wheel, {}, {contact}, .001);
  const auto rotation = rotation_increment(Vec3{.3, .8, -.2});
  wheel.pose.orientation = rotation;
  contact.normal = rotation * contact.normal;
  auto rotated = tire.compute(wheel, {}, {contact}, .001);
  REQUIRE((first.state.compression - rotated.state.compression).norm() < 1e-10);
  REQUIRE((rotation * first.wrench.force - rotated.wrench.force).norm() < 1e-8);
}

TEST_CASE("Ring rejects invalid input and bottoming out") {
  RingTire tire;
  BodyState wheel;
  REQUIRE_THROWS_AS(tire.compute(wheel, {}, {}, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(tire.compute(wheel, {}, {{0, Vec3::UnitZ(), -.01}}, .001),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(tire.compute(wheel, {},
                                 {{-std::numbers::pi / 2, Vec3::UnitZ(), -.2}},
                                 .001),
                    std::runtime_error);
  tire.nodes = 2;
  REQUIRE_THROWS_AS(tire.compute(wheel, {}, {}, .001), std::invalid_argument);
}

TEST_CASE("Damped ring converges to elastic equilibrium at fixed indentation") {
  RingTire tire;
  tire.tension_damping = 2;
  BodyState wheel;
  const std::vector<RingTireContact> contacts{
      {-std::numbers::pi / 2, Vec3::UnitZ(), -.02}};
  RingTireState history;
  RingTireResponse response;
  for (int i = 0; i < 500; ++i) {
    response = tire.compute(wheel, history, contacts, .001);
    history = response.state;
  }
  tire.radial_damping = 0;
  tire.tension_damping = 0;
  const auto equilibrium = tire.compute(wheel, {}, contacts, .001);
  REQUIRE(response.normal_forces[0] ==
          Approx(equilibrium.normal_forces[0]).epsilon(1e-6));
  REQUIRE(response.damping_power < 1e-10);
}

TEST_CASE("Ring QP handles redundant and closely spaced patch constraints") {
  RingTire tire;
  tire.radial_damping = 0;
  tire.friction = 0;
  BodyState wheel;
  const double angle = -std::numbers::pi / 2;
  std::vector<RingTireContact> contacts{{angle, Vec3::UnitZ(), -.02},
                                        {angle, Vec3::UnitZ(), -.02},
                                        {angle, Vec3::UnitZ(), -.019},
                                        {angle + 1e-5, Vec3::UnitZ(), -.02}};
  const auto response = tire.compute(wheel, {}, contacts, .001);
  REQUIRE(response.state.compression.maxCoeff() >= .02 - 1e-8);
  REQUIRE(response.normal_forces[2] == 0);
  for (double f : response.normal_forces) {
    REQUIRE(f >= 0);
  }
}
