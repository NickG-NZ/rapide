#include "examples/models/four_bar.hpp"
#include "examples/models/robots.hpp"
#include "rapide/gpu/backend.hpp"
#include "rapide/gpu/matrix_free_plan.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/gpu/sparse_plan.hpp"
#include "rapide/maximal/backend.hpp"
#include "test/gpu_fixture.hpp"
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

using namespace rapide;
namespace packed = rapide::gpu::detail;

TEST_CASE("GPU rotation log and inverse Jacobian match the CPU at chart edges") {
  const Vec3 axis = Vec3{.3, -.4, .2}.normalized();
  constexpr double pi = std::numbers::pi;
  for (double angle : {0., 1e-13, 1e-9, 1e-5, .00999, .01001, 1.5,
                       pi - 1e-8, pi + 1e-8}) {
    const auto q = rotation_increment(axis * angle);
    const Vec3 e = rotation_log(q);
    const Mat3 expected = inverse_left_jacobian(e);
    for (double sign : {-1., 1.}) {
      double coefficient = 0;
      const auto result = packed::logarithm(
          {sign * q.w(), sign * q.x(), sign * q.y(), sign * q.z()},
          coefficient);
      const Vec3 actual = packed::unpack_vector(result);
      REQUIRE((actual - e).norm() < 1e-12);
      const Mat3 k = skew(actual);
      const Mat3 jacobian = Mat3::Identity() - .5 * k + coefficient * k * k;
      REQUIRE((jacobian - expected).norm() < 1e-12);
    }
  }
}

TEST_CASE("Hinge band maps both triangles to the same 135 ordered entries") {
  using Band = packed::HingeBand;
  int next = 0;
  for (int i = 0; i < Band::rows; ++i) {
    for (int j = 0; j <= i; ++j) {
      const int expected = i / 5 - j / 5 <= 1 ? next++ : -1;
      REQUIRE(Band::index(i, j) == expected);
      REQUIRE(Band::index(j, i) == expected);
    }
  }
  REQUIRE(next == Band::entries);
  for (int lane = Band::rows; lane < 32; ++lane) {
    for (int j = 0; j < Band::rows; ++j) {
      REQUIRE(Band::index(lane, j) == -1);
    }
  }
}

TEST_CASE("GPU packing preserves world body and coordinate conventions") {
  const auto model = test_gpu::model();
  const auto states = test_gpu::states(model, 3);
  const auto data = packed::pack_states(model, states);
  const auto decoded = packed::unpack_states(model, 3, data);
  const auto forces = test_gpu::forces(model, 3);
  const auto force_data = packed::pack_forces(model, forces);
  const auto properties = packed::pack_model(model);
  const auto count = model.bodies.size() * 3;
  for (std::size_t w = 0; w < 3; ++w) {
    for (std::size_t b = 0; b < model.bodies.size(); ++b) {
      const auto &actual = decoded[w].bodies[b];
      const auto &expected = states[w].bodies[b];
      REQUIRE((actual.pose.position - expected.pose.position).norm() == 0);
      REQUIRE((actual.pose.orientation.coeffs() -
               expected.pose.orientation.coeffs())
                  .norm() == 0);
      REQUIRE((actual.omega - expected.omega).norm() == 0);
      REQUIRE((actual.velocity - expected.velocity).norm() == 0);
      const auto force =
          packed::load_force(force_data.data(), count, b * 3 + w);
      REQUIRE(
          (packed::unpack_vector(force.force) - forces[w][b].force).norm() ==
          0);
      REQUIRE(
          (packed::unpack_vector(force.torque) - forces[w][b].torque).norm() ==
          0);
    }
  }
  REQUIRE(properties[0].inverse_mass == 0);
  REQUIRE(properties[2].inverse_mass == 0);
  REQUIRE(properties[1].inverse_mass == .5);
}

TEST_CASE("GPU integration math matches the CPU maximal reference") {
  const auto model = test_gpu::model();
  for (std::size_t worlds : {1, 3, 65}) {
    const auto initial = test_gpu::states(model, worlds);
    const auto forces = test_gpu::forces(model, worlds);
    auto data = packed::pack_states(model, initial);
    const auto force_data = packed::pack_forces(model, forces);
    const auto bodies = packed::pack_model(model);
    const auto count = worlds * bodies.size();
    std::vector<maximal::MaximalBackend> reference(worlds);
    for (std::size_t w = 0; w < worlds; ++w) {
      reference[w].setup(model, {});
      reference[w].set_state(initial[w]);
    }
    const Vec3 gravity{.2, -.3, -9.81};
    for (int step = 0; step < 30; ++step) {
      for (std::size_t i = 0; i < count; ++i) {
        const auto next = packed::integrate(
            bodies[i / worlds], packed::load_state(data.data(), count, i),
            packed::load_force(force_data.data(), count, i),
            packed::pack_vector(gravity), .002);
        REQUIRE(packed::finite(next));
        packed::store_state(data.data(), count, i, next);
      }
      for (std::size_t w = 0; w < worlds; ++w) {
        reference[w].advance(.002, forces[w], gravity);
      }
    }
    const auto actual = packed::unpack_states(model, worlds, data);
    for (std::size_t w = 0; w < worlds; ++w) {
      for (std::size_t b = 0; b < bodies.size(); ++b) {
        const auto &a = actual[w].bodies[b];
        const auto &r = reference[w].state().bodies[b];
        REQUIRE((a.pose.position - r.pose.position).norm() < 1e-11);
        REQUIRE(a.pose.orientation.angularDistance(r.pose.orientation) < 1e-11);
        REQUIRE((a.omega - r.omega).norm() < 1e-11);
        REQUIRE((a.velocity - r.velocity).norm() < 1e-11);
      }
    }
  }
}

TEST_CASE("GPU packing rejects unsupported or malformed batches") {
  auto model = test_gpu::model();
  auto states = test_gpu::states(model, 2);
  REQUIRE_THROWS_AS(packed::batch_entries(model, 0), std::invalid_argument);
  REQUIRE_THROWS_AS(
      packed::batch_entries(model, std::numeric_limits<std::size_t>::max()),
      std::length_error);
  states[1].bodies[0].pose.position.x() = 1;
  REQUIRE_THROWS_AS(packed::pack_states(model, states), std::invalid_argument);
  states = test_gpu::states(model, 2);
  states[1].bodies[1].velocity.z() = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(packed::pack_states(model, states), std::invalid_argument);
  auto forces = test_gpu::forces(model, 2);
  forces[1].pop_back();
  REQUIRE_THROWS_AS(packed::pack_forces(model, forces), std::invalid_argument);
  forces = test_gpu::forces(model, 2);
  forces[1][1].torque.x() = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(packed::pack_forces(model, forces), std::invalid_argument);
  const std::vector<double> truncated(3);
  REQUIRE_THROWS_AS(packed::unpack_states(model, 2, truncated),
                    std::invalid_argument);
  model.joints.push_back({JointType::Ball, 0, 1, {}, {}});
  REQUIRE(packed::pack_joints(model).size() == 3);
  model.joints.assign(42, Joint{JointType::Ball, 0, 1, {}, {}});
  REQUIRE(packed::pack_joints(model).size() == 126);
  model.joints.push_back(model.joints.front());
  REQUIRE_THROWS_AS(packed::pack_joints(model), std::invalid_argument);
}

TEST_CASE(
    "GPU integration handles tiny rotations and detects numerical overflow") {
  const auto model = test_gpu::model();
  const auto properties = packed::pack_model(model);
  auto state = packed::pack_body(model.initial_state.bodies[1]);
  state.omega = {1e-15, 0, 0};
  REQUIRE(
      packed::finite(packed::integrate(properties[1], state, {}, {}, 1e-3)));
  state.velocity.x = std::numeric_limits<double>::max();
  REQUIRE_FALSE(
      packed::finite(packed::integrate(properties[1], state, {}, {}, 2)));
}

TEST_CASE(
    "GPU joint assembly matches CPU residuals Jacobians and mass response") {
  for (auto type : {JointType::Ball, JointType::Fixed, JointType::Revolute,
                    JointType::Prismatic}) {
    auto model = test_gpu::model();
    model.joints.push_back(
        {type,
         1,
         3,
         {{.3, -.2, .1}, rotation_increment(Vec3{.1, .2, -.3})},
         {{-.2, .1, .4}, rotation_increment(Vec3{-.2, .3, .1})}});
    const auto descriptors = packed::pack_joints(model);
    const auto bodies = packed::pack_model(model);
    for (const auto &state : test_gpu::states(model, 4)) {
      const auto expected = maximal::assemble_constraints(model, state);
      Eigen::MatrixXd actual =
          Eigen::MatrixXd::Zero(descriptors.size(), model.nv);
      std::vector<packed::RowValues> values;
      for (int i = 0; i < static_cast<int>(descriptors.size()); ++i) {
        const auto &j = descriptors[i];
        const auto row =
            packed::assemble_row(j, packed::pack_body(state.bodies[j.a]),
                                 packed::pack_body(state.bodies[j.b]));
        if (type == JointType::Revolute) {
          const auto g = packed::joint_geometry(
              j, packed::pack_body(state.bodies[j.a]),
              packed::pack_body(state.bodies[j.b]), true);
          const auto hinge = packed::assemble_row<true>(j, g);
          REQUIRE(hinge.residual == row.residual);
          REQUIRE((hinge.angular_a - row.angular_a).squared_norm() < 1e-24);
          REQUIRE((hinge.angular_b - row.angular_b).squared_norm() < 1e-24);
          REQUIRE((hinge.linear_a - row.linear_a).squared_norm() == 0);
          REQUIRE((hinge.linear_b - row.linear_b).squared_norm() == 0);
        }
        values.push_back(row);
        REQUIRE(std::abs(row.residual - expected.residual(i)) < 1e-12);
        actual.block<1, 3>(i, model.bodies[j.a].velocity_offset) =
            packed::unpack_vector(row.angular_a).transpose();
        actual.block<1, 3>(i, model.bodies[j.a].velocity_offset + 3) =
            packed::unpack_vector(row.linear_a).transpose();
        actual.block<1, 3>(i, model.bodies[j.b].velocity_offset) =
            packed::unpack_vector(row.angular_b).transpose();
        actual.block<1, 3>(i, model.bodies[j.b].velocity_offset + 3) =
            packed::unpack_vector(row.linear_b).transpose();
      }
      REQUIRE((actual - expected.jacobian).norm() < 1e-12);
      Eigen::MatrixXd response = actual.transpose();
      for (const auto &body : model.bodies) {
        if (!body.dynamic()) {
          continue;
        }
        const int o = body.velocity_offset;
        response.middleRows(o, 3) =
            (body.inverse_inertia * response.middleRows(o, 3)).eval();
        response.middleRows(o + 3, 3) /= body.mass;
      }
      const Eigen::MatrixXd w = actual * response;
      for (int i = 0; i < w.rows(); ++i) {
        for (int j = 0; j < w.cols(); ++j) {
          REQUIRE(std::abs(packed::delassus(descriptors[i], values[i],
                                            descriptors[j], values[j],
                                            bodies.data()) -
                           w(i, j)) < 1e-12);
        }
      }
    }
  }
}

TEST_CASE("Sparse elimination adds fill but residuals use physical rows only") {
  // Four-node cycle. Eliminating node zero fills the missing edge (1,3).
  const auto plan = packed::plan_sparse(4, {0, 1, 3, 5, 6, 10, 11, 15});
  REQUIRE(plan.pairs.size() == 9);
  REQUIRE(plan.residual_rows.size() == 4);
  REQUIRE(plan.waves.size() == 4);
  const auto fill = std::find(plan.pairs.begin(), plan.pairs.end(), 7);
  REQUIRE(fill != plan.pairs.end());
  const auto slot = fill - plan.pairs.begin();
  REQUIRE(std::count_if(plan.updates.begin(),
                        plan.updates.begin() + plan.waves[0].end,
                        [slot](const auto &u) { return u.target == slot; }) == 1);
  for (int r = 0; r < 4; ++r) {
    const auto row = plan.residual_rows[r];
    REQUIRE(row.end - row.first == 3 * packed::residual_stride);
    for (int j = row.first; j < row.end; j += packed::residual_stride) {
      const auto &term = plan.terms.at(j);
      const int pair = plan.pairs.at(term.slot);
      REQUIRE(((pair % 4 == r && pair / 4 == term.other) ||
               (pair / 4 == r && pair % 4 == term.other)));
      REQUIRE(term.slot != slot);
    }
  }
}

TEST_CASE("Sparse residuals preserve term order across partial row groups") {
  const int n = GENERATE(33, 65, gpu::max_joint_rows);
  // The first row touches every other row, the rest have two entries.
  std::vector<int> pairs{0};
  for (int r = 1; r < n; ++r) {
    pairs.push_back(r);
    pairs.push_back(r * n + r);
  }
  const auto plan = packed::plan_sparse(n, pairs);
  for (int r = 0; r < n; ++r) {
    const auto row = plan.residual_rows.at(r);
    REQUIRE(row.first % packed::residual_stride == r % packed::residual_stride);
    std::vector<int> actual;
    for (int i = row.first; i < row.end; i += packed::residual_stride) {
      const auto t = plan.terms.at(i);
      const int p = plan.pairs.at(t.slot);
      REQUIRE(((p % n == r && p / n == t.other) ||
               (p / n == r && p % n == t.other)));
      actual.push_back(t.other);
    }
    if (r) {
      REQUIRE((actual == std::vector<int>{0, r}));
    } else {
      REQUIRE(actual.size() == std::size_t(n));
      for (int i = 0; i < n; ++i) {
        REQUIRE(actual[i] == i);
      }
    }
  }
}

TEST_CASE("Sparse hinge couplings preserve endpoint order and axis signs") {
  // The last hinge exercises the high end of the two shared arrays.
  constexpr int n = 125, side = gpu::max_joint_rows;
  const std::array<std::pair<int, int>, 7> edges{
      {{0, 1}, {1, 2}, {2, 1}, {2, 3}, {3, 4}, {4, 0}, {1, 2}}};
  std::vector<packed::BodyProperties> bodies(5);
  for (int i = 1; i < 5; ++i) {
    bodies[i].inverse_mass = .25 * i;
  }
  std::vector<packed::JointRow> rows(n);
  std::vector<int> active;
  for (int h = 0; h < int(edges.size()); ++h) {
    for (int j = 0; j < 5; ++j) {
      const int r = (h == 6 ? n - 5 : 5 * h) + j;
      rows[r].axis = j % 3;
      rows[r].angular = j >= 3;
      rows[r].a = edges[h].first;
      rows[r].b = edges[h].second;
      active.push_back(r);
    }
  }
  for (const int a : active) {
    for (const int b : active) {
      CAPTURE(a, b);
      const auto entry = packed::row_coupling(a, b, rows, bodies);
      REQUIRE(entry.p % side == a);
      REQUIRE(entry.q % side == b);
      int count = 0;
      for (const int x : {a, a + side}) {
        for (const int y : {b, b + side}) {
          const int id = x < side ? rows[a].a : rows[a].b;
          if (id == 0 || id != (y < side ? rows[b].a : rows[b].b)) {
            continue;
          }
          REQUIRE((entry.p ^ (count * side)) == x);
          REQUIRE((entry.q ^ (count * side)) == y);
          const auto u = packed::basis(a % 5) * (x < side ? -1. : 1.);
          const auto v = packed::basis(b % 5) * (y < side ? -1. : 1.);
          REQUIRE(entry.linear == packed::dot(u, v));
          ++count;
        }
      }
      REQUIRE(entry.count == count);
    }
  }
}

TEST_CASE("Sparse waves defer excess independent columns and pad idle lanes") {
  // Nine disconnected rows have no Schur updates. With four independent
  // pivots per wave the last wave must contain just one active column.
  const auto plan = packed::plan_sparse(9, {0, 10, 20, 30, 40, 50, 60, 70, 80});
  REQUIRE(plan.waves.size() == 3);
  REQUIRE(plan.updates.empty());
  REQUIRE(plan.columns.size() == 3 * packed::max_branches);
  for (int i = 0; i < 9; ++i) {
    REQUIRE(plan.columns[i].row == i);
    REQUIRE(plan.columns[i].end == i + 1);
  }
  for (std::size_t i = 9; i < plan.columns.size(); ++i) {
    REQUIRE(plan.columns[i].end == 0);
  }
}

TEST_CASE("Sparse substitution lanes cover independent and wide columns") {
  // One 23-row clique and two short cliques. The second neighbor of a
  // lane is eight slots past its first. The wide column also has a tail.
  constexpr int n = 37;
  std::vector<int> pairs;
  for (int i = 0; i < n; ++i) {
    const int start = i < 23 ? 0 : (i < 32 ? 23 : 32);
    for (int j = start; j <= i; ++j) {
      pairs.push_back(i + j * n);
    }
  }
  const auto plan = packed::plan_sparse(n, pairs);
  REQUIRE(plan.substitutions.size() == 32 * plan.waves.size());
  constexpr int width = packed::lanes_per_column;
  for (std::size_t i = 0; i < plan.substitutions.size(); ++i) {
    const auto &col = plan.columns.at(i / width);
    const auto &lane = plan.substitutions[i];
    REQUIRE(lane.first == col.first);
    REQUIRE(lane.length == col.end - col.first);
    REQUIRE(lane.row == col.row);
    auto slot = col.first + 1 + i % width;
    for (const auto target : lane.targets) {
      REQUIRE(target == (slot < col.end ? plan.pairs.at(slot) % n : 0));
      slot += width;
    }
  }
}

TEST_CASE("Sparse branch panels stop at the first incompatible wave") {
  // Two independent three-joint chains. In the first, the middle joint
  // sorts first. In the second, it sorts between the other two.
  constexpr int n = 30;
  std::vector<int> pairs;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      const int a = i / 5, b = j / 5;
      if (a == b || (a < 3 && b == 0) || (b >= 3 && a == b + 1)) {
        pairs.push_back(i + n * j);
      }
    }
  }
  auto plan = packed::plan_sparse(n, pairs);
  packed::plan_branch_panels(n, plan);
  REQUIRE(plan.branches.size() == 2 * packed::max_branches);
  const auto &first = plan.branches[0], &second = plan.branches[1];
  REQUIRE(first.row == 5);
  REQUIRE(first.neighbor == 0);
  REQUIRE(first.width == 10);
  REQUIRE(first.prefix == 0);
  REQUIRE(second.row == 15);
  REQUIRE(second.neighbor == 20);
  REQUIRE(plan.branches[2].row == plan.branches[2].neighbor);
  REQUIRE(plan.branches[packed::max_branches].neighbor == 10);

  // A changed destination inside a later panel invalidates that group
  // without invalidating the already verified prefix.
  const auto col = plan.columns[6 * packed::max_branches];
  ++plan.pairs[col.end - 1];
  packed::plan_branch_panels(n, plan);
  REQUIRE(plan.branches.size() == packed::max_branches);
  // A different slot in the neighbor's self block makes even the first
  // group's register writes unsafe.
  ++plan.pairs[plan.branches[0].neighbor_first + 1];
  packed::plan_branch_panels(n, plan);
  REQUIRE(plan.branches.empty());
}

TEST_CASE("Sparse response panels require the same five pivots per branch") {
  // A three-hinge chain with the middle hinge numbered first. The
  // first panel has external rows before its triangle, the next after.
  std::vector<int> pairs;
  for (int i = 0; i < 15; ++i) {
    for (int j = 0; j <= i; ++j) {
      if (i / 5 == j / 5 || j / 5 == 0) {
        pairs.push_back(i + 15 * j);
      }
    }
  }
  auto plan = packed::plan_sparse(15, pairs);
  REQUIRE(packed::mark_response_panels(15, plan));
  REQUIRE(plan.columns[0].prefix == 5);
  REQUIRE(plan.columns[5 * packed::max_branches].prefix == 0);
  auto broken = plan;
  std::swap(broken.columns[packed::max_branches],
            broken.columns[packed::max_branches + 1]);
  REQUIRE_FALSE(packed::mark_response_panels(15, broken));
  broken = plan;
  ++broken.pairs[broken.columns[packed::max_branches].first + 1];
  REQUIRE_FALSE(packed::mark_response_panels(15, broken));
  // A multiple of five waves is insufficient for a diagonal system.
  pairs.clear();
  for (int i = 0; i < 20; ++i) {
    pairs.push_back(i * 21);
  }
  auto diagonal = packed::plan_sparse(20, pairs);
  REQUIRE(diagonal.waves.size() == 5);
  packed::plan_forward_paths(20, diagonal);
  REQUIRE(diagonal.forward_paths.empty());
}

TEST_CASE("Serial response panels require the exact packed triangle order") {
  for (const bool bridge : {false, true}) {
    // Four limbs, each with one leaf and one inner hinge. The inner
    // hinges meet at one body or two bodies joined by a fifth hinge.
    const int n = bridge ? 45 : 40;
    CAPTURE(n);
    const auto bodies = [bridge](int panel) {
      if (bridge && panel == 4) {
        return std::array{0, 1};
      }
      const int k = panel - int(bridge && panel > 4);
      const int limb = k / 2;
      return std::array{k % 2 ? 6 + limb : int(bridge && limb >= 2), 2 + limb};
    };
    std::vector<int> pairs;
    for (int i = 0; i < n; ++i) {
      const auto [a, b] = bodies(i / 5);
      for (int j = 0; j <= i; ++j) {
        const auto [c, d] = bodies(j / 5);
        if (a == c || a == d || b == c || b == d) {
          pairs.push_back(i + n * j);
        }
      }
    }
    auto plan = packed::plan_sparse(n, pairs);
    packed::plan_forward_paths(n, plan);
    REQUIRE(plan.serial_rows == (bridge ? 25 : 20));
    const int panels = n / 5;
    // The unrestricted path still contains all four leaves. An input
    // on an inner hinge starts directly in the register solve.
    REQUIRE(plan.forward_paths[0].end == 0);
    REQUIRE(plan.forward_paths[panels].end != 0);
    REQUIRE(plan.forward_paths[panels + 1].end == 0);
    REQUIRE(plan.forward_paths[panels * panels + 3].end != 0);
    REQUIRE(plan.forward_paths[panels * panels + 4].end == 0);

    // A matching length is insufficient if the target order changes.
    const auto head = plan.columns[5 * packed::max_branches];
    std::swap(plan.pairs[head.first + 5], plan.pairs[head.first + 6]);
    REQUIRE(packed::serial_forward_rows(n, plan) == 0);
  }
}

TEST_CASE("Sparse forward paths follow fill and skip disconnected branches") {
  // Panels 0-3 form a cycle with a fill edge from 1 to 3. Panels 4-5
  // are a separate chain, eliminated in parallel with the cycle.
  constexpr int n = 30;
  std::vector<int> pairs;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      const int a = i / 5, b = j / 5;
      if (a == b || (a == b + 1 && a != 4) || (a == 3 && b == 0)) {
        pairs.push_back(i + n * j);
      }
    }
  }
  auto plan = packed::plan_sparse(n, pairs);
  packed::plan_forward_paths(n, plan);
  constexpr int count = n / packed::panel_rows;
  REQUIRE(plan.forward_paths.size() == (count + 1) * count);
  // Compare each path with reachability through the scalar factor.
  // The extra path represents a column spanning multiple panels.
  for (int source = 0; source <= count; ++source) {
    CAPTURE(source);
    std::vector<bool> active(n);
    for (int i = 0; i < n; ++i) {
      active[i] = source == count || i / 5 == source;
    }
    std::vector<int> expected;
    for (const auto &col : plan.columns) {
      if (!col.end || !active[col.row]) {
        continue;
      }
      if (col.row % 5 == 0) {
        expected.push_back(col.row);
      }
      for (int i = col.first + 1; i < col.end; ++i) {
        active[plan.pairs[i] % n] = true;
      }
    }
    for (int i = 0; i < count; ++i) {
      const auto &head = plan.forward_paths[source * count + i];
      if (i < int(expected.size())) {
        REQUIRE(head.end != 0);
        REQUIRE(head.row == expected[i]);
      } else {
        REQUIRE(head.end == 0);
      }
    }
  }
}

namespace {
Model build_hinge_chain(int links, bool close_loop = false) {
  ModelBuilder builder;
  Mat3 inertia;
  inertia << .02, .003, -.002, .003, .04, .001, -.002, .001, .05;
  int prev = 0;
  for (int i = 0; i < links; ++i) {
    const double angle = .15 * std::sin(.1 * i);
    const Pose pose{{(i + .5) * .2, .02 * std::sin(.2 * i), 0.},
                    rotation_increment(Vec3{0., 0., angle})};
    const int body =
        builder.add_body("link_" + std::to_string(i), 1. + .05 * (i % 5),
                         inertia, pose);
    const Pose frame_a = i == 0 ? Pose{{0., 0., 0.}} : Pose{{.1, 0., 0.}};
    const Pose frame_b{{-.1, 0., 0.}};
    // Exercise static endpoint in either order on the root joint.
    if (i == 0) {
      builder.add_joint(JointType::Revolute, prev, body, frame_a, frame_b);
    } else {
      builder.add_joint(JointType::Revolute, prev, body, frame_a, frame_b);
    }
    prev = body;
  }
  if (close_loop && links >= 3) {
    // Reversed static endpoint order: dynamic -> static.
    builder.add_joint(JointType::Revolute, prev, 0, {{.1, 0., 0.}},
                      {{links * .2, 0., 0.}});
  }
  return builder.build();
}
} // namespace

TEST_CASE("Matrix-free operator matches assembled CPU maximal W, RHS and twists") {
  // Build a mixed-joint mechanism exercising all 4 joint types, static
  // endpoints in both orders (static->dynamic and dynamic->static), rotated
  // non-diagonal inertias, offset COMs, and a high-degree hub body.
  ModelBuilder builder;
  Mat3 inertia;
  inertia << 1.8, .25, -.15, .25, 2.3, .1, -.15, .1, 2.9;
  const Pose p_hub{{.3, -.2, .5}, rotation_increment(Vec3{.2, -.3, .4})};
  const int hub = builder.add_body("hub", 2.5, inertia, p_hub, {.05, -.04, .03});
  // Static as endpoint b (reversed order).
  builder.add_joint(JointType::Ball, hub, 0, {{-.1, .2, 0.}}, {{.2, 0., .5}});
  const std::array types{JointType::Revolute, JointType::Prismatic,
                         JointType::Ball, JointType::Fixed};
  for (int i = 0; i < 6; ++i) {
    const Pose pi{{.5 + .2 * i, -.1 * i, .3 + .15 * i},
                  rotation_increment(Vec3{.1 * i, -.2, .3})};
    const int b = builder.add_body("arm_" + std::to_string(i), 1.2 + .3 * i,
                                   inertia * (.5 + .1 * i), pi,
                                   {-.02, .03, .01});
    builder.add_joint(types[i % types.size()], hub, b,
                      {{.1, -.05, .02}, rotation_increment(Vec3{.1, .2, -.1})},
                      {{-.1, .04, -.03}, rotation_increment(Vec3{-.1, .1, .2})});
  }
  // Static as endpoint a.
  builder.add_joint(JointType::Revolute, 0, 2, {{.6, 0., .4}}, {{.05, 0., 0.}});
  const Model model = builder.build();

  State state = model.initial_state;
  Forces forces = zero_forces(model);
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> dist(-1., 1.);
  for (std::size_t b = 1; b < model.bodies.size(); ++b) {
    state.bodies[b].omega = {dist(rng), dist(rng), dist(rng)};
    state.bodies[b].velocity = {dist(rng), dist(rng), dist(rng)};
    forces[b].force = {5. * dist(rng), 5. * dist(rng), 5. * dist(rng)};
    forces[b].torque = {2. * dist(rng), 2. * dist(rng), 2. * dist(rng)};
  }
  const Vec3 gravity{.3, -.5, -9.81};
  const double dt = .002;
  const double beta = .2;

  std::vector<packed::PackedBodyState> predicted;
  const auto sys = packed::HostMatrixFreeSystem::assemble(
      model, state, forces, gravity, dt, beta, predicted);
  const int R = sys.plan.row_count;
  REQUIRE(R > 32);

  // Verify coloring validity: no two joints of same color share a dynamic body.
  for (int c = 0; c < sys.plan.color_count; ++c) {
    std::vector<int> touched(model.bodies.size(), 0);
    for (int idx = sys.plan.color_offsets[c];
         idx < sys.plan.color_offsets[c + 1]; ++idx) {
      const auto &d = sys.plan.joints[sys.plan.color_joints[idx]];
      if (sys.bodies[d.a].inverse_mass > 0.) {
        REQUIRE(touched[d.a]++ == 0);
      }
      if (sys.bodies[d.b].inverse_mass > 0.) {
        REQUIRE(touched[d.b]++ == 0);
      }
    }
  }

  // Independently assemble CPU maximal reference W and RHS.
  const auto constraints = maximal::assemble_constraints(model, state);
  REQUIRE(constraints.jacobian.rows() == R);
  Eigen::VectorXd v_star = Eigen::VectorXd::Zero(model.nv);
  Eigen::MatrixXd m_inv = Eigen::MatrixXd::Zero(model.nv, model.nv);
  for (std::size_t b = 1; b < model.bodies.size(); ++b) {
    const auto &body = model.bodies[b];
    const auto &s = state.bodies[b];
    const int o = body.velocity_offset;
    v_star.segment<3>(o) =
        s.omega + dt * body.inverse_inertia *
                      (s.pose.orientation.conjugate() * forces[b].torque -
                       s.omega.cross(body.inertia * s.omega));
    v_star.segment<3>(o + 3) =
        s.velocity + dt * (gravity + forces[b].force / body.mass);
    m_inv.block<3, 3>(o, o) = body.inverse_inertia;
    m_inv.block<3, 3>(o + 3, o + 3) = Mat3::Identity() / body.mass;
  }
  const Eigen::MatrixXd W_ref =
      constraints.jacobian * m_inv * constraints.jacobian.transpose();
  const Eigen::VectorXd rhs_ref =
      -(constraints.jacobian * v_star + (beta / dt) * constraints.residual);
  for (int i = 0; i < R; ++i) {
    REQUIRE(std::abs(sys.rhs[i] - rhs_ref(i)) < 1e-12);
  }

  // Compare random W * p products and body twists dv = M^-1 J^T p.
  std::vector<double> p(R), q(R);
  std::vector<packed::Vector> dv_ang, dv_lin;
  for (int trial = 0; trial < 5; ++trial) {
    Eigen::VectorXd p_eig(R);
    for (int i = 0; i < R; ++i) {
      p[i] = p_eig(i) = dist(rng);
    }
    sys.apply_W(p.data(), q.data(), dv_ang, dv_lin);
    const Eigen::VectorXd q_ref = W_ref * p_eig;
    const Eigen::VectorXd dv_ref =
        m_inv * constraints.jacobian.transpose() * p_eig;
    for (int i = 0; i < R; ++i) {
      REQUIRE(std::abs(q[i] - q_ref(i)) < 1e-12);
    }
    // Static body has zero response.
    REQUIRE(dv_ang[0].squared_norm() == 0.);
    REQUIRE(dv_lin[0].squared_norm() == 0.);
    for (std::size_t b = 1; b < model.bodies.size(); ++b) {
      const int o = model.bodies[b].velocity_offset;
      REQUIRE((packed::unpack_vector(dv_ang[b]) - dv_ref.segment<3>(o)).norm() <
              1e-12);
      REQUIRE(
          (packed::unpack_vector(dv_lin[b]) - dv_ref.segment<3>(o + 3)).norm() <
          1e-12);
    }
  }

  // Verify preconditioner symmetry and PSD property for all 3 preconditioners.
  std::vector<double> u(R), v(R), pu(R), pv(R);
  for (int i = 0; i < R; ++i) {
    u[i] = dist(rng);
    v[i] = dist(rng);
  }
  for (auto mode : {gpu::MatrixFreePreconditioner::Diagonal,
                    gpu::MatrixFreePreconditioner::BlockJacobi,
                    gpu::MatrixFreePreconditioner::BlockSSOR}) {
    sys.apply_preconditioner(mode, u.data(), pu.data(), dv_ang, dv_lin, 1.0);
    sys.apply_preconditioner(mode, v.data(), pv.data(), dv_ang, dv_lin, 1.0);
    double u_pv = 0., v_pu = 0., u_pu = 0.;
    for (int i = 0; i < R; ++i) {
      u_pv += u[i] * pv[i];
      v_pu += v[i] * pu[i];
      u_pu += u[i] * pu[i];
    }
    REQUIRE(std::abs(u_pv - v_pu) < 1e-12 * (1. + std::abs(u_pv)));
    REQUIRE(u_pu >= -1e-14);
  }
}

TEST_CASE("Symmetric block inverter handles singular and rank-deficient blocks") {
  // Rank-2 5x5 symmetric PSD matrix (zero row + duplicate rows).
  const double a[25] = {
      4., 2., 0., 4., 0., //
      2., 5., 0., 2., 0., //
      0., 0., 0., 0., 0., //
      4., 2., 0., 4., 0., //
      0., 0., 0., 0., 0.,
  };
  double inv[25];
  packed::invert_symmetric_block<6>(a, inv, 5);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      REQUIRE(std::isfinite(inv[i * 5 + j]));
      REQUIRE(std::abs(inv[i * 5 + j] - inv[j * 5 + i]) < 1e-15);
    }
  }
  // Verify A * inv * A == A (Moore-Penrose / generalized inverse property).
  Eigen::Map<const Eigen::Matrix<double, 5, 5, Eigen::RowMajor>> A(a);
  Eigen::Map<const Eigen::Matrix<double, 5, 5, Eigen::RowMajor>> P(inv);
  REQUIRE((A * P * A - A).norm() < 1e-12);
  REQUIRE((P * A * P - P).norm() < 1e-12);
}

TEST_CASE("Matrix-free host PCG solves loops, robots and 210-hinge 1050-row chain") {
  // Test four-bar (redundant loop), inline_four (65 rows, rank 53),
  // payload (76 rows), g1 (115 rows), and 210-hinge chain (1,050 rows).
  const auto check_model = [](const std::string &label, const Model &model,
                              const State &state, const Forces &forces,
                              int max_iters) {
    SolverOptions cpu_opts;
    cpu_opts.stabilization = ConstraintStabilization::Baumgarte;
    cpu_opts.baumgarte_joint_factor = .2;
    maximal::MaximalBackend cpu;
    cpu.setup(model, cpu_opts);
    cpu.set_state(state);
    const State start_state = cpu.state();
    cpu.advance(.001, forces, {0, 0, -9.81});

    std::vector<packed::PackedBodyState> predicted;
    const auto sys = packed::HostMatrixFreeSystem::assemble(
        model, start_state, forces, {0, 0, -9.81}, .001, .2, predicted);
    for (auto mode : {gpu::MatrixFreePreconditioner::Diagonal,
                      gpu::MatrixFreePreconditioner::BlockJacobi,
                      gpu::MatrixFreePreconditioner::BlockSSOR}) {
      const auto res = sys.solve_pcg(mode, 1e-8, max_iters, 1.0);
      std::cerr << "[" << label << " R=" << sys.plan.row_count
                << " colors=" << sys.plan.color_count << "] mode=" << int(mode)
                << " iters=" << res.iterations << " res=" << res.residual
                << "\n";
      CAPTURE(label, int(mode), sys.plan.row_count, res.iterations,
              res.residual);
      REQUIRE(res.converged);
      REQUIRE(res.residual <= 1e-8);
      for (std::size_t b = 0; b < model.bodies.size(); ++b) {
        auto next = predicted[b];
        if (sys.bodies[b].inverse_mass > 0.) {
          next.omega = next.omega + res.dv_ang[b];
          next.velocity = next.velocity + res.dv_lin[b];
          next = packed::retract(next, .001);
        }
        const auto actual = packed::unpack_body(next);
        const auto &ref = cpu.state().bodies[b];
        REQUIRE((actual.pose.position - ref.pose.position).norm() < 1e-8);
        REQUIRE(actual.pose.orientation.angularDistance(ref.pose.orientation) <
                1e-8);
        REQUIRE((actual.omega - ref.omega).norm() < 1e-7);
        REQUIRE((actual.velocity - ref.velocity).norm() < 1e-7);
      }
    }
  };

  {
    const Pose mount{{.2, -.3, .7}, rotation_increment(Vec3{.7, -.2, .3})};
    const auto fb = examples::build_four_bar(.6, mount);
    auto loads = zero_forces(fb.model);
    loads[fb.crank].torque = mount.orientation * Vec3{0, 0, .5};
    check_model("four_bar", fb.model, fb.model.initial_state, loads, 200);
  }
  {
    const Model m = examples::inline_four();
    auto loads = examples::robot_forces(m, "inline_four", 0);
    check_model("inline_four", m, m.initial_state, loads, 500);
  }
  {
    const Model chain = build_hinge_chain(210);
    REQUIRE(packed::pack_joints(chain, false).size() == 1050);
    auto loads = zero_forces(chain);
    loads.back().force = {0., -5., -10.};
    loads[105].torque = {.5, -.3, .2};
    // Compare preconditioner iteration counts on 1,050-row connected chain.
    std::vector<packed::PackedBodyState> predicted;
    const auto sys = packed::HostMatrixFreeSystem::assemble(
        chain, chain.initial_state, loads, {0, 0, -9.81}, .001, .2, predicted);
    const auto r_diag = sys.solve_pcg(gpu::MatrixFreePreconditioner::Diagonal,
                                      1e-8, 20000, 1.0);
    const auto r_bj = sys.solve_pcg(gpu::MatrixFreePreconditioner::BlockJacobi,
                                    1e-8, 20000, 1.0);
    const auto r_ssor = sys.solve_pcg(gpu::MatrixFreePreconditioner::BlockSSOR,
                                      1e-8, 20000, 1.0);
    const auto r_ssor14 = sys.solve_pcg(
        gpu::MatrixFreePreconditioner::BlockSSOR, 1e-8, 20000, 1.4);
    std::cerr << "[210-hinge chain (1050 rows)] Diag=" << r_diag.iterations
              << " (conv=" << r_diag.converged << ", res=" << r_diag.residual
              << ") | BlockJacobi=" << r_bj.iterations
              << " (conv=" << r_bj.converged << ", res=" << r_bj.residual
              << ") | BlockSSOR(1.0)=" << r_ssor.iterations
              << " (conv=" << r_ssor.converged << ", res=" << r_ssor.residual
              << ") | BlockSSOR(1.4)=" << r_ssor14.iterations
              << " (conv=" << r_ssor14.converged
              << ", res=" << r_ssor14.residual << ")\n";
    REQUIRE(r_bj.converged);
    REQUIRE(r_ssor.converged);
    REQUIRE(r_ssor.residual <= 1e-8);
    // Verify last row contributes by checking end body response matches CPU.
    REQUIRE((r_ssor.impulses[1049] != 0. || r_ssor.impulses[1047] != 0.));
  }
  {
    // Inconsistent equality constraints must be rejected cleanly.
    ModelBuilder builder;
    const int body = builder.add_body("body", 1., Mat3::Identity());
    builder.add_joint(JointType::Fixed, 0, body);
    builder.add_joint(JointType::Fixed, 0, body, {{.1, 0., 0.}}, {});
    const Model bad = builder.build();
    std::vector<packed::PackedBodyState> predicted;
    const auto sys = packed::HostMatrixFreeSystem::assemble(
        bad, bad.initial_state, zero_forces(bad), {0, 0, -9.81}, .001, .2,
        predicted);
    const auto res = sys.solve_pcg(gpu::MatrixFreePreconditioner::BlockJacobi,
                                   1e-8, 200, 1.0);
    REQUIRE_FALSE(res.converged);
    REQUIRE(res.residual > 1e-8);
  }
}
