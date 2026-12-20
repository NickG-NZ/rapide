#include "rapide/gpu/sparse_plan.hpp"
#include "rapide/gpu/backend.hpp"
#include "rapide/gpu/packing.hpp"
#include "rapide/maximal/backend.hpp"
#include "test/gpu_fixture.hpp"
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <numbers>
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
