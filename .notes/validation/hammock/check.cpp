// A sliding patch over a parallel sheet. Compare the saturated force
// against an independent finite difference of the normal contact energy.
#include "refine.hpp"
#include "sheets.hpp"
#include "sliding.hpp"

// Compare each half of a two-material mesh to a uniform reference under
// simultaneous bending, stretch, shear and normal motion through air.
static void check_sheets() {
  Q rest(3, 8);
  rest << 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1,
      1;
  TriangleMesh mesh{rest, {{0, 1, 2}, {4, 5, 6}, {1, 3, 2}, {5, 7, 6}}};
  const Vec3 axis = Vec3::UnitX();
  const Shell lower(
      mesh, ShellMaterial{1.2, 1000, 500, 4e-5}.with_shear_modulus(500), axis);
  const Shell upper(
      mesh, ShellMaterial{.07, 30, 15, 1e-6}.with_shear_modulus(1), axis);
  AirDrag a;
  a.coefficient = 4.8;
  a.added_mass_ratio = 1;
  a.normal_damping_rate = 3;
  AirDrag b = a;
  b.added_mass_ratio = 6;
  b.normal_damping_rate = 6;
  Shell combined = lower;
  AirDrag air = a;
  TwoSheets::combine(combined, air, upper, b, 4);
  Q y = rest;
  y.col(3) += Vec3{.1, .02, -.09};
  y.col(7) += Vec3{-.04, -.03, .12};
  constexpr double dt = 1. / 120;
  DragPotential pair;
  pair.prepare(combined, rest, dt, air);
  for (int start : {0, 4}) {
    const Shell &ref = start ? upper : lower;
    DragPotential single;
    single.prepare(ref, rest, dt, start ? b : a);
    for (int i = start; i < start + 4; ++i) {
      const Vec3 point = y.col(i) + Vec3{0, 0, .002};
      if (combined.masses()(i) != ref.masses()(i) ||
          !combined.gradient(y).col(i).isApprox(ref.gradient(y).col(i),
                                                1e-12) ||
          !pair.gradient(combined, i, point)
               .isApprox(single.gradient(ref, i, point), 1e-12) ||
          !pair.hessian(combined, i, point)
               .isApprox(single.hessian(ref, i, point), 1e-12)) {
        throw std::runtime_error("Two-sheet material mismatch");
      }
    }
  }
}

int main() {
  check_sheets();
  const std::vector<std::array<int, 3>> triangles{{0, 1, 2}, {3, 4, 5}};
  const SelfContact contact(triangles);
  constexpr double gap = .003, h = .002, k = 100, mu = .3, dt = 1. / 120;
  Q x(3, 6);
  x << 0, .1, 0, .02, .075, .04, 0, 0, .1, .03, .045, -.02, 0, 0, 0, h, h, h;
  auto normal_energy = [&](double offset) {
    Q u = x;
    u.row(2).tail(3).array() += offset;
    double val = 0;
    for (const auto &p : contact.candidates(u, u, gap)) {
      const double s = squared_distance(p.kind, SelfContact::gather(u, p));
      val += k / (gap * gap) * barrier(s, gap * gap).value;
    }
    return val;
  };
  auto check = [](bool ok) {
    if (!ok) {
      throw std::runtime_error("Friction check failed");
    }
  };
  constexpr double step = 1e-8;
  const double load = (normal_energy(-step) - normal_energy(step)) / (2 * step);
  check(load > 0);
  Sliding friction;
  friction.prepare(contact, x, dt, gap, k, mu);
  Q y = x.colwise() + Vec3{.1, -.02, .3};
  check(friction.eval(x, y) < 1e-20);
  const Q direction = Q::Random(3, 6);
  for (double speed : {.002, .3}) {
    y = x;
    y.row(0).tail(3).array() += dt * speed;
    Q grad = Q::Zero(3, 6), plus = grad, minus = grad;
    Triplets trips;
    double energy = friction.eval(x, y, &grad, &trips);
    check(energy > 0 && grad.rowwise().sum().norm() < 1.e-12);
    double slip = std::min(speed / .01, 1.);
    Vec3 expected{mu * load * slip * (2 - slip), 0, 0};
    check((grad.rightCols(3).rowwise().sum() - expected).norm() < 1.e-8);
    Sparse mat(18, 18);
    mat.setFromTriplets(trips.begin(), trips.end());
    const double up = friction.eval(x, y + step * direction, &plus);
    const double down = friction.eval(x, y - step * direction, &minus);
    const double dg = (up - down) / (2 * step);
    check(std::abs(dg - grad.reshaped().dot(direction.reshaped())) < 1.e-7);
    Eigen::VectorXd exact = mat * direction.reshaped();
    check((exact - (plus - minus).reshaped() / (2 * step)).norm() <
          1.e-6 * exact.norm());
    std::cout << "Slip speed " << speed << " m/s, load " << load
              << " N, friction " << expected.x() << " N\n";
  }
  friction.prepare(contact, x, dt, gap, k, 0);
  check(friction.eval(x, y) == 0);

  // Check grid pruning against exhaustive testing on both a disjoint
  // pair of faces and a transverse crossing, including after refinement.
  for (bool intersects : {false, true}) {
    TriangleMesh test{x, triangles};
    if (intersects) {
      test.vertices(2, 3) = -2 * h;
    }
    for (int level = 0; level < 2; ++level) {
      const SelfContact topology(test.triangles);
      const int exact = count_self_intersections(test.vertices, test.triangles);
      if ((exact > 0) != intersects ||
          crossings(test.vertices, topology, test.triangles) != exact) {
        throw std::runtime_error("Intersection check failed");
      }
      test = bisect_edges(test);
    }
  }
}
