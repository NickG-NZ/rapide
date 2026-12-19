#include "rapide/deformable/simulator.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <random>

using namespace rapide;
using namespace rapide::deformable;
using Catch::Approx;

namespace {

Eigen::Matrix3Xd perturbed(const Eigen::Matrix3Xd &x, double amount,
                           unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-amount, amount);
  Eigen::Matrix3Xd y = x;
  for (int i = 0; i < y.size(); ++i) {
    y.data()[i] += u(rng);
  }
  return y;
}

ShellMaterial cloth() {
  // Light woven fabric: membrane much stiffer than bending.
  return {.15, 2000, 500, 2e-5};
}

} // namespace

TEST_CASE("Hinge stencils cover interior edges with consistent orientation") {
  const auto mesh = rectangle_sheet(1, 1, 3, 2);
  const auto hinges = hinge_stencils(mesh);
  // 3x2 grid: 12 triangles, 3*3 + 4*2 + 6 = 23 edges, 10 on the boundary.
  REQUIRE(hinges.size() == 13);
  for (const auto &h : hinges) {
    REQUIRE(dihedral_angle(mesh.vertices.col(h[0]), mesh.vertices.col(h[1]),
                           mesh.vertices.col(h[2]),
                           mesh.vertices.col(h[3])) == Approx(0).margin(1e-12));
  }
  auto bad = mesh;
  std::swap(bad.triangles[0][0], bad.triangles[0][1]);
  REQUIRE_THROWS(hinge_stencils(bad));
}

TEST_CASE("Equilateral sheets have unit-ratio edges and consistent normals") {
  const auto mesh = equilateral_sheet(1, 1, .1);
  for (const auto &t : mesh.triangles) {
    const Vec3 a = mesh.vertices.col(t[0]), b = mesh.vertices.col(t[1]),
               c = mesh.vertices.col(t[2]);
    REQUIRE((b - a).norm() == Approx(.1));
    REQUIRE((c - b).norm() == Approx(.1));
    REQUIRE((a - c).norm() == Approx(.1));
    REQUIRE((b - a).cross(c - a).z() > 0);
  }
  REQUIRE_NOTHROW(hinge_stencils(mesh));
}

TEST_CASE("Compression-clamped membrane Hessian is PSD and exact in tension") {
  StVKMembrane membrane{1.3, .7};
  SECTION("elastic") {}
  SECTION("orthotropic") {
    membrane = {};
    membrane.orthotropic = OrthotropicStiffness{3.2, 1.8, .3, .2};
  }
  SECTION("damped orthotropic") {
    membrane = {};
    membrane.orthotropic = OrthotropicStiffness{3.2, 1.8, .3, .2};
    membrane.damping_weight = 1.7;
    membrane.previous_strain << .1, -.04, -.04, .08;
  }
  SECTION("viscous") {
    membrane.damping_weight = 1.7;
    membrane.previous_strain << .1, -.04, -.04, .08;
  }
  const Vec3 r0{0, 0, 0}, r1{1, .1, 0}, r2{.3, .9, 0};
  const auto rest = triangle_rest(r0, r1, r2);
  const auto hessians = [&](double scale_x, double scale_y) {
    const auto map = [&](const Vec3 &r) {
      return Vec3{scale_x * r.x(), scale_y * r.y(), .1 * r.x() * r.y()};
    };
    const Vec3 x0 = map(r0), x1 = map(r1), x2 = map(r2);
    return std::pair{membrane_hessian(membrane, rest, x0, x1, x2),
                     membrane_hessian(membrane, rest, x0, x1, x2, true)};
  };
  // Stretched both ways: positive stresses, nothing to clamp.
  const auto [tension, tension_clamped] = hessians(1.2, 1.1);
  REQUIRE((tension - tension_clamped).norm() < 1e-12 * tension.norm());
  // Compressed one way: the exact Hessian is indefinite, the clamped one
  // is not.
  for (const auto &[sx, sy] : {std::pair{.7, 1.1}, std::pair{.6, .8}}) {
    const auto [exact, clamped] = hessians(sx, sy);
    const Eigen::SelfAdjointEigenSolver<Mat9> e(exact), c(clamped);
    REQUIRE(e.eigenvalues().minCoeff() < -1e-6);
    REQUIRE(c.eigenvalues().minCoeff() > -1e-12 * c.eigenvalues().maxCoeff());
  }
}

TEST_CASE("Element gradients and Hessians match finite differences") {
  StVKMembrane membrane{1.3, .7};
  SECTION("elastic") {}
  SECTION("orthotropic") {
    membrane = {};
    membrane.orthotropic = OrthotropicStiffness{3.2, 1.8, .3, .2};
  }
  SECTION("damped orthotropic") {
    membrane = {};
    membrane.orthotropic = OrthotropicStiffness{3.2, 1.8, .3, .2};
    membrane.damping_weight = 1.7;
    membrane.previous_strain << .1, -.04, -.04, .08;
  }
  SECTION("viscous") {
    membrane.damping_weight = 1.7;
    membrane.previous_strain << .1, -.04, -.04, .08;
  }
  const Vec3 r0{0, 0, 0}, r1{1, .1, 0}, r2{.3, .9, 0};
  const auto rest = triangle_rest(r0, r1, r2);
  Vec9 x;
  x << .1, -.05, .2, 1.3, .2, -.1, .2, 1.1, .3;
  const auto energy = [&](const Vec9 &y) {
    return membrane_energy(membrane, rest, y.segment<3>(0), y.segment<3>(3),
                           y.segment<3>(6));
  };
  const auto gradient = [&](const Vec9 &y) {
    return membrane_gradient(membrane, rest, y.segment<3>(0), y.segment<3>(3),
                             y.segment<3>(6));
  };
  const double h = 1e-6;
  const Vec9 g = gradient(x);
  const Mat9 hess = membrane_hessian(membrane, rest, x.segment<3>(0),
                                     x.segment<3>(3), x.segment<3>(6));
  for (int i = 0; i < 9; ++i) {
    Vec9 p = x, q = x;
    p(i) += h;
    q(i) -= h;
    REQUIRE(g(i) == Approx((energy(p) - energy(q)) / (2 * h)).epsilon(1e-6));
    const Vec9 column = (gradient(p) - gradient(q)) / (2 * h);
    REQUIRE((hess.col(i) - column).norm() < 1e-6 * (1 + column.norm()));
  }
  for (int vertex = 0; vertex < 3; ++vertex) {
    Vec3 gv;
    Mat3 hv;
    membrane_vertex_block(membrane, rest, x.segment<3>(0), x.segment<3>(3),
                          x.segment<3>(6), vertex, gv, hv);
    REQUIRE(gv.isApprox(g.segment<3>(3 * vertex)));
    REQUIRE(hv.isApprox(hess.block<3, 3>(3 * vertex, 3 * vertex)));
  }

  Vec12 y;
  y << 0, 0, 0, 1, .1, .05, .4, .9, .3, .5, -.8, .4;
  const auto angle = [&](const Vec12 &z) {
    return dihedral_angle(z.segment<3>(0), z.segment<3>(3), z.segment<3>(6),
                          z.segment<3>(9));
  };
  const Vec12 ga = dihedral_angle_gradient(y.segment<3>(0), y.segment<3>(3),
                                           y.segment<3>(6), y.segment<3>(9));
  for (int i = 0; i < 12; ++i) {
    Vec12 p = y, q = y;
    p(i) += h;
    q(i) -= h;
    REQUIRE(ga(i) ==
            Approx((angle(p) - angle(q)) / (2 * h)).epsilon(1e-6).margin(1e-9));
  }
}

TEST_CASE("Dihedral angle sign and wrapping") {
  const Vec3 x0{0, 0, 0}, x1{1, 0, 0}, x2{.5, 1, 0};
  for (double fold : {.3, -.3, 2.5, -2.5}) {
    const Vec3 x3{.5, -std::cos(fold), std::sin(fold)};
    REQUIRE(std::abs(dihedral_angle(x0, x1, x2, x3)) == Approx(std::abs(fold)));
  }
  REQUIRE(wrap_angle(3 * M_PI / 2) == Approx(-M_PI / 2));
}

TEST_CASE("Uniform stretch matches the analytic StVK energy") {
  const auto mesh = rectangle_sheet(2, 1, 4, 3);
  const auto material = cloth();
  const Shell shell(mesh, material);
  const double s = 1.1;
  Eigen::Matrix3Xd x = mesh.vertices;
  x.row(0) *= s;
  const double e11 = .5 * (s * s - 1);
  const double density =
      material.stretch_mu * e11 * e11 + .5 * material.stretch_lambda * e11 * e11;
  REQUIRE(shell.energy(x) == Approx(2 * density));
  REQUIRE(shell.bending_energy(x) == Approx(0).margin(1e-14));
  REQUIRE(shell.masses().sum() == Approx(2 * material.area_density));
}

TEST_CASE("Independent warp, weft and shear reproduce material tests") {
  const double warp = 600, weft = 150, nu12 = .32, shear = 3;
  StVKMembrane law;
  law.orthotropic = OrthotropicStiffness::from_moduli(warp, weft, nu12, shear);
  const double e = .03, nu21 = nu12 * weft / warp;
  Eigen::Matrix2d strain;
  strain << e, 0, 0, -nu12 * e;
  const auto along = law.elasticity(strain);
  REQUIRE(along(0, 0) == Approx(warp * e));
  REQUIRE(std::abs(along(1, 1)) < 1e-13);
  strain << -nu21 * e, 0, 0, e;
  const auto across = law.elasticity(strain);
  REQUIRE(std::abs(across(0, 0)) < 1e-13);
  REQUIRE(across(1, 1) == Approx(weft * e));

  // Change the angle between unit-length yarns without stretching either.
  const double gamma = .4;
  Mat32 f;
  f << 1, gamma, 0, std::sqrt(1 - gamma * gamma), 0, 0;
  REQUIRE(law.energy_density(f) == Approx(.5 * shear * gamma * gamma));
  REQUIRE(law.second_piola(f)(0, 1) == Approx(shear * gamma));
}

TEST_CASE("Warp axes follow the rest pattern across triangles and rotations") {
  auto mesh = rectangle_sheet(1, 1, 2, 2);
  ShellMaterial fabric{.15, 0, 0, 2e-5};
  fabric.orthotropic = OrthotropicStiffness{600, 150, 35, 3};
  auto x = mesh.vertices;
  x.row(0) *= 1.2;
  const double e = .5 * (1.2 * 1.2 - 1);
  const Shell along(mesh, fabric, Vec3::UnitX());
  const Shell across(mesh, fabric, Vec3::UnitY());
  REQUIRE(along.energy(x) == Approx(.5 * 600 * e * e));
  REQUIRE(across.energy(x) == Approx(.5 * 150 * e * e));

  std::vector<Vec3> axes(mesh.triangles.size(), Vec3::UnitX());
  for (size_t i = 1; i < axes.size(); i += 2) {
    axes[i] = Vec3::UnitY();
  }
  const Shell mixed(mesh, fabric, axes);
  REQUIRE(mixed.energy(x) == Approx(.5 * (along.energy(x) + across.energy(x))));

  // The same mesh folded and strained, with rotated rest coordinates,
  // reversed face winding, rescaled axes and an out-of-plane component.
  const auto y = perturbed(mesh.vertices, .07, 38);
  const Mat3 rotation =
      Eigen::AngleAxisd(.8, Vec3{2, 1, -3}.normalized()).toRotationMatrix();
  mesh.vertices = rotation * mesh.vertices;
  for (size_t i = 0; i < axes.size(); ++i) {
    std::swap(mesh.triangles[i][0], mesh.triangles[i][2]);
    axes[i] = rotation * (-3 * axes[i] + Vec3::UnitZ());
  }
  const Shell turned(mesh, fabric, axes);
  REQUIRE(turned.energy(mesh.vertices) == Approx(0).margin(1e-20));
  REQUIRE(turned.energy(y) == Approx(mixed.energy(y)).epsilon(1e-11));
  const Eigen::Matrix3Xd z = (rotation * y).colwise() + Vec3{.3, .7, -.1};
  REQUIRE(turned.energy(z) == Approx(mixed.energy(y)).epsilon(1e-11));
  REQUIRE(turned.gradient(z).isApprox(rotation * mixed.gradient(y), 1e-11));
}

TEST_CASE("Independent shear recovers the isotropic law in arbitrary axes") {
  const auto mesh = equilateral_sheet(.5, .5, .1);
  auto material = cloth();
  material.membrane_damping_time = .01;
  const auto same = material.with_shear_modulus(material.stretch_mu);
  const Shell original(mesh, material);
  const Shell aligned(mesh, same, Vec3{.7, -.4, 0});
  const auto x = perturbed(mesh.vertices, .015, 5);
  const auto y = perturbed(x, .004, 8);
  std::vector<StVKMembrane> a, b;
  original.prepare_membranes(x, .005, a);
  aligned.prepare_membranes(x, .005, b);
  REQUIRE(aligned.energy(y, b) == Approx(original.energy(y, a)).epsilon(1e-11));
  REQUIRE(aligned.gradient(y, b).isApprox(original.gradient(y, a), 1e-11));
  REQUIRE(aligned.masses().isApprox(original.masses()));
  const auto soft = same.with_shear_modulus(1);
  REQUIRE(soft.orthotropic->c11 == same.orthotropic->c11);
  REQUIRE(soft.orthotropic->shear == 1);
  REQUIRE(soft.membrane_damping_time == material.membrane_damping_time);
  REQUIRE(Shell(mesh, soft, Vec3::UnitX()).energy(x) < original.energy(x));
}

TEST_CASE("Orthotropic shells require stable moduli and usable warp axes") {
  const auto mesh = rectangle_sheet(1, 1, 1, 1);
  const auto material = cloth().with_shear_modulus(4);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(Shell(mesh, material), std::invalid_argument);
  for (const Vec3 &axis :
       std::array<Vec3, 5>{Vec3::Zero(), Vec3::UnitZ(), Vec3{1e-15, 0, 1},
                           Vec3{inf, 0, 0}, Vec3{0, nan, 0}}) {
    REQUIRE_THROWS_AS(Shell(mesh, material, axis), std::invalid_argument);
  }
  std::vector<Vec3> directions(3, Vec3::UnitX());
  REQUIRE_THROWS_AS(Shell(mesh, material, directions), std::invalid_argument);
  directions.resize(2);
  directions[1] = Vec3::UnitZ();
  REQUIRE_THROWS_AS(Shell(mesh, material, directions), std::invalid_argument);
  for (double invalid : {-1., 0., inf, nan}) {
    REQUIRE_THROWS_AS(cloth().with_shear_modulus(invalid),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(OrthotropicStiffness::from_moduli(1, invalid, .2, 1),
                      std::invalid_argument);
  }
  REQUIRE_THROWS_AS(OrthotropicStiffness::from_moduli(1, 4, .5, 1),
                    std::invalid_argument);
  auto bad = material;
  bad.orthotropic = OrthotropicStiffness{1, 4, -2, 1};
  REQUIRE_THROWS_AS(bad.validate(), std::invalid_argument);
  bad = material;
  bad.stretch_mu = 1;
  REQUIRE_THROWS_AS(bad.validate(), std::invalid_argument);
}

TEST_CASE("Shell energy is invariant under rigid motion") {
  const auto mesh = rectangle_sheet(1, .8, 5, 4);
  const Shell shell(mesh, cloth());
  const Eigen::Matrix3Xd x = perturbed(mesh.vertices, .05, 3);
  const Mat3 rotation =
      Eigen::AngleAxisd(.7, Vec3{1, 2, -.5}.normalized()).toRotationMatrix();
  const Eigen::Matrix3Xd y = (rotation * x).colwise() + Vec3{.3, -1, 2};
  REQUIRE(shell.energy(y) == Approx(shell.energy(x)).epsilon(1e-10));
  REQUIRE(shell.energy(mesh.vertices) == Approx(0).margin(1e-14));
  // Internal forces carry no net force or torque.
  const Eigen::Matrix3Xd g = shell.gradient(x);
  REQUIRE(g.rowwise().sum().norm() < 1e-9 * g.norm());
  Vec3 torque = Vec3::Zero();
  for (int i = 0; i < x.cols(); ++i) {
    torque += x.col(i).cross(Vec3(g.col(i)));
  }
  REQUIRE(torque.norm() < 1e-9 * g.norm());
}

TEST_CASE("Assembled shell gradient matches finite differences") {
  const auto mesh = equilateral_sheet(.5, .5, .1);
  const Shell shell(mesh, cloth());
  const Eigen::Matrix3Xd x = perturbed(mesh.vertices, .02, 7);
  const Eigen::Matrix3Xd g = shell.gradient(x);
  const double h = 1e-7;
  for (int i = 0; i < x.size(); i += 5) {
    Eigen::Matrix3Xd p = x, q = x;
    p.data()[i] += h;
    q.data()[i] -= h;
    REQUIRE(g.data()[i] == Approx((shell.energy(p) - shell.energy(q)) / (2 * h))
                               .epsilon(1e-5)
                               .margin(1e-8));
  }
}

TEST_CASE("Cylindrical bending matches Kirchhoff plate energy") {
  // On equilateral meshes the hinge energy approaches D/2 k^2 per area.
  const double radius = .5, bending = 1e-3;
  double previous_error = 1;
  for (double spacing : {.04, .02}) {
    const auto mesh = equilateral_sheet(1, 1, spacing);
    const Shell shell(mesh, {1, 1, 1, bending});
    Eigen::Matrix3Xd x(3, mesh.vertex_count());
    for (int i = 0; i < x.cols(); ++i) {
      const double u = mesh.vertices(0, i), w = mesh.vertices(1, i);
      x.col(i) = Vec3{radius * std::sin(u / radius), w,
                      radius * (1 - std::cos(u / radius))};
    }
    double area = 0;
    for (const auto &rest : shell.triangle_rests()) {
      area += rest.area;
    }
    const double expected = .5 * bending / (radius * radius) * area;
    const double error =
        std::abs(shell.bending_energy(x) - expected) / expected;
    // Boundary edges lack hinges, so the error shrinks with the spacing.
    REQUIRE(error < 2.5 * spacing);
    REQUIRE(error < previous_error);
    previous_error = error;
  }
}

TEST_CASE(
    "Membrane damping responds to strain changes in material coordinates") {
  auto material = cloth();
  material.membrane_damping_time = .02;
  const auto mesh = rectangle_sheet(.3, .4, 3, 4);
  const Shell shell(mesh, material);
  const auto x = perturbed(mesh.vertices, .015, 5);
  std::vector<StVKMembrane> laws;
  shell.prepare_membranes(x, .01, laws);
  REQUIRE(laws.size() == mesh.triangles.size());

  // Even a previously stretched, folded sheet can undergo a finite rigid
  // transformation without internal damping.
  Mat3 rotation;
  rotation << 0, 0, 1, 1, 0, 0, 0, 1, 0;
  const Eigen::Matrix3Xd rigid = (rotation * x).colwise() + Vec3{.4, -.1, .8};
  REQUIRE(shell.energy(rigid, laws) == Approx(shell.energy(rigid)));
  REQUIRE((shell.gradient(rigid, laws) - shell.gradient(rigid)).norm() < 1e-10);

  const auto y = perturbed(x, .004, 8);
  const double damping = shell.energy(y, laws) - shell.energy(y);
  REQUIRE(damping > 0);
  const Eigen::Matrix3Xd g = shell.gradient(y, laws) - shell.gradient(y);
  REQUIRE(g.rowwise().sum().norm() < 1e-10);
  Vec3 torque = Vec3::Zero();
  for (int i = 0; i < y.cols(); ++i) {
    torque += y.col(i).cross(g.col(i));
  }
  REQUIRE(torque.norm() < 1e-10);
  shell.prepare_membranes(x, .02, laws);
  REQUIRE(shell.energy(y, laws) - shell.energy(y) == Approx(.5 * damping));

  for (double t : {-1., std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::quiet_NaN()}) {
    material.membrane_damping_time = t;
    REQUIRE_THROWS_AS(Shell(mesh, material), std::invalid_argument);
  }
}

TEST_CASE("Membrane relaxation converges to the small strain decay rate") {
  // One triangle, with the two vertices on x=0 fixed. The third vertex
  // moves along x. Linearized extension obeys q'' + tau*w²*q' + w²*q = 0.
  TriangleMesh mesh;
  mesh.vertices.resize(3, 3);
  mesh.vertices << 0, .5, 0, 0, 0, .5, 0, 0, 0;
  mesh.triangles.push_back({0, 1, 2});
  const ShellMaterial mat{1.5, 25, 0, 0, .01};
  const double omega2 = 6 * mat.stretch_mu / (mat.area_density * .5 * .5);
  const double decay = .5 * omega2 * mat.membrane_damping_time;
  const double period = 2 * M_PI / std::sqrt(omega2 - decay * decay);
  const double expected = std::exp(-decay * period);
  double previous = 1;
  for (int steps : {100, 400, 1600}) {
    auto x = mesh.vertices;
    x(0, 1) += 1e-5;
    ShellSimulator sim(Shell(mesh, mat), x);
    sim.gravity.setZero();
    sim.options().velocity_tolerance = 1e-10;
    sim.pin(0);
    sim.pin(2);
    for (int i = 0; i < steps; ++i) {
      sim.step(period / steps);
    }
    const double amplitude = (sim.positions()(0, 1) - .5) / 1e-5;
    const double error = std::abs(amplitude - expected);
    INFO(steps << " steps, amplitude " << amplitude << ", expected "
               << expected);
    REQUIRE(error < .35 * previous);
    previous = error;
  }
  REQUIRE(previous < .008);
}

TEST_CASE(
    "Damped membranes agree across solvers and preserve elastic reports") {
  const auto mesh = rectangle_sheet(.3, .2, 3, 2);
  ShellMaterial material{.3, 60, 20, 1e-4, .02};
  SECTION("isotropic") {}
  SECTION("orthotropic") {
    material = {.3, 0, 0, 1e-4, .02};
    material.orthotropic = OrthotropicStiffness::from_moduli(120, 65, .25, 4);
  }
  const Shell shell = material.orthotropic
                          ? Shell(mesh, material, Vec3{1, .3, 0})
                          : Shell(mesh, material);
  Eigen::Matrix3Xd reference;
  for (int mode = 0; mode < 5; ++mode) {
    ShellOptions options;
    options.solver = mode == 0   ? ShellSolver::Newton
                     : mode <= 2 ? ShellSolver::NewtonCG
                                 : ShellSolver::BlockDescent;
    options.multigrid = mode == 2;
    options.multigrid_options.coarse_size = 12;
    options.patch_radius = mode == 4 ? 1 : 0;
    options.velocity_tolerance = 1e-10;
    ShellSimulator sim(shell, mesh.vertices, options);
    sim.gravity.setZero();
    for (int step = 1; step <= 4; ++step) {
      sim.pin(0, {-step * .001, .002, -.003});
      const auto report = sim.step(step % 2 ? .003 : .005);
      REQUIRE(report.force_residual < 1e-7);
      REQUIRE(report.elastic_energy == Approx(shell.energy(sim.positions())));
    }
    if (!mode) {
      reference = sim.positions();
    } else {
      REQUIRE((sim.positions() - reference).norm() < 1e-8);
    }
  }
  // A static solve following a dynamic step must clear the old strain.
  ShellSimulator sim(shell, mesh.vertices);
  sim.gravity.setZero();
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    if (i != 5) {
      sim.pin(i);
    }
  }
  sim.pin(4, {-.01, .1, 0});
  sim.step(.01);
  sim.pin(4, mesh.vertices.col(4));
  sim.solve_static();
  REQUIRE((sim.positions() - mesh.vertices).norm() < 1e-7);
}

TEST_CASE("Quadratic air pressure uses end velocity and cannot reverse a sheet") {
  const double dt = .08;
  ShellOptions options;
  options.air_drag = {1.3, 1.2, Vec3{.5, .25, -1}};
  options.velocity_tolerance = 1e-10;
  const auto &air = options.air_drag;
  const double k = .5 * air.coefficient * air.density / cloth().area_density;
  for (int cells : {1, 3}) {
    auto mesh = rectangle_sheet(.3, .4, cells, cells);
    if (cells == 3) {
      for (auto &t : mesh.triangles) {
        std::swap(t[1], t[2]);
      }
    }
    for (double speed : {-10., 0., 3.}) {
      ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices, options);
      sim.gravity.setZero();
      const Vec3 u = air.velocity + Vec3{1, -2, speed};
      sim.set_velocities(u.replicate(1, mesh.vertex_count()));
      sim.step(dt);
      // v + dt k |v| v = speed for the relative normal component.
      const double v = 2 * speed / (1 + std::sqrt(1 + 4 * dt * k * std::abs(speed)));
      const Vec3 expected{u.x(), u.y(), air.velocity.z() + v};
      REQUIRE((sim.velocities().colwise() - expected).norm() < 1e-9);
      sim.options().air_drag.coefficient = 0;
      sim.step(dt);
      REQUIRE((sim.velocities().colwise() - expected).norm() < 1e-9);
    }
  }
}

TEST_CASE("Normal air inertia and damping have the flat sheet response") {
  // The dry sheet carries its own weight. Added inertia slows acceleration,
  // and linear pressure damps the final velocity relative to the wind.
  const double dt = .03;
  for (int cells : {1, 4}) {
    auto mesh = rectangle_sheet(.4, .3, cells, cells);
    if (cells == 4) {
      for (auto &t : mesh.triangles) {
        std::swap(t[1], t[2]);
      }
    }
    for (double density : {0., .6, 1.2}) {
      for (auto [ratio, rate] :
           {std::pair{1.25, 0.}, std::pair{0., 3.}, std::pair{1.25, 3.}}) {
        ShellOptions options;
        options.velocity_tolerance = 1e-10;
        options.air_drag = {0., density, Vec3{2, -1, .7}, ratio, rate};
        ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices, options);
        sim.gravity = Vec3{.3, 0., -9.81};
        Vec3 v{1., .5, -2.};
        sim.set_velocities(v.replicate(1, mesh.vertex_count()));
        const double mass = 1 + ratio * density / 1.2;
        const double drag = dt * rate * density / 1.2;
        for (int step = 0; step < 3; ++step) {
          const auto report = sim.step(dt);
          v.x() += dt * sim.gravity.x();
          v.z() =
              (mass * v.z() + dt * sim.gravity.z() + drag * .7) / (mass + drag);
          REQUIRE((sim.velocities().colwise() - v).norm() < 1e-9);
          REQUIRE(report.elastic_energy < 1e-20);
        }
        sim.options().air_drag = {};
        sim.step(dt);
        v += dt * sim.gravity;
        REQUIRE((sim.velocities().colwise() - v).norm() < 1e-9);
      }
    }
  }
}

TEST_CASE("Invalid normal response is rejected before a shell step") {
  const auto mesh = rectangle_sheet(.4, .3, 2, 2);
  ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices);
  auto &air = sim.options().air_drag;
  for (double invalid : {-1., std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    air.added_mass_ratio = invalid;
    REQUIRE_THROWS_AS(sim.step(.01), std::invalid_argument);
    air.added_mass_ratio = 0;
    air.normal_damping_rate = invalid;
    REQUIRE_THROWS_AS(sim.step(.01), std::invalid_argument);
    air.normal_damping_rate = 0;
  }
  REQUIRE(sim.positions() == mesh.vertices);
  REQUIRE(sim.velocities().isZero());
}

TEST_CASE("Air drag derivatives match the incremental potential on folded cloth") {
  const auto mesh = rectangle_sheet(.3, .25, 3, 3);
  const Shell shell(mesh, cloth());
  const auto x = perturbed(mesh.vertices, .025, 102);
  const auto y = perturbed(x, .01, 103);
  DragPotential drag;
  const auto prediction = perturbed(x, .01, 104);
  drag.prepare(shell, x, .01, {1.2, 1.1, Vec3{1, -.3, -.5}, .35, 2.},
               prediction);
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    const Vec3 g = drag.gradient(shell, i, y.col(i));
    const Mat3 h = drag.hessian(shell, i, y.col(i));
    REQUIRE(Eigen::SelfAdjointEigenSolver<Mat3>(h).eigenvalues().minCoeff() >
            -1e-12);
    for (int j = 0; j < 3; ++j) {
      const double eps = 1e-7;
      const Vec3 p = y.col(i) + eps * Vec3::Unit(j);
      const Vec3 q = y.col(i) - eps * Vec3::Unit(j);
      const double dg =
          (drag.energy(shell, i, p) - drag.energy(shell, i, q)) / (2 * eps);
      const Vec3 dh =
          (drag.gradient(shell, i, p) - drag.gradient(shell, i, q)) / (2 * eps);
      REQUIRE(std::abs(g(j) - dg) < 1e-10);
      REQUIRE((h.col(j) - dh).norm() < 1e-8);
    }
  }
}

TEST_CASE("Drag agrees across shell solvers and respects prescribed motion") {
  const auto mesh = rectangle_sheet(.3, .2, 4, 3);
  const Shell shell(mesh, {.15, 30, 10, 2e-5});
  Eigen::Matrix3Xd reference;
  for (int mode = 0; mode < 5; ++mode) {
    ShellOptions options;
    options.air_drag = {1.5, 1.2, Vec3{.5, -.25, 3}, .5, 3.};
    options.solver = mode == 0 ? ShellSolver::Newton
                     : mode <= 2 ? ShellSolver::NewtonCG
                                 : ShellSolver::BlockDescent;
    options.multigrid = mode == 2;
    options.multigrid_options.coarse_size = 12;
    options.patch_radius = mode == 4 ? 1 : 0;
    options.velocity_tolerance = 1e-10;
    ShellSimulator sim(shell, mesh.vertices, options);
    sim.gravity.setZero();
    const Vec3 target{0, 0, -.01};
    sim.pin(0, target);
    for (int step = 0; step < 3; ++step) {
      const auto report = sim.step(.01);
      REQUIRE(report.force_residual < 1e-8);
      REQUIRE(sim.positions().col(0) == target);
    }
    if (mode == 0) {
      reference = sim.positions();
      REQUIRE(reference(2, mesh.vertex_count() - 1) > .01);
    } else {
      REQUIRE((sim.positions() - reference).norm() < 1e-8);
    }
  }
}

TEST_CASE("Static solves ignore wind and dynamic solves validate air parameters") {
  const auto mesh = rectangle_sheet(.2, .2, 2, 2);
  ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices);
  sim.gravity.setZero();
  for (int i = 0; i < mesh.vertex_count(); ++i) {
    if (i != 4) {
      sim.pin(i);
    }
  }
  auto &air = sim.options().air_drag;
  air = {1.2, 1.2, Vec3{0, 0, 2}, 1.25, 3.};
  sim.step(.01);
  REQUIRE(sim.positions()(2, 4) > 0);
  sim.options().velocity_tolerance = 1e-10;
  sim.solve_static();
  REQUIRE((sim.positions() - mesh.vertices).norm() < 1e-8);
  air.coefficient = -1;
  REQUIRE_THROWS_AS(sim.step(.01), std::invalid_argument);
  air.coefficient = 0;
  air.density = std::numeric_limits<double>::infinity();
  REQUIRE_THROWS_AS(sim.step(.01), std::invalid_argument);
  air.density = 1.2;
  air.velocity.x() = std::numeric_limits<double>::quiet_NaN();
  REQUIRE_THROWS_AS(sim.options().validate(), std::invalid_argument);
}

TEST_CASE("Free fall preserves linear momentum under internal forces") {
  const auto mesh = rectangle_sheet(.4, .3, 6, 5);
  for (auto solver : {ShellSolver::Newton, ShellSolver::BlockDescent}) {
    ShellOptions options;
    options.solver = solver;
    // Block descent converges slowly on this stiff, randomly strained sheet;
    // the residual-based bound below still checks it exactly.
    options.velocity_tolerance = solver == ShellSolver::Newton ? 1e-7 : 1e-5;
    ShellSimulator sim(Shell(mesh, cloth()), perturbed(mesh.vertices, .01, 11),
                       options);
    Eigen::Matrix3Xd velocity(3, mesh.vertex_count());
    velocity.colwise() = Vec3{.2, -.1, .5};
    sim.set_velocities(velocity);
    const auto &m = sim.shell().masses();
    const double mass = m.sum();
    const auto momentum = [&] { return Vec3(sim.velocities() * m); };
    const Vec3 initial = momentum();
    const double dt = 1e-2;
    double bound = 0;
    for (int k = 1; k <= 10; ++k) {
      const auto report = sim.step(dt);
      REQUIRE(report.converged);
      // Unconverged residual forces are the only source of momentum error.
      bound += m.size() * report.force_residual * dt;
      const Vec3 expected = initial + mass * sim.gravity * dt * k;
      REQUIRE((momentum() - expected).norm() <= bound + 1e-12);
      if (solver == ShellSolver::Newton) {
        REQUIRE((momentum() - expected).norm() < 1e-9 * mass);
      }
    }
  }
}

TEST_CASE("Block descent, patches, Newton-CG and multigrid reach the Newton solution") {
  // A sheet hanging from its top edge with a sideways gust stays in tension,
  // so the step has a unique nearby minimizer for both solvers to find.
  const auto mesh = equilateral_sheet(.3, .3, .05);
  const double top = mesh.vertices.row(1).maxCoeff();
  Eigen::Matrix3Xd x0(3, mesh.vertex_count());
  for (int i = 0; i < x0.cols(); ++i) {
    x0.col(i) = Vec3{mesh.vertices(0, i), 0, mesh.vertices(1, i) - top};
  }
  Eigen::Matrix3Xd gust = Eigen::Matrix3Xd::Zero(3, x0.cols());
  gust.row(1).setConstant(.5);
  // 0 Newton; 1, 2 vertex block descent (plain, Chebyshev); 3 Newton-CG;
  // 4, 5 Newton-CG with multigrid (vertex, patch smoother); 6 overlapping
  // patch block descent with Chebyshev.
  constexpr int count = 7;
  Eigen::Matrix3Xd result[count];
  int sweeps[count] = {};
  int cg[count] = {};
  for (int index = 0; index < count; ++index) {
    ShellOptions options;
    options.solver = index >= 3 && index <= 5 ? ShellSolver::NewtonCG
                     : index != 0             ? ShellSolver::BlockDescent
                                              : ShellSolver::Newton;
    options.cg_relative_tolerance = 1e-6;
    options.multigrid = index == 4 || index == 5;
    options.multigrid_options.coarse_size = 30;
    options.multigrid_options.patch_smoother = index == 5;
    options.patch_radius = index >= 5 ? 2 : 0;
    options.patch_overlap = index >= 5 ? 1 : 0;
    options.chebyshev_rho = index == 2 ? .999 : index == 6 ? .99 : 0;
    options.velocity_tolerance = 1e-10;
    ShellSimulator sim(Shell(mesh, cloth()), x0, options);
    for (int i = 0; i < x0.cols(); ++i) {
      if (x0(2, i) > -1e-9) {
        sim.pin(i);
      }
    }
    sim.set_velocities(gust);
    const auto report = sim.step(1. / 60);
    REQUIRE(report.converged);
    REQUIRE(report.force_residual < 1e-7);
    result[index] = sim.positions();
    sweeps[index] = report.iterations;
    cg[index] = report.cg_iterations;
  }
  REQUIRE((result[0] - result[1]).cwiseAbs().maxCoeff() < 1e-8);
  REQUIRE((result[0] - result[2]).cwiseAbs().maxCoeff() < 1e-8);
  for (int index = 3; index < count; ++index) {
    REQUIRE((result[0] - result[index]).cwiseAbs().maxCoeff() < 1e-8);
  }
  // Multigrid needs far fewer CG iterations than block Jacobi, and patches
  // far fewer sweeps than single vertices.
  REQUIRE(cg[4] * 4 < cg[3]);
  REQUIRE(cg[5] <= cg[4]);
  REQUIRE(sweeps[6] * 3 < sweeps[2]);
  // Chebyshev acceleration (with restarts) needs far fewer sweeps.
  REQUIRE(sweeps[2] * 5 < sweeps[1]);
}

TEST_CASE("Patches cover the mesh and same-colored patches share no element") {
  const auto mesh = equilateral_sheet(.5, .4, .04);
  const Shell shell(mesh, cloth());
  for (int overlap : {0, 1, 2}) {
    const auto set = make_patches(shell, 2, overlap);
    std::vector<int> covered(shell.vertex_count(), 0);
    for (const auto &p : set.patches) {
      for (int v : p.vertices) {
        ++covered[v];
      }
    }
    for (int c : covered) {
      REQUIRE(c >= 1);
      if (overlap == 0) {
        REQUIRE(c == 1);
      }
    }
    int listed = 0;
    for (const auto &color : set.colors) {
      std::vector<int> owner(shell.triangles().size(), -1);
      for (int p : color) {
        ++listed;
        for (int t : set.patches[p].triangles) {
          REQUIRE(owner[t] < 0);
          owner[t] = p;
        }
      }
    }
    REQUIRE(listed == static_cast<int>(set.patches.size()));
  }
}

TEST_CASE("Multigrid V-cycle is symmetric positive definite") {
  const auto mesh = equilateral_sheet(.5, .4, .04);
  const Shell shell(mesh, cloth());
  // A deformed state, so the Hessian is not just the rest stiffness.
  Eigen::Matrix3Xd x = mesh.vertices;
  for (int i = 0; i < x.cols(); ++i) {
    x(2, i) = .05 * std::sin(7 * x(0, i)) * std::cos(5 * x(1, i));
  }
  std::vector<Eigen::Triplet<double>> triplets;
  shell.hessian_triplets(x, triplets, true);
  for (int i = 0; i < 3 * shell.vertex_count(); ++i) {
    triplets.emplace_back(i, i, 3600 * shell.masses()(i / 3));
  }
  Eigen::SparseMatrix<double> a(3 * shell.vertex_count(),
                                3 * shell.vertex_count());
  a.setFromTriplets(triplets.begin(), triplets.end());
  const auto graph = vertex_neighbors(shell.triangles(), shell.vertex_count());
  const auto set = make_patches(shell, 2, 1);
  std::vector<std::vector<int>> patches;
  for (const auto &p : set.patches) {
    patches.push_back(p.vertices);
  }
  std::mt19937 rng(3);
  std::normal_distribution<double> normal;
  for (bool patch : {false, true}) {
    MultigridOptions options;
    options.coarse_size = 40;
    options.patch_smoother = patch;
    Multigrid mg;
    mg.build(a, x, graph, options, &patches, &set.colors);
    REQUIRE(mg.level_count() >= 2);
    for (int trial = 0; trial < 5; ++trial) {
      Eigen::VectorXd u(a.rows()), v(a.rows());
      for (int i = 0; i < a.rows(); ++i) {
        u(i) = normal(rng);
        v(i) = normal(rng);
      }
      const double uv = u.dot(mg.apply(v)), vu = v.dot(mg.apply(u));
      REQUIRE(uv == Approx(vu).epsilon(1e-8));
      REQUIRE(u.dot(mg.apply(u)) > 0);
    }
  }
}

TEST_CASE("Preallocated assembly matches triplet assembly") {
  const auto mesh = equilateral_sheet(.3, .3, .05);
  const Shell shell(mesh, cloth());
  // Compressed and bent, so some membrane blocks are indefinite.
  Eigen::Matrix3Xd x = .9 * mesh.vertices;
  for (int i = 0; i < x.cols(); ++i) {
    x(2, i) = .03 * std::sin(9 * x(0, i)) * std::cos(6 * x(1, i));
  }
  // Pin two vertices so the free-dof reduction is exercised.
  std::vector<int> dof(shell.vertex_count());
  int free = 0;
  for (int i = 0; i < shell.vertex_count(); ++i) {
    dof[i] = i == 0 || i == 7 ? -1 : free++;
  }
  const double inertia = 3600;
  HessianAssembler assembler(shell, dof, free);
  // A first fill at another state must be fully overwritten.
  assembler.assemble(shell, mesh.vertices, inertia, true, true);
  assembler.assemble(shell, x, inertia, true, true);
  for (bool project : {false, true}) {
    std::vector<Eigen::Triplet<double>> full, reduced;
    shell.hessian_triplets(x, full, project);
    for (const auto &t : full) {
      const int a = dof[t.row() / 3], b = dof[t.col() / 3];
      if (a >= 0 && b >= 0) {
        reduced.emplace_back(3 * a + t.row() % 3, 3 * b + t.col() % 3,
                             t.value());
      }
    }
    for (int i = 0; i < shell.vertex_count(); ++i) {
      for (int k = 0; k < 3 && dof[i] >= 0; ++k) {
        reduced.emplace_back(3 * dof[i] + k, 3 * dof[i] + k,
                             inertia * shell.masses()(i));
      }
    }
    Eigen::SparseMatrix<double> reference(3 * free, 3 * free);
    reference.setFromTriplets(reduced.begin(), reduced.end());
    const Eigen::MatrixXd expected(reference);
    const Eigen::MatrixXd actual(project ? assembler.projected()
                                         : assembler.exact());
    REQUIRE((expected - actual).cwiseAbs().maxCoeff() <
            1e-10 * expected.cwiseAbs().maxCoeff());
  }
  REQUIRE((Eigen::MatrixXd(assembler.exact()) -
           Eigen::MatrixXd(assembler.projected()))
              .cwiseAbs()
              .maxCoeff() > 0);
}

TEST_CASE("Multigrid refresh with kept prolongators") {
  const auto mesh = equilateral_sheet(.5, .4, .04);
  const Shell shell(mesh, cloth());
  const auto system = [&](double amplitude, Eigen::Matrix3Xd &x) {
    x = mesh.vertices;
    for (int i = 0; i < x.cols(); ++i) {
      x(2, i) = amplitude * std::sin(7 * x(0, i)) * std::cos(5 * x(1, i));
    }
    std::vector<Eigen::Triplet<double>> triplets;
    shell.hessian_triplets(x, triplets, true);
    for (int i = 0; i < 3 * shell.vertex_count(); ++i) {
      triplets.emplace_back(i, i, 3600 * shell.masses()(i / 3));
    }
    Eigen::SparseMatrix<double> a(3 * shell.vertex_count(),
                                  3 * shell.vertex_count());
    a.setFromTriplets(triplets.begin(), triplets.end());
    return a;
  };
  Eigen::Matrix3Xd x0, x1;
  const auto a0 = system(.02, x0), a1 = system(.06, x1);
  const auto graph = vertex_neighbors(shell.triangles(), shell.vertex_count());
  const auto set = make_patches(shell, 2, 1);
  std::vector<std::vector<int>> patches;
  for (const auto &p : set.patches) {
    patches.push_back(p.vertices);
  }
  std::mt19937 rng(5);
  std::normal_distribution<double> normal;
  for (bool patch : {false, true}) {
    MultigridOptions options;
    options.coarse_size = 40;
    options.patch_smoother = patch;
    Multigrid fresh, kept;
    fresh.build(a0, x0, graph, options, &patches, &set.colors);
    kept.build(a1, x1, graph, options, &patches, &set.colors);
    Eigen::VectorXd u(a0.rows()), v(a0.rows());
    for (int i = 0; i < a0.rows(); ++i) {
      u(i) = normal(rng);
      v(i) = normal(rng);
    }
    // Refreshing a hierarchy for a new matrix keeps the V-cycle symmetric
    // positive definite.
    kept.update(a0);
    REQUIRE(u.dot(kept.apply(v)) == Approx(v.dot(kept.apply(u))).epsilon(1e-8));
    REQUIRE(u.dot(kept.apply(u)) > 0);
    // Refreshing with the build matrix reproduces the build.
    fresh.update(a0);
    Multigrid again;
    again.build(a0, x0, graph, options, &patches, &set.colors);
    REQUIRE((fresh.apply(u) - again.apply(u)).norm() <
            1e-10 * again.apply(u).norm());
    // Preconditioned CG on a0 still converges quickly with prolongators
    // built for a1.
    const auto pcg = [&](const Multigrid &mg) {
      Eigen::VectorXd x = Eigen::VectorXd::Zero(u.size()), r = u;
      Eigen::VectorXd z = mg.apply(r), p = z;
      double rz = r.dot(z);
      const double stop = 1e-12 * rz;
      int k = 0;
      for (; k < 200 && rz > stop; ++k) {
        const Eigen::VectorXd ap = a0 * p;
        const double alpha = rz / p.dot(ap);
        x += alpha * p;
        r -= alpha * ap;
        z = mg.apply(r);
        const double next = r.dot(z);
        p = z + (next / rz) * p;
        rz = next;
      }
      return k;
    };
    REQUIRE(pcg(kept) <= 2 * pcg(again) + 2);
  }
}

TEST_CASE("Vertex coloring separates every element stencil") {
  const auto mesh = equilateral_sheet(.5, .4, .05);
  const Shell shell(mesh, cloth());
  std::vector<int> color(shell.vertex_count(), -1);
  int count = 0;
  for (size_t c = 0; c < shell.colors().size(); ++c) {
    for (int v : shell.colors()[c]) {
      color[v] = static_cast<int>(c);
      ++count;
    }
  }
  REQUIRE(count == shell.vertex_count());
  for (const auto &h : shell.hinges()) {
    for (int a = 0; a < 4; ++a) {
      for (int b = a + 1; b < 4; ++b) {
        REQUIRE(color[h[a]] != color[h[b]]);
      }
    }
  }
}

TEST_CASE("Hanging cloth is stable at large timesteps and comes to rest") {
  const auto mesh = rectangle_sheet(.5, .5, 10, 10);
  ShellSimulator sim(Shell(mesh, cloth()), mesh.vertices);
  sim.pin(10 * 11);      // (0, 0.5)
  sim.pin(10 * 11 + 10); // (0.5, 0.5)
  for (int k = 0; k < 300; ++k) {
    const auto report = sim.step(1. / 30);
    REQUIRE(report.converged);
    REQUIRE(report.iterations < 25);
  }
  REQUIRE(sim.velocities().cwiseAbs().maxCoeff() < 5e-2);
  REQUIRE(sim.positions().row(2).minCoeff() < -.3);
  // The final state is near the static equilibrium.
  ShellSimulator equilibrium = sim;
  const auto report = equilibrium.solve_static();
  REQUIRE(report.converged);
  REQUIRE((equilibrium.positions() - sim.positions()).cwiseAbs().maxCoeff() <
          2e-2);
}

TEST_CASE("Clamped plate under gravity matches cylindrical bending theory") {
  // Wide plate clamped along y = 0: small-deflection tip displacement
  // q L^4 / (8 D) with q = rho t g. Pinning the first two rows clamps the
  // slope; the discrete clamp line sits between half a row and one row in,
  // so the error against a one-row clamp is first order in the spacing.
  const auto material = ShellMaterial::plate(2e8, 1. / 3, 1e-3, 1000);
  double previous_error = 0;
  for (double spacing : {.01, .005}) {
    const auto mesh = equilateral_sheet(.4, .1, spacing);
    ShellSimulator sim(Shell(mesh, material), mesh.vertices);
    const double row = spacing * std::sqrt(3.) / 2;
    double tip = 0;
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      if (mesh.vertices(1, i) < 1.5 * row) {
        sim.pin(i);
      }
      tip = std::max(tip, mesh.vertices(1, i));
    }
    const auto report = sim.solve_static();
    REQUIRE(report.converged);
    REQUIRE(report.iterations < 20);
    const auto theory = [&](double length) {
      return material.area_density * 9.81 * std::pow(length, 4) /
             (8 * material.bending_stiffness);
    };
    double deflection = 0;
    int samples = 0;
    for (int i = 0; i < mesh.vertex_count(); ++i) {
      // Sample the middle, away from anticlastic free-edge effects.
      if (mesh.vertices(1, i) == tip &&
          std::abs(mesh.vertices(0, i) - .2) < .02) {
        deflection += -sim.positions()(2, i);
        ++samples;
      }
    }
    REQUIRE(samples > 0);
    deflection /= samples;
    INFO("spacing " << spacing << " deflection " << deflection);
    REQUIRE(deflection == Approx(theory(tip - row / 2)).epsilon(.01));
    const double error = deflection / theory(tip - row) - 1;
    REQUIRE(error > 0);
    if (previous_error > 0) {
      REQUIRE(previous_error / error == Approx(2).epsilon(.15));
    }
    previous_error = error;
  }
}
