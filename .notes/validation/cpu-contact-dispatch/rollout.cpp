// CPU single-world contact dispatch check. See protocol.md for reproduction.
#include "examples/models/feet.hpp"
#include "rapide/simulator.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

using namespace rapide;

State run(const std::string &robot, const std::string &scene, int world,
          double penalty, int steps, std::string mode, int trial) {
  auto model = examples::robot_model(robot);
  const auto feet = examples::robot_feet(robot);
  auto state = examples::foot_start(
      model, feet, scene == "grid" || scene == "landing", world);
  if (scene == "grid") {
    for (size_t i = 1; i < state.bodies.size(); ++i) {
      state.bodies[i].pose.position.z() += .0002 * (world / 8) / 4096;
    }
  }
  model.initial_state = state;
  SolverOptions options;
  options.contact_admm_penalty = penalty;
  options.max_contact_iterations = 2000;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.contact_margin = .001;
  options.position_tolerance = 1e-8;
  if (scene == "grid" || scene == "slide") {
    options.baumgarte_joint_factor = .2;
  }
  if (mode == "dense") {
    options.contact_solver = MaximalContactSolver::DenseADMM;
  }
  if (mode == "no_newton") {
    options.contact_newton = false;
  }
  Simulator sim(model, options);
  sim.set_contact_callback([&](const Model &m, const State &s, double margin) {
    std::vector<HardContact> contacts;
    for (const auto &sphere : feet.spheres) {
      auto p = world_point(m, s, sphere.body, sphere.center);
      p.z() -= sphere.radius;
      if (p.z() <= margin) {
        contacts.push_back({0, sphere.body, p, Vec3::UnitZ(), p.z(), .6});
      }
    }
    return contacts;
  });
  int k = 0, iterations = 0, peak = 0, eliminated = 0, seeded = 0,
      predicted = 0;
  int attempts = 0, corrected = 0, restarted = 0, fallback = 0;
  double residual = 0, gap = 0, closure = 0;
  std::string failure;
  auto start = std::chrono::steady_clock::now();
  for (; k < steps; ++k) {
    try {
      const auto r = sim.step(.001);
      const auto &c = r.contact;
      const auto &stats = c.solver;
      iterations += c.iterations;
      peak = std::max(peak, c.iterations);
      eliminated += stats.eliminated_joints;
      seeded += stats.warm_started;
      predicted += stats.sticking_prediction;
      attempts += stats.newton_attempts;
      corrected += stats.newton_corrections;
      restarted += stats.restarts;
      fallback += stats.dense_fallback;
      gap = std::max(gap, r.penetration_error);
      closure = std::max(closure, r.position_error);
      residual =
          std::max({residual, r.stabilization_error, c.primal_error,
                    c.dual_error, c.complementarity_error, c.friction_error});
    } catch (const std::runtime_error &e) {
      failure = e.what();
      break;
    }
  }
  double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - start)
                  .count();
  std::cout << robot << ',' << scene << ',' << world << ',' << penalty << ','
            << mode << ',' << trial << ',' << steps << ',' << k << ',' << ms
            << ',' << iterations << ',' << peak << ',' << eliminated << ','
            << seeded << ',' << predicted << ',' << attempts << ',' << corrected
            << ',' << restarted << ',' << fallback << ',' << residual << ','
            << gap << ',' << closure << ',' << std::quoted(failure)
            << std::endl;
  return sim.state();
}

int main() {
  std::cout << "robot,scene,world,rho,mode,trial,steps,completed,ms,it,peak_it,"
               "eliminated,seeded,predicted,attempts,corrected,restarts,"
               "fallback,error,penetration,closure,failure\n";
  std::cout << std::setprecision(10);
  std::cerr << std::setprecision(10)
            << "robot,scene,trial,position,velocity,angular_velocity\n";
  for (auto name : {"anymal_c", "g1", "h1"}) {
    for (auto scene : {"support", "landing"}) {
      for (int t = 0; t < 6; ++t) {
        State ends[2];
        for (int i = 0; i < 2; ++i) {
          int index = (t + i) % 2;
          ends[index] =
              run(name, scene, 0, .03, 50, index ? "auto" : "dense", t);
        }
        double dx = 0, dv = 0, dw = 0;
        for (size_t i = 1; i < ends[0].bodies.size(); ++i) {
          const auto &a = ends[0].bodies[i], &b = ends[1].bodies[i];
          dx = std::max(dx, (a.pose.position - b.pose.position).norm());
          dv = std::max(dv, (a.velocity - b.velocity).norm());
          dw = std::max(
              dw, (a.pose.orientation * a.omega - b.pose.orientation * b.omega)
                      .norm());
        }
        std::cerr << name << ',' << scene << ',' << t << ',' << dx << ',' << dv
                  << ',' << dw << '\n';
      }
    }
  }
  for (double rho : {.03, 1.}) {
    for (auto mode : {"auto", "no_newton"}) {
      for (int id : {5768, 5776, 31641, 31649, 26355, 26363, 20599}) {
        run("h1", "grid", id, rho, 200, mode, 0);
      }
      run("h1", "slide", 0, rho, 400, mode, 0);
      run("g1", "slide", 0, rho, 1000, mode, 0);
    }
  }
}
