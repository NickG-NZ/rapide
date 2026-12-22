// Scratch diagnostic: run one world until the CPU contact solve stalls, then
// write the stalled problem (W, rhs, mu, bilateral row count) for offline study.
#define main rollout_main
#include "../../examples/accuracy_rollout.cpp"
#undef main

int main(int argc, char **argv) {
  const auto s = load(argv[1]);
  const int w = std::stoi(argv[2]);
  const double jb = .2, cb = .2, slop = 1e-8;
  const auto model = build(s);
  SolverOptions options;
  options.stabilization = ConstraintStabilization::Baumgarte;
  options.baumgarte_joint_factor = jb;
  options.baumgarte_contact_factor = cb;
  options.contact_margin = margin;
  options.contact_admm_penalty = .03;
  options.position_tolerance = slop;
  options.contact_tolerance = options.friction_tolerance = 1e-8;
  options.max_contact_iterations = argc > 4 ? std::stoi(argv[4]) : 20000;
  Model copy = model;
  copy.initial_state = initial(model, s, w);
  Simulator sim(copy, Backend::Maximal, options);
  sim.set_contact_callback([&s](const Model &m, const State &state, double reach) { return detect(m, s, state, reach); });
  int k = 0;
  try {
    for (; k < s.steps; ++k) sim.step(s.dt, loads(model, s, sim.state(), w, k * s.dt));
    std::cout << "no failure\n"; return 0;
  } catch (const std::exception &e) { std::cout << "stalled at step " << k << ": " << e.what() << "\n"; }
  const State &state = sim.state();
  const auto forces = loads(model, s, state, w, k * s.dt);
  Eigen::VectorXd v = maximal::velocities(model, state);
  Eigen::VectorXd minv(model.nv);
  Eigen::MatrixXd Minv = Eigen::MatrixXd::Zero(model.nv, model.nv);
  for (size_t i = 0; i < model.bodies.size(); ++i) {
    const auto &b = model.bodies[i];
    if (!b.dynamic()) continue;
    const auto &bs = state.bodies[i];
    const int o = b.velocity_offset;
    v.segment<3>(o) += s.dt * (b.inverse_inertia * (bs.pose.orientation.conjugate() * forces[i].torque - bs.omega.cross(b.inertia * bs.omega)));
    v.segment<3>(o + 3) += s.dt * (s.gravity + forces[i].force / b.mass);
    Minv.block<3, 3>(o, o) = b.inverse_inertia;
    Minv.block<3, 3>(o + 3, o + 3) = Mat3::Identity() / b.mass;
  }
  const auto joints = maximal::assemble_constraints(model, state);
  const auto contacts = maximal::assemble_contacts(model, state, [&s](const Model &m, const State &st, double reach) { return detect(m, s, st, reach); }, margin);
  const int nb = joints.residual.size(), nc = contacts.gaps.size();
  Eigen::MatrixXd J(nb + 3 * nc, model.nv);
  Eigen::VectorXd rhs(nb + 3 * nc);
  J.topRows(nb) = joints.jacobian;
  rhs.head(nb) = -joints.jacobian * v - jb / s.dt * joints.residual;
  for (int i = 0; i < nc; ++i) {
    const int o = nb + 3 * i;
    J.row(o) = contacts.jacobian.row(i);
    J.middleRows(o + 1, 2) = contacts.tangent_jacobian.middleRows(2 * i, 2);
    const double gap = contacts.gaps(i);
    rhs(o) = -J.row(o).dot(v) - cb / s.dt * std::min(gap + slop, 0.) - std::max(gap - slop, 0.) / s.dt;
    rhs.segment<2>(o + 1) = -J.middleRows(o + 1, 2) * v;
  }
  const Eigen::MatrixXd W = J * Minv * J.transpose();
  std::ofstream out(argv[3]);
  out << std::setprecision(17) << nb << ' ' << nc << ' ' << s.mu << ' ' << s.dt << '\n' << W << '\n' << rhs.transpose() << '\n' << contacts.gaps.transpose() << '\n';
  return 0;
}
