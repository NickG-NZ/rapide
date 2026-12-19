#include <iostream>
TEST_CASE("GPU joint elimination retains duplicated inactive points", "[pressure]") {
  // Six fixed joints take the scalar path. Seven independent hinges
  // take the panel path and cannot use the compact two-hinge basis.
  for (const bool panels : {false, true}) {
    const int joints = panels ? 7 : 6;
    const auto kind = panels ? JointType::Revolute : JointType::Fixed;
    ModelBuilder builder;
    for (int i = 0; i < joints - 1; ++i) {
      const int body =
          builder.add_body("link" + std::to_string(i), 2, Mat3::Identity());
      builder.add_joint(kind, 0, body);
    }
    const int a = builder.add_body("a", 2, Mat3::Identity());
    const int b = builder.add_body("b", 1, Mat3::Identity());
    builder.add_joint(kind, a, b);
    const auto model = builder.build();
    gpu::BatchSimulator batch(model, 2);
    Contacts contacts(2, 97);
    const auto forces = zero_forces(model);
    gpu::ContactSolverOptions options;
    options.max_iterations = 20000;
    constexpr int sizes[] = {32, 33, 64, 65, 96, 97, 32};
    for (int step = 0; step < 6; ++step) {
      auto states = std::vector<State>(2, model.initial_state);
      std::vector<State> expected;
      for (int w = 0; w < 2; ++w) {
        states[w].bodies[a].velocity.z() = -.1;
        // Frictionless contacts use one row each. A change from 96 to 97
        // switches to dense ADMM. Move the endpoint too, so stale coupling
        // coefficients from the other pair must be cleared in the fallback.
        contacts.counts[w] = sizes[w + step];
        const int loaded = contacts.counts[w] - 1;
        std::vector<HardContact> cs;
        for (int i = 0; i < contacts.counts[w]; ++i) {
          const int body = (i == loaded || contacts.counts[w] <= 96) ? b : 1;
          const double gap = i == loaded ? 0. : .001;
          cs.push_back({0, body, {.05, .03, 0}, Vec3::UnitZ(), gap, 0.});
          contacts.set(w, i, cs.back());
        }
        expected.push_back(
            reference(model, states[w], forces, cs, .001, options));
      }
      batch.set_states(states);
      batch.step_with_contacts(.001, contacts.upload(), options);
      const auto solves = batch.contact_reports();
      const auto actual = batch.states();
      for (int w = 0; w < 2; ++w) {
        std::cout << "panels=" << panels << " rows=" << contacts.counts[w] << " iterations=" << solves[w].iterations << std::endl;
        valid(solves[w], options);
        REQUIRE(solves[w].eliminated_joints == (contacts.counts[w] <= 96));
        REQUIRE(solves[w].impulses[solves[w].rows - 1] > .2);
        for (int j = solves[w].rows - contacts.counts[w];
             j < solves[w].rows - 1; ++j) {
          REQUIRE(solves[w].impulses[j] == 0.);
        }
        compare(actual[w], expected[w]);
      }
    }
  }
}
