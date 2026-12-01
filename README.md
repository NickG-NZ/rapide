<p align="center">
  <img width="100%" alt="rapide: a simulated bike with articulated suspension and a robot arm" src="docs/assets/rapide-banner.png">
</p>

<p align="center">
  <strong>Multibody simulation for robots, linkages and suspension systems.</strong>
</p>

<p align="center">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-blue.svg">
  <img alt="CMake 3.23+" src="https://img.shields.io/badge/CMake-3.23%2B-blue.svg">
  <img alt="Conan 2" src="https://img.shields.io/badge/deps-Conan%202-blue.svg">
  <img alt="Status: early development" src="https://img.shields.io/badge/status-early%20development-orange.svg">
</p>

## Overview

**rapide** is a C++20 rigid multibody simulator for robots and mechanical systems. Build mechanisms
by connecting bodies with joints, including closed loops such as four-bar linkages and parallel
mechanisms, without cutting them into trees. Combine joints, springs, actuators and contact to
simulate motion, suspension response and tire dynamics, then replay the results in your browser.

### Features

- **Closed-loop mechanisms.** Ball, fixed, revolute and prismatic joints in arbitrary graphs,
  with support for redundant constraints and position/velocity projection to maintain joint closure.
- **Rigid and compliant contact.** Frictional contact modelled with rigid constraints solved
  alongside joints or compliant spring-damper forces, with collision detection and filtering
  built on [Coal](https://github.com/coal-library/coal).
- **Springs and actuation.** Point spring-dampers, joint springs, applied forces and joint torques
  for suspension, passive mechanisms and driven motion.
- **Tire dynamics.** Compliant elliptic-torus tires with independent longitudinal and lateral
  slip responses, limited by a shared friction circle.
- **Cross-section loop tire.** An experimental 3D surface model with lateral
  deformation and sidewall bulging; see [model and examples](docs/loop-tire.md).
- A [3D full-suspension bicycle stair demo](docs/loop-tire.md#full-suspension-bicycle-descending-stairs)
  with a four-bar rear linkage, telescopic fork, and lateral balancing force.
  [Watch the demo](docs/media/suspension-stairs.mp4).
- **Simulation diagnostics.** Joint and contact impulses, constraint residuals and numerical rank
  for inspecting loads, joint closure and redundant constraints.
- **Record and replay.** Export simulations for browser playback, including tire deformation,
  using [Meshcat](https://github.com/meshcat-dev/meshcat).

The earlier 2D ring-tire prototype is preserved in [the archive](archive/ring_tire),
with an optional build for reproducing its experiments.

## Quick look

A bike with a sprung rear rocker, on deformable tires, dropped 15 cm onto the ground (condensed from [`examples/models/bike.hpp`](examples/models/bike.hpp)):

```cpp
#include "rapide/contact/compliant_tire.hpp"
#include "rapide/simulator.hpp"
#include <iostream>
#include <numbers>

using namespace rapide;

ModelBuilder builder;  // Body 0 is the static world.
const auto axle = rotation_increment(Vec3{-std::numbers::pi / 2, 0, 0});  // Hinges spin about Y.

auto frame  = builder.add_body("frame",  30, Vec3{1, 4, 4}.asDiagonal(),        {{0, 0, .80}});
auto rocker = builder.add_body("rocker",  2, Vec3{.03, .15, .15}.asDiagonal(),  {{-.2, 0, .63}});
auto rear   = builder.add_body("rear",    3, Vec3{.09, .18, .09}.asDiagonal(),  {{-.65, 0, .48}});
auto front  = builder.add_body("front",   3, Vec3{.09, .18, .09}.asDiagonal(),  {{.65, 0, .48}});

// Rear suspension: frame -> rocker -> wheel. The front wheel sits on a rigid fork.
auto pivot = builder.add_joint(JointType::Revolute, frame,  rocker, {{-.2, 0, -.17}, axle}, {Vec3::Zero(), axle});
builder.add_joint(JointType::Revolute, rocker, rear,  {{-.45, 0, -.15}, axle}, {Vec3::Zero(), axle});
builder.add_joint(JointType::Revolute, frame,  front, {{.65, 0, -.32}, axle},  {Vec3::Zero(), axle});

// Coil-over between a frame bracket and the rocker's spring arm (5 kN/m, 150 N s/m).
LinearSpring shock{frame, rocker, {.05, 0, -.42}, {.25, 0, .3}, 5000, 150, .61};
Tire tire;  // Elliptic torus: normal spring-damper, slip stiffness, friction circle.
tire.stiffness = 10000;
tire.damping = 200;

Simulator sim(builder.build());  // Backend::Maximal by default; gravity is -Z.
sim.set_force_callback([&](const Model &model, const State &state) {
  auto forces = zero_forces(model);
  for (auto wheel : {rear, front}) {
    forces[wheel] = tire.compute(state.bodies[wheel]).wrench;
  }
  add_spring(model, state, forces, shock);
  return forces;
});

while (sim.time() < 3.0) {
  sim.step(1e-3);  // Returns a report: constraint rank, residuals, impulses.
}
// Lands, compresses the shock, bounces, and settles ~15 cm lower.
std::cout << "frame height " << sim.state().bodies[frame].pose.position.z()
          << " m, rocker angle " << joint_position(sim.model(), sim.state(), pivot) << " rad\n";
```

Bodies are independent of joints: add all bodies, then connect any pair. A closed loop, like the
[four-bar linkage](docs/examples.md#four-bar-linkage-closed-loop), is just one more
`add_joint`.

[`docs/design.md`](docs/design.md) covers the model conventions, the two backends, the solver and
collision.

## Getting started

**Prerequisites:** a C++20 compiler, CMake 3.23+, Ninja and Python 3. Native dependencies
(Eigen 3.4, Coal 3.0, Catch2 3.8) are pinned in `conan.lock` and installed by Conan 2.

```bash
git clone git@github.com:NickG-NZ/rapide.git
cd rapide

python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r tools/requirements-build.txt
conan profile detect

conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing
cmake --preset conan-release
cmake --build --preset conan-release -j 2
ctest --preset conan-release --output-on-failure
```

The first `conan install` can take several minutes. Debug builds, build options and lockfile
updates are covered in [`docs/development.md`](docs/development.md).

**Run a rollout and watch it.** Drop a two-wheel bike with rear suspension onto the ground, then
open the recording in the browser:

```bash
python3 -m venv tools/viewer/.venv
tools/viewer/.venv/bin/python -m pip install -r tools/viewer/requirements.txt

./build/Release/bike_rollout --record /tmp/bike.json > /tmp/bike.csv
tools/viewer/.venv/bin/python tools/viewer/view_recording.py \
  --recording /tmp/bike.json --html /tmp/bike.html --open
```

`four_bar_rollout` and `wheel_rollout` record the same way; `motorcycle_rollout` (ABA backend)
writes CSV only. See [`docs/examples.md`](docs/examples.md) for what each one demonstrates and what its CSV
contains.

## Development

```bash
ctest --preset conan-release --output-on-failure        # C++ tests

# Format (clang-format 15+, requires ripgrep)
rg --files -0 rapide examples test -g '*.hpp' -g '*.cpp' | xargs -0 clang-format -i
```

Viewer integration tests and other workflow details are in
[`docs/development.md`](docs/development.md) and [`docs/examples.md`](docs/examples.md).

Hard-contact friction supports a circular Coulomb cone by default when a nonzero
coefficient is supplied. `SolverOptions::friction_model` can explicitly select
`FrictionModel::ConvexCone` instead. See the
[friction formulation and diagnostics](rapide/maximal/README.md#circular-coulomb-friction-and-the-convex-alternative).
