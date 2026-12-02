<p align="center">
  <img width="100%" alt="rapide: a simulated bike with articulated suspension and a robot arm" src="docs/assets/rapide-banner.png">
</p>

<p align="center">
  <strong>GPU accelerated multibody simulation for robots, linkages and suspension systems.</strong>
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

- **GPU accelerated batches.** Run many independent simulations of one model with an optional
  CUDA backend for free bodies and jointed mechanisms, including closed loops. Supports up to
  32 joint constraint rows per world, Baumgarte stabilization, and an optional PCG solver with
  eigendecomposition fallback. GPU collision detection, contacts and friction are not yet supported;
  see the [GPU API and current limits](docs/development.md#batched-gpu-api).
- **Closed-loop mechanisms.** Ball, fixed, revolute and prismatic joints in arbitrary graphs,
  with support for redundant constraints and position/velocity projection to maintain joint closure.
- **Rigid and compliant contact.** Frictional contact modelled with rigid constraints solved
  alongside joints or compliant spring-damper forces, with collision detection and filtering
  built on [Coal](https://github.com/coal-library/coal).
- **Springs and actuation.** Point spring-dampers, joint springs, applied forces and joint torques
  for suspension, passive mechanisms and driven motion.
- **Tire dynamics.** Compliant elliptic-torus tires with independent longitudinal and lateral
  slip responses, limited by a shared friction circle, plus an experimental 3D cross-section
  loop model with lateral deformation and sidewall bulging; see [model and examples](docs/loop-tire.md).
- **Simulation diagnostics.** Joint and contact impulses, constraint residuals and numerical rank
  for inspecting loads, joint closure and redundant constraints.
- **Record and replay.** Export simulations for browser playback, including tire deformation,
  using [Meshcat](https://github.com/meshcat-dev/meshcat).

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

[`docs/design.md`](docs/design.md) covers the model conventions, the CPU backends, the solver and
collision.

## Getting started

**Prerequisites:** a C++20 compiler and [uv](https://docs.astral.sh/uv/getting-started/installation/). Native dependencies
(Eigen 3.4, Coal 3.0, Catch2 3.8) are pinned in `conan.lock` and installed by Conan 2.

```bash
git clone git@github.com:NickG-NZ/rapide.git
cd rapide

uv sync --locked
uv run --locked conan profile detect

uv run --locked conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing
uv run --locked cmake --preset conan-release
uv run --locked cmake --build --preset conan-release -j 2
uv run --locked ctest --preset conan-release --output-on-failure
```

The first `uv run --locked conan install` can take several minutes. Debug builds, build options and lockfile
updates are covered in [`docs/development.md`](docs/development.md).

**Run on an NVIDIA GPU.** Use [Modal](https://modal.com/) to build and run the CUDA tests and
batched rollout remotely, including from a Mac:

```bash
uv run --locked --group modal modal setup  # Authenticate once.
uv run --locked --group modal modal run tools/modal_cuda.py
```

Results download to `build/modal/`. Add `--benchmark --gpu A100` to compare GPU and CPU
throughput. For local CUDA builds and deployment details, see
[GPU development](docs/development.md#optional-cuda-backend); measured performance and accuracy
are in the [PCG benchmark results](docs/benchmarks/gpu-pcg.md).

**Run a rollout and watch it.** Drop a two-wheel bike with rear suspension onto the ground, then
open the recording in the browser:

```bash
./build/Release/bike_rollout --record /tmp/bike.json > /tmp/bike.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/bike.json --html /tmp/bike.html --open
```

`four_bar_rollout` and `wheel_rollout` record the same way; `motorcycle_rollout` (ABA backend)
writes CSV only. See [`docs/examples.md`](docs/examples.md) for what each one demonstrates and what its CSV
contains.

## Development

```bash
uv run --locked ctest --preset conan-release --output-on-failure        # C++ tests

# Format (clang-format 15+, requires ripgrep)
rg --files -0 rapide examples test -g '*.hpp' -g '*.cpp' | xargs -0 clang-format -i
```

Viewer integration tests and other workflow details are in
[`docs/development.md`](docs/development.md) and [`docs/examples.md`](docs/examples.md).
