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
</p>

## Overview

**rapide** is a C++20 multibody simulator for robots and mechanical systems.
Connect bodies with joints—including closed loop linkages-and combine actuators, springs,
rigid and compliant contacts to simulate motion.

### Features

- **GPU accelerated batches.** Independent CUDA worlds with jointed bodies and closed loops,
  Baumgarte stabilization, eigen/PCG joint solves and contact ADMM; see the [GPU API](docs/development.md#batched-gpu-api).
- **[Closed-loop mechanisms](rapide/maximal/README.md).** Ball, fixed, revolute and prismatic joints in arbitrary graphs,
  with redundant constraints and position/velocity projection for joint closure.
- **Rigid and compliant contact.** Frictional constraints solved alongside joints or
  spring-damper contact, with collision detection and filtering from
  [Coal on CPU](https://github.com/coal-library/coal) and
  [Newton on GPU](https://github.com/newton-physics/newton).
- **Springs and actuation.** Point spring-dampers, joint springs, applied forces and joint torques
  for suspension, passive mechanisms and driven motion.
- **Tire dynamics.** Compliant elliptic-torus tires with independent longitudinal/lateral slip and a shared friction
  circle, plus a 3D loop model with lateral deformation and sidewall bulging;
  see [model and examples](docs/loop-tire.md).
- **Deformable objects.** Cloth and thin shells with membrane and bending elasticity and
  intersection-free self-contact, built on [Incremental Potential Contact (IPC)](https://ipc-sim.github.io/)
  and solved implicitly by Newton or GPU-oriented block descent;
  see [model and algorithms](docs/deformable-shells.md).
- **Simulation diagnostics.** Joint/contact impulses, residuals and numerical rank
  for inspecting loads, closure and redundancy.
- **Record and replay.** Browser playback with tire deformation using
  [Meshcat](https://github.com/meshcat-dev/meshcat).

<p align="center">
  <a href="docs/media/cloth-hammock-drop.mp4">
    <img width="480" alt="A cloth sheet dropped upright onto a hammock pinned at four corners buckles, folds and settles without passing through itself" src="docs/media/cloth-hammock-drop.gif">
  </a>
  <br>
  <em>A cloth sheet dropped onto a hammock folds and settles without passing through itself.</em>
</p>

## Quick look

Drop a moving bike 15 cm onto compliant tires and let its rear suspension settle.
The [bike model](examples/models/bike.hpp) defines the bodies, joints, tires and shock:

```cpp
#include "examples/models/bike.hpp"
#include "rapide/simulator.hpp"
#include <iostream>

int main() {
  using namespace rapide;
  const auto bike = examples::build_bike(2.0, 0.0, 0.15); // Forward/lateral speed, drop height.
  Simulator sim(bike.model);
  sim.set_force_callback([&](const Model &model, const State &state) {
    return examples::bike_forces(bike, model, state); // Tire and shock forces.
  });

  for (int step = 0; step < 3000; ++step) {
    sim.step(0.001);
  }
  std::cout << "Frame height: "
            << sim.state().bodies[bike.chassis].pose.position.z() << " m\n";
}
```

Bodies and joints are separate: create bodies with `ModelBuilder::add_body`, then
connect any pair with `add_joint`. Closing a [four-bar linkage](docs/examples.md#four-bar-linkage-closed-loop)
is one more joint.

See the [design guide](docs/design.md) for model conventions and backends, and the
[maximal solver documentation](rapide/maximal/README.md) for constraint assembly,
ADMM, friction and stabilization.

## Getting started

### 🧰 1. Prerequisites

Install a C++20 compiler and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Conan 2 installs the native dependencies (Eigen, Coal and Catch2), pinned in `conan.lock`.

### 📥 2. Get the source and tools

```bash
git clone git@github.com:NickG-NZ/rapide.git
cd rapide
uv sync --locked
uv run --locked conan profile detect
```

### 🔨 3. Install dependencies and build

```bash
uv run --locked conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing
uv run --locked cmake --preset conan-release
uv run --locked cmake --build --preset conan-release -j 2
```

The first dependency install can take several minutes. See the
[development guide](docs/development.md) for Debug builds, build options and lockfile updates.

### ✅ 4. Run the tests

```bash
uv run --locked ctest --preset conan-release --output-on-failure
```

### 🚲 5. Run and watch a simulation

Record the bike drop and open it in your browser:

```bash
./build/Release/bike_rollout --record /tmp/bike.json > /tmp/bike.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/bike.json --html /tmp/bike.html --open
```

`four_bar_rollout` and `wheel_rollout` record the same way; `motorcycle_rollout`
writes CSV. See [examples](docs/examples.md) for scenarios and output fields.

### ⚡ 6. Run on an NVIDIA GPU

Use [Modal](https://modal.com/) to build and run CUDA tests and batched simulations,
including from a Mac:

```bash
uv run --locked --group modal modal setup  # Authenticate once.
uv run --locked --group modal modal run tools/modal_cuda.py
```

Results download to `build/modal/`. Add `--newton` for GPU collision/contact tests,
`--newton --benchmark` for the complete contact-pipeline benchmark, or
`--benchmark --gpu A100` for the joint-solver GPU/CPU comparison. See
[GPU development](docs/development.md#optional-cuda-backend) for local CUDA builds and deployment.

## Development

```bash
uv run --locked ctest --preset conan-release --output-on-failure        # C++ tests

# Format (clang-format 15+, requires ripgrep)
rg --files -0 rapide examples test -g '*.hpp' -g '*.cpp' | xargs -0 clang-format -i
```

Viewer integration tests and other workflow details are in
[`docs/development.md`](docs/development.md) and [`docs/examples.md`](docs/examples.md).
