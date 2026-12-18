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

**rapide** is a massively parallel multibody simulator for robots and
mechanical systems. It solves closed-loop linkages, suspensions and drivetrains
with joints that stay rigid and contact that stays stable, across thousands of
worlds on a single GPU.

### Design goal

**Combine the efficiency of articulated-body dynamics with the flexibility
and constraint accuracy of maximal-coordinate simulation.**

GPU simulators that reach this scale usually get their speed by softening
constraints: joints stretch, closed loops drift, and heavy bodies sink into
light ones. rapide aims to match that throughput without the compromise. It
enforces rigid joints without artificial compliance, resolves joint and contact
impulses accurately, and stays stable when bodies of very different masses
collide.

### Features

- **GPU-accelerated batches.** Many independent CUDA worlds with joints, closed loops
  and contact; see the [GPU API](docs/development.md#batched-gpu-api).
- **One API across solvers.** Inspect body poses, velocities and constraint
  impulses through the same interface whether the solver uses maximal coordinates,
  generalized coordinates or a mix suited to the mechanism's structure.
- **Closed-loop mechanisms.** Ball, fixed, revolute and prismatic joints in any graph,
  including redundant constraints, using a [maximal coordinate solver](rapide/maximal/README.md).
- **Rigid and compliant contact.** Frictional contact solved together with the joints,
  with collision detection from [Coal](https://github.com/coal-library/coal) on CPU and
  [Newton](https://github.com/newton-physics/newton) on GPU.
- **Tire dynamics.** Compliant tires with combined longitudinal and lateral slip, and a
  3D model with sidewall deformation; see [model and examples](docs/loop-tire.md).
- **Deformable objects.** Cloth and thin shells that stretch, bend and never pass through
  themselves, built on IPC and solved implicitly by Newton's method with a direct or multigrid solver;
  see [model and algorithms](docs/deformable-shells.md).

<p align="center">
  <a href="docs/media/robot-bike-step-hop.mp4">
    <img height="300" alt="A robot bicycle with linkage rear suspension and a telescopic fork hops onto a 35 cm step, countersteers into a U-turn and hops back off" src="docs/media/robot-bike-step-hop-turn.gif">
  </a>
  <br>
  <em>A robot bicycle with linkage rear suspension and a telescopic fork hops onto a 35 cm step.</em>
</p>

<p align="center">
  <a href="docs/media/cloth-hammock-drop.mp4">
    <img height="300" alt="A cloth sheet dropped upright onto a hammock pinned at four corners buckles, folds and settles without passing through itself" src="docs/media/cloth-hammock-drop.gif">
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
