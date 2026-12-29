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
  <a href="docs/media/oxford-hammock-drop.mp4">
    <img height="300" alt="A cloth sheet dropped upright onto a hammock pinned at four corners buckles, folds and settles without passing through itself" src="docs/media/oxford-hammock-drop.gif">
  </a>
  <br>
  <em>A cloth sheet dropped onto a hammock folds and settles without passing through itself.</em>
</p>

## Quick look

Simulate 4,096 ANYmal C robots in parallel on one GPU. Hold their standing
pose for one simulated second, then report the average base height.

Follow the [CUDA setup guide](docs/development.md#pytorch-controllers-on-cuda)
for prerequisites, then install the Python bindings from the repository root.

```bash
python -m pip install ./python
```

```python
import rapide_cuda as rp

model = rp.anymal_c()
sim = rp.Batch(model, num_envs=4096)

stance = sim.observe().joint_pos  # PyTorch CUDA tensor, shape (4096, 12)
sim.step(stance, substeps=1000)

base = model.body_names.index("base")
heights = sim.observe().body_pos[:, base, 2]
print(f"Mean base height: {heights.mean().item():.3f} m")
```

The model includes all 12 joint drives and ground contact at each foot.
The [walking example](python/anymal_walk.py) uses a PyTorch policy to update
each robot's joint targets 50 times per simulated second.

## Getting started

### Prerequisites

- A C++20 compiler
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

Conan 2 installs the native dependencies (Eigen, Coal and Catch2), pinned in `conan.lock`.

### Build

```bash
git clone git@github.com:NickG-NZ/rapide.git
cd rapide
uv sync --locked
uv run --locked conan profile detect

uv run --locked conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing
uv run --locked cmake --preset conan-release
uv run --locked cmake --build --preset conan-release -j 2
```

The first dependency install can take several minutes.

### Test

```bash
uv run --locked ctest --preset conan-release --output-on-failure
```

### Run and view a simulation

Record the bike drop and open it in your browser:

```bash
./build/Release/bike_rollout --record /tmp/bike.json > /tmp/bike.csv
uv run --locked --group viewer python tools/viewer/view_recording.py \
  --recording /tmp/bike.json --html /tmp/bike.html --open
```

`four_bar_rollout` and `wheel_rollout` record the same way, and `motorcycle_rollout`
writes CSV. See [examples](docs/examples.md) for scenarios and output fields.

### Run on an NVIDIA GPU

[Modal](https://modal.com/) builds and runs the CUDA tests and batched simulations on
a cloud GPU, so you can use it from any machine, including a Mac:

```bash
uv run --locked --group modal modal setup  # Authenticate once.
uv run --locked --group modal modal run tools/modal_cuda.py
```

Results download to `build/modal/`. Optional flags:

| Flag | Runs |
| --- | --- |
| `--newton` | GPU collision and contact tests |
| `--newton --benchmark` | Full contact-pipeline benchmark |
| `--benchmark --gpu A100` | Joint-solver GPU/CPU comparison |

## Documentation

| Guide | Contents |
| --- | --- |
| [Design](docs/design.md) | Model conventions and backends |
| [Maximal solver](rapide/maximal/README.md) | Constraint assembly, ADMM, friction and stabilization |
| [Examples](docs/examples.md) | Scenarios, output fields and viewer workflow |
| [Development](docs/development.md) | Debug builds, build options, lockfile updates, local CUDA builds and formatting |
