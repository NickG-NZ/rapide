# Development

## Build dependencies

- **Eigen 3.4.0** — header-only linear algebra
- **Coal 3.0.4** — shared collision library (enabled by default)
- **Catch2 3.8.1** — unit tests
- **CMake 3.23+**, Ninja, and a C++20 compiler

Conan 2 supplies the native dependencies. `conanfile.py` declares versions and
options; `conan.lock` fixes the resolved dependency versions and recipe revisions,
including transitive dependencies. Coal's Python bindings, OctoMap, and Qhull are
not needed by the Coal adapter and are disabled. Assimp's unused 3MF exporter
is also disabled, avoiding its kuba-zip dependency with a failing source checksum.
Python tooling is declared in `pyproject.toml` and pinned in `uv.lock`. The default
`build` group contains Conan, CMake, and Ninja; the optional `viewer` group contains
Meshcat, NumPy, and Pillow. uv uses the Python version in `.python-version`.

## Building

Install uv, then sync the build tools and detect your compiler once:

```bash
uv sync --locked
uv run --locked conan profile detect
```

Inspect the detected profile before building. The repository's release/debug
profiles inherit its OS, architecture, and compiler settings and select C++20.

```bash
uv run --locked conan install . -pr:h=conan/profiles/release -pr:b=default --build=missing
uv run --locked cmake --preset conan-release
uv run --locked cmake --build --preset conan-release -j 2
uv run --locked ctest --preset conan-release --output-on-failure
```

Conan automatically reads `conan.lock`, downloads compatible binaries when
available, and builds missing ones. The first install can take several minutes.
Executables are under `build/Release/`, for example
`build/Release/bike_rollout`. No cmeel environment or manually configured
`CMAKE_PREFIX_PATH` is needed. Generated presets, build output, and the local
Python environment are ignored by Git.

For Debug, use `conan/profiles/debug` and the `conan-debug` presets. To omit
collision support or tests, add `-o '&:with_coal=False'` or
`-o '&:with_tests=False'` to `uv run --locked conan install`; these options also configure CMake.
Tests are enabled by default and require Catch2 rather than silently skipping it.

Coal remains a shared library. Development builds use the Conan cache at runtime;
keep that cache available. Distributing an executable requires packaging its
shared-library dependencies separately.

To deliberately refresh the dependency lock after editing the manifest:

```bash
uv run --locked conan lock create . -pr:h=conan/profiles/release -pr:b=default --lockfile="" --lockfile-out=conan.lock
```

Review the lockfile change and repeat the build/tests. A lockfile fixes dependency
recipes, not the local compiler or SDK; those remain part of the build environment.

## Optional CUDA backend

CUDA support is opt-in and does not change the default CPU build. It requires
Linux or Windows with an NVIDIA CUDA toolkit supporting C++20 and a compatible
host compiler. Running the backend also requires an NVIDIA GPU and driver.
Docker can supply the Linux build environment, but GPU execution still requires
a GPU host with the NVIDIA Container Toolkit; a local macOS VM or container does
not provide an NVIDIA device.

After installing dependencies and configuring the native compiler profile as
above, enable CUDA with:

```bash
uv run --locked cmake --preset conan-release -DRAPIDE_WITH_CUDA=ON
uv run --locked cmake --build --preset conan-release --target gpu_batch_rollout test_cuda -j 2
uv run --locked ctest --preset conan-release -L cuda --output-on-failure
./build/Release/gpu_batch_rollout
```

CMake uses its detected CUDA compiler and default target architecture. Override
`CMAKE_CUDA_COMPILER` or `CMAKE_CUDA_ARCHITECTURES` when targeting a particular
installation or GPU. Enabling CUDA without a compiler is an explicit configuration
error. Disable it again with `-DRAPIDE_WITH_CUDA=OFF`.

### Constraint and joint row limits

`step_with_contacts` solves each world's joints and contacts together. Add
one row per point to the joint rows if all points in the world are
frictionless. If any point has friction, add three rows per point instead.
The CMake variable `RAPIDE_GPU_CONSTRAINT_ROWS` limits the total at compile time.
Choose a multiple of 32 from 224 (the default) to 1024.

`RAPIDE_GPU_JOINT_ROWS` separately limits the joint rows: five per revolute
joint, or six with a servo. Choose a multiple of 32 from 128 (the default) to
384. Models with joints other than hinges can use up to 320. The constraint limit must be at least 96 rows larger, which leaves room for
32 frictional contacts. Larger limits can slow smaller scenes, so use the
smallest that fit.

`tools/gpu/constraint_rows.py` works out both values for a scene, estimates the device
memory of the contact workspace, and can configure and build with them:

```sh
uv run --locked python tools/gpu/constraint_rows.py --robot anymal_c --contacts 100
uv run --locked python tools/gpu/constraint_rows.py --hinges 12 --servos --contacts 100 --build
```

A step whose world needs more rows than the build allows is rejected, and the
error names the row count it needs. On Modal, set the environment variables
`RAPIDE_GPU_CONSTRAINT_ROWS` and `RAPIDE_GPU_JOINT_ROWS` before `modal run tools/gpu/modal_cuda.py`; add
`--capacity` to run `gpu_contact_capacity`, which steps stacked boxes up to the
limit of the build.

Link applications against `rapide_cuda`, which also supplies the normal `rapide`
headers and dependencies. `gpu_batch_rollout` runs 1,024 independent free-body
worlds and prints their final positions. It is a functional example, not a
performance benchmark.

The always-enabled `gpu_packing` test checks buffer layout, validation, and the
shared integration and joint assembly math against the CPU maximal backend. It does not execute
CUDA. The optional `cuda` test checks actual GPU batches against CPU worlds,
including a batch larger than one thread block, persistent forces, failed-step
rollback, and the single-world adapter. It returns CTest's skip code 77 when no
usable NVIDIA device is available; a skipped CUDA test is not GPU validation.

## Batched GPU API

The CUDA backend steps many independent worlds of one model in parallel: free
and static rigid bodies, ball, fixed, revolute and prismatic joints (closed
loops and redundant rows included), and frictional contact.

```cpp
#include "rapide/gpu/batch.hpp"

rapide::gpu::BatchSimulator batch(model, 1024);
std::vector<rapide::State> initial(1024, model.initial_state);
batch.set_states(initial);

// Each world has its own world-space forces and COM torques.
std::vector<rapide::Forces> loads(1024, rapide::zero_forces(model));
batch.set_forces(loads);
for (int step = 0; step < 1000; ++step) {
  batch.step(0.001); // Shared timestep and gravity, independent world states.
}
auto final_states = batch.states(); // Explicit device-to-host transfer.
```

All worlds share one immutable model; poses, velocities and applied loads are
independent. Forces persist until `set_forces` replaces them. `set_states`
replaces the whole batch (validated, not projected) without resetting time or
forces. State, joint geometry, constraint checks and integration use double
precision. The semi-implicit integration and angular-velocity transport
match the maximal CPU backend.

Body properties and field-major state/force arrays stay on the device, with
worlds contiguous within each field so adjacent threads read adjacent values.
A step writes candidate states to a second buffer and checks the batch status.
If any world produces a nonfinite state or exhausts solve retries, every world
keeps its previous state, time and solve report. An optional constructor device
index selects the GPU; operations restore the caller's active device.

### PyTorch controllers on CUDA

With Python 3.11+, Git, a CUDA toolkit, a C++20 compiler, Eigen 3.4 development
headers and CUDA PyTorch, install the optional binding from the repository root.
The build uses pinned versions of Newton and Warp to compile collision detection
into the extension. It targets the visible GPU by default. On a build host
without a GPU, set `CUDAARCHS` explicitly (for example `CUDAARCHS='90;120'`).

```sh
python -m pip install ./python
python -I python/test_controller.py -v
python python/anymal_walk.py
python python/anymal_walk.py --solver maximal
```

Simulate 4,096 ANYmal C robots for one second. The model includes ground
contact at all four feet and 12 joint drives set to the standing pose.

```python
import rapide_cuda as rp

model = rp.anymal_c()
sim = rp.Simulator(model, num_envs=4096, solver="maximal")

stance = sim.observe().joint_pos  # PyTorch CUDA tensor, shape (4096, 12)
sim.step(stance, substeps=1000)

base = model.body_names.index("base")
heights = sim.observe().body_pos[:, base, 2]
print(f"Mean base height: {heights.mean().item():.3f} m")
```

Choose `solver="maximal"` for maximal coordinates, including closed kinematic
chains. Rapide uses a direct solve through 32 joint and drive rows and a sparse
direct solve for 33 to 128 rows. For trees, `solver="aba"` (the default)
uses the articulated-body algorithm. Both solvers expose the same tensors
in model order, so you can switch solvers without changing the controller.

If you previously unpacked `model, feet = rp.anymal_c()`, use
`model = rp.anymal_c()` and omit `spheres=feet` when constructing the simulator.

The [walking example](../python/anymal_walk.py) passes a PyTorch policy's
output directly to `step`. Any callable that produces joint position targets
can use the same loop. This complete example uses a hand-written feedback law
and a custom arm with one joint.

```python
import numpy as np
import torch
import rapide_cuda as rp

builder = rp.ModelBuilder()
link = builder.add_body("arm", mass=1.0, inertia=np.eye(3), com=[0.2, 0, 0])
hinge = builder.add_joint(rp.JointType.REVOLUTE, 0, link)
model = builder.build(drives=[rp.Drive(hinge, kp=80, kd=4)])
sim = rp.Simulator(model, num_envs=4096)
command = torch.linspace(-0.5, 0.5, sim.num_envs, device=sim.device)[:, None]

def controller(obs):
    return command - 0.02 * obs.joint_vel

with torch.inference_mode():
    for _ in range(500):
        sim.step(controller(sim.observe()), substeps=20)
```

The default timestep is 1 ms. Twenty substeps hold each action for 20 ms
(50 Hz). Use `sim.set_targets(tensor)` and `sim.step()` to update and advance
separately. A call to `sim.reset()` restores the initial state and the simulator's
original drive targets for all worlds. Reset any controller memory in your own code.

| Tensor | Shape | Convention |
| --- | --- | --- |
| `obs.joint_pos`, `obs.joint_vel` | `[worlds, joints]` | Model order, rad or m and their rates. Fixed joints read zero. |
| `obs.body_pos`, `obs.body_lin_vel` | `[worlds, bodies, 3]` | Body origins and their velocities in world axes |
| `obs.body_quat` | `[worlds, bodies, 4]` | Body orientation in world axes, xyzw |
| `obs.body_ang_vel` | `[worlds, bodies, 3]` | Angular velocity in world axes, rad/s |
| Targets | `[worlds, drives]` | Absolute angles in rad, in `sim.drive_joints` order |

Body 0 is the static world. Use `sim.model.body_names` to identify other
bodies. Both solvers support fixed, revolute and prismatic joints.
Drive targets control unbounded implicit PD motors
on revolute joints with zero target speed.

For custom models, `builder.build(drives=..., spheres=...)` stores the defaults
on the model. Both lists start empty. Each `rp.Sphere(body, center, radius)`
defines a collision sphere in the body's local frame. Newton tests each sphere
against the ground plane at z=0. Rapide uses the resulting contact points,
normals and gaps to solve for contact impulses and friction. Both operations
run on the GPU.

Inspect the defaults with `model.drives` and `model.spheres`.
Passing `drives` or `spheres` to `rp.Simulator` overrides the corresponding
list for that simulator. For example, `spheres=()`
disables ground contact while keeping the model's drives.

`observe()` returns fresh FP32 CUDA tensors with independent storage from
the simulator. Fields can be strided views. Targets must be floating-point
tensors on the simulation device. The binding makes them contiguous FP32
on that device if necessary. A nonfinite target rejects the batch before
advancing. Each physics step commits independently. Simulation does not
propagate gradients. Operations synchronize with the current PyTorch CUDA
stream and read small status flags on the host. State and actions stay on
the GPU. Use ordinary PyTorch stream ordering if producing targets on a
different stream.

`Simulator` defaults to `precision="fp64", tolerance=1e-8`. The maximal
solver requires `"fp64"`. For lower-precision ABA dynamics, pass
`precision="fp32"` and an explicit `tolerance` appropriate for the problem.
Both modes use the same FP32 PyTorch interface.

```python
sim = rp.Simulator(model, num_envs=4096, precision="fp32", tolerance=1e-4)
```

Choose the tolerance against a reference run on your own model. A looser
threshold changes when the solver accepts a step. Newton computes contact
geometry in single precision in both modes.

C++ callers can select `JointSolver::Auto` for maximal coordinates or
`JointSolver::Articulated` for ABA, configure
`set_joint_drives` and supply their own CUDA buffers and stream to
`observe_device` and `set_joint_targets_device` without Python. The
[batch header](../rapide/gpu/batch.hpp) specifies the packed layouts.
For an existing CUDA CMake build, enable `RAPIDE_WITH_PYTHON` and provide
`pybind11_DIR` and `Python_EXECUTABLE`. Use a Python environment containing
the dependencies in the `newton-prototype` group. The binding builds the
Newton shape kernels automatically. Build the `_rapide_cuda` target and add
the build's `python/` directory to `PYTHONPATH`.

### Joint solver options

```cpp
rapide::gpu::JointSolverOptions options;
options.solver = rapide::gpu::JointSolver::MixedDirect;
options.baumgarte_factor = .2;
options.rank_threshold = 1e-10;
options.velocity_tolerance = 1e-8;
rapide::gpu::BatchSimulator batch(model, 129, /*device=*/0, options);
batch.step(.001);
auto reports = batch.joint_reports(); // Explicit download, one per world.
```

The assembled maximal-coordinate joint solvers accept up to 128 scalar rows per world.
A revolute or prismatic joint contributes five, a ball joint three and a fixed joint
six. Every solver checks all original constraints against
`velocity_tolerance` in double precision.

| `JointSolver` | Method | Default retry on failure |
| --- | --- | --- |
| `Auto` (default) | Direct through 32 rows, SparseDirect above 32 | Eigen through 32 rows |
| `SparseDirect` | FP64 sparse symmetric elimination through 128 rows | None |
| `Eigen` | FP64 symmetric eigendecomposition | None |
| `Direct` | FP64 symmetric elimination | Eigen |
| `MixedDirect` | FP32 elimination and one correction using the FP64 residual | Direct, then Eigen through 32 rows. SparseDirect above 32 |
| `PCG` | Preconditioned conjugate gradient | Eigen |
| `MatrixFree` | Matrix-free maximal solve without the assembled row cap | None |

Eigen, Direct and PCG support up to 32 rows. MixedDirect uses the sparse
schedule from 33 through 128 rows. If a sparse FP64 solve fails, the
whole step rolls back. The assembled joint-only selections leave the
coupled contact solver unchanged. `MatrixFree` and the [articulated options](#articulated-trees-with-contact)
apply to both stepping methods.

Only worlds that fail validation advance to the next solver. In a 20-row
batch, if two worlds fail MixedDirect and one also fails Direct, only that last
world goes to Eigen. Both retried worlds report `used_fallback = true`.
Each maximal joint report retains the impulses, rank, iteration count and
maximum biased velocity residual from the solver that accepted that world.

For joint-only Baumgarte steps, set `hinge_integration` on
`rapide::SolverOptions` or `rapide::gpu::JointSolverOptions`. The two
additional modes apply when every joint is revolute and every joint
tree has one static root. Loops, floating trees, mixed joint types and
contact steps retain the standard update.

| `rapide::HingeIntegration` | Update |
| --- | --- |
| `Standard` (default) | Use the current pose error as the Baumgarte bias. |
| `Curvature` | Also predict how the anchors and axes curve during the step using the incoming angular velocities. |
| `Projected` | Apply the curvature bias, then rebuild the poses from the hinge twists after integration. |

Both additional modes change the velocity target, so impulses can differ
from `Standard`. The reported `stabilization_error` includes the full
bias. It measures the pre-integration solve. Check the updated poses
separately for geometric drift. `Projected` preserves the solved world
velocities and applies no further impulse. It requires a well-defined
twist and rejects the step if the two axes become antiparallel.

Set `direct_fallback = false` for Direct (including Auto) or MixedDirect, or
`pcg_fallback = false` for PCG, to abort the step on the first failure.
Large sparse MixedDirect batches can run independent groups of worlds on
concurrent CUDA streams. The batch commits only after every group succeeds.
For grouped, hinge-only systems with branch elimination, up to 32 bodies
including the fixed world, and more than 256 packed matrix entries,
the first solve assembles the scaled matrix using FP32 Jacobian coefficients.
Each refinement and acceptance check evaluates the original constraints
using the FP64 Jacobian. Each world stores its angular rows once, in the
same buffer that contact steps use with a different layout. Integration
reuses the FP64 velocity changes from the final check. Rejected worlds
reconstruct their matrix and scale in FP64 before retrying, then compute
fresh velocity changes from the accepted impulses.
An integration failure aborts the step without retrying the solver. In either
failure case the previous state, time, reports and timings remain available.

Direct modes report the number of retained pivots. On redundant constraints,
they can distribute individual impulses differently from Eigen while producing
the same body motion. Select `JointSolver::Eigen` explicitly for the
minimum-norm solution in scaled coordinates.
`MixedDirect` uses a scaled pivot cutoff of at least `1e-4`, so weakly
constrained directions can change the reported rank even on an accepted
step. Prefer FP64 when resolving these directions matters. PCG reports
rank `-1` on success.

`JointSolverOptions::reconstruction` selects thread- or warp-per-world
impulse reconstruction for Eigen (warp by default).
`JointSolverOptions::profile` enables per-stage CUDA-event timings through
`timings()`. For concurrent groups each field sums the group durations,
including time that overlaps on different streams. Measure throughput with
wall time around unprofiled `step()` calls. The [GPU backend design](design.md#gpu-backend)
derives the solve.

### Contacts

`step_with_contacts(dt, contacts, options, gravity)` couples joints and
contacts in a velocity solve with Coulomb friction and Baumgarte
correction, then integrates. `DeviceContactBatch` points to world-major contact
records on the device (body pair, world point, A-to-B normal, signed gap,
friction), per-world counts and a status flag; nonzero status rejects the step.
The [contact row limit](#contact-row-limit) includes joints. A G1 with 115
joint rows uses 139 rows for eight frictional foot points. It can fit 36
such points in the default build or 303 in a 1024-row build. A larger
collision buffer is allowed. Excess active rows reject the entire step.
The two dense work matrices grow quadratically with the reserved row count,
up to the compiled limit.

`ContactSolverOptions::eliminate_joints` defaults to true. For more than
32 joint rows the solver tries sparse elimination when the workspace fits.
Mechanisms with over 32 degrees of freedom also need at most 96 active
contact rows. A deficient joint block or a larger problem uses full-system
ADMM. Set the option to false to force the full
solve. `contact_reports()` returns the original impulse order and indicates
which worlds used elimination through `eliminated_joints`.
Warm starts are enabled by default for up to 32 rows, and for larger
contact systems without joint rows or after joint elimination. The solver checks guesses against the current
constraints. Set `ContactSolverOptions::warm_start = false` for a cold start.
With profiling enabled, the five timing fields cover assembly, elimination,
ADMM, recovery with residual checks, and integration in order.

### Scenes with several robots and objects

`SceneSimulator` steps worlds that hold any mix of robots, mechanisms and loose
objects, which may touch each other. Each model is added once, with its number of
copies per world and the most contacts one copy can have at a time. Joints can be
of any type and may form closed loops. A world holds up to 32 robots and objects of
8 models.

```cpp
#include "rapide/gpu/scene.hpp"

gpu::SceneSimulator scene({{humanoid, 2, 24}, {crate, 1, 16}}, 4096);
scene.set_states(0, humanoid_states); // entry copy * worlds + world
scene.set_states(1, crate_states);
scene.set_joint_drives(0, drives);
scene.set_joint_targets(0, targets);
scene.step(.002, contacts);
```

Contacts name bodies by scene ID. Zero is the fixed world, and
`scene.body(type, copy, body)` gives the rest. `copy_poses_to_device` writes poses
in the same order for collision detection.

The default tolerance is 1e-4. Down to 1e-6, an FP32 solve is checked against the
original equations in FP64. It has no limit on joint rows, and needs no
special build for large robots. Worlds it cannot finish fall back to a dense FP64
solve of the same step, which tighter tolerances always use. `exact_worlds()`
counts them. `RAPIDE_GPU_CONSTRAINT_ROWS` and
`RAPIDE_GPU_JOINT_ROWS` only limit that solve.

Parts can be wedged between surfaces that they penetrate, such as a plug jammed in
its socket. No impulses can then undo every penetration in one step. The
simulator keeps the penetration for that step, lets friction grip, and sets
`accepted_fallback` in that world's report.

### Articulated trees with contact

Select `JointSolver::Articulated` at batch construction to run velocity-level
ABA with projected Gauss–Seidel (PGS) contacts. This path supports floating
and grounded forests of fixed, revolute and prismatic joints, including free
bodies and contact between links of one tree. Each connected component may
have at most one static mount. Use `HingeIntegration::Standard`. Construction
rejects loops and ball joints. `Auto` keeps the maximal solver selection.

```cpp
rapide::gpu::JointSolverOptions options;
options.solver = rapide::gpu::JointSolver::Articulated;
rapide::gpu::BatchSimulator batch(model, 4096, 0, options);
// contacts is a DeviceContactBatch describing the current poses.
batch.step_with_contacts(.001, contacts);
auto reports = batch.articulated_reports();
```

ABA eliminates tree joints at the current pose. For trees with at most 32
bodies and 32 independent speeds (six per floating root, one per movable
joint), contact buffers with capacity 2 through 8 use a cached solver.
It factors independent branches in parallel, assembles the contact
mobility once per step, and reuses it during PGS. Other contact buffers use
matrix-free propagation along ancestor paths. Both modes process PGS
points in input order and support self-contact. Storage grows linearly
with bodies and contact capacity. The maximal solver's row limits do
not apply.

The experimental `JointSolver::ArticulatedFP32` uses single precision for
the articulated factorization, independent speeds, contact responses,
cached iterations and velocity recovery. Poses, prediction, joint geometry,
drive inputs, stored impulse history, final checks and integration retain
the FP64 interface. The original `Articulated` path uses FP64 throughout.
For FP32, set `JointSolverOptions::velocity_tolerance` for `step` and
`ContactSolverOptions::tolerance` for `step_with_contacts`. Both retain
the same default of 1e-8, which can be tighter than FP32 roundoff. Both
solvers reject failed steps without silently relaxing the requested
tolerance or switching precision.

Use `step` for joint-only motion. For `step_with_contacts`, use Coulomb
friction and set `joint_baumgarte`, `contact_baumgarte`, `position_slop`,
`max_iterations` and `tolerance` on `ContactSolverOptions`. The cached
solver also honors `warm_start`. With the same contact count, it projects
the last committed impulses onto the current cones in slot order and keeps
the guess only if it reduces the maximum physical contact residual.
`set_states` clears the history. The matrix-free path starts from zero.
ADMM options such as penalty and mixed elimination have no effect.

A cached solve can first try simultaneous sticking with up to 16 conjugate
gradient iterations. Any accepted sticking solution must satisfy the
friction cones. Otherwise PGS updates a point's normal impulse and both
tangents together. After eight unsuccessful sweeps with five to eight
active points, the cached solver tries up to 200 reduced ADMM iterations
to redistribute load. These share the `max_iterations` budget with PGS.
An unsuccessful retry leaves the PGS iterate intact. Each completed sweep
tests feasibility, complementarity and friction. Before committing a step
both paths check the reconstructed body velocities against the original
joint and contact equations. A failed check or exhausted iteration budget
rolls back the whole batch.

`articulated_reports()` downloads one report per world from the last
successful step. Its `solve` field contains the point count, maximum
residuals, PGS sweep count (`iterations`) and the iteration count of a
successful sticking solve (`sticking_iterations`, zero otherwise). The
`redistribution_iterations` field counts any reduced ADMM iterations. A
successful predictor can complete the step with zero PGS sweeps.
The `impulses` vector gives the normal and two tangent components at
each point. ABA does not recover joint impulses. The fixed-size
`joint_reports()` and `contact_reports()` accessors reject this solver.
With profiling enabled, `decomposition_ms` covers all articulated kernels.

### Single-world adapter

```cpp
#include "rapide/simulator.hpp"
#include "rapide/gpu/backend.hpp"

rapide::SolverOptions options;
options.stabilization = rapide::ConstraintStabilization::Baumgarte;
rapide::Simulator sim(model, std::make_unique<rapide::gpu::CudaBackend>(), options);
sim.step(0.001);
```

The adapter runs the joint solve on the GPU behind the ordinary `Simulator`
interface, uploading loads and downloading state each step; host force
callbacks run on the CPU. Use `BatchSimulator` directly for batched work and
explicit transfer control.

## CUDA validation on Modal

`tools/gpu/modal_cuda.py` builds and runs the CUDA backend on a remote NVIDIA GPU
from any host, including an Apple Silicon Mac. Install the optional launcher
and authenticate once:

```bash
uv sync --locked --group modal
uv run --locked --group modal modal setup
```

Run the packing tests, CUDA parity/rollback tests, and 1,024-world example:

```bash
uv run --locked --group modal modal run tools/gpu/modal_cuda.py
uv run --locked --group modal modal run tools/gpu/modal_cuda.py --gpu RTX-PRO-6000 --output-dir build/modal-rtx
```

The default GPU is an L4. The script caches an NVIDIA CUDA 12.8.1 development
image with the locked Python and Conan dependencies, then runs incremental
Ninja builds on a CPU-only Modal container backed by a persistent build volume
(`rapide-cuda-build-cache`) before allocating the execution GPU. Each run
targets only the selected GPU's native architecture — A100 (SM80), L4 (SM89),
H100 (SM90), or RTX PRO 6000 Blackwell (SM120) — and builds only the targets
needed for the requested flags. Pass `--clean` to rebuild a cached
configuration from scratch, `--cuda-architectures` (or
`RAPIDE_CUDA_ARCHITECTURES`) to override the target architecture list, or
`--cuda-filter PATTERN` to pass a Catch2 test filter to `test_cuda`. Newton
contact images and functions are only registered when `--newton`,
`--h1-walk-args`, or `modal deploy` is used. Both Modal launchers pin H100
requests to that model so an automatic H200 upgrade cannot affect the
measurements.

Successful runs download device information, test logs, and `rollout.csv` into
`build/modal/`; `result.json` records success. Use `--output-dir PATH` to change
the destination. A missing GPU, failed test, or failed rollout fails the command;
the CUDA test's no-device skip code is deliberately treated as failure. Failed
commands print their output in the Modal logs. This is correctness validation,
not a performance benchmark. Runs incur Modal compute charges.

For a reusable deployment of the same `validate` function:

```bash
uv run --locked --group modal modal deploy tools/gpu/modal_cuda.py
```

Deployment registers the function and builds its image; it does not execute the
tests. `modal run` executes the current local source snapshot without requiring
a prior deployment. Only the explicitly listed build inputs and source trees
are copied into the image; local environments and repository metadata are not
uploaded. The container needs network access during image construction to fetch
Python, Conan dependencies, and build tools.

## Rollout accuracy

The scripts in [benchmarks/accuracy](../benchmarks/accuracy/) generate one
set of initial conditions for Rapide and Newton. The comparison uses recorded
body poses and velocities to measure joint drift, penetration and trajectory
separation. Start with a sliding brick on the CPU.

```bash
uv run --locked cmake --build --preset conan-release --target accuracy_rollout
uv run --locked --group viewer python benchmarks/accuracy/scenarios.py build/accuracy/scenarios
mkdir -p build/accuracy/cpu
./build/Release/accuracy_rollout build/accuracy/scenarios/brick_slide.txt build/accuracy/cpu/brick_slide
uv run --locked --group viewer python benchmarks/accuracy/pack_rapide.py build/accuracy/cpu build/accuracy/results rapide-cpu
uv run --locked --group viewer python benchmarks/accuracy/compare.py build/accuracy/scenarios build/accuracy/results --output build/accuracy/report
```

Check `completion.csv` for the simulated duration and any failures, then
inspect `invariants.csv` for the stopping distance error. To compare the
same case across solvers, run the following after [setting up Modal](#cuda-validation-on-modal).
Repeat the comparison command above to populate `pairs.csv`.

```bash
uv run --locked --group modal modal run -m benchmarks.accuracy.modal_accuracy \
  --only brick_slide --engines rapide,steel --output build/accuracy/results
```

## GPU joint benchmark

Build `gpu_joint_benchmark` with CUDA enabled, or run the complete tests and
benchmark remotely:

```bash
uv run --locked --group modal modal run tools/gpu/modal_cuda.py --benchmark --output-dir build/modal-benchmark-l4
uv run --locked --group modal modal run tools/gpu/modal_cuda.py --benchmark --gpu A100 --output-dir build/modal-benchmark-a100
```

The benchmark steps spatial four-bars (20 rows, rank 17) at 1 ms, sweeping
1, 16, 128, 1,024 and 4,096 worlds against the CPU maximal backend with one
and two workers. It compares the FP64 solvers with `MixedDirect`. Modes
ending in `_strict` disable retries. Each mode warms up for 10 steps and
then runs three 50-step trials from the same initial states. Every final
body state must match the CPU result within `1e-8`. A separate reference
with one degree of freedom checks crank angle and loop closure.

In `benchmark.csv`, `stepping_world_steps_per_second` uses the median
`wall_ms` for the stepping calls. The original `world_steps_per_second`
uses `roundtrip_ms`, including one upload of states and forces and one
final state download. `transfer_ms` measures those transfers. A separate
profiled pass gives mean per-step times for row assembly, matrix assembly,
the solve, reconstruction and body updates. The compact four-hinge and
sparse paths compute diagonal scaling during matrix assembly. Other paths
include it in row assembly. For direct modes,
`decomposition_ms` includes factorization, back substitution, any refinement,
the residual check and any failed attempts before the final solve.
The final status transfer and synchronization count toward wall time.
Modal also downloads
`gpu.txt` and `cpu.txt` with the hardware used.

### Larger batches and articulated mechanisms

Run the following commands from the repository root with CUDA enabled.

```bash
build/Release/gpu_joint_benchmark --large > build/scale.csv
build/Release/gpu_robot_benchmark build/poses.csv > build/robots.csv
build/Release/gpu_robot_benchmark build/poses-tuned.csv 4096 tuned > build/robots-tuned.csv
build/Release/gpu_robot_benchmark build/poses-mixed.csv 4096 mixed > build/robots-mixed.csv
```

The four-bar sweep uses 4,096 to 65,536 worlds. The robot benchmark uses
4,096 worlds for each [robot fixture](../examples/models/robots/SOURCES.md),
a two-wrist payload and an inline-four crank mechanism. It also scales the
23-joint G1 through 65,536 worlds. The benchmarks measure passive or
externally loaded joint dynamics without collision detection. Each run
warms up for 10 steps and measures three 50-step trials at 1 ms, resetting
the initial conditions before timing. Robot throughput excludes state
transfers and includes synchronization at each step.
The tuned and mixed robot presets use `Curvature` with a Baumgarte
factor of 1 for grounded hinge trees. Other models use `Standard` with
a factor of 0.2. The default preset keeps the library defaults.

For L4 comparisons, run Rapide and Steel in separate environments.

```bash
uv run --locked --group modal modal run tools/gpu/modal_cuda.py --robots --large --output-dir build/rapide-l4
uv run --locked --group modal modal run benchmarks/throughput/modal_steel.py --robots --output-dir build/steel-robots
uv run --locked --group modal modal run benchmarks/throughput/modal_steel.py --large --output-dir build/steel-four-bar
uv run --locked --group modal modal run benchmarks/throughput/modal_steel.py --robots --large --output-dir build/steel-g1
python3 benchmarks/throughput/compare_robot_poses.py build/rapide-l4/poses.csv build/steel-robots/poses.csv
```

The pose comparison reports the maximum displacement in metres and angular
difference in radians over every moving link and eight initial conditions
for each of the five shared robot trees. The Rapide run separately checks
every final world against a CPU maximal-coordinate reference.

### Comparing passing presets on one GPU

Run the full preset sweep on the same GPU for both engines. Select
`--gpu RTX-PRO-6000`, `--gpu H100` or `--gpu A100` to repeat on another device.
The final two commands use NumPy.

```bash
uv run --locked --group modal modal run -m benchmarks.throughput.modal_homogeneous --gpu L4 --study best --worlds 4096
uv run --locked --group viewer python benchmarks/throughput/compare_homogeneous.py build/homogeneous/best --all-pairs > build/pairs.csv
uv run --locked --group viewer python benchmarks/throughput/compare_homogeneous.py build/homogeneous/best --best > build/best.csv
```

The sweep adds the `mixed` preset for the four-bar and all seven joint-only
robot and mechanism cases. This preset uses MixedDirect with the same
stabilization as `tuned`. A separate replay counts world-steps that retried
in higher precision and records the maximum physical residual over all
50 steps. The other robot presets report the final step's residual. The
Steel runs vary loop settings and contact iteration counts.

To run all seven joint-only cases at up to 32,768 worlds, use
`--study sparse --worlds 4096,16384,32768` and point the comparison
commands at `build/homogeneous/sparse`. The robot benchmark with an
explicit world count runs G1 alone above 32,768 worlds.

For a single local NVIDIA GPU such as a GeForce RTX 5090, build the CUDA
Release target `gpu_robot_benchmark` for the installed GPU (SM120 for the
5090). Use a separate Python environment for Steel. The following launcher
uses the same sparse benchmark as the Modal job and runs entirely locally.
It requires one GPU visible to `nvidia-smi` and a fresh result directory.

```bash
uv venv --python 3.12 build/steel-env
uv pip install --python build/steel-env/bin/python \
  'newton @ git+https://github.com/skild-ai/newton.git@4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b' \
  warp-lang==1.20.0 numpy==2.5.5
uv run --locked python -m benchmarks.throughput.local_homogeneous --steel-python build/steel-env/bin/python
uv run --locked --group viewer python benchmarks/throughput/compare_homogeneous.py build/homogeneous/sparse --best
```

`--all-pairs` compares the measured presets for each task. `--best`
excludes Rapide's relaxed tolerances, then picks the fastest Steel preset
that passes the common endpoint checks with an eligible Rapide preset.
It selects the fastest compatible Rapide preset for that Steel result.
The checks cover final poses, joint closure and penetration, with an
analytic reference for the four-bar. They do not compare individual
impulses or equivalent solver iteration budgets.

## GPU foot contact benchmarks

Run the CUDA executable locally or compare the two engines on Modal.

```bash
build/Release/gpu_foot_benchmark > build/feet.csv
build/Release/gpu_foot_benchmark --extended > build/feet-extended.csv
build/Release/gpu_foot_benchmark --distinct-heights > build/feet-distinct.csv
build/Release/gpu_foot_benchmark --manifold 32 32 4096 > build/feet-mixed.csv
uv run --locked --group modal modal run tools/gpu/modal_cuda.py --feet --output-dir build/rapide-feet
uv run --locked --group modal modal run benchmarks/throughput/modal_steel.py --feet --output-dir build/steel-feet
```

Both runs use 4,096 worlds of G1, ANYmal C and H1 with the same
[foot geometry](../examples/models/robots/SOURCES.md). Passive support
starts with the soles on the plane. Oblique landing starts 3–4.4 mm above
it, moving forward at 0.12 m/s and downward at 0.25 m/s. Collision
detection, frictional contact, integration and per-step synchronization
are timed. The CSV reports three 50-step trials at 1 ms from identical
resets. Rapide collects stage timings and solver diagnostics in a separate
replay.

The optional `--extended` run exercises later contact transitions over
200 steps. It uses a joint Baumgarte factor of 0.2 to control position
drift as the passive robots fall. The standard 50-step run uses 0.01.
Both use the same timestep, physical tolerances and iteration limit.
Use the standard run for the matched Steel comparison.
On Modal, pass `--extended-feet` to `tools/gpu/modal_cuda.py` to save
`feet-extended.csv`. Combine it with `--feet` to measure both on one GPU.

Use `--distinct-heights` with the executable or the Rapide Modal runner
for a 200-step H1 landing with a different starting height in every
world. The first eight worlds keep the standard heights. Each subsequent
group of eight starts another 0.2/512 mm higher. This exercises grazing
impacts between the usual samples. The replay checks final joint closure
in all 4,096 worlds. The Modal runner saves the `landing_distinct` trials
in `feet-distinct.csv`.

The executable accepts an optional initial ADMM penalty after `--extended`
or `--distinct-heights`. Pass `1` to test the library penalty. Omitting it
preserves the benchmark setting of 0.03.

Use `--manifold points interval worlds` to sample G1 sole edges with the
library defaults. Every `interval`th world starting at zero uses the requested
8 to 32 points. The rest use the original eight corners. An interval of one
applies the denser geometry to every world. Both support and landing include
collision detection. The additional points all lie on the feet.

## Python tooling

Run viewer scripts with `uv run --locked --group viewer python ...`; no environment
activation is needed. To change dependencies, use `uv add --group build PACKAGE`
or `uv add --group viewer PACKAGE` and commit both `pyproject.toml` and `uv.lock`.
Use `uv lock --upgrade` to deliberately refresh Python dependency versions.
The local throughput launcher uses only the Python standard library. The
CUDA validation and accuracy runners share their Modal build configuration
in [tools/gpu/modal_build.py](../tools/gpu/modal_build.py).

## C++ formatting

Use clang-format with the repository's `.clang-format` configuration. Control
statements require braces, including single-statement loops and conditionals.
The configuration requires clang-format 15 or newer.

```bash
# Apply formatting (requires ripgrep).
rg --files -0 rapide examples test benchmarks -g '*.hpp' -g '*.cpp' | xargs -0 clang-format -i

# Check formatting without changing files.
rg --files -0 rapide examples test benchmarks -g '*.hpp' -g '*.cpp' | xargs -0 clang-format --dry-run --Werror
```
