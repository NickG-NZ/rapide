# Development

## Current build dependencies

- **Eigen 3.4.0** — header-only linear algebra
- **Coal 3.0.4** — shared collision library (enabled by default)
- **Catch2 3.8.1** — unit tests
- **CMake 3.23+**, Ninja, and a C++20 compiler

Conan 2 supplies the native dependencies. `conanfile.py` declares versions and
options; `conan.lock` fixes the resolved dependency versions and recipe revisions,
including transitive dependencies. Coal's Python bindings, OctoMap, and Qhull are
not needed by the current adapter and are disabled. Assimp's unused 3MF exporter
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
On this Mac, the compiler is Apple Clang 17 targeting ARM64. Linux users should
use their own detected compiler profile rather than copying the Mac settings.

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
Python environment are ignored by Git. Use a fresh build directory when switching
from the previous dependency setup.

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

The CUDA backend supports free and static rigid bodies, plus ball, fixed,
revolute, and prismatic joints with up to 32 scalar constraint rows per world.
Closed loops and redundant rows are supported. The single-world adapter rejects
hard-contact callbacks; GPU collision detection, contacts, and ADMM are not yet
implemented.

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

All worlds share one immutable model, but poses, velocities, and applied loads
are independent. Forces persist until `set_forces` replaces them. `set_states`
replaces the full batch without resetting time or forces, and clears joint solve
reports. It validates but does not project joint poses or velocities. State and force uploads
validate the entire host batch before copying. The backend uses double precision
and the same semi-implicit integration and angular-velocity transport as maximal.

Body properties and field-major state/force arrays remain on the device. Worlds
are contiguous within each body's field, so adjacent threads access adjacent
world values. A step writes candidate states to a second device buffer and reads
one scalar failure flag. If any world produces a nonfinite state or fails its
joint solve, every world retains its previous state, time, and solve report. Calls synchronize the instance's CUDA stream; this
initial interface is not asynchronous and does not capture a CUDA graph. GPU
runtime/device errors throw, and a device fault may require recreating the batch.
Instances are not safe for concurrent calls. An optional constructor device index
selects the GPU; operations restore the caller's previous active device.

For integration with the existing single-world interface:

```cpp
#include "rapide/simulator.hpp"
#include "rapide/gpu/backend.hpp"

rapide::SolverOptions options;
options.stabilization = rapide::ConstraintStabilization::Baumgarte;
rapide::Simulator sim(model, std::make_unique<rapide::gpu::CudaBackend>(), options);
sim.step(0.001);
```

This adapter uploads loads and downloads state each step. Host force callbacks
still execute on the CPU. Use `BatchSimulator` directly for batched work and
explicit transfer control. For joint models the adapter requires Baumgarte mode,
uses CPU assembly at initialization and explicit `set_state`, and computes final
pose/velocity diagnostics on the CPU after each GPU timestep. The actual timestep
joint solve stays on the GPU. Its report includes rank, impulses, and the biased
velocity residual. There is no post-step position projection.

### GPU joint solve

Configure the batched joint solver independently of the single-world adapter:

```cpp
rapide::gpu::JointSolverOptions options;
options.baumgarte_factor = .2;
options.rank_threshold = 1e-10;
options.velocity_tolerance = 1e-8;
rapide::gpu::BatchSimulator batch(model, 129, /*device=*/0, options);
batch.step(.001);
auto reports = batch.joint_reports(); // Explicit download, one per world.
```

Each step predicts velocities and assembles joint errors and Jacobians on the
GPU, then forms `W = J M^-1 J^T`. Diagonal scaling gives `A = S W S`, where
`S[i] = 1/sqrt(W[i,i])` for positive diagonal entries. The right-hand side is
`b = -J v_predicted - baumgarte_factor * phi / dt`.

The solver uses cuSOLVER's batched Jacobi symmetric eigendecomposition in double
precision. Eigenvalues above `rank_threshold * largest_eigenvalue` are retained;
the remaining modes are dropped when computing `p = S A^+ S b`. This handles
redundant rows without adding compliance. The cutoff is spectral, unlike the
CPU solver's rank-revealing QR threshold, so rank decisions can differ near a
singularity. Every solve must satisfy the original unscaled equation
`max(abs(W p - b)) <= velocity_tolerance`, including discarded modes. A failed
eigendecomposition or incompatible equality rejects the whole batch step.

Corrected velocities `v_predicted + M^-1 J^T p` drive semi-implicit integration
and angular-velocity transport. Baumgarte stabilization allows small position
drift rather than projecting positions. Start batches from assembled poses and
compatible velocities, or use the CPU maximal backend to assemble them before
upload. Attachment offsets, COM conventions, rotating prismatic axes, and the
principal-log orientation chart match the CPU implementation.

The implementation uses
[`cusolverDnDsyevjBatched`](https://docs.nvidia.com/cuda/archive/12.8.1/cusolver/index.html),
with a current implementation limit of 32 scalar rows for bounded per-world
reconstruction storage. This is a backend limit, not a cuSOLVER API limit.
Matrix storage scales quadratically
with row count and linearly with world count. Workspaces persist on-device;
factorizations are recomputed as joint geometry changes. Row/matrix assembly and
body updates are parallel kernels. Spectral reconstruction and residual checks
support both `ImpulseReconstruction::ThreadPerWorld` and
`ImpulseReconstruction::WarpPerWorld`; select one through
`JointSolverOptions::reconstruction` (warp by default). The warp variant distributes rows and
spectral coefficients across 32 lanes, using warp shuffles and votes to combine
results. It uses no cross-warp synchronization.

The CUDA tests compare 129 spatial four-bars (20 rows, rank 17) against independent
CPU Baumgarte worlds over 300 steps, with different poses and loads, as well as
all joint types with rotated frames and COM offsets. They also exercise the
32-row limit, redundant constraints, incompatible equalities, and batch rollback.

### Optional PCG joint solver

Eigendecomposition remains the default. Select the experimental iterative path
on `BatchSimulator` with:

```cpp
rapide::gpu::JointSolverOptions options;
options.solver = rapide::gpu::JointSolver::PCG;
options.pcg_max_iterations = 128;
options.pcg_fallback = true;
rapide::gpu::BatchSimulator batch(model, 129, 0, options);
```

PCG uses the same assembled dense `W = J M^-1 J^T`, with its diagonal Jacobi
preconditioner implemented by solving `S W S x = S b`, then returning `p = S x`.
One warp handles each world. It starts from zero every timestep, adds no
regularization, and can solve consistent positive-semidefinite systems with
redundant rows. A fresh matrix residual drives stopping, and acceptance requires
the original physical `max(abs(W p - b))` to meet `velocity_tolerance`. Every
32 iterations it restarts from the recomputed residual to limit roundoff drift.

PCG is not rank revealing. Successful PCG reports have `rank = -1` and include
an iteration count. It does not apply `rank_threshold` or reproduce the spectral
truncation of the eigen solver; near-singular systems can therefore yield
different solutions even when both satisfy their residual checks.

With fallback enabled, any PCG failure reruns the **whole batch** through the
eigen solver before integration. This adds a scalar status read and stream
synchronization to every PCG step. Fallback reports have `used_fallback = true`,
the eigen rank, and zero PCG iterations (the unsuccessful iteration count is not
retained). If the fallback also fails, the existing whole-batch rollback applies.
Set `pcg_fallback = false` for strict PCG: failed convergence, breakdown, or
incompatible equalities reject the step directly. The `reconstruction` option
only affects eigen solves, including fallback.

For PCG, the existing profiling field `decomposition_ms` measures the iterative
solve and fallback decision (plus eigendecomposition when fallback occurs).
Physical residual checking is included in this stage. The separate
`reconstruction_ms` interval is empty except for event overhead on successful
PCG solves. Workspaces for the eigen reference/fallback are still allocated;
this first implementation optimizes solve time rather than memory consumption.

Measured L4/A100 performance and accuracy are recorded in
[the PCG comparison](../.notes/benchmarks/gpu-pcg.md).

## CUDA validation on Modal

`tools/modal_cuda.py` builds and runs the CUDA backend on a remote NVIDIA GPU
from any host, including an Apple Silicon Mac. Install the optional launcher
and authenticate once:

```bash
uv sync --locked --group modal
uv run --locked --group modal modal setup
```

Run the packing tests, CUDA parity/rollback tests, and 1,024-world example:

```bash
uv run --locked --group modal modal run tools/modal_cuda.py
# Use an A100 for subsequent double-precision performance investigations:
uv run --locked --group modal modal run tools/modal_cuda.py --gpu A100
```

The default GPU is an L4. The script uses an NVIDIA CUDA 12.8.1 development
image, installs the locked build dependencies, and compiles the selected C++
targets during image construction, before allocating the execution GPU. Modal
caches those image layers; source changes rebuild the C++ layer. The binaries
include architectures 80 and 89 for A100 and L4. Coal is disabled because the
current CUDA tests do not use the collision pipeline.

Successful runs download device information, test logs, and `rollout.csv` into
`build/modal/`; `result.json` records success. Use `--output-dir PATH` to change
the destination. A missing GPU, failed test, or failed rollout fails the command;
the CUDA test's no-device skip code is deliberately treated as failure. Failed
commands print their output in the Modal logs. This is correctness validation,
not a performance benchmark. Runs incur Modal compute charges.

For a reusable deployment of the same `validate` function:

```bash
uv run --locked --group modal modal deploy tools/modal_cuda.py
```

Deployment registers the function and builds its image; it does not execute the
tests. `modal run` executes the current local source snapshot without requiring
a prior deployment. Only the explicitly listed build inputs and source trees
are copied into the image; local environments and repository metadata are not
uploaded. The container needs network access during image construction to fetch
Python, Conan dependencies, and build tools.

## GPU joint benchmark

Build `gpu_joint_benchmark` with CUDA enabled, or run the complete tests and
benchmark remotely:

```bash
uv run --locked --group modal modal run tools/modal_cuda.py --benchmark --output-dir build/modal-benchmark-l4
uv run --locked --group modal modal run tools/modal_cuda.py --benchmark --gpu A100 --output-dir build/modal-benchmark-a100
```

The benchmark uses spatial four-bars with 20 rows (rank 17), double precision,
Baumgarte factor 0.2, and a 1 ms simulation timestep. It sweeps 1, 16, 128, 1,024,
and 4,096 independent worlds, with varied initial poses and loads. Each mode
warms up for 10 steps, then runs three trials of 50 steps from the same initial
states. Construction, dependency loading, and initial CPU pose assembly are
excluded. The CSV reports the median, minimum, and maximum trial times. GPU modes include
eigen thread/warp reconstruction, PCG with fallback (`gpu_pcg`), and PCG without
fallback (`gpu_pcg_strict`). Strict-PCG benchmark success cannot hide fallback.

CPU modes use the existing maximal backend with one or two workers. Two-worker
runs include worker startup and joining; worlds are independent and results are
checked against the one-worker run. The Modal function requests two CPU cores.
The CPU backend computes full per-step pose/velocity diagnostics; the GPU batch
path checks the physical biased velocity equation and reports rank/impulses,
without computing those final pose diagnostics. This is a comparison of the
available backend APIs, not an isolated comparison of identical solver kernels.

GPU `wall_ms` includes the synchronous `step()` calls and their failure-flag
readbacks, with profiling disabled. `transfer_ms` includes one full state/force
upload and final state download per trial, including host packing, allocation,
and validation. `roundtrip_ms` measures that whole trial; GPU throughput uses
this time. Transfers are amortized over 50 steps, not performed every step.
CPU throughput uses its stepping time with states already in host memory.
All trial results and the profiled run must match CPU positions, orientations,
and velocities within `1e-8`, and eigen joint reports must have rank 17 (PCG reports rank unknown) and meet
the configured physical residual tolerance.

A separate pass enables `JointSolverOptions::profile`. Its `timings()` values
use CUDA events on the simulation stream to measure row assembly, matrix
assembly, eigendecomposition, reconstruction/residual checks, and body updates.
CSV stage times are means **per timestep**, in milliseconds; wall and transfer
times cover **50 timesteps**. Event intervals can include stream idle time
between host launches, and instrumentation adds overhead, so their sum is not
an exact decomposition of the uninstrumented wall time. Profiling is off by
default and allocates no CUDA events when disabled. Timings retain the last
successful step on failure and reset on explicit state replacement.

Modal downloads `benchmark.csv`, `gpu.txt`, and `cpu.txt` alongside the test
logs. CPU hardware and cloud scheduling can vary between runs, so use the
recorded hardware and trial spread when interpreting results.

Recorded L4/A100 measurements and their limitations are in
[the benchmark results](../.notes/benchmarks/gpu-joints.md).

## Python tooling

Run viewer scripts with `uv run --locked --group viewer python ...`; no environment
activation is needed. To change dependencies, use `uv add --group build PACKAGE`
or `uv add --group viewer PACKAGE` and commit both `pyproject.toml` and `uv.lock`.
Use `uv lock --upgrade` to deliberately refresh Python dependency versions.
The collision-library experiment keeps its separate requirements and environment
because it needs an independently patched PyBullet build.

## C++ formatting

Use clang-format with the repository's `.clang-format` configuration. Control
statements require braces, including single-statement loops and conditionals.
The configuration requires clang-format 15 or newer; the current formatting pass
used 23.1.5.

```bash
# Apply formatting (requires ripgrep).
rg --files -0 rapide examples test -g '*.hpp' -g '*.cpp' | xargs -0 clang-format -i

# Check formatting without changing files.
rg --files -0 rapide examples test -g '*.hpp' -g '*.cpp' | xargs -0 clang-format --dry-run --Werror
```
