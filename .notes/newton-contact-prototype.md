# Native Newton contact prototype

Follow-up: [convex/mesh queries and GPU batch pose connection](newton-complex-contacts.md).

2026-12-02. The prototype is in `examples/newton_contacts/` and is opt-in through
`RAPIDE_WITH_NEWTON_CONTACTS=ON` (also requires `RAPIDE_WITH_CUDA=ON`).

## What it exercises

`generate.py` imports Newton's actual plane-sphere, sphere-sphere, and plane-box
collision functions. Warp compiles a wrapper to CUDA source, which nvcc compiles
into the static `rapide_newton_contacts` library. A native C++ test executable
owns the CUDA allocations and launches the generated kernel on a supplied stream.
Python is used at build time; the executable does not initialize Python or Warp's
runtime. Generated code and matching Warp headers are used together.

Newton is pinned to `31c3d9bbfee3068c5315f74d7f3b11084db5fd22`, Warp to 1.20.0,
in the optional `newton-prototype` uv dependency group. These internal Newton
functions are not assumed to have a stable public API. Upstream attribution and
the Apache-2.0 license accompany the prototype.

The boundary uses caller-owned device arrays: pair kinds, 16 geometry doubles
per pair, a count per pair, and four seven-double contact slots per pair. Pair
indices retain world/body association externally. Normals point A to B, gaps
are negative under penetration, and points are surface midpoints, matching
Rapide's `HardContact` convention. Inactive slots are cleared every call.

Newton's imported geometry routines compute in float32. Converting double inputs
and returning double contacts does not provide double-precision geometry. Tests
use a 2e-5 absolute tolerance on modest scene scales; this is not a precision
claim for large coordinates or small contact tolerances.

## Reproduce

From the Mac, with Modal authentication configured:

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --output-dir build/modal-newton
```

On a CUDA machine, install the pinned Python group with
`uv sync --locked --group newton-prototype`, configure the existing CUDA build
with `-DRAPIDE_WITH_NEWTON_CONTACTS=ON` and
`-DPython3_EXECUTABLE=/absolute/path/to/.venv/bin/python`, then build and run
`test_newton_contacts`. See the Modal script for the full Conan/CMake environment.

The native test covers 257 independent world fixtures / 771 explicit pairs:
penetrating, touching, speculative, and separated shapes; coincident spheres;
plane normals along different axes; yawed four-point box manifolds; native CUDA
graph capture/replay; and buffer reuse after every pair separates. It compares
results with independent analytic expectations and checks inactive slots.

## Validation result

Passed on a Modal NVIDIA L4, with the native wrapper built using CUDA 12.8.1
for SM 80/89. All 771 pairs passed the initial launch, captured graph replay,
and replay after separation. The executable's dependency listing contains CUDA
and system C++ libraries, with no Python or Warp runtime library dependency.

- [Native test output](validation/newton-l4/newton.txt)
- [Device information](validation/newton-l4/gpu.txt)
- [Native dependencies](validation/newton-l4/native-dependencies.txt)
- [Run manifest](validation/newton-l4/result.json)
- [Modal run](https://modal.com/apps/nick-3/main/ap-HPNEfqkNClbmM8PBaNZN1l)

Local CPU compilation also checked Warp wrapper code generation. No performance
claim is made: this test validates contact geometry and interoperability only.

## Scope and next step

This validates narrow-phase code reuse, not a complete Newton collision pipeline
or a contact simulation. It does not modify `BatchSimulator`, generate broad-phase
pairs, handle arbitrary shapes, or solve contact impulses. Explicit pairs avoid
cross-world interaction by construction; broad-phase world filtering remains
future work. Four slots are sufficient for these selected routines only.

Next, connect pose gathering and pair/body metadata to the batch state, validate
more general convex/mesh functions and manifold behavior, then assemble contact
rows into Rapide's GPU ADMM solver. Geometry capacity and the existing 32-row joint
solver storage must be treated separately. Measure end-to-end performance before
choosing between this AOT adapter and Newton's full Warp collision orchestration.
