# Newton convex and mesh acceptance tests

2026-12-02. Extends the [primitive prototype](newton-contact-prototype.md) using
the same pinned Newton commit and Warp 1.20.0. No README additions.

## Native boundary

`generate_complex.py` imports Newton's `create_compute_gjk_mpr_contacts` and
`get_triangle_shape_from_mesh`. Convex meshes use Newton support mapping, MPR/GJK,
and multi-contact generation, rather than an analytic box shortcut. A mean of
hull vertices supplies an interior seed, including for asymmetric tetrahedra.

For triangle meshes, the wrapper traverses the Warp mesh BVH with a conservative
hull bounding sphere, extracts candidate triangles through Newton, and generates
contacts with Newton's convex query. This reuses the collision algorithms but is
not an export of Newton's entire collision pipeline: the orchestration is a small
Rapide adapter. Each thread handles an independent explicit pair.

The native `NewtonMesh` class owns vertex/index device arrays and a Warp mesh/BVH.
Construction uses Warp's C API outside graph capture, checks the loaded Warp
version, and completes setup before query streams use the mesh. Queries allocate
no memory and can be captured/replayed with CUDA graphs. The mesh must outlive all
queries and be destroyed on its owning CUDA device/context.

Unlike the primitive-only executable, this target links Warp's native shared
library for mesh/BVH setup. Python is still build-time only. Ship the matching
Warp shared library and headers/artifacts together; the native ABI is versioned
by the pinned dependency rather than assumed stable across releases.

## Precision and capacity

Inputs are double-precision poses with local float32 mesh vertices. The wrapper
subtracts the pair's shared world origin in double precision before converting
to Newton's float32 geometry. It also normalizes query lengths by hull B's local
bounding radius, including hull support maps, triangle vertices, relative poses,
and the contact margin. The writer restores physical gaps and world positions in
double precision. BVH queries stay in the original mesh-local coordinates.

An initial GPU run without length normalization lost the supporting face manifold
for a rotated 100-unit mesh/cube fixture. The normalized path keeps Newton's
internal absolute geometric tolerances at a consistent relative scale. This
changes their physical size with the query scale; it does not make local geometry
double precision or establish accuracy for arbitrarily disparate shape sizes.

Every query has a fixed slot capacity and explicit status: success, overflow, or
nonfinite output. A nonzero status invalidates that query's entire partial result.
Inactive slots and statuses are reset on every launch. The host interface bounds
index arithmetic and validates mesh dimensions, index ranges, and finite vertices.
Unit quaternions and finite input poses remain caller preconditions.

## Acceptance fixtures

The native test covers convex cube/cube and cube/tetrahedron contacts, and a finite
triangle-mesh floor against each hull. The floor includes distant triangles so
the query exercises BVH filtering, plus lateral misses that an infinite plane
would incorrectly report as contacts. Hull faces must produce multiple contacts.

For each combination, 129 independent queries cover penetration, touching,
speculative separation, and disjoint geometry, with global rotations and shared
world offsets up to 1e9. Geometry scales are 0.01, 1, and 100: 1,548 fixtures in
total. Independent analytic checks cover signed gap, normal, midpoint plane,
contact count, and finite output. Graph replay, deliberate capacity exhaustion,
and stale-contact clearing after separation are also checked.

The gap/midpoint acceptance tolerance is `2e-5 * max(1, scale)`; normal component
tolerance is `1e-3`. These are fixture acceptance thresholds, not universal bounds
or a claim of equivalence to Rapide's double-precision CPU collision detection.

## Run

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --output-dir build/modal-newton-complex
```

This runs both native Newton test executables and records shared-library
dependencies alongside device information and geometry results.

## GPU result

Passed on a Modal NVIDIA L4 with CUDA 12.8 native compilation. The final run passed
all 1,548 complex geometry fixtures, their graph replays/overflow checks, the 670
batch-state-driven queries, and the original 771 primitive pairs. The existing
CUDA regression suite passed 19,451 assertions in 13 cases.

Maximum observed absolute gap errors across the four hull/terrain combinations:

| Geometry scale | Maximum gap error (model length units) |
| --- | --- |
| 0.01 | 9.40001e-8 |
| 1 | 3.74567e-6 |
| 100 | 3.74567e-4 |

These are geometric correctness measurements, not performance benchmarks.
The original manifold-count requirement was retained after normalization.

- [Geometry and integration results](validation/newton-complex-l4/complex.txt)
- [CUDA regression results](validation/newton-complex-l4/cuda.txt)
- [Device information](validation/newton-complex-l4/gpu.txt)
- [Native dependencies](validation/newton-complex-l4/complex-dependencies.txt)
- [Run manifest](validation/newton-complex-l4/result.json)
- [Modal run](https://modal.com/apps/nick-3/main/ap-EsjaJZptii6l4tFOmCK5LE)

The dependency listing confirms that the complex executable links the pinned
Warp native library, CUDA, and system libraries without Python. Linux linking
currently records the exact Warp wheel library path; packaging outside the Modal
image must preserve or deliberately relocate that dependency.

This passes the initial native convex/mesh reuse gate and supports continuing
with Newton. It does not certify general collision robustness or full contact
dynamics; the remaining items below still apply.

## Remaining integration work

- Generalize the body-pair pose connection to shape-local transforms and retain
  per-world shape/feature IDs alongside the body IDs.
- Add world-isolated shape broad phase; the prototype receives explicit pairs.
- Add cross-triangle manifold reduction and feature persistence. Adjacent mesh
  triangles currently emit their own manifolds and can duplicate seam contacts.
- Validate edge/vertex and grazing cases, thin/degenerate meshes, and more general
  rotations/mesh assets before calling this a general-purpose collider.
- Assemble GPU contact rows and solve them with Rapide's ADMM/Coulomb formulation.
  The collision prototype does not apply impulses or advance contact dynamics.

## Connection to Rapide batch states

`BatchSimulator::copy_pair_poses_to_device` gathers two selected body frames per
world from committed state into a caller-owned device buffer. Output quaternions
use xyzw ordering. The method validates body IDs, output dimensions, and device
ownership, and synchronizes its own stream before returning. It exposes neither
internal state pointers nor the alternating current/candidate buffer addresses.
Consumers must finish reading the destination before the next export writes it.

The integration fixture advances 67 worlds through ten free-fall samples and
feeds the exported poses directly to Newton mesh queries. It checks activation
and signed gaps against the analytic semi-implicit free-fall trajectory, with
different initial heights and yaw rotations. Only contact outputs are downloaded
for test assertions; no host body-pose transfer occurs in the simulation/query
path. This intentionally applies no contact impulses, so bodies pass through
the surface while exercising contact activation.
