# GPU contact research

Investigated 2026-12-02. This is a design recommendation, not an implemented or
benchmarked contact backend.

## Recommendation

Keep Rapide's C++/CUDA solver. Separate collision generation from contact response.
Use Newton's collision pipeline as a geometry reference and Kamino's proximal
ADMM implementation as the closest solver reference. Start with native CUDA
primitive contacts; evaluate reusing generated Warp kernels before implementing
general convex and mesh collision detection ourselves.

The existing joint PCG solve is not sufficient for unilateral contacts. Its
matrix-vector and reduction machinery can support an ADMM quadratic step, but
contact projection, dual updates, convergence checks, and variable contact counts
are additional work.

## Source inspection

Source snapshots inspected locally:

- Newton: `31c3d9bbfee3068c5315f74d7f3b11084db5fd22`.
- MuJoCo Warp: `1f93cb6710dbb29385c1a4bfa02be2a6f5a9d422`.

### Newton: reusable collision architecture

Newton separates broad phase, narrow phase, contact buffers, and dynamics.
It offers explicit candidate pairs, all-pairs AABB filtering, and sweep-and-prune.
Convex collision uses MPR for penetration and GJK for separation distance.
Mesh paths use spatial queries; contact reduction bounds the output of richer
geometry. Multiple contact points matter for stable face contacts and stacking.
Buffers are preallocated, so capacity is part of the API contract.

References:

- [Collision concepts](https://newton-physics.github.io/newton/stable/concepts/collisions.html).
- [Collision orchestration](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/sim/collide.py).
- [Contact storage](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/sim/contacts.py).
- [Basic shapes example](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/examples/basic/example_basic_shapes.py): allocates contacts, runs collision detection, then passes contacts to the solver; also demonstrates CUDA graph capture.

### Kamino: closest solver reference

Kamino includes a maximal-coordinate proximal ADMM solver. Its primal update
solves a Delassus linear system, followed by separate projection and multiplier
updates. Kernels batch over worlds and constraint indices. It also has penalty
adaptation and warm-start options. This is a closer architectural match to
Rapide than MuJoCo's dynamics solver; it is not the only solver in Kamino.

- [PADMM orchestration and primal solve](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/solvers/kamino/_src/solvers/padmm/solver.py).
- [PADMM kernels](https://github.com/newton-physics/newton/blob/31c3d9bbfee3068c5315f74d7f3b11084db5fd22/newton/_src/solvers/kamino/_src/solvers/padmm/kernels.py).

### MuJoCo Warp: batching and collision reference

The collision driver orchestrates parallel broad and narrow phases with allocated
scratch storage. It includes all-pairs and sweep-and-prune variants. Convex
collision code includes GJK/EPA and multicontact generation. Contacts carry world
identity; contact capacity is pooled across worlds, while constraint capacity is
specified per world. The driver documents that overflowing contact capacity
skips remaining contacts. Rapide should instead report overflow explicitly.

MuJoCo Warp's constraint solver has Newton and CG paths, not ADMM. Its contact
response formulation should not be assumed equivalent to Rapide's hard-contact
Coulomb formulation just because both consume collision contacts.

- [Collision driver](https://github.com/google-deepmind/mujoco_warp/blob/1f93cb6710dbb29385c1a4bfa02be2a6f5a9d422/mujoco_warp/_src/collision_driver.py).
- [Convex collision](https://github.com/google-deepmind/mujoco_warp/blob/1f93cb6710dbb29385c1a4bfa02be2a6f5a9d422/mujoco_warp/_src/collision_convex.py).
- [Constraint solver](https://github.com/google-deepmind/mujoco_warp/blob/1f93cb6710dbb29385c1a4bfa02be2a6f5a9d422/mujoco_warp/_src/solver.py).

## Library choices for C++/CUDA

| Candidate | Useful component | Integration assessment |
| --- | --- | --- |
| Newton / MuJoCo Warp | Primitive, convex, mesh collision implementations | Warp-authored kernels and host orchestration; reuse needs an adapter or port. |
| Warp AOT | Export kernels for native execution | Worth a focused prototype before porting complex geometry. |
| cuBQL | GPU BVH construction and spatial queries | Natural C++/CUDA building block for meshes and terrain; does not supply complete contact manifolds or dynamics. |
| PhysX GPU | Full GPU rigid-body engine with C++ API | Strong option for replacing the dynamics backend; extracting collision generation for our solver needs investigation. |

[Warp's native integration documentation](https://nvidia.github.io/warp/stable/user_guide/programming_model/cpp_cuda_workflows.html)
provides CUBIN loading and generated CUDA-source inclusion examples under
`warp/examples/cpp/00_cubin_launch` and `01_source_include`. Native execution can
avoid Python at runtime. This does not automatically export Newton's entire
collision pipeline: kernel specialization, orchestration, mesh handles, memory
layouts, and stream ownership still need validation. Pin matching Warp artifacts
and headers; its native interfaces do not promise cross-version compatibility.

[cuBQL](https://github.com/NVIDIA/cuBQL) is mostly header-only CUDA/C++, with BVH
builders, traversal templates, and sample closest-point/triangle-surface queries.
It is a useful acceleration structure rather than a collision-response library.

[PhysX GPU rigid bodies](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/docs/GPURigidBodies.html)
documents GPU dynamics/contact generation and independently selectable GPU broad
phase. `SnippetHelloGRB` is the starting example. Adopting it would require an
explicit decision about retaining Rapide's contact law and solver.

## Proposed implementation sequence

1. Define GPU contact arrays: world/body identifiers, contact points, normal,
   signed gap, friction, and feature identifiers. Preallocate capacity per world,
   maintain active counts, and report overflow. Keep different worlds isolated.
2. Add sphere-plane and sphere-sphere generation, then box-plane manifolds.
   Start with filtered candidate pairs or all-pairs tests for small worlds.
   Add convex pairs and mesh/BVH queries when the workloads need them.
3. Assemble joint and normal rows into a coupled frictionless ADMM solve.
   The quadratic step solves the scaled Delassus system plus positive ADMM and
   proximal diagonal terms. Reuse PCG machinery with an inner tolerance suitable
   for outer convergence. Project normal impulses to nonnegative values and
   leave bilateral impulses unrestricted. Preserve physical residual checks.
4. Expand the current 32-row joint storage design to explicit joint/contact
   capacity; a larger contact buffer alone cannot remove the solver row limit.
5. Add tangential rows, per-contact cone projection, and the de Saxce correction
   needed for Rapide's selected Coulomb law. Preserve the CPU formulation rather
   than silently substituting MuJoCo's response model.
6. Validate contact geometry and trajectories against analytic cases and the CPU
   backend: falling/resting bodies, face contacts, stacks, inclined friction,
   redundant constraints, changing active sets, overflow, and world isolation.
   Benchmark complete timesteps with varied contact counts, including transfers
   and synchronization; joint-only speedups do not establish contact throughput.

Persistent contact identifiers and warm starting can follow the correctness
baseline. They should be considered in the buffer design now. For Warp reuse,
first prove a native C++ sphere/plane kernel launch against Rapide-owned device
buffers, then test a convex pair and mesh query before committing to that route.
