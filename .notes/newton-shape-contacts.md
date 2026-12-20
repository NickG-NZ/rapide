# Newton shape contacts under `rapide/collision/newton`

2026-12-20. Follows the [primitive prototype](newton-contact-prototype.md) and
the [convex and mesh tests](newton-complex-contacts.md). Same pinned Newton
commit and Warp 1.20.0. No README additions.

## What changed

The Newton bridge moved from `examples/newton_contacts/` to
`rapide/collision/newton/`, namespace `rapide::collision::newton`. It is still
optional (`RAPIDE_WITH_NEWTON_CONTACTS=ON`, which needs `RAPIDE_WITH_CUDA=ON`)
because it needs Python, Warp and Newton at build time and Warp's shared
library at run time. Its tests are `test/test_newton_*.cpp`. The contact
benchmark and the Steel reference scripts stay in `examples/newton_contacts/`.

New in `shapes.hpp`: `ShapeContacts`. It takes shapes attached to bodies, a list
of shape pairs with a friction coefficient each, and the body poses of every
world on the device, and writes `gpu::DeviceContact` buffers that
`BatchSimulator::step_with_contacts` takes directly. Shapes: plane, sphere,
capsule, ellipsoid, cylinder, cone, box and convex hull. Each shape has a pose
in its body's frame.

`BatchSimulator::copy_poses_to_device` exports every body pose to device memory
for it. `NewtonMesh` now records the vertex mean and enclosing half-extents that
the hull query needs.

## How a pair is solved

`generate_shapes.py` follows the dispatch of Newton's narrow phase. Pairs are
ordered by Newton shape type. Newton's analytic routines handle plane against
sphere, capsule, ellipsoid, cylinder and box; sphere against sphere, capsule,
cylinder and box; capsule against capsule; and the exterior barrel case of
capsule against cylinder. Every other pair goes to Newton's GJK/MPR
multi-contact manifold, with an infinite plane replaced by Newton's box proxy.

One thread handles one pair in one world and writes up to six points to
scratch. A second kernel, one thread per world, copies them into the world's
contact slots in pair order, so the contact order is fixed.

Shape poses are composed in double precision. Each query then runs in single
precision in a frame translated to its second shape, and the points are moved
back in double precision. For a plane, the reference point is the one beneath
the other shape, so a distant plane origin costs nothing.

## Limits

- Pairs are listed by the caller. There is no broad phase, so every listed
  pair is tested in every world.
- No contact reduction and no frame-to-frame contact matching.
- No heightfield, no mesh against mesh, no signed-distance-field or
  hydroelastic contact. Triangle mesh against convex hull is still the separate
  `newton_complex_contacts` query, not a `ShapeContacts` shape.
- Cylinders have no rounded barrel (Newton's `barrel_radius`).
- Geometry is single precision. Shape sizes and separations keep
  single-precision resolution; only world offsets are protected.
- A world whose contacts exceed its capacity gets status 1. A world where a
  query returns a point that is not finite or has no unit normal gets status 2.
  Both have a zero count and `step_with_contacts` rejects them.

## Newton returns zero normals for deep curved overlaps

Newton's own `CollisionPipeline` returns a contact with a zero normal for some
deeply overlapping curved pairs, ellipsoid against ellipsoid for example, where
one centre lies well inside the other shape. `ShapeContacts` reproduces the same
points, so it flags those worlds with status 2 rather than pass a contact
without a normal to the solver.

## Checks

### Against known geometry and Newton's pipeline, on the CPU

The same generated kernel runs on Warp's CPU device, so these need no GPU. The
scripts are in [validation/newton-shapes](validation/newton-shapes).

`check_shapes.py`: 40 cases with known gaps, normals and points (each shape
resting 1 mm into a plane, eleven shape pairs overlapping by 1 mm, a lying
capsule, a separated box, shape-local offsets, a tilted plane), at world
offsets 0 and 1e6 m. All pass: gaps within 2e-5 m on the plane, 5e-5 m between
shapes.

`shallow.py`: random poses for all 27 pair types, compared with Newton's
`CollisionPipeline` on the same poses, keeping poses whose deepest point is
within 5 mm of touching. Results are in
[parity-shallow.csv](validation/newton-shapes/parity-shallow.csv).

- Plane against sphere, capsule, ellipsoid, cylinder and box; sphere against
  sphere, capsule, cylinder, box and cone; capsule against capsule and box; and
  box against box: gap, point and normal agree to 3e-7 or better.
- The remaining pairs, which have a curved shape solved iteratively (ellipsoid,
  cylinder, cone): gaps agree to 1.3e-6 m, points to 1.3e-4 m and normals to
  3e-3. Newton runs these at
  world positions and `ShapeContacts` in a translated frame, so the iteration
  ends at slightly different points.
- Cylinder against cone gave a different contact count in 2 of 18 poses.

### On an L4

Results: [validation/newton-shapes/l4](validation/newton-shapes/l4).

`test_newton_shapes` checks the same geometry cases on the GPU, including the
convex hull against a plane, a box and another hull, a contact at positive gap
inside the margin, capacity overflow in one world beside a clean world, and
rejected pair lists.

It then drops seven bodies about 4 mm onto a plane in 17 worlds and steps 400
times at 5 ms through `step_with_contacts`: a box with a second box stacked on
it, a sphere, a lying capsule, a cylinder, a cube hull and an ellipsoid. Solver
settings: contact Baumgarte 0.2, slop 1e-5 m, tolerances 1e-7, up to 10000
iterations, margin 0.01 m, 48 slots per world.

| Friction | Contacts per world | Max height error | Max normal speed | Max sliding-speed error | Max ADMM iterations |
|---|---|---|---|---|---|
| 0 | 19 | 2.0e-5 m | 1.6e-7 m/s | 1.6e-5 m/s | 44 |
| 0.6 | 19 | 2.0e-5 m | 1.4e-6 m/s | 3.8e-6 m/s | 452 |

No step was rejected. With friction the sliding boxes and hull stop; without it
they keep their 0.2 m/s.

Of 64 worlds with two deeply overlapping ellipsoids, 34 were flagged with
status 2 and none returned a contact without a unit normal.

The three earlier Newton tests pass unchanged after the move.

## Reproduce

```sh
uv run --locked --group modal modal run tools/modal_cuda.py --newton --output-dir build/modal-newton-shapes
build/newton-venv/bin/python .notes/validation/newton-shapes/check_shapes.py
build/newton-venv/bin/python .notes/validation/newton-shapes/shallow.py .notes/validation/newton-shapes
```

The CPU scripts need a Python environment with the pinned Newton and Warp, and
run from the repository root.

## Not done

A broad phase, contact reduction, heightfields, mesh against mesh and
hydroelastic contact, which Steel receives from Newton's full pipeline. The
[accuracy comparison](accuracy-comparison.md) has not been rerun with these
shapes.
