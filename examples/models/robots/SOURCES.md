# Dynamics fixtures

These files are modified extracts of the URDFs in
[Newton Assets, revision aec0b5b](https://github.com/newton-physics/newton-assets/tree/aec0b5b63528862ffb39235b5c6784d0d2f66ef4).
Each license is included alongside the data.

| Fixture | Upstream path | License | Base |
| --- | --- | --- | --- |
| fr3 | franka_emika_panda/urdf/fr3.urdf | [Franka](franka_emika_panda.LICENSE) | Fixed |
| anymal_c | anybotics_anymal_c/urdf/anymal.urdf | [ANYbotics](anybotics_anymal_c.LICENSE) | Floating |
| g1_arms | unitree_g1/urdf/g1_dual_arm.urdf | [Unitree](unitree_g1.LICENSE) | Fixed |
| h1 | unitree_h1/urdf/h1.urdf | [Unitree](unitree_h1.LICENSE) | Floating |
| g1 | unitree_g1/urdf/g1_23dof.urdf | [Unitree](unitree_g1.LICENSE) | Floating |

Regenerate from the repository root with
`uv run --locked --group viewer python tools/assets/convert_robot_assets.py`.
Use `--source <checkout>` to read a local copy of the pinned revision.

Each line of a dynamics `.txt` file represents one moving body in parent-first order, in SI units.
The fields are the link name, parent index, mass, center of mass xyz,
COM inertia xx xy xz yy yz zz, parent attachment xyz, and parent and
child attachment quaternions in xyzw order. Body numbers start at 1.
Parent 0 is world and −1 marks a floating root. Each hinge rotates
about the attachment's local Z axis at the child origin.

The converter merges fixed links using rotated inertias and the parallel
axis theorem. It omits the stationary base of a fixed robot and places
FR3 joint 4 at −1.5 radians. Meshes, limits, drives, damping, friction
and collision geometry are excluded from these passive joint benchmarks.
The shared payload and inline-four examples are defined in
[robots.hpp](../robots.hpp).

The separate `.feet` fixtures start with the floating-root height that
places the lowest sole point on a horizontal plane. Subsequent lines give
a body index, sphere center in that link frame and radius in metres. G1
uses all four URDF spheres per foot. ANYmal C uses one URDF sphere per
foot, transformed into the shank frame during fixed-link aggregation.
H1 uses four 5 mm spheres tangent to the bottom corners of each URDF sole
box. Both benchmark engines use the same points and omit other shapes.

The `.shapes` fixtures list every primitive URDF collision shape of a
floating robot whose collision geometry has no meshes. Each line gives a
body index, the shape, its position and xyzw quaternion in that link
frame, and its size: sphere radius; cylinder radius and half-height
about local Z; box half-extents. Sensor markers of 2 mm or less are
omitted.
