"""AOT wrapper around Newton's primitive and GJK/MPR narrow phase for shape pairs.

The dispatch follows Newton's narrow phase at the pinned revision: the same
analytic primitive routines for the pairs Newton handles analytically, and its
GJK/MPR multi-contact manifold for every other convex pair.
"""

import argparse
from pathlib import Path
import shutil

import warp as wp
from newton._src.core.types import MAXVAL
from newton._src.geometry.collision_core import (
    compute_bounding_sphere_from_aabb,
    compute_tight_aabb_from_support,
    convert_infinite_plane_to_cube,
    create_compute_gjk_mpr_contacts,
)
from newton._src.geometry.collision_primitive import (
    _collide_capsule_cylinder_barrel,
    _collide_plane_capsule_contacts,
    collide_capsule_capsule,
    collide_plane_box,
    collide_plane_cylinder,
    collide_plane_ellipsoid,
    collide_plane_sphere,
    collide_sphere_box,
    collide_sphere_capsule,
    collide_sphere_cylinder,
    collide_sphere_sphere,
)
from newton._src.geometry.contact_data import ContactData
from newton._src.geometry.support_function import GenericShapeData, SupportMapDataProvider, pack_mesh_ptr
from newton._src.geometry.types import GeoType

wp.set_module_options({"enable_backward": False})

# Layouts shared with shapes.cu.
SHAPE_STRIDE = 16  # size xyz, local position xyz, local quaternion xyzw, center xyz, bounds xyz
PAIR_SLOTS = 6  # Newton's analytic routines write up to 4 points and its manifolds up to 5.
LIMIT = wp.constant(MAXVAL * 0.99)


@wp.struct
class Writer:
    query: int
    counts: wp.array[wp.int32]
    status: wp.array[wp.int32]
    contacts: wp.array[wp.float64]
    origin: wp.vec3d


@wp.func
def emit(writer: Writer, distance: float, point: wp.vec3, normal: wp.vec3):
    i = writer.query
    # Newton's MPR returns a zero normal for some deeply overlapping curved
    # shapes. Report that as a failed query, not as a contact.
    if (
        not wp.isfinite(distance)
        or not wp.isfinite(point)
        or not wp.isfinite(normal)
        or wp.abs(wp.length(normal) - 1.0) > 1.0e-3
    ):
        writer.status[i] = 2
        return
    slot = writer.counts[i]
    if slot >= PAIR_SLOTS:
        writer.status[i] = 1
        return
    writer.counts[i] = slot + 1
    out = (i * PAIR_SLOTS + slot) * 7
    writer.contacts[out] = wp.float64(distance)
    for axis in range(3):
        # Queries run in a frame translated to shape B; restore it in double precision.
        writer.contacts[out + 1 + axis] = wp.float64(point[axis]) + writer.origin[axis]
        writer.contacts[out + 4 + axis] = wp.float64(normal[axis])


@wp.func
def write_contact(contact: ContactData, writer: Writer, unused: int):
    if wp.isfinite(contact.contact_distance) and contact.contact_distance > contact.gap_sum:
        return
    emit(writer, contact.contact_distance, contact.contact_point_center, wp.normalize(contact.contact_normal_a_to_b))


compute_contacts = create_compute_gjk_mpr_contacts(write_contact, use_precomputed_center=True)


@wp.func
def analytic(writer: Writer, distance: float, point: wp.vec3, normal: wp.vec3, margin: float):
    if distance < LIMIT and not (distance > margin):
        emit(writer, distance, point, normal)


@wp.func
def bounds_half(shape_type: int, scale: wp.vec3, hull: wp.vec3) -> wp.vec3:
    half = wp.vec3(0.0)
    if shape_type == GeoType.BOX or shape_type == GeoType.ELLIPSOID:
        half = scale
    elif shape_type == GeoType.SPHERE:
        half = wp.vec3(scale[0])
    elif shape_type == GeoType.CAPSULE:
        half = wp.vec3(scale[0], scale[0], scale[0] + scale[1])
    elif shape_type == GeoType.CYLINDER or shape_type == GeoType.CONE:
        half = wp.vec3(scale[0], scale[0], scale[1])
    elif shape_type == GeoType.CONVEX_MESH:
        half = hull
    return half


@wp.func
def generic(shape_type: int, scale: wp.vec3, center: wp.vec3, mesh: wp.uint64) -> GenericShapeData:
    shape = GenericShapeData()
    shape.shape_type = shape_type
    shape.scale = scale
    shape.auxiliary = wp.vec3(0.0)
    shape.center = center
    shape.shape_index = -1
    if shape_type == GeoType.CONVEX_MESH:
        shape.auxiliary = pack_mesh_ptr(mesh)
    return shape


@wp.func
def vector(data: wp.array[wp.float64], base: int) -> wp.vec3d:
    return wp.vec3d(data[base], data[base + 1], data[base + 2])


@wp.func
def rotation(data: wp.array[wp.float64], base: int) -> wp.quatd:
    return wp.quatd(data[base], data[base + 1], data[base + 2], data[base + 3])


@wp.func
def single(v: wp.vec3d) -> wp.vec3:
    return wp.vec3(float(v[0]), float(v[1]), float(v[2]))


@wp.kernel
def newton_shapes(
    pair_count: int,
    body_count: int,
    shape_type: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_mesh: wp.array[wp.uint64],
    shape_data: wp.array[wp.float64],
    pairs: wp.array[wp.int32],
    poses: wp.array[wp.float64],
    margin: float,
    counts: wp.array[wp.int32],
    status: wp.array[wp.int32],
    contacts: wp.array[wp.float64],
):
    i = wp.tid()
    world = i // pair_count
    pair = i - world * pair_count
    sa = pairs[pair * 2]
    sb = pairs[pair * 2 + 1]
    counts[i] = 0
    status[i] = 0
    for slot in range(PAIR_SLOTS * 7):
        contacts[i * PAIR_SLOTS * 7 + slot] = wp.float64(0.0)

    # Shape poses in world coordinates, in double precision.
    base_a = (world * body_count + shape_body[sa]) * 7
    base_b = (world * body_count + shape_body[sb]) * 7
    data_a = sa * SHAPE_STRIDE
    data_b = sb * SHAPE_STRIDE
    body_qa = rotation(poses, base_a + 3)
    body_qb = rotation(poses, base_b + 3)
    world_pa = vector(poses, base_a) + wp.quat_rotate(body_qa, vector(shape_data, data_a + 3))
    world_pb = vector(poses, base_b) + wp.quat_rotate(body_qb, vector(shape_data, data_b + 3))
    world_qa = wp.normalize(body_qa * rotation(shape_data, data_a + 6))
    world_qb = wp.normalize(body_qb * rotation(shape_data, data_b + 6))

    type_a = shape_type[sa]
    type_b = shape_type[sb]
    is_plane_a = type_a == GeoType.PLANE
    if is_plane_a:
        # Any point of an infinite plane represents it. Use the one beneath
        # shape B so a distant plane origin costs no single-precision digits.
        normal = wp.quat_rotate(world_qa, wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(1.0)))
        world_pa = world_pb - normal * wp.dot(world_pb - world_pa, normal)

    writer = Writer()
    writer.query = i
    writer.counts = counts
    writer.status = status
    writer.contacts = contacts
    writer.origin = world_pb

    pos_a = single(world_pa - world_pb)
    pos_b = wp.vec3(0.0)
    quat_a = wp.quat(float(world_qa[0]), float(world_qa[1]), float(world_qa[2]), float(world_qa[3]))
    quat_b = wp.quat(float(world_qb[0]), float(world_qb[1]), float(world_qb[2]), float(world_qb[3]))
    scale_a = single(vector(shape_data, data_a))
    scale_b = single(vector(shape_data, data_b))

    is_sphere_a = type_a == GeoType.SPHERE
    is_sphere_b = type_b == GeoType.SPHERE
    is_capsule_a = type_a == GeoType.CAPSULE
    is_capsule_b = type_b == GeoType.CAPSULE
    is_cylinder_b = type_b == GeoType.CYLINDER
    is_box_b = type_b == GeoType.BOX
    axis_a = wp.quat_rotate(quat_a, wp.vec3(0.0, 0.0, 1.0))
    axis_b = wp.quat_rotate(quat_b, wp.vec3(0.0, 0.0, 1.0))

    # Newton routes these pairs to GJK/MPR before its analytic chain.
    convex = (
        type_a >= GeoType.ELLIPSOID
        or type_b == GeoType.CONE
        or (is_capsule_a and type_b > GeoType.CAPSULE and not is_cylinder_b)
    )
    handled = False
    if not convex:
        if is_plane_a and is_sphere_b:
            d, p = collide_plane_sphere(axis_a, pos_a, pos_b, scale_b[0])
            analytic(writer, d, p, axis_a, margin)
            handled = True
        elif is_plane_a and type_b == GeoType.ELLIPSOID:
            d, p, n = collide_plane_ellipsoid(axis_a, pos_a, pos_b, wp.quat_to_matrix(quat_b), scale_b)
            analytic(writer, d, p, n, margin)
            handled = True
        elif is_plane_a and is_box_b:
            d4, p4, n = collide_plane_box(axis_a, pos_a, pos_b, wp.quat_to_matrix(quat_b), scale_b, margin)
            for k in range(4):
                analytic(writer, d4[k], p4[k], n, margin)
            handled = True
        elif is_sphere_a and is_sphere_b:
            d, p, n = collide_sphere_sphere(pos_a, scale_a[0], pos_b, scale_b[0])
            analytic(writer, d, p, n, margin)
            handled = True
        elif is_plane_a and is_capsule_b:
            d0, p0, d1, p1 = _collide_plane_capsule_contacts(axis_a, pos_a, pos_b, axis_b, scale_b[0], scale_b[1])
            analytic(writer, d0, p0, axis_a, margin)
            analytic(writer, d1, p1, axis_a, margin)
            handled = True
        elif is_plane_a and is_cylinder_b:
            d4, p4, n = collide_plane_cylinder(axis_a, pos_a, pos_b, axis_b, scale_b[0], scale_b[1])
            for k in range(4):
                analytic(writer, d4[k], p4[k], n, margin)
            handled = True
        elif is_sphere_a and is_capsule_b:
            d, p, n = collide_sphere_capsule(pos_a, scale_a[0], pos_b, axis_b, scale_b[0], scale_b[1])
            analytic(writer, d, p, n, margin)
            handled = True
        elif is_capsule_a and is_capsule_b:
            d2, p2, n = collide_capsule_capsule(
                pos_a, axis_a, scale_a[0], scale_a[1], pos_b, axis_b, scale_b[0], scale_b[1]
            )
            for k in range(2):
                analytic(writer, d2[k], p2[k], n, margin)
            handled = True
        elif is_sphere_a and is_cylinder_b:
            d, p, n = collide_sphere_cylinder(pos_a, scale_a[0], pos_b, axis_b, scale_b[0], scale_b[1])
            analytic(writer, d, p, n, margin)
            handled = True
        elif is_capsule_a and is_cylinder_b:
            # Exterior barrel witnesses only; other configurations use GJK/MPR.
            found, d, p, n = _collide_capsule_cylinder_barrel(
                pos_a, axis_a, scale_a[0], scale_a[1], pos_b, axis_b, scale_b[0], scale_b[1]
            )
            if found:
                analytic(writer, d, p, n, margin)
                handled = True
        elif is_sphere_a and is_box_b:
            d, p, n = collide_sphere_box(pos_a, scale_a[0], pos_b, wp.quat_to_matrix(quat_b), scale_b)
            analytic(writer, d, p, n, margin)
            handled = True
    if handled:
        return

    provider = SupportMapDataProvider()
    a = generic(type_a, scale_a, single(vector(shape_data, data_a + 10)), shape_mesh[sa])
    b = generic(type_b, scale_b, single(vector(shape_data, data_b + 10)), shape_mesh[sb])
    if is_plane_a:
        lower, upper = compute_tight_aabb_from_support(b, quat_b, pos_b, provider)
        center, radius = compute_bounding_sphere_from_aabb(lower, upper)
        radius += margin
        # Half-space test against the bounding sphere, as in Newton.
        if wp.dot(center - pos_a, axis_a) > radius:
            return
        a, pos_a = convert_infinite_plane_to_cube(a, quat_a, pos_a, pos_b, radius)
    else:
        a.bounds_half = bounds_half(type_a, scale_a, single(vector(shape_data, data_a + 13)))
        b.bounds_half = bounds_half(type_b, scale_b, single(vector(shape_data, data_b + 13)))
    compute_contacts(a, b, quat_a, quat_b, pos_a, pos_b, margin, 0, 1, 0.0, 0.0, provider, writer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wp.compile_aot_module(__name__, arch=80, module_dir=args.output, strip_hash=True)
    shutil.copyfile(args.output / "wp___main__.cu", args.output / "newton_shapes_generated.cu")
