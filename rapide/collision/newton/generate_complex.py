"""AOT wrapper around Newton convex manifolds and Warp mesh BVH queries."""

import argparse
from pathlib import Path
import shutil

import warp as wp
from newton._src.geometry.collision_core import create_compute_gjk_mpr_contacts, get_triangle_shape_from_mesh
from newton._src.geometry.contact_data import ContactData
from newton._src.geometry.support_function import GenericShapeData, SupportMapDataProvider, pack_mesh_ptr
from newton._src.geometry.types import GeoType

wp.set_module_options({"enable_backward": False})


@wp.struct
class Writer:
    query: int
    capacity: int
    counts: wp.array[wp.int32]
    status: wp.array[wp.int32]
    contacts: wp.array[wp.float64]
    poses: wp.array[wp.float64]
    length_scale: wp.float64


@wp.func
def write_contact(contact: ContactData, writer: Writer, unused: int):
    i = writer.query
    d = contact.contact_distance
    if not wp.isfinite(d) or not wp.isfinite(contact.contact_point_center) or not wp.isfinite(contact.contact_normal_a_to_b):
        writer.status[i] = 2
        return
    if d > contact.gap_sum:
        return
    slot = writer.counts[i]
    if slot >= writer.capacity:
        writer.status[i] = 1
        return
    writer.counts[i] = slot + 1
    out = (i * writer.capacity + slot) * 7
    writer.contacts[out] = wp.float64(d) * writer.length_scale
    for axis in range(3):
        # Query in a translated frame; restore the origin in double precision.
        writer.contacts[out + 1 + axis] = wp.float64(contact.contact_point_center[axis]) * writer.length_scale + writer.poses[i * 14 + axis]
        writer.contacts[out + 4 + axis] = wp.float64(contact.contact_normal_a_to_b[axis])


compute_contacts = create_compute_gjk_mpr_contacts(write_contact, use_precomputed_center=True)


@wp.func
def hull(mesh_id: wp.uint64, inverse_scale: float) -> GenericShapeData:
    mesh = wp.mesh_get(mesh_id)
    shape = GenericShapeData()
    shape.shape_type = int(GeoType.CONVEX_MESH)
    shape.shape_index = -1
    shape.scale = wp.vec3(inverse_scale)
    shape.auxiliary = pack_mesh_ptr(mesh_id)
    # A convex combination of vertices gives a valid interior seed even when
    # the AABB center lies outside an asymmetric hull.
    center = wp.vec3(0.0)
    for vertex in range(mesh.points.shape[0]):
        center += mesh.points[vertex]
    shape.center = center * (inverse_scale / float(mesh.points.shape[0]))
    return shape


@wp.kernel
def newton_complex(
    mesh_a: wp.uint64,
    mesh_b: wp.uint64,
    triangle_mesh: int,
    radius_b: float,
    length_scale: wp.float64,
    poses: wp.array[wp.float64],
    margin: float,
    capacity: int,
    counts: wp.array[wp.int32],
    status: wp.array[wp.int32],
    contacts: wp.array[wp.float64],
):
    i = wp.tid()
    base = i * 14
    qa = wp.quat(float(poses[base + 3]), float(poses[base + 4]), float(poses[base + 5]), float(poses[base + 6]))
    qb = wp.quat(float(poses[base + 10]), float(poses[base + 11]), float(poses[base + 12]), float(poses[base + 13]))
    pb = wp.vec3(float((poses[base + 7] - poses[base]) / length_scale), float((poses[base + 8] - poses[base + 1]) / length_scale), float((poses[base + 9] - poses[base + 2]) / length_scale))
    inverse_scale = float(wp.float64(1.0) / length_scale)
    query_margin = margin * inverse_scale
    counts[i] = 0
    status[i] = 0
    for slot in range(capacity * 7):
        contacts[i * capacity * 7 + slot] = wp.float64(0.0)
    writer = Writer(i, capacity, counts, status, contacts, poses, length_scale)
    provider = SupportMapDataProvider()
    b = hull(mesh_b, inverse_scale)
    if triangle_mesh == 0:
        a = hull(mesh_a, inverse_scale)
        compute_contacts(a, b, qa, qb, wp.vec3(0.0), pb, query_margin, 0, 1, 0.0, 0.0, provider, writer)
    else:
        # Conservative sphere bound in mesh-local coordinates. The caller
        # computes radius_b over all hull vertices relative to its local origin.
        physical_pb = wp.vec3(float(poses[base + 7] - poses[base]), float(poses[base + 8] - poses[base + 1]), float(poses[base + 9] - poses[base + 2]))
        local_center = wp.quat_rotate_inv(qa, physical_pb)
        extent = wp.vec3(radius_b + margin)
        query = wp.mesh_query_aabb(mesh_a, local_center - extent, local_center + extent)
        face = int(0)
        while wp.mesh_query_aabb_next(query, face):
            a, pa = get_triangle_shape_from_mesh(mesh_a, wp.vec3(inverse_scale), wp.transform(wp.vec3(0.0), qa), face)
            compute_contacts(a, b, wp.quat_identity(), qb, pa, pb, query_margin, 0, 1, 0.0, 0.0, provider, writer, (face << 1) | 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wp.compile_aot_module(__name__, arch=80, module_dir=args.output, strip_hash=True)
    shutil.copyfile(args.output / "wp___main__.cu", args.output / "newton_complex_generated.cu")
