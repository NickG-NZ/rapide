"""Compile pinned Newton collision functions for the native CUDA prototype."""

import argparse
from pathlib import Path
import shutil

import warp as wp
from newton._src.core.types import MAXVAL
from newton._src.geometry.collision_primitive import (
    collide_plane_box,
    collide_plane_sphere,
    collide_sphere_sphere,
)

wp.set_module_options({"enable_backward": False})
Mat43 = wp.types.matrix((4, 3), wp.float32)


@wp.kernel
def newton_contacts(
    kinds: wp.array[wp.int32],
    geometry: wp.array[wp.float64],
    margin: float,
    counts: wp.array[wp.int32],
    contacts: wp.array[wp.float64],
):
    i = wp.tid()
    base = i * 16
    a = wp.vec3(float(geometry[base]), float(geometry[base + 1]), float(geometry[base + 2]))
    b = wp.vec3(float(geometry[base + 3]), float(geometry[base + 4]), float(geometry[base + 5]))
    sa = wp.vec3(float(geometry[base + 6]), float(geometry[base + 7]), float(geometry[base + 8]))
    sb = wp.vec3(float(geometry[base + 9]), float(geometry[base + 10]), float(geometry[base + 11]))
    q = wp.quat(float(geometry[base + 12]), float(geometry[base + 13]),
                float(geometry[base + 14]), float(geometry[base + 15]))
    counts[i] = 0
    # Clear inactive slots as well as the count, including on buffer reuse.
    for j in range(28):
        contacts[i * 28 + j] = wp.float64(0.0)
    distances = wp.vec4(MAXVAL)
    points = Mat43()
    normal = sa
    if kinds[i] == 0:
        d, p = collide_plane_sphere(sa, a, b, sb[0])
        distances[0] = d
        points[0] = p
    elif kinds[i] == 1:
        d, p, n = collide_sphere_sphere(a, sa[0], b, sb[0])
        distances[0] = d
        points[0] = p
        normal = n
    elif kinds[i] == 2:
        distances, points, normal = collide_plane_box(sa, a, b, wp.quat_to_matrix(q), sb, margin)
    for slot in range(4):
        if distances[slot] < wp.static(MAXVAL * 0.99) and distances[slot] <= margin:
            out = i * 28 + counts[i] * 7
            contacts[out] = wp.float64(distances[slot])
            for axis in range(3):
                contacts[out + 1 + axis] = wp.float64(points[slot, axis])
                contacts[out + 4 + axis] = wp.float64(normal[axis])
            counts[i] += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Explicit architecture permits generation on a Linux CUDA builder without
    # an attached GPU. nvcc subsequently builds the requested target architectures.
    wp.compile_aot_module(__name__, arch=80, module_dir=args.output, strip_hash=True)
    source = args.output / "wp___main__.cu"
    if not source.exists():
        raise RuntimeError("Warp AOT did not generate the expected CUDA source")
    shutil.copyfile(source, args.output / "newton_generated.cu")
