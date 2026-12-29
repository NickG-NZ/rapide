"""Regenerate the robot dynamics and foot-contact benchmark fixtures with Python and NumPy."""

import argparse
from collections import defaultdict
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np


REVISION = "aec0b5b63528862ffb39235b5c6784d0d2f66ef4"
BASE = f"https://raw.githubusercontent.com/newton-physics/newton-assets/{REVISION}"
OUTPUT = Path(__file__).resolve().parents[1] / "examples/models/robots"
# Name, asset, URDF, floating base.
ROBOTS = [
    ("fr3", "franka_emika_panda", "fr3", False),
    ("anymal_c", "anybotics_anymal_c", "anymal", True),
    ("g1_arms", "unitree_g1", "g1_dual_arm", False),
    ("h1", "unitree_h1", "h1", True),
    ("g1", "unitree_g1", "g1_23dof", True),
]


def origin(node):
    T = np.eye(4)
    xyz = node.find("origin")
    if xyz is not None:
        T[:3, 3] = np.fromstring(xyz.get("xyz", "0 0 0"), sep=" ")
        angles = np.fromstring(xyz.get("rpy", "0 0 0"), sep=" ")
        for axis, angle in zip(np.eye(3), angles, strict=True):
            T[:3, :3] = rotation(axis, angle) @ T[:3, :3]
    return T


def rotation(axis, angle):
    cross = np.cross(np.eye(3), axis)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def quaternion(R):
    # The symmetric matrix is 4*q*q.T in xyzw order.
    trace = np.trace(R)
    Q = np.empty((4, 4))
    Q[:3, :3] = R + R.T + (1 - trace) * np.eye(3)
    Q[3, 3] = 1 + trace
    skew = R - R.T
    Q[:3, 3] = Q[3, :3] = (skew[2, 1], skew[0, 2], skew[1, 0])
    i = np.argmax(np.diag(Q))
    return Q[i] / (2 * np.sqrt(Q[i, i]))


def convert(source, floating):
    robot = ET.fromstring(source)
    links = {l.get("name"): l for l in robot.findall("link")}
    children = defaultdict(list)
    roots = set(links)
    for joint in robot.findall("joint"):
        child = joint.find("child").get("link")
        roots.remove(child)
        children[joint.find("parent").get("link")].append((joint, child))
    root, = roots
    records, feet, shapes = [], [], []
    meshes = 0
    poses = [np.eye(4)]

    def group(name, parent, frame, basis):
        parts, edges, spheres, solids = [], [], [], []

        def collect(link, T):
            nonlocal meshes
            for shape in links[link].findall("collision"):
                pose = T @ origin(shape)
                kind, = shape.find("geometry")
                if kind.tag == "sphere":
                    size = [float(kind.get("radius")), 0, 0]
                elif kind.tag == "cylinder":
                    size = [float(kind.get("radius")), float(kind.get("length")) / 2, 0]
                elif kind.tag == "box":
                    size = np.fromstring(kind.get("size"), sep=" ") / 2
                else:
                    meshes += 1
                    continue
                # URDFs mark sensor frames with millimetre spheres.
                if max(size) > .002:
                    solids.append((kind.tag, *pose[:3, 3], *quaternion(pose[:3, :3]), *size))
            if link.endswith(("_FOOT", "_ankle_roll_link", "_ankle_link")):
                for shape in links[link].findall("collision"):
                    pose = T @ origin(shape)
                    sphere = shape.find("geometry/sphere")
                    box = shape.find("geometry/box")
                    if sphere is not None:
                        spheres.append((pose[:3, 3], float(sphere.get("radius"))))
                    elif box is not None:
                        # H1 has a single narrow sole box. Approximate its four
                        # bottom corners by 5 mm spheres tangent to the sole.
                        x, y, z = np.fromstring(box.get("size"), sep=" ") / 2
                        for dx in (-x, x):
                            for dy in (-y, y):
                                center = pose @ [dx, dy, .005 - z, 1]
                                spheres.append((center[:3], .005))
            inertial = links[link].find("inertial")
            if inertial is not None:
                mass = float(inertial.find("mass").get("value"))
                pose = T @ origin(inertial)
                R = pose[:3, :3]
                tensor = inertial.find("inertia")
                I = np.array([[float(tensor.get("i" + "".join(sorted((a, b)))))
                               for a in "xyz"] for b in "xyz"])
                parts.append((mass, pose[:3, 3], R @ I @ R.T))
            for joint, child in children[link]:
                attachment = T @ origin(joint)
                if joint.get("type") == "fixed":
                    collect(child, attachment)
                elif joint.get("type") in ("revolute", "continuous"):
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    axis /= np.linalg.norm(axis)
                    x = np.cross(np.eye(3)[np.argmin(abs(axis))], axis)
                    x /= np.linalg.norm(x)
                    axes = np.column_stack((x, np.cross(axis, x), axis))
                    # Bake a bent elbow into the FR3's zero configuration.
                    if joint.get("name") == "fr3_joint4":
                        attachment[:3, :3] = attachment[:3, :3] @ rotation(axis, -1.5)
                    edges.append((child, attachment, axes))
                else:
                    raise ValueError(joint.get("type"))

        collect(name, np.eye(4))
        if name == root and not floating:
            index = 0  # Weld the entire base group to the world.
        else:
            mass = sum(m for m, _, _ in parts)
            com = sum(m * c for m, c, _ in parts) / mass
            inertia = np.zeros((3, 3))
            for m, c, I in parts:
                d = c - com
                inertia += I + m * ((d @ d) * np.eye(3) - np.outer(d, d))
            np.linalg.cholesky(inertia)
            data = [mass, *com, *inertia[np.triu_indices(3)], *frame[:3, 3],
                    *quaternion(frame[:3, :3] @ basis), *quaternion(basis)]
            records.append(f"{name} {parent} " + " ".join(f"{x:.15g}" for x in data))
            index = len(records)
            poses.append(poses[max(0, parent)] @ frame)
            shapes.extend((index, *solid) for solid in solids)
            for center, radius in spheres:
                sole = (poses[index] @ [*center, 1])[2] - radius
                feet.append((index, *center, radius, sole))
        for child, attachment, axes in edges:
            group(child, index, attachment, axes)

    group(root, -1, np.eye(4), np.eye(3))
    # Mesh collision geometry is not exported, so such a robot has no shape file.
    return "\n".join(records) + "\n", feet, [] if meshes else shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local checkout of the pinned newton-assets revision")
    args = parser.parse_args()

    def read(path):
        if args.source:
            return (args.source / path).read_text()
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=60) as response:
            return response.read().decode()

    OUTPUT.mkdir(exist_ok=True, parents=True)
    for name, asset, stem, floating in ROBOTS:
        uri = f"{asset}/urdf/{stem}.urdf"
        dynamics, feet, shapes = convert(read(uri), floating)
        (OUTPUT / f"{name}.txt").write_text(dynamics)
        if floating and shapes:
            # Link index, shape, then its pose in the link frame and its size.
            (OUTPUT / f"{name}.shapes").write_text("".join(
                f"{row[0]} {row[1]} " + " ".join(f"{v:.15g}" for v in row[2:]) + "\n"
                for row in shapes))
        if floating:
            # Initial root height, then link index, local center and radius.
            lines = [f"{-min(row[-1] for row in feet):.15g}"]
            lines.extend(" ".join(f"{v:.15g}" for v in row[:-1]) for row in feet)
            (OUTPUT / f"{name}.feet").write_text("\n".join(lines) + "\n")
        license_text = read(f"{asset}/LICENSE").splitlines()
        (OUTPUT / f"{asset}.LICENSE").write_text("\n".join(s.rstrip() for s in license_text).strip() + "\n")


if __name__ == "__main__":
    main()
