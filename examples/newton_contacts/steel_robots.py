"""Run the same joint-only fixtures and reset protocol as gpu_robot_benchmark."""

import argparse
import csv
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from steel_benchmark import trials


def build(path, worlds, *, feet=None, payload=False, gains=None, at_rest=False,
          armature=0., gap=.0005, friction=.6):
    scene = newton.ModelBuilder()
    links, tree, speeds = [], [], []
    origins = [wp.transform(wp.vec3(), wp.quat_identity())]
    for index, line in enumerate(path.read_text().splitlines(), 1):
        _, parent, *data = line.split()
        parent = int(parent)
        if index == 1 and parent != -1:
            base = scene.add_link()
            tree.append(scene.add_joint_fixed(-1, base))
        v = np.asarray(data, dtype=float)
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = v[4:10]
        inertia = inertia + np.triu(inertia, 1).T
        link = scene.add_link(mass=float(v[0]), com=wp.vec3(*v[1:4]), inertia=wp.mat33(inertia))
        links.append(link)
        if payload:
            attachment = wp.transform(wp.vec3(*v[10:13]), wp.quat(*v[13:17]))
            child = wp.transform(wp.vec3(), wp.quat(*v[17:21]))
            origins.append(wp.transform_multiply(
                wp.transform_multiply(origins[parent], attachment), wp.transform_inverse(child)
            ))
        if parent == -1:
            tree.append(scene.add_joint_free(child=link))
        else:
            speeds.append((len(scene.joint_qd), index))
            tree.append(scene.add_joint_revolute(
                links[parent - 1] if parent else base, link, axis=newton.Axis.Z, armature=armature,
                **({} if gains is None else dict(target_ke=gains[0], target_kd=gains[1])),
                parent_xform=wp.transform(wp.vec3(*v[10:13]), wp.quat(*v[13:17])),
                child_xform=wp.transform(wp.vec3(), wp.quat(*v[17:21])),
            ))
    if payload:
        # A 1 kg link held at both G1 wrist origins, as in robots.hpp.
        center = (origins[7].p + origins[14].p) * 0.5
        links.append(scene.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * .015)))

        def wrist_joint(wrist):
            pose = origins[wrist]
            return scene.add_joint_ball(
                links[wrist - 1], links[-1], armature=0.0,
                parent_xform=wp.transform(wp.vec3(), wp.quat_inverse(pose.q)),
                child_xform=wp.transform(pose.p - center, wp.quat_identity()),
            )

        tree.append(wrist_joint(7))
    scene.add_articulation(tree)
    if payload:
        wrist_joint(14)  # The second wrist closes the loop.
    if feet is not None:
        cfg = scene.ShapeConfig(density=0, gap=gap, mu=friction, mu_rolling=0, mu_torsional=0)
        scene.add_ground_plane(cfg=cfg)
        shapes = []
        for body, x, y, z, radius in feet:
            shape = scene.add_shape_sphere(
                links[int(body) - 1], xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()),
                radius=float(radius), cfg=cfg,
            )
            for other in shapes:
                scene.add_shape_collision_filter_pair(shape, other)
            shapes.append(shape)
    builder = newton.ModelBuilder()
    builder.replicate(scene, worlds)
    if feet is None and not payload and not at_rest:
        for w in range(worlds):
            for offset, index in speeds:
                builder.joint_qd[w * len(scene.joint_qd) + offset] = 0.12 * ((index * 3 + w % 8) % 9 - 4)
    return builder.finalize(), links


def run(path, worlds, results, poses):
    model, links = build(path, worlds)
    solver = SolverSteel(model, iterations=1, reuse_kinematics=True)
    steps = 50
    for trial, wall, state, _ in trials(model, model.control(), solver, None, 0.001, 10, steps):
        q = state.body_q.numpy().reshape(worlds, -1, 7)[:, links]
        if (not np.isfinite(q).all() or not np.isfinite(state.body_qd.numpy()).all()
                or solver.constraint_overflow.numpy().any()):
            raise RuntimeError(f"Invalid state in {path.stem}")
        repeat_error = np.abs(q.reshape(-1, 8, len(links), 7) - q[:8]).max()
        results.writerow([path.stem, worlds, trial, steps, 1000 * wall, steps * worlds / wall, repeat_error])
        if trial == 2:
            for w, bodies in enumerate(q[:8]):
                for b, pose in enumerate(bodies, 1):
                    poses.writerow([path.stem, worlds, w, b, *pose])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="Sweep the floating G1 up to 65,536 worlds")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    directory = Path(__file__).resolve().parent.parent / "models/robots"
    with open("robots.csv", "w") as output, open("poses.csv", "w") as samples:
        writer = csv.writer(output, lineterminator="\n")
        poses = csv.writer(samples, lineterminator="\n")
        writer.writerow(["model", "worlds", "trial", "steps", "wall_ms", "world_steps_per_second", "repeat_error"])
        poses.writerow(["model", "worlds", "world", "body", "x", "y", "z", "qx", "qy", "qz", "qw"])
        if args.large:
            cases = [("g1", n) for n in (4096, 8192, 16384, 32768, 65536)]
        else:
            cases = [(name, 4096) for name in ("fr3", "anymal_c", "g1_arms", "h1", "g1")]
        for name, worlds in cases:
            print(name, worlds, flush=True)
            run(directory / f"{name}.txt", worlds, writer, poses)
            output.flush()
            samples.flush()
