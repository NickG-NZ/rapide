"""Passive support and oblique landing with the same foot spheres as Rapide."""

import csv
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from steel_benchmark import trials
from steel_robots import build


def min_gap(poses, feet):
    # Newton poses are link origins and xyzw rotations.
    gaps = []
    for body, x, y, z, radius in feet:
        q = poses[:, int(body) - 1].astype(float)
        center = np.array([x, y, z])
        t = 2 * np.cross(q[:, 3:6], center)
        gaps.append(q[:, 2] + z + q[:, 6] * t[:, 2] + np.cross(q[:, 3:6], t)[:, 2] - radius)
    return np.min(gaps)


def run(path, worlds, writer):
    info = path.with_suffix(".feet")
    height = float(info.read_text().splitlines()[0])
    feet = np.loadtxt(info, skiprows=1)
    model, links = build(path, worlds, feet=feet)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=False,
                                        rigid_contact_max=2 * len(feet) * worlds)
    control = model.control()
    q = model.joint_q.numpy().copy().reshape(worlds, -1)
    v = model.joint_qd.numpy().copy().reshape(worlds, -1)
    steps = 50
    for case in ("support", "landing"):
        q[:, 2] = height
        if case == "landing":
            q[:, 2] += .003 + .0002 * (np.arange(worlds) % 8)
            v[:, 0], v[:, 2] = .12, -.25
        model.joint_q.assign(q.ravel())
        model.joint_qd.assign(v.ravel())
        for iterations in (12, 32):
            print(path.stem, case, iterations, flush=True)
            solver = SolverSteel(model, iterations=iterations, enable_restitution=False, reuse_kinematics=True)
            for trial, wall, state, contacts in trials(
                model, control, solver, pipeline, .001, 10, steps, reset_after_warmup=True
            ):
                poses = state.body_q.numpy().reshape(worlds, -1, 7)[:, links]
                count = int(contacts.rigid_contact_count.numpy()[0])
                if (not np.isfinite(poses).all() or not np.isfinite(state.body_qd.numpy()).all()
                        or solver.constraint_overflow.numpy().any() or not 0 < count <= len(feet) * worlds):
                    raise RuntimeError(f"Invalid {path.stem} {case} with {count} contacts")
                writer.writerow([path.stem, case, worlds, iterations, trial, steps, wall * 1000,
                                 worlds * steps / wall, count / worlds, min_gap(poses, feet),
                                 poses[:, 0, 2].mean(dtype=float) - height, poses[:, 0, 0].mean(dtype=float)])


if __name__ == "__main__":
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    directory = Path(__file__).resolve().parent.parent / "models/robots"
    with open("feet.csv", "w") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["model", "case", "worlds", "iterations", "trial", "steps", "wall_ms",
                         "world_steps_per_second", "final_contacts", "min_gap_m", "root_dz_m", "root_x_m"])
        for name in ("g1", "anymal_c", "h1"):
            run(directory / f"{name}.txt", 4096, writer)
            output.flush()
