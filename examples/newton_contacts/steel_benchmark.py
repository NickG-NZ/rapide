"""Steel reference for benchmark.cpp using Steel 0.4.0 and its pinned Newton fork."""

import argparse
import csv
import time

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel


def build(worlds, mu):
    scene = newton.ModelBuilder()
    floor = newton.Mesh(
        [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)],
        [0, 1, 2, 0, 2, 3],
        compute_inertia=False,
    )
    cube = newton.Mesh(
        [tuple(0.5 if i & bit else -0.5 for bit in (1, 2, 4)) for i in range(8)],
        [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
        compute_inertia=False,
    )
    cfg = scene.ShapeConfig(density=0, gap=0.005, mu=mu, mu_rolling=0, mu_torsional=0)
    scene.add_shape_mesh(-1, mesh=floor, cfg=cfg)
    box = scene.add_body(mass=1, inertia=wp.mat33(np.eye(3) / 6))
    scene.add_shape_convex_hull(box, mesh=cube, cfg=cfg)
    builder = newton.ModelBuilder()
    builder.replicate(scene, worlds)
    for w in range(worlds):
        builder.joint_q[7 * w + 2] = 0.6 + 0.001 * (w % 17)
        builder.joint_qd[6 * w] = 0.2
    return builder.finalize()


def mount():
    vector = np.array([0.7, -0.2, 0.3])
    angle = np.linalg.norm(vector)
    axis = vector / angle
    rotation = wp.quat_from_axis_angle(wp.vec3(*axis), float(angle))
    return wp.transform((0.2, -0.3, 0.7), rotation)


def four_bar(worlds):
    """Match examples/models/four_bar.hpp and gpu_joint_benchmark.cpp."""
    scene = newton.ModelBuilder()
    base = scene.add_link()
    crank, coupler, follower = [
        scene.add_link(mass=m, inertia=wp.mat33(np.diag(inertia)))
        for m, inertia in [(1, [0.01, 1 / 12, 1 / 12]), (2, [0.02, 2 / 3, 2 / 3]), (1, [0.01, 1 / 12, 1 / 12])]
    ]

    def hinge(parent, child, p, c):
        return scene.add_joint_revolute(
            parent,
            child,
            axis=newton.Axis.Z,
            armature=0,
            parent_xform=wp.transform((p, 0, 0), wp.quat_identity()),
            child_xform=wp.transform((c, 0, 0), wp.quat_identity()),
        )

    scene.add_articulation(
        [
            scene.add_joint_fixed(-1, base, parent_xform=mount()),
            hinge(base, crank, 0, -0.5),
            hinge(crank, coupler, 0.5, -1),
            hinge(coupler, follower, 1, 0.5),
        ]
    )
    # The fourth hinge lies outside the tree and closes the loop.
    hinge(base, follower, 2, -0.5)
    builder = newton.ModelBuilder()
    builder.replicate(scene, worlds)
    stride = len(builder.joint_q) // worlds
    for w in range(worlds):
        angle = 0.5 + 0.003 * (w % 129)
        for j, q in enumerate((angle, -angle, angle)):
            builder.joint_q[stride * w + j] = q
    model = builder.finalize()
    control = model.control()
    force = np.zeros_like(control.joint_f.numpy())
    force.reshape(worlds, -1)[:, 0] = 0.2 + 0.01 * (np.arange(worlds) % 129)
    control.joint_f.assign(force)
    return model, control


def check_loop(poses, steps):
    # Compute both endpoints in the mount frame, then compare the crank with
    # the one-DOF symplectic Euler solution for this parallelogram.
    q = poses.astype(float).reshape(-1, 4, 7)
    rotation = np.asarray(wp.quat_to_matrix(mount().q)).reshape(3, 3)
    p = (q[:, :, :3] - [0.2, -0.3, 0.7]) @ rotation
    x, y, z, w = q[:, 3, 3:].T
    axis = np.column_stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)))
    gap = np.linalg.norm(p[:, 3] - 0.5 * (axis @ rotation) - [2, 0, 0], axis=1)
    i = np.arange(len(q)) % 129
    theta = 0.5 + 0.003 * i
    omega = np.zeros_like(theta)
    gx, gy, _ = np.array([0, 0, -9.81]) @ rotation
    for _ in range(steps):
        torque = 0.2 + 0.01 * i + 3 * (gy * np.cos(theta) - gx * np.sin(theta))
        omega += 0.001 * torque / (8 / 3)
        theta += 0.001 * omega
    error = np.abs(np.arctan2(p[:, 1, 1], p[:, 1, 0]) - theta)
    return gap.max(), error.max()


def trials(model, control, solver, pipeline, dt, warmup, steps, *, reset_after_warmup=False, body_forces=None):
    contacts = pipeline.contacts() if pipeline is not None else None
    a, b = model.state(), model.state()
    if body_forces is not None:
        # Constant world-frame wrenches at body COMs, resident for both graphs.
        for state in (a, b):
            state.body_f.assign(body_forces)
    assert warmup % 2 == steps % 2 == 0

    def step(src, dst):
        if pipeline is not None:
            pipeline.collide(src, contacts)
        solver.step(src, dst, control, contacts, dt)

    def reset():
        a.joint_q.assign(model.joint_q)
        a.joint_qd.assign(model.joint_qd)
        newton.eval_fk(model, a.joint_q, a.joint_qd, a)
        solver.reset(a)

    reset()
    step(a, b)
    step(b, a)
    wp.synchronize()
    graphs = []
    for src, dst in ((a, b), (b, a)):
        with wp.ScopedCapture() as capture:
            step(src, dst)
        graphs.append(capture.graph)

    for trial in range(3):
        reset()
        for i in range(warmup):
            wp.capture_launch(graphs[i % 2])
        wp.synchronize()
        if pipeline is None or reset_after_warmup:
            reset()  # Rapide resets after four-bar warmup.
            wp.synchronize()
        start = time.perf_counter()
        for i in range(steps):
            wp.capture_launch(graphs[i % 2])
            wp.synchronize()
        wall = time.perf_counter() - start
        yield trial, wall, a, contacts


def run_loop(worlds, writer):
    model, control = four_bar(worlds)
    solver = SolverSteel(
        model, iterations=1, closure_direct_factor="sparse", closure_direct_eps=1e-4, reuse_kinematics=True
    )
    dt, warmup, steps = 0.001, 10, 50
    for trial, wall, a, _ in trials(model, control, solver, None, dt, warmup, steps):
        gap, error = check_loop(a.body_q.numpy(), steps)
        passed = (
            gap < 1e-4
            and error < 1e-4
            and np.isfinite(a.body_qd.numpy()).all()
            and not solver.constraint_overflow.numpy().any()
        )
        writer.writerow([worlds, trial, warmup, steps, dt, wall * 1000, worlds * steps / wall, gap, error, passed])


def run(worlds, mu, iterations, writer):
    model = build(worlds, mu)
    control = model.control()
    solver = SolverSteel(
        model, iterations=iterations, free_body_constraint_max=96, enable_restitution=False, reuse_kinematics=True
    )
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        reduce_contacts=False,
        rigid_contact_max=32 * worlds,
    )
    dt, warmup, steps = 0.005, 20, 200
    for trial, wall, a, contacts in trials(model, control, solver, pipeline, dt, warmup, steps):
        q, v = a.body_q.numpy(), a.body_qd.numpy()
        height = np.max(np.abs(q[:, 2] - 0.5))
        normal = np.max(np.abs(v[:, 2]))
        slide = np.max(np.abs(v[:, 0] - (0 if mu else 0.2)))
        passed = (
            np.all(np.isfinite(q))
            and np.all(np.isfinite(v))
            and not solver.constraint_overflow.numpy().any()
            and height < 3e-4
            and normal < 2e-4
            and slide < 2e-4
        )
        writer.writerow(
            [
                worlds,
                mu,
                iterations,
                trial,
                warmup,
                steps,
                dt,
                wall * 1000,
                worlds * steps / wall,
                contacts.rigid_contact_count.numpy()[0] / worlds,
                height,
                normal,
                slide,
                passed,
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true", help="Run the four-bar world-count sweep only")
    args = parser.parse_args()
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    with open("four-bar.csv", "w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "worlds",
                "trial",
                "warmup_steps",
                "measured_steps",
                "dt",
                "wall_ms",
                "world_steps_per_second",
                "max_gap",
                "max_angle_error",
                "passed",
            ]
        )
        for worlds in ([4096, 8192, 16384, 32768, 65536] if args.large else [4096]):
            print(f"Four-bar {worlds}", flush=True)
            run_loop(worlds, writer)
    if args.large:
        raise SystemExit(0)
    with open("steel.csv", "w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "worlds",
                "mu",
                "iterations",
                "trial",
                "warmup_steps",
                "measured_steps",
                "dt",
                "wall_ms",
                "world_steps_per_second",
                "last_mean_contacts",
                "max_height_error",
                "max_normal_speed",
                "max_slide_error",
                "passed",
            ]
        )
        for friction in (0.0, 0.6):
            for iterations in (12, 32):
                run(4096, friction, iterations, writer)
