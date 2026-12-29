"""Run the same C++ ANYmal controller with Newton Steel or MuJoCo Warp."""
import ctypes as ct
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time

import newton
import numpy as np
import warp as wp

from steel_robots import build


def contact_solver(engine, m, n):
    steel = engine.startswith("steel")
    if steel:
        from newton.solvers import SolverSteel
        solver = SolverSteel(m, iterations=int(engine[5:]), reuse_kinematics=True,
                             enable_restitution=False, baumgarte=.2, drive_mode="augmented")
    else:
        from newton.solvers import SolverMuJoCo
        print("MuJoCo Warp", version("mujoco-warp"), "MuJoCo", version("mujoco-core"), flush=True)
        count = int(engine[3:])
        solver = SolverMuJoCo(m, use_mujoco_cpu=False, use_mujoco_contacts=False,
                              iterations=count, ls_iterations=min(50, count),
                              cone="elliptic", njmax=64, nconmax=8)
    pipe = newton.CollisionPipeline(m, broad_phase="explicit", reduce_contacts=False,
                                    rigid_contact_max=8 * n)
    contacts = pipe.contacts()
    return solver, pipe, contacts


def setup(engine, n, stance, height):
    root = Path(__file__).resolve().parents[1] / "models/robots"
    feet = np.loadtxt(root / "anymal_c.feet", skiprows=1)
    m, links = build(root / "anymal_c.txt", n, feet=feet, at_rest=True,
                     gains=(150., 5.), armature=.06, gap=.0025, friction=.75)
    assert links == list(range(13)) and m.body_count == n * 13
    q = m.joint_q.numpy().copy().reshape(n, 19)
    q[:, 2] = height
    q[:, 7:] = stance
    m.joint_q.assign(q.ravel())
    control = m.control()
    targets = control.joint_target_q.numpy().copy().reshape(n, -1)
    targets[:, -12:] = stance
    control.joint_target_q.assign(targets.ravel())
    for arr, val in ((m.joint_armature, .06), (m.joint_target_ke, 150.), (m.joint_target_kd, 5.)):
        assert np.allclose(arr.numpy().reshape(n, -1)[:, -12:], val)
    steel = engine.startswith("steel")
    solver, pipe, contacts = contact_solver(engine, m, n)
    a, b = m.state(), m.state()

    def reset():
        a.joint_q.assign(m.joint_q)
        a.joint_qd.assign(m.joint_qd)
        newton.eval_fk(m, a.joint_q, a.joint_qd, a)
        if steel:
            solver.reset(a)

    def step(src, dst):
        pipe.collide(src, contacts)
        solver.step(src, dst, control, contacts, .001)

    reset()
    step(a, b)
    step(b, a)
    wp.synchronize()
    graphs = []
    for src, dst in ((a, b), (b, a)):
        with wp.ScopedCapture() as capture:
            step(src, dst)
        graphs.append(capture.graph)
    reset()
    wp.synchronize()
    # Captured kernels still need the original device allocations.
    return a, b, control, solver, graphs, (m, pipe, contacts)


def run(engine, n, steps):
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    policy = ct.CDLL("build/Release/libwalk_policy.so")
    policy.init_walk.argtypes = [ct.c_int, ct.c_void_p]
    policy.init_walk.restype = ct.c_double
    policy.observe_walk.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                    ct.c_double, ct.c_double]
    stance = np.empty(12, dtype=np.float32)
    height = policy.init_walk(n, stance.ctypes.data)
    a, b, control, solver, graphs, keepalive = setup(engine, n, stance, height)
    steel = engine.startswith("steel")
    targets = control.joint_target_q.numpy().copy().reshape(n, -1)
    out = np.empty((n, 12), dtype=np.float32)

    profile = "WALK_PROFILE" in os.environ
    geometry = "WALK_GEOMETRY" in os.environ
    read = upload = 0.

    def observe(k, update):
        nonlocal read, upload
        if profile:
            start = time.perf_counter()
        state = b if k % 2 else a
        pose = np.ascontiguousarray(state.body_q.numpy(), dtype=np.float32)
        twist = np.ascontiguousarray(state.body_qd.numpy(), dtype=np.float32)
        if profile and update:
            read += time.perf_counter() - start
        assert pose.size == n * 13 * 7 and twist.size == n * 13 * 6
        if policy.observe_walk(k, pose.ctypes.data, twist.ctypes.data,
                               out.ctypes.data if update else None, physics, controller):
            raise ValueError(f"Bad state at step {k}")
        if update:
            if profile:
                start = time.perf_counter()
            targets[:, -12:] = out
            control.joint_target_q.assign(targets.ravel())
            wp.synchronize()
            if profile:
                upload += time.perf_counter() - start
        elif profile:
            print("transfer", k, read, upload, sep=",", flush=True)

    physics = controller = 0.
    for k in range(steps):
        if k % 20 == 0:
            t = time.perf_counter()
            observe(k, True)
            controller += time.perf_counter() - t
        t = time.perf_counter()
        wp.capture_launch(graphs[k % 2])
        wp.synchronize()
        physics += time.perf_counter() - t
        if geometry or (k + 1) % 100 == 0:
            if steel and solver.constraint_overflow.numpy().any():
                raise RuntimeError("Steel overflow")
            observe(k + 1, False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
