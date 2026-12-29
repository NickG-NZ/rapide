"""Paired ANYmal C solver snapshots and collision-inclusive trajectories."""

import csv
import sys
from pathlib import Path
from time import perf_counter

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel


WORLDS = 4096
ASSETS = Path(__file__).parent / "models" / "robots"


def anymal(feet):
    # Preserve the authored frames and inertia tensors in the Rapide asset.
    robot = newton.ModelBuilder()
    joints = []
    for line in (ASSETS / "anymal_c.txt").read_text().splitlines():
        _, parent, *fields = line.split()
        values = np.array(fields, dtype=float)
        xx, xy, xz, yy, yz, zz = values[4:10]
        body = robot.add_link(
            mass=float(values[0]),
            com=wp.vec3(*values[1:4]),
            inertia=wp.mat33(xx, xy, xz, xy, yy, yz, xz, yz, zz),
        )
        if int(parent) < 0:
            joint = robot.add_joint_free(child=body)
        else:
            joint = robot.add_joint_revolute(
                int(parent) - 1, body, axis=newton.Axis.Z, armature=0.0,
                parent_xform=wp.transform(wp.vec3(*values[10:13]), wp.quat(*values[13:17])),
                child_xform=wp.transform(wp.vec3(), wp.quat(*values[17:21])),
            )
        joints.append(joint)
    robot.add_articulation(joints)
    material = robot.ShapeConfig(mu=.6, density=0, gap=.0005, mu_rolling=0, mu_torsional=0)
    robot.add_ground_plane(cfg=material)
    spheres = []
    for body, x, y, z, radius in feet:
        sphere = robot.add_shape_sphere(
            int(body) - 1, radius=float(radius), cfg=material,
            xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()),
        )
        for other in spheres:
            robot.add_shape_collision_filter_pair(sphere, other)
        spheres.append(sphere)
    batch = newton.ModelBuilder()
    batch.replicate(robot, WORLDS)
    return batch.finalize()


def min_gap(pose, feet):
    links = pose[:, feet[:, 0].astype(int) - 1].astype(float)
    xyz = feet[:, 1:4]
    q = links[:, :, 3:6]
    t = 2 * np.cross(q, xyz)
    offsets = xyz + links[:, :, 6:] * t + np.cross(q, t)
    return np.min(links[:, :, 2] + offsets[:, :, 2] - feet[:, 4])


def measure(model, pipeline, feet, height, case, iterations, timings, samples, trajectory=None):
    cold = case in ("one", "four")
    steps = 2000 if trajectory else 1 if cold else 50
    solver = SolverSteel(model, iterations=iterations, reuse_kinematics=True,
                         enable_restitution=False, baumgarte=.01)
    control = model.control()
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    q = model.joint_q.numpy().copy().reshape(WORLDS, -1)
    v = np.zeros_like(model.joint_qd.numpy()).reshape(WORLDS, -1)
    q[:, 2] = height
    if case == "landing":
        q[:, 2] += .003 + .0002 * (np.arange(WORLDS) % 8)
        v[:, 0] = .12
        v[:, 2] = -.25

    def reset():
        a = states[0]
        a.joint_q.assign(q.ravel())
        a.joint_qd.assign(v.ravel())
        newton.eval_fk(model, a.joint_q, a.joint_qd, a)
        solver.reset(a)
        if cold:
            pipeline.collide(a, contacts)
        wp.synchronize()

    def step(i):
        if not cold:
            pipeline.collide(states[i], contacts)
        solver.step(states[i], states[1 - i], control, contacts, .001)

    reset()
    step(0)
    if not cold:
        step(1)
    wp.synchronize()
    graphs = []
    for index in range(1 if cold else 2):
        with wp.ScopedCapture() as capture:
            step(index)
        graphs.append(capture.graph)
    for trial in range(-5 if cold else -1, 1 if trajectory else 21 if cold else 5):
        reset()
        start = perf_counter()
        total = 0.
        for k in range(50 if trajectory and trial < 0 else steps):
            begin = perf_counter() if trajectory else start
            wp.capture_launch(graphs[k % 2])
            wp.synchronize()
            if trajectory and trial >= 0:
                elapsed = (perf_counter() - begin) * 1000
                total += elapsed
                count = ""
                if k == 0 or (k + 1) % 100 == 0:
                    count = int(contacts.rigid_contact_count.numpy()[0]) / WORLDS
                    if solver.constraint_overflow.numpy().any():
                        raise RuntimeError(f"{case} overflow on step {k + 1}")
                trajectory.writerow([case, f"steel{iterations}", k+1, elapsed,
                                     count, iterations, "", ""])
        ms = (total if trajectory else (perf_counter() - start) * 1000) / steps
        if trial < 0:
            continue
        out = states[steps % 2]
        pose = out.body_q.numpy().reshape(WORLDS, -1, 7)
        twist = out.body_qd.numpy().reshape(WORLDS, -1, 6)
        count = int(contacts.rigid_contact_count.numpy()[0])
        if ((not trajectory and count != len(feet) * WORLDS) or solver.constraint_overflow.numpy().any()
                or not np.isfinite(pose).all() or not np.isfinite(twist).all()):
            raise RuntimeError(f"{case} failed validation with {count} contacts")
        label = f"steel{iterations}"
        timings.writerow([case, label, trial, steps, ms, count / WORLDS,
                          iterations, min_gap(pose, feet)])
        if trial == 0:
            for w in range(8):
                for b in range(pose.shape[1]):
                    samples.writerow([case, label, w, b + 1, *pose[w, b], *twist[w, b]])


def main():
    long = sys.argv[1:] == ["--long"]
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    path = ASSETS / "anymal_c.feet"
    height = float(path.read_text().splitlines()[0])
    with open("steel.csv", "w") as results, open("steel-state.csv", "w") as states:
        timings = csv.writer(results, lineterminator="\n")
        samples = csv.writer(states, lineterminator="\n")
        timings.writerow("case,solver,trial,steps,ms_per_step,contacts,iterations,min_gap_m".split(","))
        samples.writerow("case,solver,world,body,x,y,z,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz".split(","))
        if long:
            trajectory_file = open("steel-trajectory.csv", "w")
            trajectory = csv.writer(trajectory_file, lineterminator="\n")
            trajectory.writerow("case,solver,step,ms,contacts,iterations,peak_sweeps,max_residual".split(","))
        else:
            trajectory = None
        workloads = [(4, ["support", "landing"])] if long else [
            (1, ["one"]), (4, ["four", "support", "landing"])]
        for n, cases in workloads:
            feet = np.loadtxt(path, skiprows=1)[:n]
            model = anymal(feet)
            pipeline = newton.CollisionPipeline(
                model, broad_phase="explicit", reduce_contacts=False,
                rigid_contact_max=2 * WORLDS * n,
            )
            for case in cases:
                for budget in ([12] if long else [4, 12, 32, 64, 128]):
                    print(case, budget, flush=True)
                    measure(model, pipeline, feet, height, case, budget, timings, samples, trajectory)
        if long:
            trajectory_file.close()


if __name__ == "__main__":
    main()
