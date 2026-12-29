"""Roll out an accuracy scenario with a Newton solver (Steel, MuJoCo or Kamino).

The controller runs on the host from body poses and applies equal and opposite
body torques, exactly as the Rapide rollout does, so drive behaviour does not
depend on any solver's own joint-drive implementation.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def parse(path):
    s = {"links": [], "spheres": [], "joints": [], "worlds_data": []}
    for line in Path(path).read_text().splitlines():
        key, *v = line.split()
        if key == "link":
            s["links"].append((v[0], int(v[1]), np.array(v[2:], dtype=float)))
        elif key == "sphere":
            s["spheres"].append((int(v[0]), *map(float, v[1:])))
        elif key == "joint":
            s["joints"].append((int(v[0]), *map(float, v[1:])))
        elif key == "world":
            s["worlds_data"].append(np.array(v, dtype=float))
        elif key in ("name", "robot"):
            s[key] = v[0]
        elif key == "gravity":
            s[key] = np.array(v, dtype=float)
        else:
            s[key] = float(v[0]) if "." in v[0] or "e" in v[0] else int(v[0])
    return s


def rotate(q, v):
    """Rotate v by xyzw quaternions q, broadcasting over leading axes."""
    u = q[..., :3]
    t = 2 * np.cross(u, v)
    return v + q[..., 3:4] * t + np.cross(u, t)


def multiply(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def conjugate(q):
    return q * np.array([-1, -1, -1, 1.0])


class Controller:
    """Explicit PD on hinge angles measured from link poses, as body torques."""

    def __init__(self, s):
        j = np.array(s["joints"]).reshape(-1, 9)
        self.limit = j[:, 8]
        self.child = j[:, 0].astype(int) - 1
        self.parent = np.array([s["links"][c][1] for c in self.child]) - 1
        self.q0, self.kp, self.kd = j[:, 1], j[:, 3], j[:, 4]
        self.amp, self.freq, self.phase = j[:, 5], j[:, 6], j[:, 7]
        data = np.array([s["links"][c][2] for c in self.child]).reshape(-1, 21)
        self.child, self.parent = self.child.astype(int), self.parent.astype(int)
        self.qa, self.qb = data[:, 13:17], data[:, 17:21]
        self.ramp = s["ramp"]
        worlds = np.array(s["worlds_data"])
        self.push_body = worlds[:, 13].astype(int) - 1
        self.push_force, self.push_window = worlds[:, 14:17], worlds[:, 17:19]

    def angles(self, q, omega):
        """Hinge angle and rate from origin quaternions (W,B,4) and world angular velocity."""
        a = multiply(q[:, self.parent], self.qa)
        b = multiply(q[:, self.child], self.qb)
        r = multiply(conjugate(a), b)
        r = r * np.where(r[..., 3:4] < 0, -1, 1)
        angle = 2 * np.arctan2(r[..., 2], r[..., 3])
        axis = rotate(a, np.array([0, 0, 1.0]))
        rate = np.einsum("wjk,wjk->wj", axis, omega[:, self.child] - omega[:, self.parent])
        return angle, rate, axis

    def wrench(self, t, q, omega):
        """World-frame force and COM torque for every body, shapes (W,B,3)."""
        angle, rate, axis = self.angles(q, omega)
        gain = min(1.0, t / self.ramp) if self.ramp > 0 else 1.0
        target = self.q0 + gain * self.amp * np.sin(2 * np.pi * self.freq * t + self.phase)
        effort = np.clip(self.kp * (target - angle) - self.kd * rate, -self.limit, self.limit)
        torque = np.zeros(q.shape[:2] + (3,))
        force = np.zeros_like(torque)
        np.add.at(torque, (slice(None), self.child), effort[..., None] * axis)
        np.add.at(torque, (slice(None), self.parent), -effort[..., None] * axis)
        active = (self.push_window[:, 0] <= t) & (t < self.push_window[:, 1])
        force[np.arange(len(force)), self.push_body] += self.push_force * active[:, None]
        return force, torque


def build(s, mu_scale=1.0):
    import newton
    import warp as wp

    scene = newton.ModelBuilder()
    links, tree, hinge = [], [], {}
    for index, (_, parent, v) in enumerate(s["links"], 1):
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = v[4:10]
        inertia = inertia + np.triu(inertia, 1).T
        link = scene.add_link(mass=float(v[0]), com=wp.vec3(*v[1:4]), inertia=wp.mat33(inertia))
        links.append(link)
        if parent == -1:
            tree.append(scene.add_joint_free(child=link))
        else:
            hinge[index] = (len(scene.joint_q), len(scene.joint_qd))
            tree.append(scene.add_joint_revolute(
                links[parent - 1], link, axis=newton.Axis.Z, armature=0,
                parent_xform=wp.transform(wp.vec3(*v[10:13]), wp.quat(*v[13:17])),
                child_xform=wp.transform(wp.vec3(), wp.quat(*v[17:21])),
            ))
    scene.add_articulation(tree)
    if s["spheres"]:
        cfg = scene.ShapeConfig(density=0, gap=0.01, mu=s["mu"] * mu_scale, mu_rolling=0, mu_torsional=0,
                                restitution=0)
        scene.add_ground_plane(cfg=cfg)
        shapes = []
        for body, x, y, z, radius in s["spheres"]:
            shape = scene.add_shape_sphere(links[body - 1], xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()),
                                           radius=radius, cfg=cfg)
            for other in shapes:
                scene.add_shape_collision_filter_pair(shape, other)
            shapes.append(shape)
    builder = newton.ModelBuilder()
    builder.replicate(scene, s["worlds"])
    nq, nv = len(scene.joint_q), len(scene.joint_qd)
    for w, data in enumerate(s["worlds_data"]):
        builder.joint_q[w * nq:w * nq + 7] = data[:7]
        for index, q0, qd0, *_ in s["joints"]:
            builder.joint_q[w * nq + hinge[index][0]] = q0
            builder.joint_qd[w * nv + hinge[index][1]] = qd0
    return builder.finalize(), links


def initial_twists(s, body_q):
    """COM linear and world angular velocity of every link from the scenario's
    root twist (origin velocity, world angular velocity) and hinge rates."""
    worlds = np.array(s["worlds_data"])
    n = len(s["links"])
    v = np.zeros((len(worlds), n, 3))
    w = np.zeros_like(v)
    rates = {index: qd0 for index, _, qd0, *_ in s["joints"]}
    for i, (_, parent, data) in enumerate(s["links"]):
        if parent == -1:
            v[:, i], w[:, i] = worlds[:, 7:10], worlds[:, 10:13]
            continue
        p = parent - 1
        axis = rotate(multiply(body_q[:, p, 3:], data[13:17]), np.array([0, 0, 1.0]))
        w[:, i] = w[:, p] + rates[i + 1] * axis
        # The child origin sits on the hinge, so it moves with the parent.
        v[:, i] = v[:, p] + np.cross(w[:, p], body_q[:, i, :3] - body_q[:, p, :3])
    com = np.array([data[1:4] for _, _, data in s["links"]])
    return v + np.cross(w, rotate(body_q[..., 3:], com)), w


def make_solver(name, model, option, ground=True):
    from newton.solvers import SolverKamino, SolverMuJoCo, SolverSteel

    if name == "steel":
        return SolverSteel(model, iterations=int(option or 32), enable_restitution=False)
    if name == "mujoco":
        return SolverMuJoCo(model, use_mujoco_contacts=not ground, disable_contacts=not ground, iterations=100, ls_iterations=50,
                            cone=option or "elliptic", njmax=400, nconmax=64)
    if name == "kamino":
        if not option:
            return SolverKamino(model)
        # "tolerance/iterations", e.g. "1e-8/2000", overrides PADMM's 1e-6 and 200.
        from newton._src.solvers.kamino.config import PADMMSolverConfig

        tolerance, iterations = option.split("/")
        return SolverKamino(model, SolverKamino.Config(padmm=PADMMSolverConfig(
            primal_tolerance=float(tolerance), dual_tolerance=float(tolerance), max_iterations=int(iterations))))
    raise ValueError(name)


def run(path, solver_name, output, option=None, device=None):
    import newton
    import warp as wp

    wp.config.quiet = True
    if device:
        wp.set_device(device)
    s = parse(path)
    model, links = build(s)
    worlds, n = s["worlds"], len(links)
    # Put the scenario's twists into the model before any solver reads it:
    # reduced-coordinate solvers start from joint velocities, not body twists.
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    q = a.body_q.numpy().astype(float).reshape(worlds, -1, 7)[:, links]
    com_v, omega = initial_twists(s, q)
    twist = a.body_qd.numpy().reshape(worlds, -1, 6)
    twist[:, links, :3], twist[:, links, 3:] = com_v, omega
    a.body_qd.assign(twist.reshape(-1, 6))
    newton.eval_ik(model, a, a.joint_q, a.joint_qd)
    model.joint_qd.assign(a.joint_qd)
    solver = make_solver(solver_name, model, option, bool(s["spheres"]))
    pipeline = contacts = None
    if s["spheres"]:
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=False,
                                            rigid_contact_max=len(s["spheres"]) * worlds)
        contacts = pipeline.contacts()
    a, b = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, a)
    if solver_name == "steel":
        solver.reset(a)
    elif solver_name == "kamino":
        # Kamino's default reset zeroes velocities; keep the scenario's twists.
        solver.reset(a, config=solver.ResetConfig.preserve())
    controller = Controller(s)
    control = model.control()
    com = np.array([data[1:4] for _, _, data in s["links"]])
    frames, counts, failure, residuals = [], [], "none", []
    wrench = np.zeros((worlds, a.body_f.shape[0] // worlds, 6), dtype=np.float32)
    start = time.perf_counter()
    for k in range(s["steps"] + 1):
        pose = a.body_q.numpy().astype(float).reshape(worlds, -1, 7)[:, links]
        twist = a.body_qd.numpy().astype(float).reshape(worlds, -1, 6)[:, links]
        if not (np.isfinite(pose).all() and np.isfinite(twist).all()):
            failure = f"step {k}: nonfinite state"
            break
        if k % s["record"] == 0:
            frames.append(np.concatenate([pose, twist], axis=-1))
            counts.append(0 if contacts is None else int(contacts.rigid_contact_count.numpy()[0]))
        if k == s["steps"]:
            break
        force, torque = controller.wrench(k * s["dt"], pose[..., 3:], twist[..., 3:])
        wrench[:, links, :3], wrench[:, links, 3:] = force, torque
        a.body_f.assign(wrench.reshape(-1, 6))
        if pipeline is not None:
            pipeline.collide(a, contacts)
        solver.step(a, b, control, contacts, s["dt"])
        if solver_name == "kamino":
            # Kamino accepts its last iterate whether or not it converged.
            status = solver.status.numpy()
            residuals.append(np.stack([status["converged"], status["iterations"], status["r_p"], status["r_d"]],
                                      axis=-1).astype(float))
        a, b = b, a
    wall = time.perf_counter() - start
    np.savez_compressed(output, frames=np.array(frames), contacts=np.array(counts), dt=s["dt"], record=s["record"],
                        wall=wall, com=com, failure=failure, solver_status=np.array(residuals),
                        options=f"{solver_name} {option or 'default'}")
    return wall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("solver", choices=["steel", "mujoco", "kamino"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--option")
    parser.add_argument("--device")
    args = parser.parse_args()
    print(args.scenario.stem, args.solver, f"{run(args.scenario, args.solver, args.output, args.option, args.device):.1f}s")
