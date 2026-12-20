"""Newton VBD with either its own rigid solver or Steel and staggered feedback."""

import sys
import time

import newton as nt
import numpy as np
import warp as wp
from cases import (
    CLEARANCE,
    DENSITY,
    DRAG,
    HALF,
    JAW_MASS,
    OUT,
    SKIN,
    K,
    X,
    key,
    newton_cases,
    schedule,
    strip,
)
from newton.solvers import SolverSteel, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupledProxy as Proxy


def setup(method, mu, refine):
    full = "surface" in method
    steel = "steel" in method
    it = 40 if "iter" in method else 10
    ke = 2000.0
    b = nt.ModelBuilder(gravity=(0, 0, 0))
    shapes = []
    sign = np.array([1.0, -1.0])
    for j, s in enumerate(sign):
        pos = wp.transform(
            wp.vec3(X, 0, s * (HALF[2] + SKIN + CLEARANCE)), wp.quat_identity()
        )
        body = b.add_link(xform=pos)
        cfg = b.ShapeConfig(
            density=float(JAW_MASS / (8 * np.prod(HALF))),
            ke=ke,
            kd=0.0,
            mu=mu,
            restitution=0.0,
        )
        shapes.append(b.add_shape_box(body=body, hx=0.015, hy=0.025, hz=0.005, cfg=cfg))
        joint = b.add_joint_prismatic(
            -1, body, parent_xform=pos, axis=nt.Axis.Z, armature=0.0
        )
        b.add_articulation([joint])
    b.add_shape_collision_filter_pair(*shapes)
    rest, faces, edges = strip(refine)
    b.add_cloth_mesh(
        pos=wp.vec3(),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        scale=1.0,
        vertices=rest,
        indices=faces.flatten(),
        density=DENSITY,
        particle_radius=SKIN,
        tri_ke=0.0,
        tri_ka=0.0,
        tri_kd=0.0,
        edge_ke=0.0,
        edge_kd=0.0,
    )
    for i, j in edges:
        b.add_spring(int(i), int(j), K, 0.0, control=0.0)
    pins = np.flatnonzero(rest[:, 0] == 0)
    for i in pins:
        b.particle_mass[i] = 0.0
        b.particle_flags[i] = 0
    b.color()
    m = b.finalize(device="cpu")
    nt.eval_fk(m, m.joint_q, m.joint_qd, m)
    np.testing.assert_allclose(m.body_mass.numpy(), JAW_MASS, rtol=1e-5)
    masses = np.bincount(faces.ravel()) * DENSITY * (0.01 / refine) ** 2 / 6
    masses[pins] = 0
    np.testing.assert_allclose(m.particle_mass.numpy(), masses, rtol=1e-5, atol=1e-11)
    m.soft_contact_ke = ke
    m.soft_contact_kd = 0.0
    m.soft_contact_mu = mu
    m.particle_mu = mu

    def pipe(model):
        return nt.CollisionPipeline(
            model,
            soft_contact_gap=0.0005,
            enable_rigid_soft_full_surface_contact=full,
            reduce_contacts=False,
        )

    def vbd(model):
        return SolverVBD(
            model,
            iterations=it,
            friction_epsilon=0.001 if "sharp" in method else 0.01,
            particle_enable_tile_solve=False,
        )

    if steel:
        solver = Proxy(
            m,
            [
                Proxy.Entry("steel", SolverSteel, bodies=[0, 1], joints=[0, 1]),
                Proxy.Entry("strip", vbd, particles=list(range(len(rest)))),
            ],
            Proxy.Config(
                proxies=[
                    Proxy.Proxy(
                        "steel",
                        "strip",
                        bodies=[0, 1],
                        mode="staggered",
                        collision_pipeline=pipe,
                    )
                ]
            ),
        )
        contacts = None
    else:
        solver = vbd(m)
        pipeline = pipe(m)
        contacts = pipeline.contacts()
    a, c = m.state(), m.state()
    nt.eval_fk(m, m.joint_q, m.joint_qd, a)
    ctrl = m.control()
    np.testing.assert_allclose(
        a.body_q.numpy()[:, 2], sign * (HALF[2] + SKIN + CLEARANCE), atol=1e-7
    )
    return m, solver, a, c, ctrl, (None if steel else pipeline), contacts, pins


def run(method, load, speed, hz=1000, mu=0.5, refine=1):
    name = key(method, load, speed, hz, mu, refine)
    _m, solver, a, c, ctrl, pipeline, contacts, pins = setup(method, mu, refine)
    sign = np.array([1.0, -1.0])
    history = []
    trajectory = schedule(hz, speed, load)
    for i, (t, dist, cmd) in enumerate(trajectory):
        a.clear_forces()
        # Place the kinematic edge at the end-of-step target before solving.
        a.particle_q.numpy()[pins, 0] = -dist
        ctrl.joint_f.numpy()[:] = -sign * cmd - DRAG * a.body_qd.numpy()[:, 2]
        start = time.perf_counter()
        if contacts is not None:
            pipeline.collide(a, contacts)
        solver.step(a, c, ctrl, contacts, 1 / hz)
        elapsed = time.perf_counter() - start
        a, c = c, a
        pose = a.body_q.numpy()
        vel = a.body_qd.numpy()
        x = a.particle_q.numpy()
        np.testing.assert_allclose(x[pins, 0], -dist, atol=1e-7)
        row = np.r_[
            t,
            dist,
            cmd,
            pose.ravel(),
            vel.ravel(),
            x.ravel(),
            a.particle_qd.numpy().ravel(),
            elapsed,
        ]
        history.append(row)
        if i in (19, 49, 119, len(trajectory) - 1):
            print(name, i + 1, pose[:, 2], vel[:, 2], x[32], flush=True)
        if (
            not np.isfinite(row).all()
            or abs(x).max() > 0.3
            or np.max(abs(pose[:, 2])) > 0.1
            or np.any(pose[:, 2] * sign < 0)
        ):
            break
    np.save(OUT / (name + ".npy"), np.asarray(history))
    print("finished", name, len(history), flush=True)


if __name__ == "__main__":
    wp.init()
    if len(sys.argv) == 1:
        for job in newton_cases():
            run(*job)
    else:
        for m in sys.argv[1:]:
            run(m, 2, 0.24)
