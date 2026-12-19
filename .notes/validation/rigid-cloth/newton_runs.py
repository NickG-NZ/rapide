"""Newton CPU comparators for the pinned membrane impact."""

import argparse
import time
from pathlib import Path

import newton as nt
import numpy as np
import warp as wp
from newton.solvers import SolverSteel, SolverVBD, SolverXPBD
from newton.solvers.experimental.coupled import SolverCoupledADMM as ADMM
from newton.solvers.experimental.coupled import SolverCoupledProxy as Proxy

OUT = Path("build/rigid-cloth")
RADIUS = 0.07
SKIN = 0.001
MASS = 0.1
K = 300.0
DENSITY = 0.9
CONTACT = 20000.0


def grid(n):
    vertices = np.array(
        [
            (0.4 * i / n - 0.2, 0.4 * j / n - 0.2, 0.0)
            for j in range(n + 1)
            for i in range(n + 1)
        ]
    )
    faces = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            faces.extend(
                [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            )
    return vertices, np.array(faces, dtype=np.int32)


def simulate(method, n, hz, it, contact, record=True):
    steps = hz // 4
    full = method in {
        "vbd-surface",
        "vbd-dat",
        "vbd-log",
        "vbd-surface-staggered",
        "vbd-surface-lagged",
    }
    dat = method in {"vbd-dat", "vbd-log"}
    b = nt.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    ball = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.091), wp.quat_identity()))
    cfg = b.ShapeConfig(
        density=MASS / (4 * np.pi * RADIUS**3 / 3),
        ke=contact,
        kd=0.0,
        mu=0.0,
        restitution=0.0,
    )
    b.add_shape_sphere(body=ball, radius=RADIUS, cfg=cfg)
    b.joint_qd[2] = -1.0
    vertices, faces = grid(n)
    b.add_cloth_mesh(
        pos=wp.vec3(),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        scale=1.0,
        vertices=vertices,
        indices=faces.flatten(),
        density=DENSITY,
        particle_radius=SKIN,
        tri_ke=0.0,
        tri_ka=0.0,
        tri_kd=0.0,
        edge_ke=0.0,
        edge_kd=0.0,
    )
    for i, j in sorted(
        {
            tuple(sorted((a, b)))
            for t in faces
            for a, b in zip(t, np.roll(t, -1), strict=True)
        }
    ):
        b.add_spring(int(i), int(j), K, 0.0, control=0.0)
    for i, x in enumerate(vertices):
        if max(abs(x)) > 0.1999:
            b.particle_mass[i] = 0.0
            b.particle_flags[i] = 0
    b.color()
    model = b.finalize(device="cpu")
    nt.eval_fk(model, model.joint_q, model.joint_qd, model)
    assert abs(model.body_mass.numpy()[0] - MASS) < 1e-6
    lumped = np.bincount(faces.ravel()) * DENSITY * (0.4 / n) ** 2 / 6
    lumped[np.max(np.abs(vertices), axis=1) > 0.1999] = 0
    np.testing.assert_allclose(model.particle_mass.numpy(), lumped, rtol=1e-5)
    model.soft_contact_ke = contact
    model.soft_contact_kd = 0.0
    model.soft_contact_mu = 0.0

    def collision(m):
        return nt.CollisionPipeline(
            m,
            soft_contact_gap=0.01,
            enable_rigid_soft_full_surface_contact=full,
            reduce_contacts=False,
        )

    pipeline = collision(model)
    contacts = pipeline.contacts()
    mode, _, style = method.partition("-")
    if full:
        style = style.split("-")[1] if "-" in style else ""

    def factory(m):
        if mode == "vbd":
            options = {}
            if dat:
                options = {
                    "rigid_soft_enable_dat": True,
                    "collision_pipeline": pipeline,
                    "rigid_soft_contact_use_log_barrier": method == "vbd-log",
                }
            return SolverVBD(
                m, iterations=it, particle_enable_tile_solve=False, **options
            )
        if mode == "xpbd":
            return SolverXPBD(m, iterations=it)
        raise ValueError(mode)

    entries = [
        Proxy.Entry("steel", SolverSteel, bodies=[ball], joints=[0]),
        Proxy.Entry("sheet", factory, particles=list(range(len(vertices)))),
    ]
    if style.startswith("admm"):
        # Legacy global-buffer runs retained only as a wiring diagnostic.
        # ADMM performs its own cross-owner detection. The velocity penalty
        # multiplies reduced mass to produce force, so also test rho ~ 1/dt.
        params = {
            "admm": {},
            "admm-damped": {
                "iterations": 10,
                "rho": 0.25,
                "gamma": 1.0,
                "baumgarte": 0.1,
            },
            "admm-private": {},
            "admm-rho": {"rho": 0.5 * hz},
            "admm-bias": {"baumgarte": 0.2},
            "admm-scaled": {"rho": 0.5 * hz, "baumgarte": 0.2},
            "admm-proximal": {
                "iterations": 10,
                "gamma": 1.0,
                "rho": hz,
                "baumgarte": 0.2,
            },
        }[style]
        model.particle_mu = 0.0
        solver = ADMM(
            model,
            entries,
            ADMM.Config(contact_pairs=[ADMM.ContactPair("steel", "sheet")], **params),
        )
    elif style:
        solver = Proxy(
            model,
            entries,
            Proxy.Config(
                proxies=[
                    Proxy.Proxy(
                        "steel",
                        "sheet",
                        bodies=[ball],
                        mode=style,
                        collision_pipeline=collision,
                    )
                ]
            ),
        )
    else:
        solver = factory(model)
    a, c = model.state(), model.state()
    nt.eval_fk(model, model.joint_q, model.joint_qd, a)
    ctrl = model.control()

    def read():
        return np.r_[
            a.body_q.numpy()[0, :3],
            a.body_qd.numpy()[0],
            a.particle_q.numpy().ravel(),
            a.particle_qd.numpy().ravel(),
        ]

    history = [read()]
    assert history[0][5] == -1.0
    assert (
        np.max(np.abs(history[0][9 : 9 + vertices.size].reshape(-1, 3) - vertices))
        < 1.0e-6
    )
    # No within-owner collisions in this scene. The proxy's private pipeline
    # already supplies all relevant pairs, just as ADMM does internally.
    if dat or (style and style not in ("admm", "admm-damped")):
        contacts = None
    elapsed = 0.0
    for _ in range(steps):
        start = time.perf_counter()
        a.clear_forces()
        if contacts is not None:
            pipeline.collide(a, contacts)
        solver.step(a, c, ctrl, contacts, 1 / hz)
        a, c = c, a
        elapsed += time.perf_counter() - start
        x = read()
        history.append(x)
        if (
            not np.isfinite(x).all()
            or max(abs(x[:3])) > 1.0
            or max(abs(x[9 : 9 + vertices.size])) > 1.0
        ):
            break
    name = f"{method}_{n}_{hz}_{it}"
    if contact != CONTACT:
        name = "soft-" + name
    if record:
        np.asarray(history, dtype=np.float64).tofile(OUT / (name + ".bin"))
    print(
        name,
        len(history) - 1,
        np.min(np.array(history)[:, 2]),
        x[:6],
        elapsed,
        flush=True,
    )
    if not record:
        assert len(history) == steps + 1
    return 1000 * elapsed / (len(history) - 1)


if __name__ == "__main__":
    wp.init()
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--hz", nargs="+", type=int, default=[960])
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 9])
    parser.add_argument("--iterations", nargs="+", type=int, default=[10])
    parser.add_argument("--soft", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        for n in args.cells:
            for hz in args.hz:
                for it in args.iterations:
                    simulate(method, n, hz, it, 2000.0 if args.soft else CONTACT)
