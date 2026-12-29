"""Untimed contact measurements. Run one GPU engine per process."""
import io
import subprocess
import sys
import traceback

import numpy as np

G, DT, MU = 9.81, .001, .75
HEIGHT = .5488201518630488


def fixture(case):
    # Each world specifies z, vx, vz, and additional COM force x,z.
    if case == "sphere":
        return (400, [.4 * .125**2] * 3, [[1, 0, 0, 0, .125]],
                [[.125, 0, 0, 0, 0], [.125 + .5 * G * .2**2, 0, 0, 0, 0]])
    if case == "block":
        # Rotate gravity into plane coordinates using an equivalent COM load.
        # Broad support polygon prevents tipping before sliding.
        half = np.array([.125, .09375, .0625])
        inertia = (half @ half - half**2) / 3
        feet = [[1, x, y, -.03125, .03125] for x in (-.125, .125) for y in (-.09375, .09375)]
        angles = np.radians([0, 10, 20, 30, 34, 35, 36, 36.5, 36.75, 36.8, 36.85, 36.9,
                             36.95, 37, 37.25, 37.5, 38, 39, 40, 45, 50])
        rows = [[.0625, 1.4715, 0, 0, 0]]
        rows += [[.0625, 0, 0, G*np.sin(a), G*(1-np.cos(a))] for a in angles]
        return 500, inertia, feet, rows
    from anymal_walk import ASSETS
    feet = np.loadtxt(ASSETS / "anymal_c.feet", skiprows=1)
    rows = [[HEIGHT + gap, vx, vz, 0, 0] for gap, vx, vz in [
        (0, 0, 0), (0, 0, -.25), (0, 0, -1), (0, .3, -.25),
        (0, -.6, -.5), (0, .1, -1), (.0005, .4, -1), (.002, .2, -.25)]]
    return 1, np.zeros(3), feet, rows


def rapide(engine, case, steps, inertia, feet, rows):
    buf = io.StringIO()
    print(len(rows), steps, len(feet), *inertia, file=buf)
    for body, *values in feet:
        print(int(body), *values, file=buf)
    for row in rows:
        print(*row, file=buf)
    p = subprocess.run(["build/Release/contact_probe", engine, case], input=buf.getvalue(),
                       text=True, capture_output=True)
    if p.returncode:
        if case != "block" or "not committed" not in p.stderr:
            raise RuntimeError(p.stderr)
        # A rejected world rolls back the entire batch. Isolate the failing
        # loads, retaining the failure and the other worlds' measurements.
        if len(rows) > 1:
            print("Rejected block batch", p.stderr, flush=True)
            return np.concatenate([rapide(engine, case, steps, inertia, feet, [row])
                                   for row in rows], axis=1)
        recorded = np.fromstring(p.stdout, sep=" ").reshape(-1, 1, 1, 13)
        if not 0 < len(recorded) <= steps:
            raise RuntimeError(p.stderr)
        print("Rejected load", rows[0], "step", len(recorded), p.stderr, flush=True)
        return np.pad(recorded, ((0, steps+1-len(recorded)), (0, 0), (0, 0), (0, 0)),
                      constant_values=np.nan)
    return np.fromstring(p.stdout, sep=" ").reshape(steps+1, len(rows), -1, 13)


def rotate(q, v):
    xyz = q[..., :3]
    return v + 2 * np.cross(xyz, np.cross(xyz, v) + q[..., 3:] * v)


def newton_probe(engine, case, steps, inertia, feet, rows):
    import newton
    import warp as wp
    from anymal_walk import ASSETS, STANCE
    from steel_robots import build
    from walk_compare import contact_solver
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    n = len(rows)
    if case == "robot":
        m, _ = build(ASSETS / "anymal_c.txt", n, feet=feet, at_rest=True,
                     gains=(150., 5.), armature=.06, gap=.0025, friction=MU)
    else:
        scene = newton.ModelBuilder()
        body = scene.add_link(mass=1., inertia=wp.mat33(np.diag(inertia)))
        scene.add_articulation([scene.add_joint_free(child=body)])
        cfg = scene.ShapeConfig(density=0, gap=.0025, mu=MU, mu_rolling=0, mu_torsional=0)
        scene.add_ground_plane(cfg=cfg)
        for _, x, y, z, r in feet:
            scene.add_shape_sphere(body, xform=wp.transform(wp.vec3(x, y, z), wp.quat_identity()),
                                   radius=r, cfg=cfg)
        builder = newton.ModelBuilder()
        builder.replicate(scene, n)
        m = builder.finalize()
    q = m.joint_q.numpy().copy().reshape(n, -1)
    qd = m.joint_qd.numpy().copy().reshape(n, -1)
    rows = np.array(rows)
    q[:, 2] = rows[:, 0]
    qd[:, [0, 2]] = rows[:, 1:3]
    control = m.control()
    if case == "robot":
        q[:, 7:] = STANCE
        targets = control.joint_target_q.numpy().copy().reshape(n, -1)
        targets[:, -12:] = STANCE
        control.joint_target_q.assign(targets.ravel())
    m.joint_q.assign(q.ravel())
    m.joint_qd.assign(qd.ravel())
    solver, pipe, contacts = contact_solver(engine, m, n)
    a, b = m.state(), m.state()
    a.joint_q.assign(m.joint_q)
    a.joint_qd.assign(m.joint_qd)
    newton.eval_fk(m, a.joint_q, a.joint_qd, a)
    steel = engine.startswith("steel")
    if steel:
        solver.reset(a)
    forces = np.zeros((n, m.body_count // n, 6), dtype=np.float32)
    forces[:, 0, [0, 2]] = rows[:, 3:]
    com = m.body_com.numpy()
    states = []
    for i in range(steps + 1):
        if i:
            a.body_f.assign(forces.reshape(-1, 6))
            pipe.collide(a, contacts)
            solver.step(a, b, control, contacts, DT)
            a, b = b, a
            if steel and solver.constraint_overflow.numpy().any():
                raise RuntimeError("Steel constraint overflow")
        pose = a.body_q.numpy().copy()
        pose[:, :3] += rotate(pose[:, 3:], com)
        states.append(np.hstack([pose, a.body_qd.numpy()]).reshape(n, -1, 13))
    return np.stack(states)


def probes(engine, case):
    args = fixture(case)
    run = rapide if engine.startswith("aba") else newton_probe
    state = run(engine, case, *args)
    assert np.isfinite(state[0]).all()
    if case != "block":
        assert np.isfinite(state).all()
    steps, inertia, feet, rows = args
    initial = np.zeros((len(rows), 1, 3))
    initial[:, 0, [0, 2]] = np.array(rows)[:, 1:3]
    np.testing.assert_allclose(state[0, :, :, 7:10],
                               np.broadcast_to(initial, state[0, :, :, 7:10].shape),
                               atol=1e-6)
    if case == "block":
        assert state[-1, -1, 0, 7] > .5, "Incline load missing"
    np.savez_compressed(f"{engine}-{case}.npz", state=state, inertia=inertia,
                        feet=feet, rows=rows)
    print(case, state.shape, state[-1, -1, 0, :3], flush=True)


def walking(engine):
    import torch
    from anymal_walk import Walk, simulation, ASSETS
    from device_walk import Newton, asset_data
    torch.backends.cuda.matmul.allow_tf32 = False
    base = int(engine.startswith("aba"))
    n, steps = 8, 10000
    with torch.inference_mode():
        device = torch.device("cuda:0")
        com, feet = asset_data(device)
        policy = Walk(n, device)
        if base:
            sim = simulation(n, precision="fp32" if engine == "aba32" else "fp64",
                             tolerance=1e-8 if engine == "aba" else 1e-4)
        else:
            sim = Newton(engine, n, com)
            poses = [sim.wp.to_torch(s.body_q).view(n, 13, 7) for s in sim.scene[:2]]
            twists = [sim.wp.to_torch(s.body_qd).view(n, 13, 6) for s in sim.scene[:2]]
        frames = torch.empty(steps+1, n, 13, 13, device=device)
        for k in range(steps+1):
            if k:
                if base:
                    sim.step()
                else:
                    sim.wp.capture_launch(sim.graphs[(k-1) % 2])
                    sim.wp.synchronize()
                    sim.check()
            if base:
                state = sim.observe()
                frames[k] = torch.cat([x[:, 1:] for x in state[2:]], dim=-1)
            else:
                frames[k] = torch.cat((poses[k % 2], twists[k % 2]), dim=-1)
            if k % 20 == 0 and k < steps:
                sim.set_targets(policy(state if base else sim.observe(), base))
        frames = frames.cpu().numpy().astype(float)
    assert np.isfinite(frames).all()
    # Each foot's lowest material point, including its rotational velocity.
    p, q, v, w = np.split(frames, [3, 7, 10], axis=-1)
    mass_com = np.array([line.split()[2:6] for line in
                         (ASSETS / "anymal_c.txt").read_text().splitlines()], float)
    mass = mass_com[:, 0]
    arm = rotate(q, mass_com[:, 1:])
    if base:
        v += np.cross(w, arm)  # Rapide exposes origin speeds, Newton COM speeds.
    momentum = (v * mass[:, None]).sum(axis=2)
    feet = np.loadtxt(ASSETS / "anymal_c.feet", skiprows=1)
    ids = feet[:, 0].astype(int) - 1
    bottom = rotate(q[:, :, ids], feet[:, 1:4])
    bottom[..., 2] -= feet[:, 4]
    gap = p[:, :, ids, 2] + bottom[..., 2]
    vel = v[:, :, ids] + np.cross(w[:, :, ids], bottom - arm[:, :, ids])
    slip = np.linalg.norm(vel[..., :2], axis=-1)
    up = 1 - 2 * (q[:, :, 0, :2]**2).sum(axis=-1)
    z = p[:, :, 0, 2] + arm[:, :, 0, 2]
    assert up.min() > .7 and z.min() > .3
    np.savez_compressed(f"{engine}-walk.npz", gap=gap.astype("f"), slip=slip.astype("f"),
                        momentum=momentum, mass=mass.sum(), travel=p[-1, :, 0, 0])
    print("walk", engine, gap.min(), p[-1, :, 0, 0].mean(), flush=True)


if __name__ == "__main__":
    failed = False
    for name in sys.argv[2].split(","):
        try:
            if name == "walk":
                walking(sys.argv[1])
            else:
                probes(sys.argv[1], name)
        except Exception:
            failed = True
            traceback.print_exc()
    sys.exit(int(failed))
