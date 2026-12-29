"""Insertion and hold tests: Newton mesh/SDF contacts, Rapide's CUDA contact solver.

    python examples/contact_insertion.py <contact_insertion binary> <output dir> <part> <phase> [option=value ...]

Each step computes contacts from Rapide's committed poses, keeps at most `cap`
per world, and sends them to the solver process. Parts: peg (10 mm round peg,
0.1 mm diametral clearance) and rj45 (Newton's plug and socket, no latch).
engine selects Rapide or Newton's steel, kamino or mujoco solver, which take all
of Newton's contacts. Phases: hold (jammed under a constant load) and insert (pushed in by a soft
position servo with lateral and angular misalignment). freeze=1 keeps the
contact set found at 0.2 s and only updates its gaps from the pose, which
separates solver drift from changes in the contact set. sticky=1 turns on
Newton's contact persistence; reduce=0 turns off its contact reduction. persist=1
(with sticky=1) also keeps the selected contacts from step to step. SI units; +Z out of the
hole for the peg, -Y for the RJ45 plug.
"""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import warp as wp

import newton

MASS = 0.1  # The part plus what holds it.
INERTIA = 2e-5
GAP = 5e-4  # Contacts are reported below this separation, summed over a pair.
DT = 1e-3
RELEASE = 1e-4  # A selected contact is dropped above this gap.


def lathe(profile, segments=96):
    """Closed surface of revolution. Profile points are (r, z), counter-clockwise."""
    vertices, rings = [], []
    for r, z in profile:
        if r == 0:
            rings.append([len(vertices)] * segments)
            vertices.append((0, 0, z))
        else:
            rings.append(list(range(len(vertices), len(vertices) + segments)))
            angle = np.arange(segments) * 2 * np.pi / segments
            vertices.extend(np.stack([r * np.cos(angle), r * np.sin(angle), np.full(segments, z)], 1))
    triangles = []
    for lower, upper in zip(rings, rings[1:]):
        for i in range(segments):
            j = (i + 1) % segments
            for t in ((lower[i], lower[j], upper[j]), (lower[i], upper[j], upper[i])):
                if len(set(t)) == 3:
                    triangles.append(t)
    return newton.Mesh(np.array(vertices, np.float32), np.array(triangles, np.int32).flatten())


def part_meshes(name, segments=96):
    """Fixture mesh, part mesh, pose offset of a fully inserted part, insertion axis."""
    if name == "peg":
        # Hole radius 5.05 mm, 20 mm deep with a 0.5 mm chamfer. Peg radius 5 mm, 30 mm long.
        fixture = lathe([(0, -.025), (.015, -.025), (.015, 0), (.00555, 0), (.00505, -.0005), (.00505, -.02), (0, -.02)], segments)
        peg = lathe([(0, -.015), (.0045, -.015), (.005, -.0145), (.005, .015), (0, .015)], segments)
        return fixture, peg, np.array([0, 0, -.005]), np.array([0, 0, -1.0])
    from pxr import Usd
    import newton.examples
    import newton.usd

    stage = Usd.Stage.Open(newton.examples.get_asset("rj45_plug.usd"))
    out = []
    for path in ("/World/Socket", "/World/Plug"):
        prim = stage.GetPrimAtPath(path)
        mesh = newton.usd.get_mesh(prim)
        origin = np.array(wp.transform_get_translation(newton.usd.get_transform(prim, local=False)))
        vertices = np.array(mesh.vertices) + origin
        # Put the plug's body frame at its bounding-box center.
        center = np.zeros(3) if path.endswith("Socket") else (vertices.min(0) + vertices.max(0)) / 2
        out.append((newton.Mesh((vertices - center).astype(np.float32), np.array(mesh.indices, np.int32)), center))
    return out[0][0], out[1][0], out[1][1], np.array([0, 1.0, 0])


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def rotate(q, v):
    t = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def rotation_vector(q):
    q = np.where(q[..., 3:] < 0, -q, q)
    n = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    return np.where(n > 1e-12, 2 * np.arctan2(n, q[..., 3:]) / np.maximum(n, 1e-12), 2) * q[..., :3]


def select(point, normal, gap, center, cap, kept=(), evict=2e-6):
    """Keep the deepest contact, then points far apart in position and normal, nearer ones first.

    kept lists contacts selected at the last step. They stay while their gap is
    below RELEASE. One gives way, largest gap first, only to an unselected contact
    that penetrates evict deeper than every kept one."""
    if len(gap) <= cap:
        return np.arange(len(gap))
    feature = np.concatenate([(point - center) / .01, normal], 1)
    weight = np.exp(-np.maximum(gap - gap.min(), 0) / 5e-5)
    chosen = [int(i) for i in kept if gap[i] < RELEASE]
    deepest = int(np.argmin(gap))
    if not chosen:
        chosen = [deepest]
    elif deepest not in chosen and gap[deepest] < min(gap[chosen].min(), 0) - evict:
        if len(chosen) == cap:
            chosen.remove(max(chosen, key=lambda i: gap[i]))
        chosen.append(deepest)
    distance = np.linalg.norm(feature[:, None] - feature[chosen], axis=2).min(1)
    while len(chosen) < cap:
        score = distance * weight
        score[chosen] = -1
        chosen.append(int(np.argmax(score)))
        distance = np.minimum(distance, np.linalg.norm(feature - feature[chosen[-1]], axis=1))
    return np.array(chosen)


class Collider:
    def __init__(self, fixture, part, worlds, resolution, sticky=0, reduce=1, mu=.5, ke=1e7, kd=1e4):
        for mesh in (fixture, part):
            mesh.build_sdf(max_resolution=resolution, narrow_band_range=(-.002, .002), margin=.002)
        cfg = newton.ModelBuilder.ShapeConfig(gap=GAP / 2, margin=0.0, density=0, mu=mu, ke=ke, kd=kd, mu_rolling=0,
                                               mu_torsional=0, restitution=0)
        world = newton.ModelBuilder(gravity=(0, 0, 0))
        newton.solvers.SolverKamino.register_custom_attributes(world)
        world.add_shape_mesh(-1, mesh=fixture, cfg=cfg)
        body = world.add_body(mass=MASS, inertia=wp.mat33(np.eye(3) * INERTIA))
        world.add_shape_mesh(body, mesh=part, cfg=cfg)
        scene = newton.ModelBuilder(gravity=(0, 0, 0))
        newton.solvers.SolverKamino.register_custom_attributes(scene)
        scene.replicate(world, worlds)
        self.model = scene.finalize()
        self.limit = 512 * worlds
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase="nxn", reduce_contacts=bool(reduce),
                                                 rigid_contact_max=self.limit,
                                                 contact_matching="sticky" if sticky else "disabled")
        self.contacts = self.pipeline.contacts()
        self.state = self.model.state()
        self.shape_body = self.model.shape_body.numpy()

    def __call__(self, pose):
        """Per contact: world, point, normal from the fixture to the part, gap,
        index in Newton's buffer, and index at the last call (negative if new)."""
        self.state.body_q.assign(pose.astype(np.float32))
        self.pipeline.collide(self.state, self.contacts)
        c = self.contacts
        n = int(c.rigid_contact_count.numpy()[0])
        if n > self.limit:
            raise RuntimeError(f"Contact buffer overflow: {n}")
        body = [self.shape_body[s.numpy()[:n]] for s in (c.rigid_contact_shape0, c.rigid_contact_shape1)]
        local = [p.numpy()[:n].astype(float) for p in (c.rigid_contact_point0, c.rigid_contact_point1)]
        margin = c.rigid_contact_margin0.numpy()[:n] + c.rigid_contact_margin1.numpy()[:n]
        normal = c.rigid_contact_normal.numpy()[:n].astype(float)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        point = [np.where(b[:, None] < 0, p, pose[b, :3] + rotate(pose[b, 3:], p)) for b, p in zip(body, local)]
        gap = np.einsum("ij,ij->i", normal, point[1] - point[0]) - margin
        normal[body[0] >= 0] *= -1  # Shape 0 is the part: flip to fixture-to-part.
        keep = gap < GAP
        match = c.rigid_contact_match_index
        match = np.full(n, -1) if match is None else match.numpy()[:n]
        return (np.maximum(*body)[keep], ((point[0] + point[1]) / 2)[keep], normal[keep], gap[keep],
                np.flatnonzero(keep), match[keep])


class NewtonStepper:
    """Advance the collider's model with one of Newton's solvers, using all its contacts."""

    def __init__(self, collide, pose, engine, option, capture):
        from newton.solvers import SolverKamino, SolverMuJoCo, SolverSteel

        self.collide, model = collide, collide.model
        assert np.allclose(model.body_mass.numpy(), MASS)
        assert np.allclose(model.body_inertia.numpy(), np.eye(3) * INERTIA)
        model.joint_q.assign(pose.astype(np.float32).flatten())
        model.body_q.assign(pose.astype(np.float32))
        if engine == "steel":
            self.solver = SolverSteel(model, iterations=int(option.split("/")[0] or 32), enable_restitution=False,
                                      contact_gap_gate=0.0 if option.endswith("/gate") else None)
        elif engine == "mujoco":
            self.solver = SolverMuJoCo(model, use_mujoco_contacts=False, solver="newton", integrator="implicitfast",
                                       cone="elliptic", njmax=600, nconmax=200, iterations=100, ls_iterations=50,
                                       impratio=float(option or 1))
        elif option == "scc":
            config = SolverKamino.Config.from_model(model, dynamics_solver="scc", sparse_dynamics=True,
                                                    sparse_jacobian=True)
            config.scc.max_alternating_iterations = 4
            self.solver = SolverKamino(model, config=config)
        elif option:
            from newton._src.solvers.kamino.config import PADMMSolverConfig

            tolerance, iterations = option.split("/")
            self.solver = SolverKamino(model, SolverKamino.Config(padmm=PADMMSolverConfig(
                primal_tolerance=float(tolerance), dual_tolerance=float(tolerance), max_iterations=int(iterations))))
        else:
            self.solver = SolverKamino(model)
        self.engine, self.control = engine, model.control()
        self.a, self.b = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.a)
        if engine == "steel":
            self.solver.reset(self.a)
        elif engine == "kamino":
            self.solver.reset(self.a, config=self.solver.ResetConfig.preserve())
        assert np.abs(self.a.body_q.numpy() - pose).max() < 1e-6
        collide.state = self.a
        self.capture, self.graph = capture, None

    def step(self, force, torque):
        self.a.body_f.assign(np.concatenate([force, torque], 1).astype(np.float32))
        contacts = self.collide.contacts
        if self.capture and self.graph is None:
            with wp.ScopedCapture() as capture:
                self.solver.step(self.a, self.b, self.control, contacts, DT)
            self.graph = capture.graph
        wp.synchronize()
        begin = time.perf_counter()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.solver.step(self.a, self.b, self.control, contacts, DT)
        wp.synchronize()
        elapsed = (time.perf_counter() - begin) * 1e3
        if self.graph:
            self.a.assign(self.b)
        else:
            self.a, self.b = self.b, self.a
            self.collide.state = self.a
        report = np.zeros((len(force), 7))
        if self.engine == "kamino":
            status = self.solver.status.numpy()
            report[:, 1], report[:, 2] = status["iterations"], status["converged"] == 0
        return self.a.body_q.numpy().astype(float), self.a.body_qd.numpy().astype(float), report, elapsed


def t_settled(k):
    return k >= 200


def main(binary, output, part, phase, **options):
    Path(output).mkdir(parents=True, exist_ok=True)
    o = dict(cap=32, worlds=32, resolution=512, tolerance=1e-8, iterations=2000, fallback=1e-3, penalty=.03,
             baumgarte=.2, mu=.5, seconds=1.2, freeze=0, sticky=0, reduce=1, persist=0, evict=1e-5, segments=96, engine="rapide",
             option="", ke=1e7, kd=1e4, capture=0)
    o.update({k: v if isinstance(o[k], str) else type(o[k])(float(v)) for k, v in options.items()})
    native = o["engine"] != "rapide"
    if native:
        o["cap"] = 512
    worlds, cap = o["worlds"], o["cap"]
    rng = np.random.default_rng(1)
    fixture, mesh, seated, axis = part_meshes(part, o["segments"])
    collide = Collider(fixture, mesh, worlds, o["resolution"], o["sticky"], o["reduce"], o["mu"], o["ke"], o["kd"])
    side = np.eye(3)[[i for i in range(3) if axis[i] == 0]]
    phi = np.arange(worlds) * 2 * np.pi / worlds
    lateral = np.cos(phi)[:, None] * side[0] + np.sin(phi)[:, None] * side[1]
    depth = {"peg": .02, "rj45": .01}[part]

    pose = np.zeros((worlds, 7))
    pose[:, 6] = 1
    pose[:, :3] = seated
    if phase == "hold":
        pose[:, :3] -= axis * depth * .4
    else:
        pose[:, :3] -= axis * (depth + .001)
        pose[:, :3] += lateral * rng.uniform(.5, 1, (worlds, 1)) * 2e-4
        tilt = np.cross(axis, lateral) * np.radians(rng.uniform(.2, 1, (worlds, 1)))
        pose[:, 3:6] = tilt / 2
        pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    start = pose.copy()
    velocity = np.zeros((worlds, 6))
    _, _, _, gap, _, _ = collide(pose)
    initial_gap = float(gap.min()) if len(gap) else None

    stepper = NewtonStepper(collide, pose, o["engine"], o["option"], o["capture"]) if native else None
    server = None if native else subprocess.Popen(
        [binary] + [str(v) for v in (worlds, cap, DT, MASS, INERTIA, INERTIA, INERTIA, o["tolerance"], o["iterations"],
                                     o["fallback"], o["penalty"], o["baumgarte"])],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def receive(shape, dtype=np.float64):
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        data = server.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("Solver process stopped")
        return np.frombuffer(data, dtype).reshape(shape)

    if server:
        server.stdin.write(np.concatenate([pose, velocity], 1).tobytes())
    steps = round(o["seconds"] / DT)
    failure, poses, reports, times, found, deepest, slip = "", [], [], [], [], [], []
    begin = time.time()
    frozen, subsets, selected, changes = None, {}, np.zeros(0, int), 0
    lost, swapped = np.zeros(worlds, int), np.zeros(worlds, int)
    for k in range(steps):
        if frozen:
            # First-order motion of the part's material point along a fixed normal.
            world, local, first, normal, base = frozen
            point = pose[world, :3] + rotate(pose[world, 3:], local)
            gap = base + np.einsum("ij,ij->i", normal, point - first)
        else:
            world, point, normal, gap, index, match = collide(pose)
            if o["freeze"] and k == 200:
                inverse = pose[world, 3:] * [-1, -1, -1, 1]
                frozen = world, rotate(inverse, point - pose[world, :3]), point, normal, gap
        retained = np.isin(match, selected) & (match >= 0) if o["persist"] else np.zeros(len(gap), bool)
        now = []
        count = np.zeros(worlds, np.int32)
        packed = np.zeros((worlds, cap, 8))
        raw, low = np.zeros(worlds, int), np.zeros(worlds)
        for w in range(worlds):
            mask = world == w
            raw[w] = mask.sum()
            if not raw[w]:
                continue
            p, n, g = point[mask], normal[mask], gap[mask]
            low[w] = min(g.min(), 0)
            if frozen and w in subsets:
                chosen = subsets[w]
            else:
                chosen = select(p, n, g, pose[w, :3], cap, np.flatnonzero(retained[mask]), o["evict"])
                now.append(index[mask][chosen])
                if t_settled(k):
                    new = int((~np.isin(match[mask][chosen], selected)).sum())
                    changes += new
                    swapped[w] += new
                    lost[w] += int(((match[mask] < 0) & (g < 1e-5)).sum())
                if frozen:
                    subsets[w] = chosen
            count[w] = len(chosen)
            packed[w, :len(chosen)] = np.concatenate(
                [p[chosen], n[chosen], g[chosen, None], np.full((len(chosen), 1), o["mu"])], 1)
        selected = np.concatenate(now) if now else np.zeros(0, int)
        t = k * DT
        if phase == "hold":
            # 20 N sideways at the outer end jams the part. 2 N of push stays inside the friction limit.
            ramp = min(t / .05, 1)
            force = ramp * (20 * lateral + 2 * axis)
            torque = np.cross(-axis * .01, ramp * 20 * lateral)
            # Settle with damping, then let contact alone hold it.
            if t < .2:
                force = force - 20 * velocity[:, :3]
                torque = torque - .004 * velocity[:, 3:]
        else:
            progress = min(t / (.8 * o["seconds"]), 1)
            target = start[:, :3] + axis * progress * (depth + .001)
            force = 2000 * (target - pose[:, :3]) - 25 * velocity[:, :3]
            size = np.linalg.norm(force, axis=1, keepdims=True)
            force *= np.minimum(1, 40 / np.maximum(size, 1e-9))
            inverse = pose[:, 3:] * [-1, -1, -1, 1]
            torque = rotation_vector(quat_mul(start[:, 3:], inverse)) - .006 * velocity[:, 3:]
        if native:
            pose, velocity, report, elapsed = stepper.step(force, torque)
            if not (np.isfinite(pose).all() and np.isfinite(velocity).all()):
                failure = f"step {k}: nonfinite state"
                break
            report[:, 0] = 3 * count
            reports.append(report)
            times.append(elapsed)
        else:
            server.stdin.write(count.tobytes() + packed.tobytes() + np.concatenate([force, torque], 1).tobytes())
            server.stdin.flush()
            if not receive(1, np.int32)[0]:
                failure = server.stdout.read(receive(1, np.int32)[0]).decode()
                break
            state = receive((worlds, 13)).copy()
            pose, velocity = state[:, :7], state[:, 7:]
            velocity[:, 3:] = rotate(pose[:, 3:], velocity[:, 3:])  # Body to world.
            reports.append(receive((worlds, 7)).copy())
            times.append(receive(1)[0])
        poses.append(pose.copy())
        found.append(raw)
        deepest.append(low)
        slip.append(count)
    if server:
        server.stdin.close()
        server.wait(timeout=30)

    result = dict(part=part, phase=phase, **o, failure=failure, simulated_s=len(poses) * DT,
                  initial_gap_mm=None if initial_gap is None else initial_gap * 1e3, wall_s=time.time() - begin)
    if poses:
        poses, reports, found, deepest = map(np.array, (poses, reports, found, deepest))
        residual = reports[:, :, 3:6].max(2)
        active = reports[:, :, 0] > 0
        share = lambda x: float(100 * x[active].mean()) if active.any() else 0.0
        result.update(
            changed_per_world_step=changes / max(1, (len(poses) - 200) * worlds),
            swapped=swapped.tolist(), lost_near_contacts=lost.tolist(),
            found_mean=float(found.mean()), found_max=int(found.max()), used_mean=float(np.mean(slip)),
            fallback_pct=share(reports[:, :, 2] > 0), worst_residual=float(residual.max()),
            residual_over_1e5_pct=share(residual > 1e-5),
            iterations_mean=float(reports[:, :, 1].mean()), iterations_p99=float(np.percentile(reports[:, :, 1], 99)),
            iterations_max=int(reports[:, :, 1].max()),
            step_ms_median=float(np.median(times)), step_ms_p99=float(np.percentile(times, 99)),
            penetration_max_um=float(-deepest.min() * 1e6),
            penetration_p99_um=float(-np.percentile(deepest, 1) * 1e6))
        moved = (poses[:, :, :3] - start[None, :, :3]) @ axis * 1e3
        if phase == "hold" and len(poses) > 200:
            drift = np.linalg.norm(poses[-1, :, :3] - poses[199, :, :3], axis=1) * 1e3
            turn = np.linalg.norm(rotation_vector(quat_mul(poses[-1, :, 3:], poses[199, :, 3:] * [-1, -1, -1, 1])), axis=1)
            result.update(drift_median_mm=float(np.median(drift)), drift_max_mm=float(drift.max()),
                          turn_max_mrad=float(turn.max() * 1e3))
        if phase == "insert":
            remaining = (depth + .001) * 1e3 - moved[-1]
            result.update(remaining_median_mm=float(np.median(remaining)), remaining_max_mm=float(remaining.max()),
                          inserted_worlds=int((remaining < .5).sum()))
        name = f"{part}-{phase}-" + "-".join(f"{k}{v}" for k, v in sorted(options.items())).replace("/", "_")
        np.savez_compressed(Path(output) / f"{name}.npz", poses=poses.astype(np.float32), reports=reports,
                            found=found.astype(np.int16), deepest=deepest.astype(np.float32), times=np.array(times))
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    wp.config.quiet = True
    main(*sys.argv[1:5], **dict(a.split("=") for a in sys.argv[5:]))
