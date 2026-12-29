"""Matched static target holds, with both driven and passive controls."""
import csv
import gc
from pathlib import Path
import sys
import traceback

import newton
import numpy as np
from newton.solvers import SolverSteel
import warp as wp

from steel_benchmark import trials
from steel_feet import min_gap
from steel_homogeneous import anchor_gap
from steel_robots import build

DT = .001
KP, KD = 200., 4.
MODELS = Path(__file__).resolve().parents[1] / "models/robots"


def targets(worlds, joints):
    j = np.arange(joints)[None, :]
    w = np.arange(worlds)[:, None] % 8
    return ((5 * j + 3 * w) % 17 - 8).astype(np.float32) / 1024


def rotor(armature):
    scene = newton.ModelBuilder()
    base = scene.add_link()
    link = scene.add_link(mass=1., inertia=wp.mat33(np.eye(3) * .02))
    scene.add_articulation([
        scene.add_joint_fixed(-1, base),
        scene.add_joint_revolute(base, link, axis=newton.Axis.Z,
                                 armature=armature, target_ke=KP, target_kd=KD),
    ])
    b = newton.ModelBuilder()
    b.replicate(scene, 8)
    model = b.finalize()
    control = model.control()
    t = targets(8, 1).ravel()
    control.joint_target_q.assign(t)
    model.joint_qd.assign(np.full(8, .25, dtype=np.float32))
    solver = SolverSteel(model, reuse_kinematics=True, iterations=1, drive_mode="augmented")
    a, out = model.state(), model.state()
    a.joint_q.assign(model.joint_q)
    a.joint_qd.assign(model.joint_qd)
    newton.eval_fk(model, a.joint_q, a.joint_qd, a)
    solver.reset(a)
    solver.step(a, out, control, None, DT)
    expected = ((.02 + armature) * .25 + DT * KP * t.astype(float)) / (
        .02 + armature + DT * (KD + DT * KP))
    error = np.max(np.abs(out.joint_qd.numpy() - expected))
    print(f"rotor {armature=} {error=}", file=sys.stderr, flush=True)
    if not error < 1.e-6:
        raise ValueError("Rotor did not match the analytical implicit update")


def case(name, n, steps, driven, writer, samples, pilot):
    path = MODELS / (name + ".txt")
    feet = None
    if name != "fr3":
        info = path.with_suffix(".feet")
        feet = np.loadtxt(info, skiprows=1)
        height = float(info.read_text().splitlines()[0])
    m, links = build(path, n, feet=feet, at_rest=True, gains=(KP, KD) if driven else None)
    pipeline = None
    if feet is not None:
        q = m.joint_q.numpy().copy().reshape(n, -1)
        q[:, 2] = height
        m.joint_q.assign(q.ravel())
        pipeline = newton.CollisionPipeline(m, broad_phase="explicit", reduce_contacts=False,
                                            rigid_contact_max=2 * len(feet) * n)
    nj = len(links) - int(feet is not None)
    control = m.control()
    if driven:
        target = targets(n, nj)
        data = control.joint_target_q.numpy().copy().reshape(n, -1)
        data[:, -nj:] = target
        control.joint_target_q.assign(data.ravel())
        assert np.array_equal(control.joint_target_q.numpy().reshape(n, -1)[:, -nj:], target)
        assert np.all(m.joint_target_ke.numpy().reshape(n, -1)[:, -nj:] == KP)
        assert np.all(m.joint_target_kd.numpy().reshape(n, -1)[:, -nj:] == KD)
    presets = (1,) if feet is None else ((12, 32) if pilot else (1, 2, 4, 8, 12, 16, 24, 32, 64))
    for it in presets:
        key = [name, n, int(driven), it]
        try:
            solver = SolverSteel(m, reuse_kinematics=True, iterations=it,
                                 enable_restitution=False, baumgarte=.01, drive_mode="augmented")
            rates = []
            for _, elapsed, state, contacts in trials(
                m, control, solver, pipeline, DT, 10, steps, reset_after_warmup=True
            ):
                rates.append(n * steps / elapsed)
                if solver.constraint_overflow.numpy().any():
                    raise RuntimeError("Steel constraint overflow")
            poses = state.body_q.numpy().reshape(n, -1, 7)
            if not np.isfinite(poses).all() or not np.isfinite(state.body_qd.numpy()).all():
                raise RuntimeError("Non-finite state")
            anchor = anchor_gap(m, poses)
            poses = poses[:, links].astype(float)
            count = penetration = tracking = 0.
            if feet is not None:
                count = int(contacts.rigid_contact_count.numpy()[0]) / n
                penetration = max(0., -min_gap(poses, feet))
                if not 0 < count <= len(feet):
                    raise ValueError(f"Final contact count {count}")
            if driven:
                angle = state.joint_q.numpy().reshape(n, -1)[:, -nj:].astype(float)
                tracking = np.sqrt(np.mean((angle - target)**2))
            for w in range(8):
                for i, pose in enumerate(poses[w], start=1):
                    samples.writerow([*key, w, i, *pose])
            writer.writerow([*key, *rates, penetration, anchor, count, tracking, it, "ok"])
            print(*key, round(np.median(rates)/1e6, 3), "M/s", file=sys.stderr, flush=True)
            del solver
        except Exception:
            traceback.print_exc(file=sys.stderr)
            writer.writerow([*key, *([""] * 8), "failed"])
        sys.stdout.flush()
        gc.collect()


def main():
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    n, steps = map(int, sys.argv[1:3])
    rotor(0.)
    rotor(.005)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    with open(sys.argv[3], "w") as out:
        samples = csv.writer(out, lineterminator="\n")
        for name in ("fr3", "anymal_c", "h1", "g1"):
            for driven in (False, True):
                case(name, n, steps, driven, writer, samples, n <= 64)
                out.flush()
                gc.collect()


if __name__ == "__main__":
    main()
