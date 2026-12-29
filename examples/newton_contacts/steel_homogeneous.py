"""Steel side of benchmarks/throughput/modal_homogeneous.py. One mechanism per batch."""

import csv
from pathlib import Path
import sys
import traceback

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from steel_benchmark import check_loop, four_bar, trials
from steel_feet import min_gap
from steel_robots import build

DIRECTORY = Path(__file__).resolve().parent.parent / "models/robots"
STEPS = 50


def inline_four(worlds):
    """The shaft and four rods form one subtree. Each slider closes at the wrist pin."""
    scene = newton.ModelBuilder()
    base = scene.add_link()
    shaft = scene.add_link(mass=5.0, inertia=wp.mat33(np.diag([.05, .05, .012])))
    tree = [scene.add_joint_fixed(-1, base),
            scene.add_joint_revolute(base, shaft, axis=newton.Axis.Z, armature=0)]
    links = [shaft]
    closures = []

    def at(point):
        return wp.transform(wp.vec3(*point), wp.quat_identity())

    for i in range(4):
        phase = .6 + (np.pi if i in (1, 2) else 0)
        pin = np.array([.04 * np.cos(phase), .04 * np.sin(phase), .1 * (i - 1.5)])
        wrist = np.array([0, pin[1] + np.sqrt(.14**2 - pin[0]**2), pin[2]])
        midpoint = (pin + wrist) * .5
        rod = scene.add_link(mass=.3, inertia=wp.mat33(np.eye(3) * .0005))
        piston = scene.add_link(mass=.5, inertia=wp.mat33(np.eye(3) * .0003))
        links.extend([rod, piston])
        tree.append(scene.add_joint_revolute(
            shaft, rod, axis=newton.Axis.Z, armature=0,
            parent_xform=at(pin), child_xform=at(pin - midpoint),
        ))
        tree.append(scene.add_joint_prismatic(
            base, piston, axis=newton.Axis.Y, armature=0, parent_xform=at(wrist),
        ))
        closures.append((rod, piston, at(wrist - midpoint)))
    scene.add_articulation(tree)
    for rod, piston, anchor in closures:
        scene.add_joint_revolute(rod, piston, axis=newton.Axis.Z, armature=0, parent_xform=anchor)
    builder = newton.ModelBuilder()
    builder.replicate(scene, worlds)
    return builder.finalize(), links


def anchor_gap(model, poses):
    """Check hinge and ball anchor separations in the eight distinct final worlds."""
    worlds = len(poses)
    n = model.joint_count // worlds
    kind = model.joint_type.numpy()[:n]
    keep = np.isin(kind, [int(newton.JointType.REVOLUTE), int(newton.JointType.BALL)])

    def points(indices, offsets):
        body = indices.numpy()[:n][keep]
        xyz = offsets.numpy()[:n, :3][keep].astype(float)
        q = poses[:8, body].astype(float)
        t = 2 * np.cross(q[..., 3:6], xyz)
        return q[..., :3] + xyz + q[..., 6:] * t + np.cross(q[..., 3:6], t)

    parent = points(model.joint_parent, model.joint_X_p)
    child = points(model.joint_child, model.joint_X_c)
    return np.linalg.norm(parent - child, axis=-1).max()


def measure(name, case, worlds, model, control, links, writer, samples, *,
            pipeline=None, feet=None, height=None, forces=None, study=False, sweep=False):
    presets = {"default": {}}
    if feet is not None:
        presets["reuse12"] = dict(iterations=12, reuse_kinematics=True, enable_restitution=False)
        # The large-batch friction study covers the transition to passing
        # endpoints without the long tail of the exhaustive contact study.
        counts = (4, 8, 12, 16, 24, 32) if sweep else (12, 32, 64, 128)
        if study:
            counts = (1, 2, 4, 8, 12, 16, 20, 24, 32, 64, 128)
            if name == "h1":
                counts += (256, 512)
        for it in counts:
            presets[f"i{it}"] = dict(iterations=it, reuse_kinematics=True,
                                    enable_restitution=False, baumgarte=.01)
    else:
        presets["tuned"] = dict(iterations=1, reuse_kinematics=True)
        if name in ("four_bar", "payload", "inline_four"):
            presets["tuned"].update(closure_direct_factor="sparse", closure_direct_eps=1e-4)

    if study and name in ("four_bar", "payload", "inline_four"):
        # Isolate the effects of reuse, iteration count and direct compliance.
        presets["reuse12"] = dict(reuse_kinematics=True)
        presets["reuse1"] = dict(reuse_kinematics=True, iterations=1)
        presets["direct12"] = dict(presets["tuned"], iterations=12)
        presets["direct_no_reuse"] = dict(presets["tuned"], reuse_kinematics=False)
        for eps in (1e-3, 3e-4, 3e-5, 1e-5):
            presets[f"eps{eps:g}"] = dict(presets["tuned"], closure_direct_eps=eps)

    for preset, kwargs in presets.items():
        print(name, case, worlds, preset, flush=True)
        solver = SolverSteel(model, **kwargs)
        for trial, wall, state, contacts in trials(
            model, control, solver, pipeline, .001, 10, STEPS,
            reset_after_warmup=True, body_forces=forces,
        ):
            poses = state.body_q.numpy().reshape(worlds, -1, 7)
            if (not np.isfinite(poses).all() or not np.isfinite(state.body_qd.numpy()).all()
                    or solver.constraint_overflow.numpy().any()):
                raise RuntimeError(f"Invalid state or constraint overflow for {name} {case} {preset}")
            angle = count = gap = dz = x = ""
            if name == "four_bar":
                closure, angle = check_loop(poses, STEPS)
            else:
                closure = anchor_gap(model, poses)
                q = poses[:, links]
                if feet is not None:
                    count = int(contacts.rigid_contact_count.numpy()[0]) / worlds
                    # Uncontrolled robots can leave the ground in long rollouts.
                    if count > len(feet) or (count == 0 and STEPS <= 200):
                        raise RuntimeError(f"Invalid {name} {case} contact count {count}")
                    gap = min_gap(q, feet)
                    dz = q[:, 0, 2].mean(dtype=float) - height
                    x = q[:, 0, 0].mean(dtype=float)
                if trial == 2:
                    for w, bodies in enumerate(q[:8]):
                        for b, pose in enumerate(bodies, 1):
                            samples.writerow([name, case, worlds, preset, w, b, *pose])
            writer.writerow([name, case, worlds, preset, trial, STEPS, wall * 1000,
                             worlds * STEPS / wall, closure, angle, count, gap, dz, x])
        del solver


def run(name, worlds, writer, samples):
    study = name.endswith("_study")
    sweep = name.endswith("_sweep")
    name = name.removesuffix("_study").removesuffix("_sweep")
    if name == "four_bar":
        model, control = four_bar(worlds)
        measure(name, "loop", worlds, model, control, None, writer, samples, study=study)
    elif name.endswith("_feet"):
        name = name.removesuffix("_feet")
        info = DIRECTORY / f"{name}.feet"
        height = float(info.read_text().splitlines()[0])
        feet = np.loadtxt(info, skiprows=1)
        model, links = build(info.with_suffix(".txt"), worlds, feet=feet)
        pipeline = newton.CollisionPipeline(model, broad_phase="explicit", reduce_contacts=False,
                                            rigid_contact_max=2 * len(feet) * worlds)
        q = model.joint_q.numpy().copy().reshape(worlds, -1)
        v = model.joint_qd.numpy().copy().reshape(worlds, -1)
        for case in ("support", "landing"):
            q[:, 2] = height
            if case == "landing":
                q[:, 2] += .003 + .0002 * (np.arange(worlds) % 8)
                v[:, 0], v[:, 2] = .12, -.25
            model.joint_q.assign(q.ravel())
            model.joint_qd.assign(v.ravel())
            measure(name, case, worlds, model, model.control(), links, writer, samples,
                    pipeline=pipeline, feet=feet, height=height, study=study, sweep=sweep)
    else:
        if name == "inline_four":
            model, links = inline_four(worlds)
        elif name == "payload":
            model, links = build(DIRECTORY / "g1_arms.txt", worlds, payload=True)
        else:
            model, links = build(DIRECTORY / f"{name}.txt", worlds)
        forces = None
        if name in ("inline_four", "payload"):
            forces = np.zeros((model.body_count, 6), dtype=np.float32)
            f = forces.reshape(worlds, -1, 6)
            if name == "inline_four":
                f[:, links[2], 1] = -80 - 5 * (np.arange(worlds) % 8)
            else:
                f[:, links[-1], 0] = 2 + .2 * (np.arange(worlds) % 8)
        measure(name, "joints", worlds, model, model.control(), links, writer, samples,
                forces=forces, study=study)


def main(worlds, names):
    wp.config.quiet = True
    wp.init()
    wp.set_device("cuda:0")
    failures = 0
    with open("steel.csv", "w") as output, open("steel-poses.csv", "w") as poses:
        writer = csv.writer(output, lineterminator="\n")
        samples = csv.writer(poses, lineterminator="\n")
        writer.writerow(["model", "case", "worlds", "preset", "trial", "steps", "wall_ms",
                         "world_steps_per_second", "joint_gap_m", "angle_error_rad",
                         "final_contacts", "min_gap_m", "root_dz_m", "root_x_m"])
        samples.writerow(["model", "case", "worlds", "preset", "world", "body",
                          "x", "y", "z", "qx", "qy", "qz", "qw"])
        for name in names:
            try:
                run(name, worlds, writer, samples)
            except Exception:
                traceback.print_exc()
                failures += 1
            output.flush()
            poses.flush()
    return int(failures > 0)


if __name__ == "__main__":
    names = sys.argv[2:]
    if names[0].startswith("--steps="):
        STEPS = int(names.pop(0).removeprefix("--steps="))
    raise SystemExit(main(int(sys.argv[1]), names))
