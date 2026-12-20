"""Advance Newton in gripper coordinates with a world-space free predictor."""

import numpy as np
import warp as wp
from protocol import (
    CENTER,
    DRAG,
    JAW_MASS,
    OUT,
    SUPPORT,
    comparators,
    motion,
    name,
    strip,
)


def run(method, elev, pitch, hz, load, mu, r):
    from newton_grip import setup

    label = name(method, elev, pitch, hz, load, mu, r)
    _m, solver, a, c, ctrl, pipeline, contacts, pins = setup(method, mu, r)
    _t, _d, cmd, path, rot, _ = motion(elev, pitch, hz, load)
    world = strip(r)[0]
    velocity = np.zeros_like(world)
    jaw_world = a.body_q.numpy()[:, :3].astype(float)
    jaw_vel = np.zeros((2, 3))
    history = []
    for i, (p, R) in enumerate(zip(path, rot, strict=True)):
        a.clear_forces()
        q = a.particle_q.numpy()
        # The predictor is inertial in world coordinates. A uniform rotation
        # and translation maps it into this step's final wrist frame.
        target = CENTER + (world + velocity / hz - p) @ R
        q[pins] = target[pins]
        a.particle_qd.numpy()[:] = (target - q) * hz
        a.particle_qd.numpy()[pins] = 0
        z = a.body_q.numpy()[:, 2].astype(float)
        vz = a.body_qd.numpy()[:, 2].astype(float)
        free = (jaw_world + jaw_vel / hz - p) @ R[:, 2]
        correction = JAW_MASS * hz**2 * (free - z - vz / hz)
        ctrl.joint_f.numpy()[:] = (
            np.array([-1.0, 1.0]) * cmd[i] - DRAG * vz - SUPPORT * z.mean() + correction
        )
        if contacts is not None:
            pipeline.collide(a, contacts)
        solver.step(a, c, ctrl, contacts, 1 / hz)
        a, c = c, a
        q = a.particle_q.numpy().astype(float)
        b = a.body_q.numpy().astype(float)
        world_next = (q - CENTER) @ R.T + p
        jaw_next = (b[:, :3] - CENTER) @ R.T + p
        np.testing.assert_allclose(world_next[pins], world[pins], atol=2e-7)
        world_next[pins] = world[pins]
        velocity = (world_next - world) * hz
        jaw_vel = (jaw_next - jaw_world) * hz
        world, jaw_world = world_next, jaw_next
        row = np.r_[b.ravel(), q.ravel()]
        history.append(row)
        if (
            not np.isfinite(row).all()
            or np.max(abs(q)) > 0.30
            or np.max(abs(b[:, 2])) > 0.10
            or b[0, 2] < b[1, 2] + 0.01
        ):
            break
    np.save(OUT / (label + ".npy"), history)
    print(label, len(history), b[:, 2], flush=True)


if __name__ == "__main__":
    wp.init()
    for j in comparators():
        run(*j)
