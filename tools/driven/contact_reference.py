"""Dense 18-DOF ANYmal reference. No Rapide, Newton, PGS or GPU dependency."""
from pathlib import Path

import numpy as np

from contact_accuracy import DT, G, HEIGHT, MU, rotate

ASSETS = Path(__file__).resolve().parents[2] / "examples/models/robots"


def cross(r):
    x, y, z = r
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(q):
    return rotate(q, np.eye(3)).T


def assemble():
    """COM Jacobians in world axes for a fixed standing configuration."""
    raw = np.array([s.split()[1:] for s in (ASSETS / "anymal_c.txt").read_text().splitlines()], float)
    mass = raw[:, 1]
    stance = [0., .4, -.8]*2 + [0., -.4, .8]*2
    n = len(raw)
    origin, R = np.zeros((n, 3)), np.zeros((n, 3, 3))
    V, W = np.zeros((2, n, 3, 18))
    origin[0, 2] = HEIGHT
    R[0] = V[0, :, :3] = W[0, :, 3:6] = np.eye(3)
    M = np.zeros((18, 18))
    for i, row in enumerate(raw):
        if i:
            a = int(row[0]) - 1
            d = R[a] @ row[11:14]
            origin[i] = origin[a] + d
            A = R[a] @ rotation(row[14:18])
            c, s = np.cos(stance[i-1]), np.sin(stance[i-1])
            R[i] = A @ [[c, -s, 0], [s, c, 0], [0, 0, 1]] @ rotation(row[18:22]).T
            V[i] = V[a] - cross(d) @ W[a]
            W[i] = W[a]
            W[i, :, i+5] = A[:, 2]
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = row[5:11]
        inertia += np.triu(inertia, 1).T
        M += W[i].T @ R[i] @ inertia @ R[i].T @ W[i]
    feet = np.loadtxt(ASSETS / "anymal_c.feet", skiprows=1)
    J = []
    for body, x, y, z, radius in feet:
        i = int(body) - 1
        arm = R[i] @ [x, y, z] - [0, 0, radius]
        assert abs(origin[i, 2] + arm[2]) < 1e-12
        J.append(V[i] - cross(arm) @ W[i])
    com = np.einsum("ijk,ik->ij", R, raw[:, 2:5])
    V -= np.array([cross(r) for r in com]) @ W
    M += np.einsum("i,ijk,ijl->kl", mass, V, V)
    M[6:, 6:] += (.06 + DT * (5 + DT * 150)) * np.eye(12)
    J = np.vstack(J)
    response = np.linalg.solve(M, J.T)
    assert np.linalg.eigvalsh(J @ response).min() > 0
    return mass, origin+com, R, V, W, J, response


def solve(D, free, seed):
    """Simultaneous normal projection and tangential disk fixed point."""
    step = .8 / np.linalg.eigvalsh(D)[-1]
    p = np.zeros((4, 3))
    p[:, 2] = seed
    for _ in range(50000):
        v = (free + D @ p.ravel()).reshape(4, 3)
        trial = p - step*v
        normal = np.maximum(trial[:, 2], 0.)
        trial[:, 2] = normal
        length = np.linalg.norm(trial[:, :2], axis=1)
        trial[:, :2] *= np.minimum(1., MU*normal / np.maximum(1e-100, length))[:, None]
        if np.max(np.abs(trial - p)) < 2e-13 * step:
            # Check Signorini conditions, cone and dissipation independently.
            assert min(v[:, 2]) > -1e-11 and max(np.abs(p[:, 2]*v[:, 2])) < 1e-10
            assert max(np.linalg.norm(p[:, :2], axis=1) - MU*p[:, 2]) < 1e-11
            dissipation = (p[:, :2]*v[:, :2]).sum(axis=1)
            assert max(abs(dissipation + MU*p[:, 2]*np.linalg.norm(v[:, :2], axis=1))) < 1e-10
            return p
        p = trial
    raise RuntimeError("Dense reference failed to converge")


def observed_gaps(initial, feet):
    """Reconstruct the sphere bottoms from reported COM poses in FP64."""
    com = np.array([s.split()[3:6] for s in (ASSETS / "anymal_c.txt").read_text().splitlines()], float)
    ids = feet[:, 0].astype(int) - 1
    arm = rotate(initial[:, ids, 3:7], feet[:, 1:4] - com[ids])
    return initial[:, ids, 2] + arm[..., 2] - feet[:, 4]


def reference(rows, gaps=None):
    mass, pos, R, V, W, J, response = assemble()
    states, impulses = [], []
    for i, (z, vx, vz, fx, fz) in enumerate(rows):
        assert fx == fz == 0
        # Zero spin, joint rates and target errors. Gravity is a free translation.
        speed = np.zeros(18)
        speed[:3] = [vx, 0, vz - DT*G]
        free = J @ speed
        gap = z - HEIGHT if gaps is None else gaps[i]
        free[2::3] += (np.maximum(gap, 0.) + .2*np.minimum(gap, 0.))/DT
        p = solve(J @ response, free, 0.)
        other = solve(J @ response, free, 1.)
        np.testing.assert_allclose(p, other, atol=1e-9, rtol=0.)
        speed += response @ p.ravel()
        vel = V @ speed
        impulse = (mass[:, None]*(vel - [vx, 0, vz - DT*G])).sum(axis=0)
        np.testing.assert_allclose(p.sum(axis=0), impulse, atol=1e-11, rtol=0.)
        states.append(np.hstack([vel, W @ speed]))
        impulses.append(impulse)
    return mass, pos, R, np.stack(states), np.stack(impulses)
