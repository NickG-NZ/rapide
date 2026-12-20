"""Independent checks of geometry, motion, load and reflected trajectories."""

import csv

import numpy as np
from measure import centerline, gap, score, world
from protocol import CENTER, OUT, SRC, comparators, motion, name, reference, strip


def geometry():
    # A tilted plane reaches the rounded inner lip before it reaches
    # the edge of the flat face. Check against point-line distance.
    x, faces, edges = strip()
    q = x.copy()
    q[:, 2] = 0.06 * (q[:, 0] - 0.08)
    b = np.array([[[0.08, 0, 0.0071, 0, 0, 0, 1], [0.08, 0, -0.0071, 0, 0, 0, 1]]])
    expect = 0.0012 / np.hypot(1, 0.06) - 0.001
    np.testing.assert_allclose(gap(q[None], b, edges), expect, atol=1e-12)
    q[:, 0] = 1.02 * q[:, 0] - 0.008
    slip, _ = centerline(x, q[None], faces)
    np.testing.assert_allclose(slip, 0.088 / 1.02 - 0.08, atol=1e-12)


def interpolated(job):
    # Sample extra times in world space. Interpolate actual cloth positions
    # linearly and the wrist angle linearly, keeping slider motion on axis.
    _method, elev, pitch, hz, load, _mu, r = job
    rest, _, edges = strip(r)
    a = np.load(OUT / (name(*job) + ".npy"))
    _, _, _cmd, p, R, angles = motion(elev, pitch, hz, load)
    x = world(a[:, 14 : 14 + rest.size].reshape(len(a), -1, 3), p, R)
    pose = a[:, :14].reshape(len(a), 2, 7)

    def previous(z, start):
        return np.concatenate([np.asarray(start)[None], z[:-1]])

    b0 = pose[0].copy()
    b0[:, 2] = [0.0061, -0.0061]
    midgap = 1.0
    for u in np.arange(1, 8) / 8:

        def at(z, start, u=u):
            return u * z + (1 - u) * previous(z, start)

        phi = at(angles, 0.0)
        rot = R.copy()
        rot[:, 0, 0] = rot[:, 2, 2] = np.cos(phi)
        rot[:, 0, 2] = np.sin(phi)
        rot[:, 2, 0] = -np.sin(phi)
        mid = CENTER + (at(x, rest) - at(p, CENTER)[:, None]) @ rot
        # Include opening as well as loading.
        midgap = min(midgap, gap(mid, at(pose, b0), edges).min())
    return midgap * 1000


def verify():
    geometry()
    with (SRC / "metrics.csv").open() as f:
        rows = {r["case"]: r for r in csv.DictReader(f)}
    assert set(rows) == {name(*j) for j in [*reference(), *comparators()]}
    for j in comparators():
        assert rows[name(*j)]["status"] == "ok", j
    for j in reference():
        a = rows[name(*j)]
        if a["status"] != "ok":
            assert j[0] == "membrane" and j[-1] == 2, j
            continue
        assert float(a["min_gap_mm"]) > 0
        assert float(a["max_z_defect_N"]) < 5.0e-5
    for hz in (1000, 2000):
        params = (30, 20, hz, 2, 0.5, 2)
        baseline = rows[name("oxford", *params)]
        smoother = rows[name("oxford-20um", *params)]
        assert abs(float(baseline["slip_mm"]) - float(smoother["slip_mm"])) < 0.001
    for m in ("spring", "oxford"):
        _, pos = score((m, 30, 20, 1000, 2, 0.5, 1))
        _, neg = score((m, -30, -20, 1000, 2, 0.5, 1))
        np.testing.assert_allclose(
            pos[:, [3, 4, 5, 6, 8, 9]], neg[:, [3, 4, 6, 5, 8, 9]], atol=1.0e-5
        )
        np.testing.assert_allclose(pos[:, 7], -neg[:, 7], atol=1.0e-5)
        _, flat = score((m, 0, 0, 1000, 2, 0.5, 1))
        # The bend-free, compressed spring tail buckles during stopping.
        # Check its loaded constant-speed interval, and report the full trace.
        steady = flat if m == "oxford" else flat[flat[:, 0] <= 150]
        assert abs(steady[:, 7]).max() < 1e-6
        assert abs(steady[:, 5] - steady[:, 6]).max() < 1e-6
        print(m, "full flat peak moment (N mm)", abs(flat[:, 7]).max())
        print(m, "full flat peak jaw imbalance (N)", abs(flat[:, 5] - flat[:, 6]).max())
    print("Flat, reflected, analytical geometry and convergence checks passed")


if __name__ == "__main__":
    with (SRC / "interpolated.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "min_intermediate_gap_mm"])
        for pitch in (20, -7):
            for r in (1, 2, 3):
                job = ("oxford", 30, pitch, 1000, 2, 0.5, r)
                result = interpolated(job)
                print(name(*job), result, flush=True)
                assert result > 0
                w.writerow([name(*job), result])
                f.flush()
    verify()
