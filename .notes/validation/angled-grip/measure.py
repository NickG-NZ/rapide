"""Score solver trajectories using a common wrist-frame geometry and world balance."""

import csv

import numpy as np
from protocol import (
    CENTER,
    DENSITY,
    DRAG,
    HALF,
    JAW_MASS,
    OUT,
    SKIN,
    SRC,
    SUPPORT,
    K,
    comparators,
    motion,
    name,
    reference,
    strip,
)
from score import normal_clearance


def centerline(rest, x, faces):
    # Folds in the free tail do not affect the unique ray through the nip.
    # Require a single material coordinate across all center hits.
    def det(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    a, b, c = (x[:, i, :2] for i in faces.T)
    p = CENTER[:2] - a
    d = det(b - a, c - a)
    nondeg = abs(d) > 1e-16
    den = np.where(nondeg, d, 1)
    u, v = det(p, c - a) / den, det(b - a, p) / den
    hits = nondeg & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    coords = rest[faces, 0]
    pos = (1 - u - v) * coords[:, 0] + u * coords[:, 1] + v * coords[:, 2]
    lo = np.where(hits, pos, np.inf).min(axis=1)
    hi = np.where(hits, pos, -np.inf).max(axis=1)
    if not np.isfinite(lo).all() or np.any(hi - lo > 1.0e-7):
        raise ValueError("centerline not unique")
    return lo - CENTER[0], int((d <= 0).sum(axis=1).max())


def gap(q, b, edges):
    # Include the rounded skin around each inner lip. Within the pad width
    # a projected triangle is a triangle in xz. Its closest point to a lip
    # is on a projected edge unless the lip is inside (caught by face clip).
    g = normal_clearance(q, b, edges)
    for j, s in enumerate((1, -1)):
        v = b[:, j, 3:6]
        w = b[:, j, 6]
        x = q - b[:, j, None, :3]
        t = 2 * np.cross(v[:, None], x)
        r = x - w[:, None, None] * t + np.cross(v[:, None], t)
        p = r[:, :, [0, 2]]
        a = p[:, edges[:, 0]]
        u = p[:, edges[:, 1]] - a

        def dot(c, d):
            return np.einsum("...i,...i->...", c, d)

        for end in [-1, 1]:
            z = a - [HALF[0] * end, -s * HALF[2]]
            t = np.clip(-dot(z, u) / np.maximum(dot(u, u), 1.0e-30), 0.0, 1.0)
            d = z + t[:, :, None] * u
            g = np.minimum(g, np.sqrt(dot(d, d).min(axis=1)) - SKIN)
    return g


def second(x, start, hz):
    return hz**2 * np.diff(np.concatenate([start[None], start[None], x]), n=2, axis=0)


def world(local, p, R):
    return (local - CENTER) @ R.transpose(0, 2, 1) + p[:, None]


def score(job):
    method, elev, pitch, hz, load, mu, r = job
    label = name(*job)
    t, d, cmd, p, R, angle = motion(elev, pitch, hz, load)
    rest, faces, edges = strip(r)
    a = np.load(OUT / (label + ".npy"))
    row = {
        "case": label,
        "solver": method,
        "elevation": elev,
        "pitch": pitch,
        "hz": hz,
        "load_N": load,
        "mu": mu,
        "refine": r,
        "steps": len(a),
        "status": "ok",
    }
    if len(a) != len(t) or not np.isfinite(a).all():
        row["status"] = "incomplete"
        return row, None
    proxy = method.startswith(("vbd", "steel"))
    shell = not proxy and method != "spring"
    pose = a[:, :14].reshape(len(t), 2, 7)
    q = a[:, 14 : 14 + rest.size].reshape(len(t), -1, 3)
    x = world(q, p, R)
    pins = rest[:, 0] == 0.0
    assert np.max(abs(x[:, pins] - rest[pins])) < 2e-7
    press = cmd > 0
    late = (d >= 0.018) & (d <= 0.022)
    last = round(0.16 * hz) - 1
    try:
        clearance = gap(q[press], pose[press], edges)
        slip, flips = centerline(rest, q[press], faces)
    except ValueError as e:
        row["status"] = str(e)
        return row, None
    start = CENTER + np.array([[0, 0, 0.0061], [0, 0, -0.0061]])
    z = pose[:, :, 2]
    acc = second(world(pose[:, :, :3], p, R), start, hz)
    prev = np.vstack([start[:, 2], z[:-1]])
    prevv = np.diff(prev, axis=0, prepend=start[None, :, 2]) * hz
    nz = (
        JAW_MASS * np.einsum("tbi,ti->tb", acc, R[:, :, 2])
        + DRAG * prevv
        + SUPPORT * prev.mean(axis=1)[:, None]
    )
    outward = cmd[:, None] + np.array([1.0, -1.0]) * nz
    # If only the jaw forces and pinned boundary act on the strip, the
    # contact wrench on the jaws follows from linear and angular momentum.
    masses = (
        np.bincount(faces.ravel())
        * (0.01 / r) ** 2
        * (1.76818 if shell else DENSITY)
        / 6
    )
    masses[pins] = 0.0
    ma = second(x, rest, hz) * masses[None, :, None]
    if shell:
        # The C++ model saves both components of the boundary reaction.
        anchor = R[:, :, 0] * a[:, -7, None] + R[:, :, 2] * a[:, -6, None]
    else:
        i, j = edges[pins[edges[:, 0]] != pins[edges[:, 1]]].T
        i, j = np.where(pins[i], i, j), np.where(pins[i], j, i)
        delta = x[:, i] - x[:, j]
        ratio = np.linalg.norm(rest[i] - rest[j], axis=-1) / np.linalg.norm(
            delta, axis=2
        )
        anchor = K * ((1 - ratio)[:, :, None] * delta).sum(axis=1)
    reaction = anchor - ma.sum(axis=1)
    arm = rest[0] - p
    moment = np.cross(arm, anchor) - np.cross(x - p[:, None], ma).sum(axis=1)
    local = np.einsum("ti,tij->tj", reaction, R)
    if not proxy:
        np.testing.assert_allclose(local[:, [0, 2]], a[:, -10:-8], atol=5e-5)
        np.testing.assert_allclose(moment[:, 1], a[:, -8], atol=5e-6)
        np.testing.assert_allclose(outward, a[:, -4:-2], atol=1e-6)
        assert clearance.min() > 0
    axis = np.deg2rad(elev)
    resistance = -reaction @ np.array([np.cos(axis), 0, np.sin(axis)])
    torque = 1000 * moment[:, 1]
    onset = np.flatnonzero(slip[: last + 1] >= 0.0005)
    # Angle between the free span and the pad at the end of travel,
    # measured with a 10 mm chord in undeformed material coordinates.
    mid = 2 * r * (12 * r + 1)
    direction = q[last, mid + 4 * r] - q[last, mid + 3 * r]
    bend = np.degrees(np.arctan2(direction[2], direction[0]))
    defect = outward[:, 0] - outward[:, 1] - local[:, 2]
    row.update(
        slip_mm=1000 * slip[last],
        onset_mm=1000 * d[onset[0]] if len(onset) else "",
        path_N=resistance[late].mean(),
        axial_N=-local[late, 0].mean(),
        top_N=outward[late, 0].mean(),
        bottom_N=outward[late, 1].mean(),
        moment_Nmm=torque[late].mean(),
        moment_rms_Nmm=np.sqrt((torque[late] ** 2).mean()),
        max_reversed_faces=flips,
        moment_sd_Nmm=torque[late].std(),
        peak_moment_Nmm=abs(torque[press]).max(),
        span_angle_deg=bend,
        min_gap_mm=1000 * clearance.min(),
        midplane_mm=1000 * abs(z[press].mean(axis=1)).max(),
        max_bending_uJ=1e6 * a[press, -5].max() if shell else "",
        end_stroke_gap_mm=1000 * clearance[last],
        release_gap_mm=1000 * (z[-1, 0] - z[-1, 1] - 2 * (HALF[2] + SKIN)),
        max_z_defect_N=abs(defect[press]).max(),
        peak_defect_ms=1000 * t[press][abs(defect[press]).argmax()],
        mean_late_z_defect_N=defect[late].mean(),
        rms_late_z_defect_N=np.sqrt((defect[late] ** 2).mean()),
    )
    times = np.c_[
        t * 1000,
        d * 1000,
        np.rad2deg(angle),
        resistance,
        -local[:, 0],
        outward,
        torque,
        np.r_[1000 * slip, np.full((~press).sum(), np.nan)],
        np.r_[1000 * clearance, np.full((~press).sum(), np.nan)],
        a[:, -5] * 1e6 if shell else np.full(len(t), np.nan),
    ]
    return row, times


def main():
    rows = []
    samples = []
    for job in [*reference(), *comparators()]:
        r, trace = score(job)
        rows.append(r)
        print(
            r["case"],
            r["status"],
            *[
                round(float(r[k]), 4) if r.get(k) != "" else "-"
                for k in [
                    "slip_mm",
                    "path_N",
                    "top_N",
                    "bottom_N",
                    "moment_Nmm",
                    "span_angle_deg",
                    "min_gap_mm",
                    "max_bending_uJ",
                ]
                if k in r
            ],
            flush=True,
        )
        if trace is not None and job[1:] in (
            (30, 20, 1000, 2, 0.5, 1),
            (30, 20, 2000, 2, 0.5, 1),
            (30, -7, 1000, 2, 0.5, 1),
            (30, 0, 1000, 2, 0.5, 1),
            (30, 20, 1000, 2, 0.5, 2),
            (30, -7, 1000, 2, 0.5, 2),
        ):
            samples.extend(
                [
                    [r["case"], *[round(y, 7) if np.isfinite(y) else "" for y in line]]
                    for line in trace
                ]
            )
    with (SRC / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, dict.fromkeys(k for x in rows for k in x), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    with (SRC / "traces.csv").open("w", newline="") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(
            [
                "case",
                "ms",
                "stroke_mm",
                "pitch_deg",
                "path_N",
                "axial_N",
                "top_N",
                "bottom_N",
                "moment_Nmm",
                "slip_mm",
                "gap_mm",
                "bending_uJ",
            ]
        )
        c.writerows(samples)


if __name__ == "__main__":
    main()
