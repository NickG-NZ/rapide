"""Read both trajectory formats. Use independent spring tension and face gaps."""

import csv

import numpy as np
from cases import (
    DENSITY,
    DRAG,
    HALF,
    JAW_MASS,
    OUT,
    SKIN,
    SRC,
    K,
    X,
    key,
    newton_cases,
    rapide_cases,
    schedule,
    strip,
)


def normal_clearance(x, pose, edges):
    # Transform into each pad frame. No y clipping is necessary when the
    # entire strip fits inside the pad width. Extremal z over each clipped
    # triangle is attained at a vertex or an edge/footprint intersection.
    values = []
    for i, s in enumerate((1, -1)):
        p = pose[:, i, :3]
        a = pose[:, i, 3:6]
        w = pose[:, i, 6]
        r = x - p[:, None, :]
        t = 2 * np.cross(a[:, None, :], r)
        local = r - w[:, None, None] * t + np.cross(a[:, None, :], t)
        if np.max(abs(local[:, :, 1])) >= HALF[1]:
            raise ValueError("strip exceeded pad width")
        u = local[:, :, 0]
        z = -s * local[:, :, 2] - HALF[2] - SKIN
        closest = np.where(abs(u) <= HALF[0], z, np.inf).min(axis=1)
        left, right = edges.T
        dx = u[:, right] - u[:, left]
        for plane in (-HALF[0], HALF[0]):
            f = (plane - u[:, left]) / np.where(dx == 0, 1, dx)
            valid = (dx != 0) & (f >= 0) & (f <= 1)
            crossing = z[:, left] + f * (z[:, right] - z[:, left])
            closest = np.minimum(closest, np.where(valid, crossing, np.inf).min(axis=1))
        values.append(closest)
    return np.minimum(*values)


def material_at_center(rest, x, faces):
    # Invert the projected piecewise linear map under the center of the jaws.
    def area(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    a, b, c = (x[:, f, :2] for f in faces.T)
    p = np.array([X, 0.0]) - a
    d = area(b - a, c - a)
    if np.any(d <= 0):
        raise ValueError("fold or inversion")
    u = area(p, c - a) / d
    v = area(b - a, p) / d
    inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    if not inside.any(axis=1).all():
        raise ValueError("center uncovered")
    mat = rest[faces, 0]
    xref = (1 - u - v) * mat[:, 0] + u * mat[:, 1] + v * mat[:, 2]
    return xref[np.arange(len(x)), inside.argmax(axis=1)] - X


def analyze(method, load, speed, hz, mu, refine):
    name = key(method, load, speed, hz, mu, refine)
    data = np.load(OUT / (name + ".npy"))
    inputs = schedule(hz, speed, load)
    row = {
        "method": method,
        "load_N": load,
        "speed_m_s": speed,
        "hz": hz,
        "mu": mu,
        "refine": refine,
        "steps": len(data),
        "status": "ok",
    }
    release = np.flatnonzero(inputs[:, 2] < 0)[0]
    rest, faces, edges = strip(refine)
    row["max_coordinate_m"] = (
        np.max(np.abs(data[:, 29 : 29 + rest.size])) if len(data) else 0.0
    )
    invalid = (
        len(data) != len(inputs)
        or not np.isfinite(data).all()
        or row["max_coordinate_m"] > 0.3
    )
    if invalid:
        if len(data) <= release or not np.isfinite(data[:release]).all():
            row["status"] = "stopped before release"
            return row, None
        row["status"] = "stopped after opening"
        data = data[:release]
    np.testing.assert_allclose(inputs[: len(data)], data[:, :3])
    t, d, cmd = data[:, :3].T
    pose = data[:, 3:17].reshape(-1, 2, 7)
    vz = data[:, 17:29].reshape(-1, 2, 6)[:, :, 2]
    x = data[:, 29 : 29 + rest.size].reshape(len(t), -1, 3)
    v = data[:, 29 + rest.size : 29 + 2 * rest.size].reshape(x.shape)
    pins = rest[:, 0] == 0
    assert np.max(abs(x[:, pins, 0] + d[:, None])) < 1e-7
    prev = np.vstack([np.zeros(2), vz[:-1]])
    normal = cmd[:, None] + (JAW_MASS * hz * (vz - prev) + DRAG * prev) * np.array(
        [1, -1]
    )
    stop = release - round(0.02 * hz) - 1
    hold = release - 1
    press = slice(0, release)
    try:
        gap = normal_clearance(x[press], pose[press], edges)
        slip = material_at_center(rest, x[press], faces)
    except ValueError as error:
        row["status"] = str(error)
        return row, None
    # Newton and Rapide use the same springs except for the Oxford variant.
    if method.startswith("oxford"):
        pull = data[:, -4]
        grip = data[:, -3]
    else:
        left, right = edges.T
        i, j = edges[pins[left] != pins[right]].T
        i, j = np.where(pins[i], i, j), np.where(pins[i], j, i)
        assert pins[i].all()
        dx = x[:, j] - x[:, i]
        ratio = np.linalg.norm(rest[j] - rest[i], axis=-1) / np.linalg.norm(dx, axis=-1)
        pull = K * ((1 - ratio) * dx[:, :, 0]).sum(axis=1)
        masses = np.bincount(faces.ravel()) * DENSITY * (0.01 / refine) ** 2 / 6
        masses[pins] = 0
        momentum = v[:, :, 0] @ masses
        grip = pull + hz * np.diff(momentum, prepend=0.0)
    if not method.startswith(("vbd", "steel")):
        np.testing.assert_allclose(normal.mean(axis=1), data[:, -5], atol=1e-8)
        np.testing.assert_allclose(pull, data[:, -4], atol=1e-8)
        np.testing.assert_allclose(grip, data[:, -3], atol=1e-5)
        np.testing.assert_allclose(gap, data[:release, -2], atol=1e-9)
    late = (d >= 0.018) & (d <= 0.022)
    onset = np.flatnonzero(slip[: stop + 1] >= 0.0005)
    axis = pose[press, :, :2] - np.array([X, 0])
    center = pose[press, :, 2].mean(axis=1)
    row.update(
        onset_mm=1000 * d[onset[0]] if len(onset) else "",
        slip_mm=1000 * slip[stop],
        hold_slip_mm=1000 * slip[hold],
        pull_N=pull[late].mean(),
        pull_sd_N=pull[late].std(),
        peak_pull_N=pull[: stop + 1].max(),
        grip_N=grip[late].mean(),
        normal_N=normal[late].mean(),
        min_gap_mm=1000 * gap.min(),
        midplane_mm=1000 * abs(center).max(),
        guide_um=1e6 * np.linalg.norm(axis, axis=2).max(),
        tilt_mrad=2000 * np.arcsin(np.linalg.norm(pose[press, :, 3:6], axis=2).max()),
        release_gap_mm=1000 * (pose[-1, 0, 2] - pose[-1, 1, 2] - 2 * (HALF[2] + SKIN)),
        final_pull_N=pull[-1],
        work_mJ=1000 * np.dot(pull, np.diff(d, prepend=0)),
        elapsed_s=data[:, 29 + 2 * rest.size].sum(),
    )
    trace = np.c_[
        t * 1000,
        d * 1000,
        pull,
        grip,
        normal.mean(axis=1),
        np.r_[1000 * slip, np.full(len(t) - release, np.nan)],
        np.r_[1000 * gap, np.full(len(t) - release, np.nan)],
        pose[:, :, 2] * 1000,
    ]
    if row["status"] != "ok":
        row["final_pull_N"] = row["release_gap_mm"] = ""
    else:
        side = x[:, edges[:, 0]] - x[:, edges[:, 1]]
        stretch = np.linalg.norm(side, axis=2) / np.linalg.norm(
            rest[edges[:, 0]] - rest[edges[:, 1]], axis=1
        )
        row["peak_edge_ratio"] = stretch.max()
        row["postrelease_speed_m_s"] = np.linalg.norm(v[release:], axis=2).max()
    return row, trace


def main():
    rows = []
    traces = []
    for job in [*rapide_cases(), *newton_cases()]:
        r, trace = analyze(*job)
        rows.append(r)
        print(
            key(*job),
            r["status"],
            *(
                round(r[k], 4)
                for k in ["pull_N", "slip_mm", "min_gap_mm", "midplane_mm", "normal_N"]
                if k in r
            ),
        )
        if (
            trace is not None
            and job[1:3] == (2, 0.24)
            and job[3] in (1000, 2000)
            and job[4:] == (0.5, 1)
        ):
            traces.extend(
                [
                    [
                        key(*job),
                        *[round(y, 7) if np.isfinite(y) else "" for y in sample],
                    ]
                    for sample in trace
                ]
            )
    with (SRC / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, dict.fromkeys(k for row in rows for k in row), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    with (SRC / "traces.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "time_ms",
                "stroke_mm",
                "pull_N",
                "grip_N",
                "normal_N",
                "slip_mm",
                "gap_mm",
                "upper_z_mm",
                "lower_z_mm",
            ]
        )
        writer.writerows(traces)


if __name__ == "__main__":
    main()
