"""Independent impact metrics. Use the entire triangle surface for every solver."""

import csv

import numpy as np
from newton_runs import DENSITY, MASS, RADIUS, SKIN, K, grid
from rapide_runs import OUT, SRC, sweep


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def norm(x):
    return np.sqrt(dot(x, x))


def gaps(ball, q, faces):
    """Plane projection when inside a face, otherwise nearest clamped edge."""
    p = ball[:, None, :]
    a, b, c = (q[:, faces[:, i], :] for i in range(3))
    normal = np.cross(b - a, c - a)
    norm2 = dot(normal, normal)
    inside = norm2 > 1.0e-24
    closest = np.full(norm2.shape, np.inf)
    for x, y in ((a, b), (b, c), (c, a)):
        e = y - x
        d = p - x
        u = np.clip(dot(d, e) / np.maximum(dot(e, e), 1.0e-30), 0, 1)
        closest = np.minimum(closest, norm(d - u[..., None] * e))
        inside &= dot(np.cross(e, d), normal) >= 0
    plane = np.abs(dot(p - a, normal)) / np.sqrt(np.maximum(norm2, 1.0e-24))
    closest = np.minimum(closest, np.where(inside, plane, np.inf))
    return closest.min(axis=1) - RADIUS - SKIN


def metric(method, n, hz, it):
    name = f"{method}_{n}_{hz}_{it}"
    rest, faces = grid(n)
    series = np.fromfile(OUT / (name + ".bin")).reshape(-1, 9 + 2 * rest.size)
    steps = len(series) - 1
    row = {"method": method, "cells": n, "hz": hz, "iterations": it, "steps": steps}
    if (
        not np.isfinite(series).all()
        or steps != hz // 4
        or np.max(np.abs(series[:, :3])) > 1
        or np.max(np.abs(series[:, 9 : 9 + rest.size])) > 1
    ):
        return {**row, "status": "stopped"}
    ball = series[:, :3]
    q = series[:, 9 : 9 + rest.size].reshape(len(series), -1, 3)
    v = series[:, 9 + rest.size :].reshape(q.shape)
    rim = np.max(np.abs(rest), axis=1) > 0.1999
    np.testing.assert_allclose(q[0], rest, atol=1e-7)
    assert np.max(np.abs(q[:, rim] - rest[rim])) < 1e-6
    assert np.max(np.abs(v[0])) < 1.0e-6
    gap = gaps(ball, q, faces)
    vertex = norm(ball[:, None, :] - q).min(axis=1) - RADIUS - SKIN
    assert np.all(gap < vertex + 1e-9)
    # At t=0 a ball over either layout sees exactly 20 mm clearance.
    assert abs(gap[0] - 0.02) < 1e-7
    if method in ("surface", "shell"):
        assert gap.min() > 0
    # Check against initial kinetic energy without assuming either solver's
    # contact potential. Omit contact energy throughout (a lower bound).
    kinetic = (
        0.5
        * MASS
        * (
            dot(series[:, 3:6], series[:, 3:6])
            + 0.4 * RADIUS**2 * dot(series[:, 6:9], series[:, 6:9])
        )
    )
    np.testing.assert_allclose(kinetic[0], 0.05, atol=1.0e-8)
    row.update(
        status="ok",
        min_gap_mm=1000 * gap.min(),
        min_vertex_gap_mm=1000 * vertex.min(),
        max_depth_mm=1000 * (RADIUS + SKIN - ball[:, 2].min()),
        time_to_bottom_ms=1000 * ball[:, 2].argmin() / hz,
        end_vz=series[-1, 5],
        end_gap_mm=1000 * gap[-1],
        max_ball_ke_ratio=kinetic.max() / 0.05,
    )
    if method != "shell":
        masses = (
            np.bincount(faces.ravel(), minlength=len(rest))
            * (0.4 / n) ** 2
            * DENSITY
            / 6
        )
        edges = np.unique(
            np.sort(np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1),
            axis=0,
        )
        i, j = edges.T
        stretch = norm(q[:, i] - q[:, j]) - norm(rest[i] - rest[j])
        energy = kinetic + 0.5 * (dot(v, v) @ masses) + 0.5 * K * dot(stretch, stretch)
        row.update(
            max_energy_ratio=energy.max() / 0.05, end_energy_ratio=energy[-1] / 0.05
        )
        # Net support force from boundary-crossing springs at the step end.
        # The two sides of each internal impulse should cancel in the sum.
        rim_edges = rim[i] != rim[j]
        left, right = i[rim_edges], j[rim_edges]
        d = q[:, right] - q[:, left]
        support = K * stretch[:, rim_edges] / norm(d) * (rim[right] * 2.0 - 1.0)
        fz = dot(support, d[:, :, 2])
        momentum = MASS * series[:, 5] + v[:, :, 2] @ masses
        defect = np.diff(momentum) - fz[1:] / hz
        row["max_impulse_defect_Ns"] = np.max(np.abs(defect))
    if hz == 960 and it in (0, 10) and n in (8, 9):
        np.savetxt(
            OUT / (name + ".txt"), np.c_[ball[:, 2] * 1000, gap * 1000, series[:, 5]]
        )
    return row


def cases():
    for method, n, hz in sweep():
        yield method, n, hz, 0
    for k in (
        "vbd",
        "xpbd",
        "vbd-staggered",
        "xpbd-staggered",
        "vbd-lagged",
        "xpbd-lagged",
        "vbd-surface",
        "vbd-dat",
        "vbd-log",
        "soft-vbd-surface",
        "soft-vbd-dat",
        "soft-vbd-log",
    ):
        for n in (8, 9):
            for hz in (240, 480, 960, 1920):
                yield k, n, hz, 10
            if k in ("vbd", "vbd-surface", "vbd-dat", "vbd-log"):
                yield k, n, 960, 40

    for method in (
        "vbd-surface-staggered",
        "vbd-surface-lagged",
        "soft-vbd-surface-staggered",
        "soft-vbd-surface-lagged",
        "vbd-admm",
        "vbd-admm-damped",
        "vbd-admm-private",
        "vbd-admm-rho",
        "vbd-admm-bias",
        "vbd-admm-scaled",
        "vbd-admm-proximal",
    ):
        for n in (8, 9):
            yield method, n, 960, 10


def main():
    rows = [metric(*key) for key in cases()]
    with (SRC / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "cases", sum(r["status"] != "ok" for r in rows), "stopped")
    fields = [
        "min_gap_mm",
        "min_vertex_gap_mm",
        "max_depth_mm",
        "end_vz",
        "max_energy_ratio",
        "end_energy_ratio",
    ]
    print("method n iterations", *fields)
    for r in rows:
        if r["hz"] == 960:
            print(
                r["method"],
                r["cells"],
                r["iterations"],
                *[round(r.get(k, float("nan")), 4) for k in fields],
            )


if __name__ == "__main__":
    main()
