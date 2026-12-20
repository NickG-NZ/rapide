"""Measure the vertical part of the falling sheet, in its material coordinates."""

import csv
from pathlib import Path

import numpy as np

OUT = Path("build/hammock")
SRC = Path(__file__).resolve().parent
CASES = ("sliding", "soft", "light", "fine")
HZ = 120


def load(name):
    path = OUT / name
    with (path / "scene.txt").open() as f:
        base, count, hz = map(int, f.readline().split())
        pins = list(map(int, f.readline().split()))
        faces = np.loadtxt(f, dtype=np.int32)
    assert hz == HZ and len(set(pins)) == 4
    x = np.fromfile(path / "xyz.bin").reshape(-1, base + count, 3)
    assert np.isfinite(x).all() and (x[:, pins] == x[0, pins]).all()
    return x, base, faces, pins


def size(x, faces):
    a, b, c = (x[faces[:, i]] for i in range(3))
    edges = np.stack((a - b, b - c, c - a), axis=0)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2, np.linalg.norm(
        edges, axis=2
    )


def reference_row(z, x, ids):
    # Trapezoidal integration on a material line. The fine mesh includes
    # all old vertices as well as the midpoint of each old edge.
    row = np.flatnonzero(ids)
    row = row[np.argsort(x[row, 0])]
    length = np.linalg.norm(np.diff(x[row], axis=0), axis=1)
    assert np.isclose(length.sum(), 0.36)
    return 0.5 * (z[:, row[1:]] + z[:, row[:-1]]) @ length / length.sum()


def measure(name):
    x, base, f, pins = load(name)
    ref, b0, f0, p0 = load(Path(name).parent / "sliding")
    for upper in (False, True):
        a = x[0, base:] if upper else x[0, :base]
        b = ref[0, b0:] if upper else ref[0, :b0]
        # Original vertices retain their indices within each sheet.
        np.testing.assert_array_equal(a[: len(b)], b)
        af = f[(f[:, 0] >= base) == upper] - (base if upper else 0)
        bf = f0[(f0[:, 0] >= b0) == upper] - (b0 if upper else 0)
        areas, edges = size(a, af)
        original, old_edges = size(b, bf)
        np.testing.assert_allclose(areas.sum(), original.sum(), atol=1e-13)
        np.testing.assert_allclose(
            edges,
            old_edges.mean() * (0.5 if Path(name).name == "fine" else 1),
            atol=1e-13,
        )
        assert len(af) == len(bf) * (4 if Path(name).name == "fine" else 1)
    np.testing.assert_array_equal(x[0, pins], ref[0, p0])
    return motion(name, x, base, f)


def motion(name, x, base, faces):
    """Score the blue sheet and check each step against the recorder."""
    q = x[:, base:]
    triangles = faces[faces[:, 0] >= base] - base
    areas, _ = size(q[0], triangles)
    z = q[:, :, 2]
    bottom = z[0].min()
    peak = z[0].max()
    middle = (peak + bottom) / 2
    top = reference_row(z, q[0], np.isclose(z[0], peak))
    mid = reference_row(z, q[0], np.isclose(z[0], middle))
    top_half = z[0, triangles].mean(axis=1) > middle
    assert np.isclose(areas[top_half].sum(), areas.sum() / 2)
    vertical = []
    for p in q:
        a, b, c = (p[triangles[:, j]] for j in range(3))
        normals = np.cross(b - a, c - a)
        norm = np.linalg.norm(normals, axis=1)
        assert (norm > 0).all()
        sine = abs(normals[:, 2]) / norm

        def fraction(angle, mask=slice(None), sine=sine):
            threshold = np.sin(np.deg2rad(angle))
            return 100 * np.average(sine[mask] < threshold, weights=areas[mask])

        vertical.append(
            [fraction(15), fraction(15, top_half), fraction(10), fraction(20)]
        )
    whole, upper, tight, loose = np.array(vertical).T
    with (OUT / name / "steps.csv").open() as f:
        steps = list(csv.DictReader(f))[: len(x)]
    assert len(steps) == len(x)
    for k, s in enumerate(steps):
        assert int(s["step"]) == k and int(s["intersections"]) == 0
        assert (
            float(s["update_m_s"]) <= 1e-4 and float(s["min_distance_mm"] or "inf") > 0
        )
    sag = -1000 * x[:, :base, 2].min(axis=1)
    np.testing.assert_allclose(sag, [-float(s["hammock_low_mm"]) for s in steps])
    assert np.isclose(whole[0], 100) and np.isclose((top - mid)[0], peak - middle)
    metrics = {
        "near_vertical_pct": whole,
        "upper_near_vertical_pct": upper,
        "within_10_pct": tight,
        "within_20_pct": loose,
        "upper_rise_mm": 1000 * (top - mid),
        "top_edge_z_mm": 1000 * top,
        "top_edge_vz_m_s": HZ * np.diff(top, prepend=top[0]),
        "sheet_height_mm": 1000 * np.ptp(z, axis=1),
        "sag_mm": sag,
    }
    return steps, metrics


def first_below(values, limit):
    indices = np.flatnonzero(values < limit)
    return indices[0] if len(indices) else None


def summary(name, steps, m):
    contact = next(i for i, r in enumerate(steps) if int(r["contacts"]) > 0)
    result = {"case": name, "contact_ms": 1000 * contact / HZ}
    for key in ["within_10_pct", "near_vertical_pct", "within_20_pct"]:
        first = first_below(m[key], 50)
        assert first is not None
        result[key + "_below_half_after_contact_ms"] = 1000 * (first - contact) / HZ
    rise = m["upper_rise_mm"]
    result.update(
        upper_rise_halved_after_contact_ms=1000
        * (first_below(rise, 0.5 * rise[0]) - contact)
        / HZ,
        upper_rise_200ms_mm=rise[24],
        upper_rise_400ms_mm=rise[48],
        upper_rise_600ms_mm=rise[72],
        sheet_height_600ms_mm=m["sheet_height_mm"][72],
        sheet_height_end_mm=m["sheet_height_mm"][-1],
        peak_sag_mm=max(m["sag_mm"]),
        end_sag_mm=m["sag_mm"][-1],
        upright_at_200ms_pct=m["near_vertical_pct"][24],
        top_velocity_200ms_m_s=m["top_edge_vz_m_s"][24],
        minimum_gap_mm=min(float(r["min_distance_mm"] or "inf") for r in steps),
        maximum_residual_N=max(float(r["residual_N"]) for r in steps),
    )
    return result


def save(file, rows):
    with (SRC / file).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (np.floating, float)) else v
                    for k, v in r.items()
                }
            )


if __name__ == "__main__":
    t = []
    rows = []
    for case in CASES:
        s, m = measure("matched/" + case)
        assert len(s) == 2 * HZ + 1
        rows.append(summary(case, s, m))
        for k, step in enumerate(s):
            t.append(dict(case=case, **step, **{name: v[k] for name, v in m.items()}))
    save("sensitivity.csv", rows)
    save("histories.csv", t)
