"""Replay the lighter GAUGE satin and compare with the same Oxford geometry."""

import argparse

import numpy as np
from render import export, frames
from sensitivity import HZ, OUT, SRC, load, motion, save, size, summary
from upright import pair

OXFORD = "long/fine"
SATIN = "long/satin-oxford"
SECONDS = 3
END = SECONDS * HZ


def hammock_deformation(x, faces):
    # The hammock starts flat in XY, with warp along X. Map those two
    # directions through each triangle to see how far they depart from 90°.
    i, j, k = faces.T

    def edges(p):
        return np.stack((p[j] - p[i], p[k] - p[i]), axis=-1)

    rest_inv = np.linalg.inv(edges(x[0])[:, :2, :])
    for p in x:
        grad = edges(p) @ rest_inv
        u, v = grad[:, :, 0], grad[:, :, 1]
        area_ratio = np.linalg.norm(np.cross(u, v), axis=1)
        assert area_ratio.min() > 0
        dot = (u * v).sum(axis=1)
        shear = np.rad2deg(np.arctan2(abs(dot), area_ratio))
        yield area_ratio.min(), shear.max(), np.percentile(shear, 95)


def check():
    ref, b, faces, anchors = load(OXFORD)
    x, base, f, pins = load(SATIN)
    assert x.shape == ref.shape and len(x) == END + 1
    assert base == b and pins == anchors
    np.testing.assert_array_equal(x[0], ref[0])
    np.testing.assert_array_equal(f, faces)
    area = size(x[0], f[f[:, 0] >= base])[0].sum()
    original, baseline = motion(OXFORD, ref, b, faces)
    steps, metrics = motion(SATIN, x, base, f)
    contact = next(i for i, step in enumerate(steps) if int(step["contacts"]))
    # Falling sheet and hammock interact only after entering contact range.
    np.testing.assert_allclose(
        x[:contact, :base], ref[:contact, :base], rtol=0, atol=1e-12
    )
    deformation = np.array(list(hammock_deformation(x, f[f[:, 0] < base])))
    np.testing.assert_allclose(deformation[0], [1, 0, 0], atol=1e-10)
    metrics["hammock_min_area_ratio"] = deformation[:, 0]
    metrics["hammock_max_shear_deg"] = deformation[:, 1]
    metrics["hammock_p95_shear_deg"] = deformation[:, 2]
    for history in (original, steps):
        for k, s in enumerate(history):
            assert abs(float(s["time_s"]) - k / HZ) < 1e-8
            if int(s["contacts"]):
                assert 0 < float(s["min_distance_mm"]) < 3
    save(
        "materials.csv",
        [summary("Oxford", original, baseline), summary("Satin", steps, metrics)],
    )
    save(
        "satin.csv",
        [
            dict(**r, **{key: a[k] for key, a in metrics.items()})
            for k, r in enumerate(steps)
        ],
    )
    return area


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", nargs="?", choices=["frames", "export"], default="export"
    )
    args = parser.parse_args()
    area = check()
    if args.action == "frames":
        for case in (OXFORD, SATIN):
            frames(case, 0, END, HZ)
        frames(SATIN, 0, END // 2, HZ // 2, high=True)
    high = SATIN + "/high"
    for case, last in [(OXFORD, END), (SATIN, END), (high, END // 2)]:
        assert all((OUT / case / f"{k:03d}.png").is_file() for k in range(last + 1))
    export(high, "drop-satin", HZ // 2, seconds=SECONDS)
    pair(
        [
            (OXFORD, "Oxford", f"Falling sheet   {1768.18 * area:.1f} g"),
            (SATIN, "Satin", f"Falling sheet   {71.21 * area:.1f} g"),
        ],
        SRC / "oxford-satin.mp4",
        "Oxford hammock in both drops",
        END,
        4,
    )
