"""Compare FR3 poses with the same definitions for all solvers."""
import csv
import gzip
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
src = here.parents[2] / "examples/models/robots/fr3.txt"
joints = [line.split() for line in src.read_text().splitlines()]
parent = [int(j[1]) for j in joints]
frames = np.array([j[12:] for j in joints], dtype=float)
norm = lambda x: np.linalg.norm(x, axis=-1)


def rotate(q, v):
    u = 2 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * u + np.cross(q[..., :3], u)


def read(name):
    x = np.fromfile(name + ".bin", dtype="<f8").reshape(1001, 8, 7, 7)
    q = x[..., 3:]
    assert np.isfinite(x).all() and np.max(abs(norm(q) - 1)) < 1e-4
    q /= norm(q)[..., None]
    return x


def errors(x, reference):
    base = np.zeros((1001, 8, 1, 7))
    base[..., 6] = 1
    p = np.concatenate((base, x), axis=2)[:, :, parent]
    pivot = p[..., :3] + rotate(p[..., 3:], frames[:, :3])
    gap = norm(x[..., :3] - pivot)  # FR3 child anchors are at authored origins.
    z = np.array([0., 0., 1.])
    a = rotate(p[..., 3:], rotate(frames[:, 3:7], z))
    b = rotate(x[..., 3:], rotate(frames[:, 7:11], z))
    axis = np.arctan2(norm(np.cross(a, b)), (a * b).sum(axis=-1))
    d = norm(x[..., :3] - reference[..., :3])
    q, r = x[..., 3:], reference[..., 3:]
    theta = 4 * np.arcsin(.5 * np.minimum(norm(q - r), norm(q + r)))
    return np.stack((gap, axis, d, theta), axis=-1)


def stats(data):
    return np.r_[data.max(axis=(0, 1, 2)), np.sqrt((data ** 2).mean(axis=(0, 1, 2)))]


labels = ["gap_m", "axis_rad", "position_m", "angle_rad"]
header = ["mode", "ms"] + [f"{metric}_{k}" for metric in ("peak", "rms") for k in labels]
reference = read("rk16")
ticks = [0, 50, 250, 500, 750, 1000]
snapshots = {"rk16": reference[ticks]}
starts = []
with (here / "summary.csv").open("w") as summary, gzip.open(here / "steps.csv.gz", "wt") as steps:
    a, b = [csv.writer(f, lineterminator="\n") for f in (summary, steps)]
    a.writerow(header)
    b.writerow(header)
    for name in ("rk4", "rk8", "rapide", "projected", "steel-default", "steel-tuned"):
        x = read(name)
        snapshots[name] = x[ticks]
        data = errors(x, reference)
        for w in range(8):
            starts.append([name, w, *stats(data[1:, w:w+1])])
        for t in ticks:
            a.writerow([name, t, *stats(data[1:t+1] if t else data[:1])])
        for t in range(1001):
            b.writerow([name, t, *stats(data[t:t+1])])
np.savez_compressed(here / "checkpoints.npz", time_ms=ticks, **snapshots)
with (here / "starts.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["mode", "start", *header[2:]])
    writer.writerows(starts)
