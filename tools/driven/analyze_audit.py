"""Reproduce stage costs and signed sphere-to-plane gaps from the walk audit."""
import argparse
import csv
import gzip
from pathlib import Path
from statistics import median

import numpy as np


def records(path):
    with gzip.open(path, "rt") as f:
        lines = f.read().splitlines()
    if lines[-1] != "exit=0":
        raise RuntimeError(f"Failed run in {path}")
    return [line.split(",") for line in lines]


def frames(rows, label, count, stride):
    data = np.array([row[1:] for row in rows if row[0] == label], dtype=float)
    assert np.array_equal(data[:, 0], np.arange(1, count + 1) * stride)
    assert np.isfinite(data).all()
    return data[:, 1:]


def profile(root, engine):
    rows = records(root / f"profile-{engine}.log.gz")
    timers = frames(rows, "stages", 20, 100)
    io = frames(rows, "transfer", 20, 100)
    conversion = (np.zeros((20, 1)) if engine.startswith("aba")
                  else frames(rows, "conversion", 20, 100))
    state = frames(rows, "sample", 20, 100)
    # Cumulative timestamps in seconds. Exclude the first 500 physics steps.
    def per_update(array):
        return (array[-1] - array[4]) * 1000 / 75

    read, write = per_update(io)
    read += per_update(conversion)[0]
    obs, net = per_update(timers)
    physics, control = per_update(state[:, -2:])
    return dict(engine=engine, read_convert_ms=read, obs_ms=obs, network_ms=net,
                upload_ms=write, other_ms=control - read - obs - net - write,
                total_ms=control, physics_20_ms=physics)


def gaps(root, engine):
    rows = records(root / f"geometry-{engine}.log.gz")
    data = 1000 * frames(rows, "gap", 10000, 1)
    state = frames(rows, "sample", 100, 100)
    assert data.shape == (10000, 8)
    assert np.allclose(np.maximum(-data[99::100].min(axis=1), 0), state[:, 4] * 1000)
    peak, world = np.unravel_index(data.argmin(), data.shape)
    return dict(engine=engine, min_mm=data.min(), median_mm=median(data.ravel()),
                p99_mm=np.quantile(data, .99), max_mm=data.max(),
                sampled_min_mm=data[99::100].min(), after_500_min_mm=data[500:].min(),
                within_10um_fraction=np.mean(np.abs(data) <= .01), min_step=peak + 1,
                min_command=.4 + .1 * world,
                below_0p1mm=int((data < -.1).sum()), above_0p1mm=int((data > .1).sum()),
                fallen=int(state[:, 3].max()), mean_x=state[-1, 0])


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    write(root / "profile.csv", [profile(root, e) for e in ("aba1", "steel8", "aba2", "mjw100", "aba3")])
    write(root / "gaps.csv", [gaps(root, e) for e in ("aba", "steel8", "steel12", "steel64", "mjw100")])
