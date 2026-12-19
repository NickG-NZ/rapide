"""Serial wall-clock comparison of the tested CPU code paths, after warmup."""

import csv
import random

import warp as wp
from newton_runs import CONTACT, simulate
from rapide_runs import OUT, SRC, run

MODES = [
    "node",
    "triangle",
    "surface",
    "shell",
    "vbd",
    "xpbd",
    "vbd-staggered",
    "xpbd-staggered",
    "soft-vbd-surface-staggered",
    "vbd-admm-scaled",
    "soft-vbd-dat",
    "soft-vbd-surface",
]


def timed(method):
    if method in {"node", "triangle", "surface", "shell"}:
        return run(method, 9, 960)["step_ms"]
    return simulate(
        method.removeprefix("soft-"),
        9,
        960,
        10,
        2000 if method.startswith("soft-") else CONTACT,
        record=False,
    )


if __name__ == "__main__":
    wp.init()
    assert (OUT / "impact").exists()
    rng = random.Random(43)
    with (SRC / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["repeat", "order", "method", "ms_per_step"])
        for rep in range(4):
            rng.shuffle(MODES)
            for i, method in enumerate(MODES):
                ms = timed(method)
                if rep:
                    writer.writerow([rep, i + 1, method, ms])
                    f.flush()
