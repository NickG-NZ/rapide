"""Compare the two factorizations and estimate wall time from recorder logs."""

from csv import DictReader

import numpy as np
from sensitivity import CASES, HZ, OUT, load, save


def stats(case):
    p = OUT / case / "steps.csv"
    with p.open() as f:
        steps = list(DictReader(f))[1:]
    assert len(steps) == (31 if case == "fine" else 2 * HZ)
    iters = [int(r["iterations"]) for r in steps]
    meta = p.stat()
    # macOS birth time of the fresh file to the last flushed timestep.
    elapsed = meta.st_mtime - meta.st_birthtime
    return {
        "case": case,
        "steps": len(steps),
        "newton_iterations": sum(iters),
        "max_iterations": max(iters),
        "max_iterations_step": 1 + iters.index(max(iters)),
        "wall_s": elapsed,
        "wall_s_per_step": elapsed / len(steps),
    }


def compare(case):
    eigen = "repeat" if case == "sliding" else case
    matched = "matched/" + case
    a, _, _, _ = load(eigen)
    b, _, _, _ = load(matched)
    # The slower verification run on the fine grid only covers impact.
    n = 30 if case == "fine" else 2 * HZ
    assert len(a) > n and len(b) > n
    dr = 1000 * np.linalg.norm(a[: n + 1] - b[: n + 1], axis=2)
    return {
        "case": case,
        "steps": n,
        "through_s": n / HZ,
        "max_error_mm": f"{dr.max():.8g}",
        "rms_error_mm": f"{np.sqrt((dr**2).mean()):.8g}",
    }


if __name__ == "__main__":
    checks = [compare(c) for c in CASES]
    baseline, _, _, _ = load("sliding")
    repeated, _, _, _ = load("repeat")
    assert baseline.shape == repeated.shape
    print("Eigen repeat bitwise identical:", baseline.tobytes() == repeated.tobytes())
    print(
        "Maximum repeat difference in mm:",
        1000 * np.linalg.norm(baseline - repeated, axis=2).max(),
    )
    save("crosscheck.csv", checks)
    runs = ["repeat", "soft", "light", "fine"] + [f"matched/{c}" for c in CASES]
    save("wall.csv", [stats(c) for c in runs])
