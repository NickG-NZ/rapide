"""Oxford stretching transfer. Reuse the prior probe geometry and baseline."""

import subprocess
from pathlib import Path
from runpy import run_path

import numpy as np
from measure import OUT, run, settings

oxford = run_path(str(OUT.parent / "gauge-oxford/oxford.py"))
target = Path("build/calibration")


def probe(job):
    n, ratio, rate, damping = job
    truth, center, material, tip = oxford["probe_data"](n)
    params = (len(tip), 4, *material, ratio, rate, damping, *center)
    payload = " ".join(map(str, params)) + "\n" + " ".join(map(str, (tip / 1000).flat))
    result = subprocess.run(
        [target / "probe"], input=payload, text=True, capture_output=True, check=True
    )
    p = np.fromstring(result.stdout, sep=" ").reshape(truth.shape) * 1000
    assert np.isfinite(p).all()
    with np.load(oxford["CACHE"] / f"probe-{n}-base-4.npz") as d:
        np.testing.assert_array_equal(truth, d["truth"])
        np.testing.assert_array_equal(tip, d["tip"])
        base = d["prediction"]
    np.testing.assert_allclose(p[0], base[0], rtol=0, atol=1e-6)
    row = {"trial": n, "frames": len(p), "splits": int(result.stderr)}
    for label, points in [("base", base), ("fit", p)]:
        diff = points - truth
        row[label + "_rmse_mm"] = oxford["rms"](diff)
        row[label + "_motion_rmse_mm"] = oxford["rms"](diff - diff[0])
    return row


if __name__ == "__main__":
    target.mkdir(parents=True, exist_ok=True)
    cd, ratio, rate = settings()[0]["oxford"]
    assert cd == 4.8
    oxford["build"](target)
    run("stretching", probe, [(n, ratio, rate, 0) for n in range(1, 21)], 4)
