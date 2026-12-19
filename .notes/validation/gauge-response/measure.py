"""Run from the repo root with PYTHONPATH=tools/gauge and the GAUGE cache."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from fetch import FABRICS, REVISION, trials
from run import metrics, predict, recording, shell_material

OUT = Path(__file__).parent
CACHE = Path("build/gauge") / REVISION
BIN = Path("build/Release/gauge_cloth")
CD = 4.8
RATIOS = (0, 0.5, 1, 1.25, 2, 3, 4, 6)
RATES = (0, 1, 3, 6, 12)
DRAG = (0, 0.6, 1.2, 2.4, 4.8, 9.6, 19.2, 38.4, 76.8)


def simulate(task, key, n, settings, substeps=4):
    path = CACHE / task
    material = json.loads((path / "metadata.json").read_bytes())["assets"]["textile"]
    raw = json.loads((path / key / f"{n}.json").read_bytes())
    edges, truth, _ = recording(raw, task)
    p = predict(
        BIN, edges, shell_material(material["material"][key]), 8, substeps, *settings
    )
    return p, truth, edges


def calibrate(job):
    key, ratio, rate = job
    p, truth, _ = simulate("flinging", key, 1, (CD, ratio, rate))
    return {
        "fabric": key,
        "added_mass_ratio": ratio,
        "damping_rate": rate,
        "rmse_mm": np.sqrt(np.sum((p - truth) ** 2, axis=-1).mean()),
    }


def settings():
    with (OUT / "grid.csv").open() as src:
        rows = list(csv.DictReader(src))
    grid = {
        (r["fabric"], float(r["added_mass_ratio"]), float(r["damping_rate"])): float(
            r["rmse_mm"]
        )
        for r in rows
    }
    assert len(rows) == len(grid) and set(grid) == set(product(FABRICS, RATIOS, RATES))
    assert np.isfinite(list(grid.values())).all()
    best = {}
    for key in FABRICS:
        _, f, r = min((v, f, r) for (k, f, r), v in grid.items() if k == key)
        best[key] = (CD, f, r)
    return best, grid


def tuned_drag():
    # Same calibration recording and loss, with only Cd adjustable.
    table = {}
    with (OUT.parent / "gauge-drag/calibration.csv").open() as src:
        for row in csv.DictReader(src):
            assert int(row["trial"]) == 1
            table[row["fabric"], float(row["drag"])] = float(row["rmse_mm"])
    return {key: min(DRAG, key=lambda cd: table[key, cd]) for key in FABRICS}


def validate(job):
    task, key, n, response, substeps = job
    p, truth, edges = simulate(task, key, n, response, substeps)
    if task == "flinging" and substeps == 4:
        with np.load(f"build/air-effective/{key}-{n}.npz") as d:
            np.testing.assert_array_equal(d["edges"], edges)
            np.testing.assert_array_equal(d["truth"], truth)
            base = d["prediction"]
    else:
        base, _, _ = simulate(task, key, n, (CD, 0, 0), substeps)
    np.testing.assert_allclose(p[0], base[0], atol=1e-6, rtol=0)
    dest = Path("build/response") / f"{task}-{key}-{n}-{substeps}.npz"
    np.savez_compressed(dest, base=base, prediction=p, truth=truth, edges=edges)
    row = {
        "fabric": key,
        "trial": n,
        "cd": response[0],
        "added_mass_ratio": response[1],
        "damping_rate": response[2],
        "substeps": substeps,
        "frames": len(p),
    }
    for label, points in [("base", base), ("fit", p)]:
        s = metrics(points, truth, edges)
        row[label + "_rmse_mm"] = s["rmse_mm"]
        if task == "flinging":
            for quantity in ("peak_lag_mm", "last_second_range_mm"):
                row["measured_" + quantity] = s["measured_" + quantity]
                row[label + "_" + quantity] = s["predicted_" + quantity]
        else:
            row[label + "_sag_mm"] = s["sag_rmse_mm"]
    return row


def drag_only(job):
    key, n, cd = job
    p, truth, edges = simulate("flinging", key, n, (cd, 0, 0))
    return {
        "fabric": key,
        "trial": n,
        "cd": cd,
        "rmse_mm": metrics(p, truth, edges)["rmse_mm"],
    }


def run(name, fn, jobs, workers):
    with ThreadPoolExecutor(workers) as pool:
        rows = []
        for row in pool.map(fn, jobs):
            rows.append(row)
            if len(rows) % 10 == 0:
                print(name, len(rows), "/", len(jobs), flush=True)
    with (OUT / f"{name}.csv").open("w", newline="") as dst:
        w = csv.DictWriter(dst, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("grid", "flinging", "bending", "refine", "drag")
    )
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    Path("build/response").mkdir(exist_ok=True)
    if args.stage == "grid":
        run("grid", calibrate, list(product(FABRICS, RATIOS, RATES)), args.jobs)
    elif args.stage == "drag":
        cd = tuned_drag()
        jobs = [
            (k, n, cd[k]) for k in FABRICS for n in trials("flinging", k, 25) if n > 1
        ]
        run("drag", drag_only, jobs, args.jobs)
    else:
        fit, grid = settings()
        print(fit, flush=True)
        if args.stage == "refine":
            jobs = [("flinging", k, 2, fit[k], 8) for k in FABRICS]
        else:
            jobs = [
                (args.stage, k, n, fit[k], 4)
                for k in FABRICS
                for n in trials(args.stage, k, 25)
            ]
        rows = run(args.stage, validate, jobs, args.jobs)
        if args.stage == "flinging":
            for r in rows:
                if r["trial"] == 1:
                    k = r["fabric"]
                    np.testing.assert_allclose(
                        r["fit_rmse_mm"], grid[k, *fit[k][1:]], atol=1e-6, rtol=0
                    )


if __name__ == "__main__":
    main()
