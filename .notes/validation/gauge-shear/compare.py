"""Compare the orthotropic membrane law with the fixed GAUGE air fit."""

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fetch import FABRICS, trials
from measure import BIN, CACHE, settings
from probe import oxford
from run import metrics, predict, recording, shell_material

OUT = Path(__file__).parent
TARGET = Path("build/shear")
FIT, _ = settings()


def sheets(job):
    task, key, n, old = job
    folder = CACHE / task
    meta = json.loads((folder / "metadata.json").read_bytes())
    values = meta["assets"]["textile"]["material"][key]
    shear = values["shear stiffness"]
    mat = shell_material(values)
    edges, truth, _ = recording(
        json.loads((folder / key / f"{n}.json").read_bytes()), task
    )
    assert int(old["frames"]) == len(truth)
    air = FIT[key]
    assert air == tuple(
        float(old[q]) for q in ("cd", "added_mass_ratio", "damping_rate")
    )

    def solve(g):
        return predict(BIN, edges, mat, 8, 4, *air, shear_modulus=g)

    p = solve(shear)
    score = metrics(p, truth, edges)
    baseline = float(old["fit_rmse_mm"])
    if n == 2:
        # Recheck the published reference and the isotropic limit.
        reference = solve(None)
        np.testing.assert_allclose(
            metrics(reference, truth, edges)["rmse_mm"], baseline, rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(solve(mat[1]), reference, rtol=0, atol=1e-6)
    return {
        "fabric": key,
        "trial": n,
        "frames": len(p),
        "isotropic_shear_N_m": mat[1],
        "recorded_shear_N_m": shear,
        "isotropic_rmse_mm": baseline,
        "measured_rmse_mm": score["rmse_mm"],
    }


def stretching(job):
    n, old = job
    cd, ratio, rate = FIT["oxford"]
    assert cd == 4.8
    truth, center, material, tip = oxford["probe_data"](n)
    assert int(old["frames"]) == len(truth)
    meta = oxford["read"]("metadata/textile/textile stretching.json")
    shear = meta["assets"]["textile"]["material"]["oxford"]["shear stiffness"]
    params = (len(tip), 4, *material, ratio, rate, 0, *center)
    payload = " ".join(map(str, params)) + "\n" + " ".join(map(str, (tip / 1000).flat))
    result = subprocess.run(
        [TARGET / "probe", str(shear)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    diff = np.fromstring(result.stdout, sep=" ").reshape(truth.shape) * 1000 - truth
    assert np.isfinite(diff).all()
    return {
        "fabric": "oxford",
        "trial": n,
        "frames": len(tip),
        "splits": int(result.stderr),
        "isotropic_shear_N_m": material[1],
        "recorded_shear_N_m": shear,
        "isotropic_rmse_mm": float(old["fit_rmse_mm"]),
        "measured_rmse_mm": oxford["rms"](diff),
        "isotropic_motion_rmse_mm": float(old["fit_motion_rmse_mm"]),
        "measured_motion_rmse_mm": oxford["rms"](diff - diff[0]),
    }


def summary(rows, field="rmse_mm"):
    def pooled(label):
        return np.sqrt(
            np.average(
                [float(r[f"{label}_{field}"]) ** 2 for r in rows],
                weights=[int(r["frames"]) for r in rows],
            )
        )

    delta = np.array(
        [float(r[f"measured_{field}"]) - float(r[f"isotropic_{field}"]) for r in rows]
    )
    return (
        len(rows),
        round(pooled("isotropic"), 6),
        round(pooled("measured"), 6),
        sum(delta < -1e-6),
        sum(delta > 1e-6),
    )


def study(task):
    with (OUT.parent / "gauge-response" / f"{task}.csv").open() as src:
        old = {
            (r.get("fabric", "oxford"), int(r["trial"])): r for r in csv.DictReader(src)
        }
    if task == "stretching":
        jobs = [(n, old["oxford", n]) for n in range(1, 21)]
        run = stretching
    else:
        jobs = [(task, k, n, old[k, n]) for k in FABRICS for n in trials(task, k, 25)]
        run = sheets
    assert len(jobs) == len(old)
    with ThreadPoolExecutor(5) as pool:
        output = []
        for row in pool.map(run, jobs):
            output.append(row)
            if len(output) % 10 == 0:
                print(task, len(output), "/", len(jobs), flush=True)
    with (OUT / f"{task}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, output[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    rows = [r for r in output if task != "flinging" or r["trial"] != 1]
    for key in FABRICS:
        group = [r for r in rows if r["fabric"] == key]
        if group:
            print(key, *summary(group))
    print(task, *summary(rows), flush=True)
    if task == "stretching":
        print("relative", *summary(rows, "motion_rmse_mm"))


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    for task in ("bending", "flinging", "stretching"):
        if task == "stretching":
            oxford["build"](TARGET)
        study(task)
