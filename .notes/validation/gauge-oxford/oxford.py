"""Oxford transfer test. Run with PYTHONPATH=tools/gauge from the repo root."""

import csv
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path

import numpy as np
from fetch import ROOT, fetch
from run import columns, endpoints, metrics, shell_material

OUT = Path(__file__).parent
CACHE = Path("build/oxford")
SETTINGS = {"base": (0, 0), "combined": (1.25, 3)}


def build():
    run_path(str(OUT.parent / "gauge-damping/sweep.py"))["compile_probe"]()
    db = json.loads(Path("build/Release/compile_commands.json").read_text())
    replay = next(q for q in db if q["file"].endswith("tools/gauge/replay.cpp"))
    args = shlex.split(replay["command"])
    flags = [args[0], "-Ibuild/damping", *args[1 : args.index("-o")]]
    subprocess.run([*flags, OUT / "probe.cpp", "-o", CACHE / "probe"], check=True)


def read(remote):
    fetch(CACHE, remote, remote)
    return json.loads((CACHE / remote).read_bytes())


def trial(task, n):
    data = read(f"data/textile/{task}/json/Oxford fabric/{n}.json")
    assert data["FPS"] == 30 and data["translation unit"] == "mm"
    points = np.stack([columns(a, "xyz") for a in data["textile"].values()], axis=1)
    return data, points


def probe_data(n):
    data, points = trial("textile stretching", n)
    meta = read("metadata/textile/textile stretching.json")
    center = np.array(meta["tasks"]["default"]["translation"]["frame"])
    material = shell_material(meta["assets"]["textile"]["material"]["oxford"])
    # Match IDs once to the frame's nominal checkerboard in the yz plane.
    grid = 1000 * center + np.array(
        [[0, i * 50, j * 50] for j in range(-3, 4) for i in range(-3, 4)
         if i % 2 == j % 2]
    )
    delta = np.linalg.norm(grid[:, None, :] - points[0], axis=2)
    order = delta.argmin(axis=1)
    assert len(set(order)) == points.shape[1] == 25 and delta.min(axis=1).max() < 25
    # The measured pose is at the center of a 200 mm long, 10 mm diameter rod.
    a = np.arange(8) * np.pi / 4
    local = [[100, 0, 0], *[[100, 5 * np.cos(v), 5 * np.sin(v)] for v in a]]
    tip = endpoints(data["rod"], np.array(local))
    assert len(tip) == len(points)
    return points[:, order], center, material, tip


def run_probe(job):
    n, label, substeps = job
    fraction, rate = SETTINGS[label]
    truth, center, material, tip = probe_data(n)
    params = (len(tip), substeps, *material, *center)
    payload = " ".join(map(str, params)) + "\n" + " ".join(map(str, (tip / 1000).flat))
    result = subprocess.run(
        [CACHE / "probe"], input=payload, text=True, capture_output=True,
        env=dict(os.environ, EXTRA_NORMAL_INERTIA=str(fraction),
                 NORMAL_DAMPING_RATE=str(rate)),
    )
    if result.returncode:
        raise RuntimeError(f"{job} {result.stderr}")
    prediction = np.fromstring(result.stdout, sep=" ").reshape(truth.shape) * 1000
    assert np.isfinite(prediction).all()
    path = CACHE / f"probe-{n}-{label}-{substeps}.npz"
    np.savez(path, truth=truth, prediction=prediction, tip=tip, splits=int(result.stderr))
    print(job, int(result.stderr), flush=True)


def probes():
    jobs = [(n, label, 4) for n in range(1, 21) for label in SETTINGS]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(run_probe, jobs))


def bend():
    for label, (fraction, rate) in SETTINGS.items():
        subprocess.run(
            [sys.executable, "tools/gauge/run.py", "build/gauge", CACHE / label,
             "--binary", "build/damping/replay", "--task", "bending",
             "--fabric", "oxford", "--drag", "4.8"],
            env=dict(os.environ, EXTRA_NORMAL_INERTIA=str(fraction),
                     NORMAL_DAMPING_RATE=str(rate)), check=True,
        )


def rms(vectors):
    return np.sqrt(np.sum(vectors**2, axis=-1).mean())


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(task, n, substeps=4):
    def path(label):
        if task == "bending":
            return CACHE / label / f"oxford-{n}.npz"
        return CACHE / f"probe-{n}-{label}-{substeps}.npz"

    with np.load(path("base")) as a, np.load(path("combined")) as b:
        t = a["truth"]
        np.testing.assert_array_equal(t, b["truth"])
        drive = "edges" if task == "bending" else "tip"
        np.testing.assert_array_equal(a[drive], b[drive])
        p, q = a["prediction"], b["prediction"]
        np.testing.assert_allclose(p[0], q[0], rtol=0, atol=1e-6)
        assert p.shape == q.shape == t.shape
        assert np.isfinite([p, q, t]).all()
        row = dict(
            trial=n, frames=len(t), markers=t.shape[1],
            initial_rmse_mm=rms(p[0] - t[0]), measured_motion_mm=rms(t - t[0]),
            prediction_change_mm=rms(p - q),
        )
        for label, data, y in (("base", a, p), ("combined", b, q)):
            row[label + "_rmse_mm"] = rms(y - t)
            row[label + "_motion_rmse_mm"] = rms((y - y[0]) - (t - t[0]))
            if task == "bending":
                result = metrics(y, t, data["edges"])
                for k in ("sag_rmse_mm", "peak_predicted_sag_mm"):
                    row[label + "_" + k] = result[k]
                row["peak_measured_sag_mm"] = result["peak_measured_sag_mm"]
            else:
                row[label + "_splits"] = int(data["splits"])
                row["max_tip_depth_mm"] = data["tip"][:, 0, 0].max() - 491
        return row


def aggregate(task):
    rows = [summarize(task, n) for n in range(1, 21)]
    write(task + ".csv", rows)
    for k in rows[0]:
        if k.endswith("_mm"):
            v = np.array([r[k] for r in rows])
            score = v.mean() if "peak" in k or k == "max_tip_depth_mm" else (
                np.sqrt(np.average(v**2, weights=[r["frames"] for r in rows]))
            )
            print(task, k, round(score, 5))
    print(task, sum(r["frames"] for r in rows), "frames",
          sum(r["combined_rmse_mm"] < r["base_rmse_mm"] for r in rows), "wins")


def funnel():
    # Check whether the unadjusted track drives the nominal sphere to the sheet.
    meta = read("metadata/textile/funnel.json")
    height = 1000 * meta["tasks"]["default"]["translation"]["textile"][2]
    obj = "assets/obj/ball-14.obj"
    if not (CACHE / obj).exists():
        (CACHE / obj).parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "4", f"{ROOT}/{obj}", "-o", CACHE / obj],
            check=True,
        )
    verts = np.array([list(map(float, line.split()[1:]))
                      for line in (CACHE / obj).read_text().splitlines()
                      if line.startswith("v ")])
    bottom = 1000 * verts[:, 2].min()
    assert abs(bottom + 70) < 1e-4
    rows = []
    for n in range(1, 24):
        data, t = trial("funnel", n)
        ball = columns(data["ball"], "xyz")
        assert t.shape == (len(ball), 40, 3)
        rows.append(dict(
            trial=n, frames=len(t), min_ball_z_mm=ball[:, 2].min(),
            min_nominal_clearance_mm=ball[:, 2].min() + bottom - height,
            measured_motion_mm=rms(t - t[0]),
            max_measured_motion_mm=np.linalg.norm(t - t[0], axis=-1).max(),
        ))
    write("funnel.csv", rows)
    print("Minimum nominal clearances", np.round(
        [r["min_nominal_clearance_mm"] for r in rows], 2
    ))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    build()
    bend()
    aggregate("bending")
    probes()
    aggregate("stretching")
    funnel()
