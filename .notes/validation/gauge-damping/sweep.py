"""GAUGE sensitivity to a linear normal damping term. Run from the repo root."""

import csv
import json
import os
import shlex
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from runpy import run_path

import numpy as np
from fetch import FLING_TRIALS, REVISION
from run import predict, shell_material

OUT = Path(__file__).parent
PREVIOUS = OUT.parent / "gauge-added-inertia"
TMP = Path("build/damping")
stats = run_path(str(PREVIOUS / "measure.py"))["stats"]


def compile_probe():
    src = Path("rapide/deformable")
    (TMP / src).mkdir(parents=True, exist_ok=True)
    for name in ("drag.hpp", "simulator.hpp"):
        shutil.copy(src / name, TMP / src / name)
    for patch in (PREVIOUS / "normal.patch", OUT / "damping.patch"):
        subprocess.run(["git", "apply", f"--directory={TMP}", patch], check=True)
    db = json.loads(Path("build/Release/compile_commands.json").read_text())
    replay = next(q for q in db if q["file"].endswith("tools/gauge/replay.cpp"))
    args = shlex.split(replay["command"])
    flags = [args[0], f"-I{TMP}", *args[1 : args.index("-o")]]
    subprocess.run([*flags, replay["file"], "-o", TMP / "replay"], check=True)


def measure(job):
    key, trial, fraction, rate, cd = job
    os.environ["EXTRA_NORMAL_INERTIA"] = str(fraction)
    os.environ["NORMAL_DAMPING_RATE"] = str(rate)
    meta = Path("build/gauge") / REVISION / "flinging/metadata.json"
    material = json.loads(meta.read_bytes())["assets"]["textile"]["material"][key]
    with np.load(f"build/air-effective/{key}-{trial}.npz") as d:
        edges, truth, drive, base = (
            d[k] for k in ("edges", "truth", "drive", "prediction")
        )
    p = predict(TMP / "replay", edges, shell_material(material), 8, 4, cd)
    np.testing.assert_allclose(p[0], base[0], rtol=0, atol=1e-6)
    if fraction == rate == 0 and cd == 4.8:
        np.testing.assert_allclose(p, base, rtol=0, atol=1e-6)
    squared = np.sum((p - truth) ** 2, axis=-1)
    row = dict(
        fabric=key,
        trial=trial,
        extra_fraction=fraction,
        rate_per_s=rate,
        cd=cd,
        rmse_mm=np.sqrt(squared.mean()),
        through_2s_rmse_mm=np.sqrt(squared[:61].mean()),
        after_2s_rmse_mm=np.sqrt(squared[61:].mean()),
        **stats(p, drive),
        **{"measured_" + k: v for k, v in stats(truth, drive).items()},
    )
    if trial == 2 and rate == 0 and cd == 4.8 and fraction in (0, 0.5, 1):
        with (PREVIOUS / "sweep.csv").open() as f:
            old = next(
                r for r in csv.DictReader(f)
                if r["fabric"] == key and float(r["extra_fraction"]) == fraction
            )
        for metric, value in old.items():
            if metric != "fabric":
                np.testing.assert_allclose(row[metric], float(value), rtol=0, atol=1e-6)
    row["baseline_rmse_mm"] = np.sqrt(np.sum((base - truth) ** 2, axis=-1).mean())
    row.update({"baseline_" + k: v for k, v in stats(base, drive).items()})
    np.save(TMP / ("-".join(map(str, job)) + ".npy"), p)
    return row


def sweep(jobs, path, include_baseline=False):
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = []
        for row in pool.map(measure, jobs):
            if not include_baseline:
                row = {k: v for k, v in row.items() if not k.startswith("baseline_")}
            rows.append(row)
            print(f"{path.name} {len(rows)}/{len(jobs)}", flush=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run():
    jobs = [
        (key, 2, fraction, rate, 4.8)
        for fraction in (0.5, 0, 1)
        for rate in (0, 0.5, 1, 1.5, 2, 3)
        for key in ("oxford", "nylon")
    ]
    sweep(jobs, OUT / "sweep.csv")
    refine()
    repeats()


def refine():
    # Refine the Oxford swing and compare simply increasing quadratic drag.
    targets = [
        ("oxford", 2, fraction, rate, 4.8)
        for fraction in (1, 1.25, 1.5)
        for rate in (2.5, 3, 3.5, 4)
        if (fraction, rate) != (1, 3)
    ]
    targets.extend(("oxford", 2, 0.5, 0, cd) for cd in (9.6, 19.2, 38.4))
    sweep(targets, OUT / "oxford.csv")


def repeats():
    jobs = [(key, 2, 1.25, 0, 4.8) for key in ("oxford", "nylon")]
    jobs.extend(
        (key, trial, 1.25, 3, 4.8)
        for key in ("oxford", "nylon")
        for trial in range(2, FLING_TRIALS[key] + 1)
    )
    sweep(jobs, OUT / "check.csv", include_baseline=True)


if __name__ == "__main__":
    compile_probe()
    run()
