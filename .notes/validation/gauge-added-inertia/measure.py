"""Isolated normal-inertia sensitivity test. Run from the repo root."""

import csv
import json
import os
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fetch import FABRICS, REVISION
from run import predict, shell_material

OUT = Path(__file__).parent
TMP = Path("build/inertia")
FRACTIONS = (0, 0.25, 0.5, 1, 2)


def compile_probe():
    # Apply the experiment only to shadow copies of the simulator headers.
    src = Path("rapide/deformable")
    (TMP / src).mkdir(parents=True, exist_ok=True)
    for name in ("drag.hpp", "simulator.hpp"):
        shutil.copy(src / name, TMP / src / name)
    subprocess.run(
        ["git", "apply", f"--directory={TMP}", OUT / "normal.patch"], check=True
    )
    database = json.loads(Path("build/Release/compile_commands.json").read_text())
    replay = next(q for q in database if q["file"].endswith("tools/gauge/replay.cpp"))
    args = shlex.split(replay["command"])
    subprocess.run(
        [
            args[0],
            f"-I{TMP}",
            *args[1 : args.index("-o")],
            replay["file"],
            "-o",
            TMP / "replay",
        ],
        check=True,
    )


def stats(p, drive):
    # Positive when the bottom marker row travels ahead of the top rod.
    lead = drive - p[:, -7:, 1].mean(axis=1)
    peak = lead.argmax()
    rows = p[60].reshape(9, 7, 3).mean(axis=1)
    chord = rows[-1] - rows[0]
    bow = np.linalg.norm(np.cross(rows[4] - rows[0], chord)) / np.linalg.norm(chord)
    return dict(
        bow_at_2s_mm=bow,
        peak_mm=lead[peak],
        peak_s=peak / 30,
        lead_at_2s_mm=lead[60],
        final_range_mm=np.ptp(lead[-31:]),
    )


def measure(key):
    path = Path("build/gauge") / REVISION / "flinging/metadata.json"
    material = json.loads(path.read_bytes())["assets"]["textile"]["material"][key]
    with np.load(f"build/air-effective/{key}-2.npz") as d:
        edges, truth, drive, base = (
            d[k] for k in ("edges", "truth", "drive", "prediction")
        )
    p = predict(TMP / "replay", edges, shell_material(material), 8, 4, 4.8)
    if os.environ["EXTRA_NORMAL_INERTIA"] == "0":
        np.testing.assert_allclose(p, base, rtol=0, atol=1e-6)
    np.testing.assert_allclose(p[0], base[0], rtol=0, atol=1e-6)
    squared = np.sum((p - truth) ** 2, axis=-1)
    return dict(
        fabric=key,
        trial=2,
        extra_fraction=os.environ["EXTRA_NORMAL_INERTIA"],
        rmse_mm=np.sqrt(squared.mean()),
        through_2s_rmse_mm=np.sqrt(squared[:61].mean()),
        after_2s_rmse_mm=np.sqrt(squared[61:].mean()),
        **stats(p, drive),
        **{"measured_" + k: v for k, v in stats(truth, drive).items()},
    )


def sweep():
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = []
        for fraction in FRACTIONS:
            os.environ["EXTRA_NORMAL_INERTIA"] = str(fraction)
            rows.extend(pool.map(measure, FABRICS))
            print(f"Completed extra inertia fraction {fraction}", flush=True)
    with (OUT / "sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    compile_probe()
    sweep()
