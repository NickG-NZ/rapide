"""Time the GAUGE shell step on trial 2 of each fabric, serially."""

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from fetch import FABRICS
from measure import CACHE, settings
from run import recording, shell_material

OUT = Path(__file__).parent
BUILD = Path("build/gauge-time")
MODES = ["baseline", "control", "measured"]


def replay(task, key, fit, mode, production=False):
    path = CACHE / task
    material = json.loads((path / "metadata.json").read_bytes())["assets"]["textile"][
        "material"
    ][key]
    edges, truth, _ = recording(json.loads((path / key / "2.json").read_bytes()), task)
    cd, ratio, rate = fit
    params = shell_material(material)
    _, mu, lam, _ = params
    shear = material["shear stiffness"] if mode == "measured" else mu
    header = [edges.shape[1] // 2, 8, 4, len(edges), 30, *params, cd]
    executable = "baseline"
    extra = []
    if production and mode != "baseline":
        # Compare the default and opt-in paths of the same binary against
        # the pre-change executable. The control keeps the isotropic law.
        executable = "production"
        if mode == "measured":
            extra = ["0", str(shear)]
    elif mode != "baseline":
        executable = "directional"
        header.extend([2 * mu + lam, shear])
    payload = (
        " ".join(map(str, header)) + "\n" + " ".join(map(str, (edges / 1000).flatten()))
    )
    result = subprocess.run(
        [BUILD / executable / "replay", str(ratio), str(rate), *extra],
        check=False,
        capture_output=True,
        input=payload,
        text=True,
    )
    if result.returncode:
        raise RuntimeError((task, key, mode, result.stderr))
    steps, elapsed, iterations, projected, init, static_iters = result.stderr.split()
    assert int(steps) == 4 * (len(edges) - 1)
    p = 1000 * np.fromstring(result.stdout, sep=" ").reshape(truth.shape)
    assert np.isfinite(p).all()
    return {
        "task": task,
        "fabric": key,
        "mode": mode,
        "shear_N_m": shear,
        "steps": int(steps),
        "step_total_s": float(elapsed),
        "iterations": int(iterations),
        "projected": int(projected),
        "init_s": float(init),
        "static_iterations": int(static_iters),
        "rmse_mm": np.sqrt(np.mean(np.sum((p - truth) ** 2, axis=-1))),
    }, p


def main(out_dir=OUT, production=False):
    fit, _ = settings()
    for mode in MODES:
        replay("flinging", "oxford", fit["oxford"], mode, production)
    with (out_dir / "times.csv").open("w", newline="") as out:
        writer = None
        for rep in range(3):
            for task in ("flinging", "bending"):
                for i, key in enumerate(FABRICS):
                    offset = (i + rep) % 3
                    results = {
                        m: replay(task, key, fit[key], m, production)
                        for m in MODES[offset:] + MODES[:offset]
                    }
                    print(rep + 1, task, key, flush=True)
                    for mode, (row, p) in results.items():
                        row["repeat"] = rep + 1
                        row["max_delta_mm"] = np.linalg.norm(
                            p - results["baseline"][1], axis=-1
                        ).max()
                        if writer is None:
                            writer = csv.DictWriter(
                                out, row.keys(), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(row)
                        print(
                            mode,
                            round(1e6 * row["step_total_s"] / row["steps"], 1),
                            row["iterations"],
                            row["max_delta_mm"],
                            flush=True,
                        )
                    out.flush()


if __name__ == "__main__":
    main()
