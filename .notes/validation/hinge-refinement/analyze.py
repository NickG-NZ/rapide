"""Rebuild the hinge refinement tables from trial medians and per-link poses."""

import csv
from pathlib import Path
from statistics import geometric_mean, mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as compare

GPUS = ("rtx-pro-6000", "l4", "h100")
SIZES = (4096, 16384, 32768)
MODELS = compare.TREES + compare.LOOPS
HINGES = compare.TREES[1:]
FIELDS = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s rapide_over_steel "
          "rapide_gap_m steel_gap_m rapide_penetration_m steel_penetration_m max_position_m "
          "max_angle_rad pass tight").split()


def write(name, fields, rows):
    with (HERE / name).open("w", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(fields)
        for row in rows:
            out.writerow(f"{v:.9g}" if isinstance(v, float) else v for v in row)


def comparison():
    summary, best, tight, default = [], [], [], []
    for sweep in ("before", "paired", "confirm"):
        for gpu in GPUS[:1] if sweep == "confirm" else GPUS:
            for n in SIZES:
                path = HERE / sweep / gpu / str(n) / "robot"
                rows = list(compare.compare(path, all_pairs=True))
                if len(rows) != 90 or any(not r[6] or not r[7] for r in rows):
                    raise ValueError(f"Incomplete timing sweep in {path}")
                default_rows = [r for r in rows if r[4:6] == ["default", "default"]]
                best_rows = list(compare.best_passing(rows))
                tight_rows = [max((r for r in rows if r[2] == model and r[-1]),
                                  key=lambda r: (r[7], r[6])) for model in MODELS]
                mixed = list(compare.read(path / "rapide-mixed.csv"))
                if [r["model"] for r in mixed] != list(MODELS):
                    raise ValueError(f"Incomplete diagnostics in {path}")
                line = [sweep, gpu, n]
                for selected, output in ((default_rows, default), (best_rows, best),
                                         (tight_rows, tight)):
                    if len(selected) != len(MODELS):
                        raise ValueError(f"Missing presets in {path}")
                    line.extend([geometric_mean(r[8] for r in selected),
                                 sum(r[8] >= 1 for r in selected),
                                 sum(r[-2] for r in selected), sum(r[-1] for r in selected),
                                 sum(r[4] == "mixed" for r in selected)])
                    if sweep == ("confirm" if gpu == "rtx-pro-6000" else "paired"):
                        output.extend(selected)
                line.extend([sum(int(r["steps"]) * n for r in mixed),
                             sum(int(r["fallback_world_steps"]) for r in mixed),
                             max(float(r["max_state_error"]) for r in mixed),
                             max(float(r["max_residual"]) for r in mixed)])
                summary.append(line)
    write("summary.csv", ["sweep", "gpu", "worlds"] +
          [f"{k}_{s}" for k in ("default", "best", "tight")
           for s in ("ratio", "wins", "pass", "tight", "mixed")] +
          ["mixed_replay_world_steps", "retries", "max_cpu_state_error", "max_residual"], summary)
    for name, rows in (("default", default), ("best", best), ("tight", tight)):
        write(name + ".csv", FIELDS, rows)


def rates(files, n):
    def read(file):
        rows = {r["model"]: r for r in compare.read(file)}
        return {m: compare.timing([rows[m]], n, aggregate=True) for m in MODELS}
    data = [read(f) for f in files]
    return {m: mean(d[m] for d in data) for m in MODELS}


def speedups():
    out = []

    def record(kind, gpu, n, control, new):
        old, updated = rates(control, n), rates(new, n)
        ratios = {m: updated[m] / old[m] for m in MODELS}
        out.append([kind, gpu, n, geometric_mean(ratios.values()),
                    geometric_mean(ratios[m] for m in HINGES), *ratios.values()])

    for gpu in GPUS[:2]:
        for n in (4096, 32768):
            d = HERE / "paired" / gpu / str(n) / "robot"
            record("paired", gpu, n, [d / "rapide-control.csv"], [d / "rapide-mixed.csv"])
            if gpu == "rtx-pro-6000":
                d = HERE / "confirm" / gpu / str(n) / "robot"
                record("confirm", gpu, n, [d / "rapide-control.csv"], [d / "rapide-mixed.csv"])
                for kind in ("repeat", "capped", "bounded"):
                    d = HERE / kind / str(n)
                    record(kind, gpu, n, [d / "0-old.csv", d / "3-old.csv"],
                           [d / "1-new.csv", d / "2-new.csv"])
            d = HERE / "experiments" / gpu / str(n)
            for f in sorted(d.glob("?-?.csv")):
                record("probe_" + f.stem[-1], gpu, n, sorted(d.glob("*-base.csv")), [f])
    write("speedup.csv", ["run", "gpu", "worlds", "all", "eligible", *MODELS], out)


if __name__ == "__main__":
    comparison()
    speedups()
