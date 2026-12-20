"""Regenerate the Jacobian experiment tables with the project's pose checks."""

import csv
from pathlib import Path
from statistics import geometric_mean, mean
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as compare

GPUS = ("rtx-pro-6000", "l4")
SIZES = (4096, 16384, 32768)
MODELS = compare.TREES + compare.LOOPS
HINGES = compare.TREES[1:]
FIELDS = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s rapide_over_steel "
          "rapide_gap_m steel_gap_m rapide_penetration_m steel_penetration_m max_position_m "
          "max_angle_rad pass tight").split()


def write(name, fields, rows):
    with (HERE / name).open("w", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(fields)
        for row in rows:
            output.writerow(f"{v:.9g}" if isinstance(v, float) else v for v in row)


def records(path, n, steps, models=HINGES):
    rows = {r["model"]: r for r in compare.read(path)}
    for m in models:
        r = rows[m]
        if (int(r["worlds"]) != n or int(r["steps"]) != steps or int(r["trials"]) != 3
                or not 0 < float(r["min_ms"]) <= float(r["wall_ms"]) <= float(r["max_ms"])
                or not float(r["max_residual"]) <= 1e-8 or not float(r["max_state_error"]) <= 1e-8):
            raise ValueError(f"Invalid timing or diagnostics for {m} in {path}")
    return rows


def rate(row):
    return int(row["worlds"]) * int(row["steps"]) * 1000 / float(row["wall_ms"])


def experiments():
    table = []
    for run, control in (("probe", "base"), ("tuning", "11"), ("long", "old")):
        length = 250 if run == "long" else 50
        models = [m for m in HINGES if length == 50 or m != "g1_arms"]
        for gpu in GPUS:
            for n in (4096, 32768):
                d = HERE / run / gpu / str(n)
                files = sorted(f for f in d.glob("*.csv") if "poses" not in f.name)
                variants = {}
                for f in files:
                    label = f.stem.split("-")[1]
                    if run == "long":
                        error = f.with_suffix(".log").read_text().strip()
                        if error != "g1_arms g1_arms joint closure failed":
                            raise ValueError(f"Unexpected exclusions in {f}")
                    variants.setdefault(label, []).append(records(f, n, length, models))
                if len(variants[control]) != 2:
                    raise ValueError(f"Expected two controls in {d}")
                for name, trials in variants.items():
                    if name == control:
                        continue
                    ratios = {m: mean(rate(t[m]) for t in trials) /
                              mean(rate(t[m]) for t in variants[control]) for m in models}
                    table.append([run, gpu, n, name, control, len(models),
                                  geometric_mean(ratios.values()), *(ratios.get(m, "") for m in HINGES)])
    write("experiments.csv", ["run", "gpu", "worlds", "mode", "control",
                              "models", "ratio", *HINGES], table)


def long_closure():
    table = []
    for gpu in GPUS:
        for n in (4096, 32768):
            directory = HERE / "long" / gpu / str(n)
            for trial in ("0-old", "1-new", "2-new", "3-old"):
                rows = [r for r in compare.read(directory / (trial + "-poses.csv"))
                        if r["model"] == "g1_arms"]
                if [(int(r["world"]), int(r["body"])) for r in rows] != [
                        (w, b) for w in range(8) for b in range(1, 15)]:
                    raise ValueError(f"Incomplete arms poses for {directory}/{trial}")
                pose = np.array([[float(r[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
                                         for r in rows]).reshape(8, 14, 7)
                gap = compare.closure("g1_arms", pose)
                table.append([gpu, n, trial, gap])
    write("arms.csv", ["gpu", "worlds", "trial", "max_anchor_distance_m"], table)


def paired():
    summary, speedup, tight, standard, defaults = [], [], [], [], []
    for gpu in GPUS:
        for n in SIZES:
            d = HERE / "confirm" / gpu / str(n) / "robot"
            rows = list(compare.compare(d, all_pairs=True))
            if len(rows) != 90 or any(not r[6] or not r[7] for r in rows):
                raise ValueError(f"Incomplete sweep in {d}")
            new = records(d / "rapide-mixed.csv", n, 50, MODELS)
            old = records(d / "rapide-control.csv", n, 50, MODELS)
            gains = {}
            for m in MODELS:
                gains[m] = rate(new[m]) / rate(old[m])
                speedup.append([gpu, n, m, rate(old[m]), rate(new[m]), gains[m]])
            line = [gpu, n, geometric_mean(gains[m] for m in HINGES),
                    geometric_mean(gains.values())]
            default = [r for r in rows if r[4:6] == ["default", "default"]]
            passing = list(compare.best_passing(rows))
            strict = [max((r for r in rows if r[2] == m and r[-1]),
                          key=lambda r: (r[7], r[6])) for m in MODELS]
            for selection, output in ((default, defaults), (passing, standard), (strict, tight)):
                if len(selection) != len(MODELS):
                    raise ValueError(f"Missing pairs in {d}")
                output.extend(selection)
                line.extend([geometric_mean(r[8] for r in selection),
                             sum(r[8] >= 1 for r in selection), sum(r[-1] for r in selection)])
            line.extend([n * 50 * len(new), sum(int(r["fallback_world_steps"]) for r in new.values()),
                         max(float(r["max_state_error"]) for r in new.values()),
                         max(float(r["max_residual"]) for r in new.values())])
            summary.append(line)
    for name, data in (("tight", tight), ("best", standard), ("default", defaults)):
        write(name + ".csv", FIELDS, data)
    write("summary.csv", ["gpu", "worlds", "four_over_control", "all_over_control"] +
          [f"{p}_{k}" for p in ("default", "best", "tight")
           for k in ("over_steel", "wins", "within_tight_limits")] +
          ["mixed_replay_world_steps", "retries", "max_state_error", "max_residual"], summary)
    write("speedup.csv", ["gpu", "worlds", "model", "old_steps_s", "new_steps_s",
                          "new_over_old"], speedup)


if __name__ == "__main__":
    experiments()
    long_closure()
    paired()
