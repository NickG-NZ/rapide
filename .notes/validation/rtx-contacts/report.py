"""Rebuild the RTX comparison from paired runs and the isolated CUDA events."""

import csv
import gzip
from pathlib import Path
from statistics import fmean, geometric_mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as check

RUN = HERE / "paired/rtx-pro-6000"
CASES = [(model, case) for model in check.FOOT for case in ("support", "landing")]
PAIR = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s "
        "rapide_over_steel rapide_gap_m steel_gap_m rapide_penetration_m "
        "steel_penetration_m max_position_m max_angle_rad pass tight")


def write(name, columns, rows):
    with (HERE / name).open("w", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(columns.split())
        for row in rows:
            output.writerow([f"{v:.11g}" if isinstance(v, float) else v for v in row])


def profile():
    shares = []
    for n in (4096, 32768):
        rows = list(check.read(HERE / "events" / f"{n}-events.csv"))
        assert len(rows) == len(CASES) * 50
        for i, (model, case) in enumerate(CASES):
            # Omit the first step of each rollout, including cold kernel loads.
            steps = rows[50 * i + 1:50 * (i + 1)]
            times = [fmean(float(r[k]) for r in steps) for k in rows[0]]
            shares.append([n, model, case, *[t / sum(times) for t in times]])
    write("phases.csv", "worlds model case " + " ".join(rows[0]), shares)


def fixed_penalty(path, n):
    runs = []
    for label in ("control", "previous", "tuned", "repeat"):
        rows = list(check.read(path / f"rapide-{label}.csv"))
        assert len(rows) == len(CASES) * 3
        assert all(float(r["penalty"]) == .03 and float(r["max_residual"]) <= 1e-8
                   for r in rows)
        with gzip.open(path / f"rapide-{label}-poses.csv.gz") as f:
            poses = f.read()
        diagnostics = [[r[k] for k in list(r)[:6] + list(r)[8:17]] for r in rows]
        if not runs:
            reference = poses, diagnostics
        assert reference == (poses, diagnostics)
        runs.append(rows)
    for model, case in CASES:
        rates = [check.timing([r for r in rows if (r["model"], r["case"]) == (model, case)],
                              n, aggregate=False) for rows in runs]
        old, new = fmean(rates[:2]), fmean(rates[2:])
        yield [n, model, case, *rates, old, new, new / old]


def comparison():
    pairs, selected, totals, speedups = [], [], [], []
    for n in (4096, 32768):
        path = RUN / str(n) / "foot"
        trials = list(check.compare(path, all_pairs=True))
        best = list(check.best_passing(trials))
        defaults = [r for r in trials if r[4:6] == ["default", "default"]]
        assert len(trials) == 96 and len(defaults) == len(best) == 6
        fixed = list(fixed_penalty(path, n))
        pairs.extend(trials)
        selected.extend(best)
        speedups.extend(fixed)
        totals.append([n, *(geometric_mean(r[i] for r in best) for i in (6, 7, 8)),
                       sum(r[8] > 1 for r in best), sum(r[-1] for r in best),
                       geometric_mean(r[8] for r in defaults), sum(r[-2] for r in defaults),
                       geometric_mean(r[-1] for r in fixed)])
    write("pairs.csv", PAIR, pairs)
    write("best.csv", PAIR, selected)
    write("speedup.csv", "worlds model case control previous tuned repeat "
          "old_steps_s new_steps_s new_over_old", speedups)
    write("summary.csv", "worlds rapide_steps_s steel_steps_s rapide_over_steel "
          "faster tight default_over_steel default_pass new_over_old", totals)


if __name__ == "__main__":
    profile()
    comparison()
