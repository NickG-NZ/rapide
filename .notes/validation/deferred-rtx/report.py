"""Regenerate the paired RTX timing and endpoint comparisons."""

import csv
from pathlib import Path
from statistics import fmean, geometric_mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as check

PAIR = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s "
        "rapide_over_steel rapide_gap_m steel_gap_m rapide_penetration_m "
        "steel_penetration_m max_position_m max_angle_rad pass tight")


def write(name, columns, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        for row in rows:
            writer.writerow([f"{v:.11g}" if isinstance(v, float) else v for v in row])


def changes(path, labels, n):
    samples = check.load_poses(path)
    runs = {key: list(check.read(path / f"rapide-{key}.csv")) for key in labels}
    for rows in runs.values():
        assert len(rows) == 18
        assert all(float(r["penalty"]) == .03 and float(r["max_residual"]) <= 1e-8
                   for r in rows)
    for model in check.FOOT:
        for case in ("support", "landing"):
            rates = []
            differences = []
            for key, rows in runs.items():
                trials = [r for r in rows if (r["model"], r["case"]) == (model, case)]
                rates.append(check.timing(trials, n, aggregate=False))
                reference = samples["rapide", model, case, "control"]
                differences.append(check.errors(reference, samples["rapide", model, case, key]))
            pos, angle = map(max, zip(*differences))
            old, new = fmean(rates[::2]), fmean(rates[1::2])
            yield [n, model, case, old, new, new / old, pos, angle]


def paired():
    pilots = list(check.read(HERE / "pilots.csv"))
    experiments, gains, stages = [], [], []
    for n in (4096, 32768):
        for label in ("defer", "partial5", "paths", "sparsegram"):
            trials = [r for r in pilots if r["experiment"] == label and int(r["worlds"]) == n]
            ratios = []
            for model in check.FOOT:
                for case in ("support", "landing"):
                    rows = [r for r in trials if (r["model"], r["case"]) == (model, case)]

                    def rate(kind):
                        runs = sorted({r["run"] for r in rows if kind in r["run"]})
                        return fmean(check.timing([r for r in rows if r["run"] == k],
                                                  n, aggregate=False) for k in runs)

                    ratios.append(rate("new") / rate("base"))
            experiments.append([label, n, *ratios, geometric_mean(ratios)])
        order = ("control", "tuned", "previous", "repeat")
        folder = HERE / "paired" / str(n) / "foot"
        gains.extend(changes(folder, order, n))
        runs = [list(check.read(folder / f"rapide-{key}.csv")) for key in order]
        for key in ("eliminate_ms", "recover_ms", "admm_ms"):
            # Stage times are recorded once per diagnostic replay.
            ratios = []
            for i in range(0, 18, 3):
                assert len({(t[i]["model"], t[i]["case"]) for t in runs}) == 1
                values = [float(t[i][key]) for t in runs]
                ratios.append(fmean(values[1::2]) / fmean(values[::2]))
            stages.append([n, key, geometric_mean(ratios)])
    write("stages.csv", "worlds stage new_over_old", stages)
    write("pilots-summary.csv", "experiment worlds g1_support g1_landing anymal_support "
          "anymal_landing h1_support h1_landing new_over_old", experiments)
    write("speedup.csv", "worlds model case old_steps_s new_steps_s new_over_old "
          "max_position_m max_angle_rad", gains)
    return gains


def reference(gains):
    comparisons, selected, totals = [], [], []
    for n in (4096, 32768):
        path = HERE / "reference/rtx-pro-6000" / str(n) / "foot"
        rows = list(check.compare(path, all_pairs=True))
        best = list(check.best_passing(rows))
        defaults = [r for r in rows if r[4:6] == ["default", "default"]]
        assert len(rows) == 96 and len(defaults) == len(best) == 6
        comparisons.extend(rows)
        selected.extend(best)
        repeat = list(changes(path, ("control", "tuned"), n))
        totals.append([n, *(geometric_mean(r[i] for r in best) for i in (6, 7, 8)),
                       sum(r[8] > 1 for r in best), sum(r[-1] for r in best),
                       geometric_mean(r[8] for r in defaults), sum(r[-2] for r in defaults),
                       geometric_mean(r[5] for r in gains if r[0] == n),
                       geometric_mean(r[5] for r in repeat)])
    write("pairs.csv", PAIR, comparisons)
    write("best.csv", PAIR, selected)
    write("summary.csv", "worlds rapide_steps_s steel_steps_s rapide_over_steel faster "
          "tight default_over_steel default_pass paired_new_over_old repeat_new_over_old", totals)


if __name__ == "__main__":
    reference(paired())
