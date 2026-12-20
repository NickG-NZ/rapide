"""Regenerate the paired RTX timing and endpoint comparisons."""

import csv
from pathlib import Path
from statistics import fmean, geometric_mean, median
import sys

import numpy as np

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


def pilots():
    trials = list(check.read(HERE / "pilots.csv"))
    comparisons = []
    cases = [(m, c) for m in check.FOOT for c in ("support", "landing")]
    for experiment, n in sorted({(t["experiment"], int(t["worlds"])) for t in trials}):
        subset = [t for t in trials if t["experiment"] == experiment and int(t["worlds"]) == n]
        runs = {}
        for run in sorted({t["run"] for t in subset}):
            rows = [t for t in subset if t["run"] == run]
            runs[run] = [check.timing([t for t in rows if (t["model"], t["case"]) == case],
                                      n, aggregate=False) for case in cases]
        controls = [rates for name, rates in runs.items() if name.endswith("-base")]
        assert len(controls) == 2
        baseline = [fmean(pair) for pair in zip(*controls)]
        for name, rates in runs.items():
            ratios = [r / b for r, b in zip(rates, baseline)]
            comparisons.append([experiment, n, name, *ratios, geometric_mean(ratios)])
    write("pilots-summary.csv", "experiment worlds run g1_support g1_landing anymal_support "
          "anymal_landing h1_support h1_landing new_over_old", comparisons)


def paired():
    gains, stages = [], []
    # Pair the two controls with the two new runs in changes().
    order = ("control", "tuned", "previous", "repeat")
    for n in (4096, 32768):
        folder = HERE / "paired" / str(n) / "foot"
        gains.extend(changes(folder, order, n))
        runs = [list(check.read(folder / f"rapide-{key}.csv")) for key in order]
        for i in range(0, 18, 3):
            rows = [run[i] for run in runs]
            model, case = rows[0]["model"], rows[0]["case"]
            assert all((r["model"], r["case"]) == (model, case) for r in rows)
            for key in ("mixed_fraction", "retry_fraction"):
                assert rows[1][key] == rows[3][key]
            mixed, retry = map(float, (rows[1]["mixed_fraction"], rows[1]["retry_fraction"]))
            assert 0 <= mixed + retry <= 1 and (mixed > 0) == (model == "anymal_c")
            for key in ("detection_ms", "assembly_ms", "eliminate_ms", "admm_ms",
                        "recover_ms", "integrate_ms"):
                old = fmean(float(r[key]) for r in rows[::2])
                new = fmean(float(r[key]) for r in rows[1::2])
                stages.append([n, model, case, mixed, retry, key, old, new, new / old])
    write("stages.csv", "worlds model case mixed_fraction retry_fraction stage "
          "old_ms new_ms new_over_old", stages)
    write("speedup.csv", "worlds model case old_steps_s new_steps_s new_over_old "
          "max_position_m max_angle_rad", gains)
    return gains


def reference(gains):
    comparisons, selected, totals, repeats = [], [], [], []
    for n in (4096, 32768):
        path = HERE / "reference/rtx-pro-6000" / str(n) / "foot"
        rows = list(check.compare(path, all_pairs=True))
        best = list(check.best_passing(rows))
        defaults = [r for r in rows if r[4:6] == ["default", "default"]]
        assert len(rows) == 96 and len(defaults) == len(best) == 6
        comparisons.extend(rows)
        selected.extend(best)
        repeat = list(changes(path, ("control", "tuned"), n))
        repeats.extend(repeat)
        totals.append([n, *(geometric_mean(r[i] for r in best) for i in (6, 7, 8)),
                       sum(r[8] > 1 for r in best), sum(r[-1] for r in best),
                       geometric_mean(r[8] for r in defaults), sum(r[-2] for r in defaults),
                       geometric_mean(r[5] for r in gains if r[0] == n),
                       geometric_mean(r[5] for r in repeat)])
    write("repeat.csv", "worlds model case old_steps_s new_steps_s new_over_old "
          "max_position_m max_angle_rad", repeats)
    write("pairs.csv", PAIR, comparisons)
    write("best.csv", PAIR, selected)
    write("summary.csv", "worlds rapide_steps_s steel_steps_s rapide_over_steel faster "
          "tight default_over_steel default_pass paired_new_over_old repeat_new_over_old", totals)


def stress():
    folder = HERE / "reference/rtx-pro-6000"
    results = []
    for suite, case in (("long", "support"), ("long", "landing"), ("distinct", "landing_distinct")):
        rates = []
        for mode in ("fp64", "mixed"):
            rows = [r for r in check.read(folder / f"{suite}-{mode}.csv")
                    if r["model"] == "anymal_c" and r["case"] == case]
            assert sorted(int(r["trial"]) for r in rows) == [0, 1, 2]
            assert all(int(r["worlds"]) == 4096 and int(r["steps"]) == 200 and
                       float(r["penalty"]) == .03 and float(r["max_residual"]) <= 1e-8
                       for r in rows)
            rates.append(4096 * 200 * 1000 / median(float(r["wall_ms"]) for r in rows))
            if mode == "fp64":
                assert all(float(r["mixed_fraction"]) == float(r["retry_fraction"]) == 0
                           for r in rows)
        results.append([case, *rates, rates[1] / rates[0], rows[0]["mixed_fraction"],
                        rows[0]["retry_fraction"], rows[0]["max_residual"],
                        rows[0]["joint_gap_m"], rows[0]["max_iterations"]])
    write("stress.csv", "case fp64_steps_s mixed_steps_s mixed_over_fp64 mixed_fraction "
          "retry_fraction max_residual joint_gap_m max_iterations", results)


def impulses():
    """Compare each sole point and each foot's resultant about the world origin."""
    def load(label):
        points, feet = {}, {}
        for row in check.read(HERE / f"trace-{label}.csv"):
            key = (row["model"], "landing" if int(row["landing"]) else "support",
                   int(row["k"]), int(row["world"]), int(row["body"]))
            pos = np.array([float(row[k]) for k in ("x", "y", "z")])
            p = np.array([float(row[k]) for k in ("px", "py", "pz")])
            point = (*key, int(row["slot"]))
            assert point not in points and np.isfinite(p).all() and np.isfinite(pos).all()
            points[point] = p
            feet.setdefault(key, np.zeros(6))[:] += np.r_[p, np.cross(pos, p)]
        return points, feet

    a, u = load("control")
    b, v = load("new")
    rows = []
    for model in check.FOOT:
        for case in ("support", "landing"):
            def select(keys):
                return [k for k in keys if k[:2] == (model, case)]

            points = sorted(select(a.keys() & b.keys()))
            different = select(a.keys() ^ b.keys())
            feet = select(u.keys() | v.keys())
            change = np.array([a[p] - b[p] for p in points])
            net = np.array([u.get(k, 0) - v.get(k, 0) for k in feet])
            def peak(m):
                return np.max(np.linalg.norm(m, axis=1))

            p = points[np.argmax(abs(change[:, 2]))]
            rows.append([model, case, len(points), len(different), peak(change),
                         np.max(abs(change[:, 2])), peak(net[:, :3]), peak(net[:, 3:]),
                         *p[2:], a[p][2], b[p][2], u[p[:-1]][2], v[p[:-1]][2]])
    write("impulses.csv", "model case matching_points unmatched_points "
          "max_point_delta_Ns max_normal_delta_Ns max_foot_delta_Ns "
          "max_angular_delta_Nms peak_normal_step world body slot old_normal_Ns "
          "new_normal_Ns old_foot_normal_Ns new_foot_normal_Ns", rows)


if __name__ == "__main__":
    pilots()
    reference(paired())
    stress()
    impulses()
