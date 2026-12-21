"""Regenerate the contact transfer comparison from the archived RTX results."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
import runpy


HERE = Path(__file__).resolve().parent
previous = runpy.run_path(str(HERE.parent / "compact-mixed-rtx/report.py"))
read, write = previous["check"].read, previous["write"]


def trials(path, steps=None):
    groups = defaultdict(list)
    for row in read(path):
        key = tuple(row.get(k) for k in ("experiment", "run", "worlds", "model", "case"))
        groups[key].append(row)
    for key, rows in groups.items():
        assert sorted(int(r["trial"]) for r in rows) == [0, 1, 2], (path, key)
        assert all(float(r["max_residual"]) <= 1e-8 for r in rows)
        assert all(0 < float(r["wall_ms"]) and int(r["max_iterations"]) <= 2000 for r in rows)
        if steps is not None:
            assert all(int(r["steps"]) == steps for r in rows), path
        r = rows[0]
        rate = int(r["worlds"]) * int(r["steps"]) * 1000 / median(
            float(t["wall_ms"]) for t in rows)
        yield key, [rate, r["mean_iterations"], r["max_iterations"], r["retry_fraction"],
                    r["max_residual"], r["joint_gap_m"]]


def stress():
    paired = HERE / "paired"
    reference = HERE / "reference/rtx-pro-6000"
    sources = {
        "paired": [(name, paired / (prefix + suffix + ".csv"))
                   for name, prefix in (("previous", "control-"), ("new", ""), ("original", "fp64-"))
                   for suffix in ("extended", "heights")],
        "repeat": [(mode, reference / f"{name}-{mode}.csv")
                   for mode in ("fp64", "mixed")
                   for name in ("long", "heights", "distinct", "large")]
                  + [("previous", reference / "baseline-heights.csv")],
    }
    rows = []
    for allocation, cases in sources.items():
        for config, path in cases:
            results = list(trials(path, 200))
            if path.stem.startswith("large-"):
                expected = 0  # Failed before the correction. See diagnostic/cap-*.txt.
            elif path.stem.endswith("extended") or path.stem.startswith("long-"):
                expected = 6
            else:
                expected = 1
            assert len(results) == expected, path
            for key, stats in results:
                rows.append([allocation, config, *key[2:], *stats])
    write(HERE, "stress.csv", "allocation build worlds model case steps_s mean_iterations "
          "max_iterations retry_fraction max_residual joint_gap_m", rows)


def distribution():
    # Diagnostic replays save the eight original worlds plus every solve
    # over 20 iterations. Counts above that threshold are complete.
    groups = defaultdict(list)
    for row in read(HERE / "history.csv"):
        phase = "impact" if int(row["k"]) < 20 else "later"
        groups[row["build"], phase].append(int(row["iterations"]))
    rows = []
    for (build, phase), steps in sorted(groups.items()):
        counts = Counter(steps)
        rows.append([build, phase, max(steps),
                     *(sum(v for k, v in counts.items() if k > t) for t in (20, 100, 500, 1000))])
    write(HERE, "tail.csv", "build phase peak over20 over100 over500 over1000", rows)


def grazing():
    groups = defaultdict(list)
    for row in read(HERE / "grazing.csv"):
        groups[row["experiment"], int(row["mode"])].append(row)
    rows = []
    for key, samples in groups.items():
        if any(s["error"] for s in samples):
            rows.append([*key, False, "", "", "", ""])
            continue
        worst = max(samples, key=lambda s: int(s["iterations"]))
        over = sum(int(s["iterations"]) > 2000 for s in samples)
        rows.append([*key, True, over, worst["iterations"], worst["w"], worst["k"]])
    write(HERE, "grazing-summary.csv", "experiment mode completed over2000 peak world step", rows)


def paired_change(folder, output, sizes):
    root = HERE / folder
    rows = []
    for worlds in sizes:
        names = ("00-base", "01-new", "02-new", "03-base")
        runs = [dict(trials(root / worlds / f"{name}.csv", 50)) for name in names]
        assert len(runs[0]) == 6 and all(run.keys() == runs[0].keys() for run in runs)
        poses = [list(read(root / worlds / f"{name}-poses.csv")) for name in names]
        assert poses[0] and all(p == poses[0] for p in poses)
        for key, values in runs[0].items():
            assert all(run[key][1:] == values[1:] for run in runs)
            rates = [run[key][0] for run in runs]
            old, new = fmean((rates[0], rates[3])), fmean(rates[1:3])
            rows.append([*key[2:], old, new, new / old])
    write(HERE, output, "worlds model case previous_steps_s new_steps_s new_over_old", rows)


def corrected():
    paired_change("confirm", "correction.csv", ("4096", "32768"))
    paired_change("schedule", "schedule.csv", ("32768",))
    root = HERE / "confirm"
    assert len(list(trials(root / "extended.csv", 200))) == 6
    assert len(list(trials(root / "manifold.csv", 50))) == 2
    rows = []
    for path in sorted(root.glob("heights-*.csv")):
        result = list(trials(path, 200))
        assert len(result) == 1
        key, stats = result[0]
        rows.append([path.stem, *key[2:], *stats])
    assert len(rows) == 4
    write(HERE, "heights.csv", "run worlds model case steps_s mean_iterations max_iterations "
          "retry_fraction max_residual joint_gap_m", rows)


def final():
    root = HERE / "final"
    order = ("control", "tuned", "previous", "repeat")
    paired = []
    for n in (4096, 32768):
        folder = root / "reference/rtx-pro-6000" / str(n) / "foot"
        for name in (*order, "default"):
            assert len(list(trials(folder / f"rapide-{name}.csv", 50))) == 6
        paired.extend(previous["changes"](folder, order, n))
    write(root, "speedup.csv", "worlds model case old_steps_s new_steps_s new_over_old "
          "max_position_m max_angle_rad", paired)
    previous["reference"](root, paired)


if __name__ == "__main__":
    distribution()
    stress()
    grazing()
    write(HERE, "pilots-summary.csv", "experiment run worlds model case steps_s mean_iterations "
          "max_iterations retry_fraction max_residual joint_gap_m",
          [[*k, *v] for k, v in trials(HERE / "pilots.csv")])
    previous["reference"](HERE, previous["paired"](HERE))
    previous["impulses"](HERE)
    corrected()
    final()
