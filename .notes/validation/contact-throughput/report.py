"""Regenerate the contact comparison from the saved three-trial runs."""

import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as check

PAIR = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s "
        "rapide_over_steel rapide_gap_m steel_gap_m rapide_penetration_m "
        "steel_penetration_m max_position_m max_angle_rad pass tight")
STAGES = "detection assembly eliminate admm recover integrate".split()


def write(file, columns, data):
    with (HERE / file).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns.split())
        for row in data:
            writer.writerow([f"{x:.11g}" if isinstance(x, float) else x for x in row])


def rate(rows):
    if sorted(int(r["trial"]) for r in rows) != [0, 1, 2]:
        raise ValueError("Expected three trials")
    return statistics.median(float(r["world_steps_per_second"]) for r in rows)


def summary():
    pairs, selected, totals, speedup, shares = [], [], [], [], []
    for gpu in ("rtx-pro-6000", "l4", "h100"):
        for n in (4096, 32768):
            for run in ("baseline", "confirm"):
                path = HERE / run / gpu / str(n) / "foot"
                # Both Rapide presets use the same 1e-8 tolerances.
                rows = [r for r in check.compare(path, all_pairs=True) if r[4] != "relaxed"]
                best = list(check.best_passing(rows))
                defaults = [r for r in rows if r[4:6] == ["default", "default"]]
                assert len(defaults) == len(best) == 6
                pairs.extend([[run, *r] for r in rows])
                selected.extend([[run, *r] for r in best])
                profiles = list(check.read(path / "rapide-tuned.csv"))
                assert len(profiles) == 18
                ratios = []
                if run == "confirm":
                    control = list(check.read(path / "rapide-control.csv"))
                    poses = check.load_poses(path)
                for row in best:
                    name, case = row[2:4]

                    def matches(r):
                        return r["model"] == name and r["case"] == case

                    tuned = [r for r in profiles if matches(r)]
                    if run == "baseline":
                        times = [float(tuned[0][stage + "_ms"]) for stage in STAGES]
                        shares.append([gpu, n, name, case, *[t / sum(times) for t in times]])
                        continue
                    old = rate([r for r in control if matches(r)])
                    new = rate(tuned)
                    ratios.append(new / old)
                    pos, angle = check.errors(poses["rapide", name, case, "control"],
                                              poses["rapide", name, case, "tuned"])
                    speedup.append([gpu, n, name, case, old, new, new / old, pos, angle,
                                    float(tuned[0]["max_residual"])])
                totals.append([run, gpu, n,
                               *(statistics.geometric_mean(r[i] for r in best) for i in (6, 7, 8)),
                               sum(r[8] > 1 for r in best), sum(r[-1] for r in best),
                               statistics.geometric_mean(r[8] for r in defaults),
                               sum(r[-2] for r in defaults),
                               statistics.geometric_mean(ratios) if ratios else ""])
    write("pairs.csv", "run " + PAIR, pairs)
    write("best.csv", "run " + PAIR, selected)
    write("summary.csv", "run gpu worlds rapide_steps_s steel_steps_s rapide_over_steel "
          "faster tight default_over_steel default_pass tuned_over_control", totals)
    write("speedup.csv", "gpu worlds model case control_steps_s new_steps_s new_over_control "
          "max_position_m max_angle_rad max_residual", speedup)
    write("shares.csv", "gpu worlds model case " + " ".join(STAGES), shares)


def wide():
    data = []
    for path in sorted((HERE / "wide").glob("*/*-new.csv")):
        points, interval, _ = path.name.split("-")
        control = list(check.read(path.with_name(f"{points}-{interval}-control.csv")))
        new = list(check.read(path))
        for case in ("support", "landing"):
            a = [r for r in control if r["case"] == case]
            b = [r for r in new if r["case"] == case]
            # Columns from contact count through maximum iteration count.
            same = all(x[k] == y[k] for x, y in zip(a, b) for k in list(x)[8:17])
            data.append([path.parent.name, points, interval, case, rate(a), rate(b),
                         rate(b) / rate(a), same])
    assert len(data) == 24
    write("wide.csv", "gpu points every_n_worlds case control_steps_s new_steps_s "
          "new_over_control same_diagnostics", data)


if __name__ == "__main__":
    summary()
    wide()
