"""Recompute the six-case Steel comparison and the paired row-budget effect."""

import argparse
import csv
import itertools
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from compare_homogeneous import FOOT, best_passing, compare, errors, load_poses, read, timing

STUDY = HERE
GPUS = ("h100", "rtx-pro-6000", "l4")
CASES = tuple(itertools.product(FOOT, ("support", "landing")))
WIDTHS = ("224", "1024")
FIELDS = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s "
          "rapide_over_steel rapide_gap_m steel_gap_m rapide_penetration_m "
          "steel_penetration_m max_position_m max_angle_rad pass tight").split()
CHECKS = ("final_contacts min_gap_m root_dz_m root_x_m normal_Ns joint_gap_m "
          "max_residual mean_iterations max_iterations").split()
# These fields are present on the archived mixed-precision build only.
MIXED = ("mixed_fraction", "retry_fraction")


def write(name, data):
    with (STUDY / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def directory(gpu, label):
    return STUDY / "runs" / label / gpu / "16384" / "foot"


def paired(gpu, model, case, poses):
    # Each executable performs three independent timed resets per invocation.
    # Compare both orders at the same penalty. Keep the repeats out of preset selection.
    rates = {}
    positions, angles, residuals = [], [], []
    diagnostics = []
    for label in ("224", "1024", "repeat-1024", "repeat-224"):
        for preset in (("tuned",) if label.startswith("repeat") else ("default", "tuned")):
            path = directory(gpu, label)
            trials = [r for r in read(path / f"rapide-{preset}.csv")
                      if (r["model"], r["case"]) == (model, case)]
            speed = timing(trials, 16384, aggregate=False)
            fields = [*CHECKS, *MIXED] if STUDY == HERE or any(
                k in row for row in trials for k in MIXED
            ) else CHECKS
            if not speed or len({tuple(r[k] for k in fields) for r in trials}) != 1:
                raise ValueError(f"Incomplete diagnostic replay at {path}")
            if preset == "tuned":
                rates[label] = speed
            residuals.append(float(trials[0]["max_residual"]))
            if not math.isfinite(residuals[-1]) or residuals[-1] > 1e-8:
                raise ValueError(f"Residual out of bounds at {path}")
            key = "rapide", model, case, preset
            pos, angle = errors(poses["224"][key], poses[label][key])
            positions.append(pos)
            angles.append(angle)
            ref = next(r for r in read(directory(gpu, "224") / f"rapide-{preset}.csv")
                       if (r["model"], r["case"]) == (model, case))
            if any((k in ref) != (k in trials[0]) for k in MIXED):
                raise ValueError(f"Different diagnostic columns at {path}")
            diagnostics.append(all(ref[k] == trials[0][k] for k in fields))
    small, large = (statistics.mean([rates[w], rates["repeat-" + w]]) for w in WIDTHS)
    return dict(gpu=gpu, worlds=16384, model=model, case=case, steps_s_224=small,
                steps_s_1024=large, wide_over_standard=large / small,
                first_ratio=rates["1024"] / rates["224"],
                reverse_ratio=rates["repeat-1024"] / rates["repeat-224"],
                max_position_m=max(positions), max_angle_rad=max(angles),
                diagnostics_match=all(diagnostics), max_residual=max(residuals))


def main():
    selected, comparisons, changes, summary, tight = [], [], [], [], []
    for gpu in GPUS:
        checks = STUDY / "runs" / "checks" / gpu
        if "RAPIDE_GPU_CONTACT_ROWS:STRING=1024" not in (checks / "cmake.txt").read_text():
            raise ValueError(f"Missing wide build for {gpu}")
        for width in WIDTHS:
            if not (checks / f"cuda-{width}.txt").read_text().startswith("exit=0\n"):
                raise ValueError(f"CUDA tests did not pass on {gpu} at {width} rows")
        # Give the repository comparison tool a self-contained input directory for each
        # width. Both refer to the single Steel sweep on that allocation.
        for name in ("steel.csv", "steel-poses.csv.gz"):
            src, dest = (directory(gpu, w) / name for w in WIDTHS)
            if STUDY != HERE or not dest.exists():
                dest.write_bytes(src.read_bytes())
            if src.read_bytes() != dest.read_bytes():
                raise ValueError(f"Different Steel reference for {gpu}")
        poses = {label: load_poses(directory(gpu, label))
                 for label in ("224", "1024", "repeat-1024", "repeat-224")}
        delta = [paired(gpu, *task, poses) for task in CASES]
        changes.extend(delta)
        for width in WIDTHS:
            path = directory(gpu, width)
            options = list(compare(path, all_pairs=True))
            if len(options) != 96:
                raise ValueError(f"Expected 2 Rapide × 8 Steel × 6 workloads at {path}")
            best = list(best_passing(options))
            tight.extend(dict(rows=width, **dict(zip(FIELDS, r)))
                         for r in best_passing(v for v in options if v[-1]))
            if len(best) != 6:
                raise ValueError(f"Incomplete sweep at {path}")
            comparisons.extend(dict(rows=width, **dict(zip(FIELDS, r))) for r in options)
            selected.extend(dict(rows=width, **dict(zip(FIELDS, r))) for r in best)
            mean = statistics.geometric_mean
            row = dict(gpu=gpu, worlds=16384, rows=width,
                       rapide_steps_s=mean(r[6] for r in best), steel_steps_s=mean(r[7] for r in best),
                       rapide_over_steel=mean(r[8] for r in best),
                       faster=sum(r[8] > 1 for r in best), tight=sum(r[-1] for r in best))
            if width == "1024":
                row.update({k: mean(d[k] for d in delta)
                            for k in ("wide_over_standard", "first_ratio", "reverse_ratio")})
            else:
                row.update(wide_over_standard="", first_ratio="", reverse_ratio="")
            summary.append(row)
    write("pairs.csv", comparisons)
    write("best.csv", selected)
    write("tight.csv", tight)
    write("width.csv", changes)
    write("summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, nargs="?", default=HERE,
                        help="Directory containing runs/ and receiving the result tables")
    STUDY = parser.parse_args().study.resolve()
    main()
