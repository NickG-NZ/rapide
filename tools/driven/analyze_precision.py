"""Summarize paired solver precisions. Never time a truncated trajectory as complete."""
import argparse
import csv
import gzip
import math
from pathlib import Path
from statistics import mean, median

from analyze_walk import initial_targets, validate


def write(path, rows):
    with path.open("w", newline="") as f:
        keys = dict.fromkeys(k for row in rows for k in row)
        table = csv.DictWriter(f, fieldnames=list(keys), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def poses(path):
    with gzip.open(path, "rt") as f:
        return {(name, int(driven), int(world), int(body)): tuple(map(float, fields[:3]))
                for name, _, driven, _, world, body, *fields in csv.reader(f)}


def summarize(root):
    walks, holds = [], []
    reference = initial_targets(Path(__file__).resolve().parents[2] /
                                ".notes/validation/aba-walk/h100/aba.log")
    for gpu in ("rtx", "h100"):
        folder = root / gpu
        truth = poses(folder / "fp64-1e-8-poses.csv.gz")
        for precision in ("fp64", "fp32"):
            for tolerance in ("1e-8", "1e-5", "1e-4"):
                tag = f"{precision}-{tolerance}"
                log = (folder / f"{tag}.log").read_text()
                settings = dict(gpu=gpu, precision=precision, tolerance=tolerance)
                if log.rstrip().endswith("exit=0"):
                    _, delta, rows = validate(folder, tag, reference)
                    cold, last = rows[4], rows[-1]
                    seconds = last["physics_s"] - cold["physics_s"]
                    control = last["control_s"] - cold["control_s"]
                    count = 4096 * 9500
                    walks.append(dict(**settings, status="ok", physics_rate=count / seconds,
                                      combined_rate=count / (seconds + control),
                                      full_rate=4096 * 10000 / (last["physics_s"] + last["control_s"]),
                                      mean_x=last["mean_x"], initial_target_delta=delta,
                                      mean_abs_speed_error=mean(r["mean_abs_speed_error"] for r in rows[5:]),
                                      max_depth_mm=max(r["max_depth"] for r in rows) * 1000,
                                      fallen_peak=int(max(r["fallen"] for r in rows))))
                else:
                    if "CUDA ABA/PGS step was not committed" not in log:
                        raise RuntimeError(f"Unexpected failure in {folder}/{tag}.log")
                    walks.append(dict(**settings, status="rejected"))
                pos = poses(folder / f"{tag}-poses.csv.gz")
                with (folder / f"{tag}-holds.csv").open() as f:
                    cases = list(csv.reader(f))
                assert len(cases) == 8
                for row in cases:
                    model, worlds, driven = row[0], int(row[1]), int(row[2])
                    assert worlds == 4096
                    result = dict(**settings, model=model, driven=driven, status=row[-1])
                    if row[-1] == "ok":
                        keys = [k for k in truth if k[:2] == (model, driven)]
                        assert len(keys) == 8 * dict(fr3=7, anymal_c=13, h1=20, g1=24)[model]
                        result.update(rate=median(map(float, row[4:7])),
                                      max_link_delta_mm=1000 * max(math.dist(pos[k], truth[k]) for k in keys),
                                      endpoint_depth_mm=1000 * float(row[7]),
                                      max_anchor_mm=1000 * float(row[8]), last_sweeps=float(row[11]))
                    holds.append(result)
    write(root / "walks.csv", walks)
    write(root / "holds.csv", holds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
