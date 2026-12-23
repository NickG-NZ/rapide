"""Compare homogeneous runs by complete timing triplets and per-link final poses."""

import argparse
import csv
from functools import lru_cache
import gzip
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np


MODELS = Path(__file__).resolve().parents[1] / "examples/models/robots"
TREES = ("fr3", "anymal_c", "g1_arms", "h1", "g1")
LOOPS = ("payload", "inline_four")
FOOT = ("g1", "anymal_c", "h1")


def read(path):
    if path.exists():
        with path.open() as stream:
            yield from csv.DictReader(stream)
    elif path.with_suffix(".csv.gz").exists():
        with gzip.open(path.with_suffix(".csv.gz"), "rt") as stream:
            yield from csv.DictReader(stream)


@lru_cache(None)
def geometry(name):
    """Rest-frame joints as (parent, child, parent anchor, child anchor)."""
    zero = np.zeros(3)
    if name == "inline_four":
        joints = [(0, 1, zero, zero)]
        for i in range(4):
            phase = .6 + (np.pi if i in (1, 2) else 0)
            pin = np.array([.04 * np.cos(phase), .04 * np.sin(phase), .1 * (i - 1.5)])
            wrist = np.array([0, pin[1] + np.sqrt(.14**2 - pin[0]**2), pin[2]])
            rod = 2 + 2 * i
            joints.extend([(1, rod, pin, (pin - wrist) / 2),
                           (rod, rod + 1, (wrist - pin) / 2, zero)])
        return 9, joints
    path = MODELS / ("g1_arms.txt" if name == "payload" else name + ".txt")
    joints = []
    rest = [(zero, np.eye(3))]
    for i, line in enumerate(path.read_text().splitlines(), 1):
        _, p, *raw = line.split()
        p = int(p)
        data = np.array(raw, dtype=float)
        if p >= 0:
            joints.append((p, i, data[10:13], zero))
        pos, rot = rest[max(0, p)]
        if name == "payload":
            pos = pos + rot @ data[10:13]
            rot = rot @ rotation(data[13:17]) @ rotation(data[17:21]).T
        rest.append((pos, rot))
    if name == "payload":
        center = (rest[7][0] + rest[14][0]) / 2
        for wrist in (7, 14):
            joints.append((wrist, 15, zero, rest[wrist][0] - center))
        return 15, joints
    return len(rest) - 1, joints


def rotation(q):
    x, y, z, w = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def load_poses(directory):
    out = {}
    for file in sorted(directory.glob("*-poses.csv*")):
        if file.suffix == ".gz" and file.with_suffix("").exists():
            raise ValueError(f"Duplicate pose data for {file}")
        for row in read(file.with_suffix("") if file.suffix == ".gz" else file):
            engine, preset, *_ = file.name.split("-")
            key = engine, row["model"], row.get("case", "joints"), row.get("preset", preset)
            if int(row["worlds"]) != int(directory.parent.name):
                raise ValueError(f"Unexpected batch in {file}")
            if key not in out:
                n = geometry(row["model"])[0]
                out[key] = np.full((8, n, 7), np.nan)
            pose = out[key][int(row["world"]), int(row["body"]) - 1]
            if np.isfinite(pose).any():
                raise ValueError(f"Duplicate pose for {key}")
            pose[:] = [float(row[k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    for key, q in out.items():
        norm = np.linalg.norm(q[..., 3:], axis=-1)
        if not np.isfinite(q).all() or abs(norm - 1).max() > 1e-4:
            raise ValueError(f"Missing or invalid poses for {key}")
        q[..., 3:] /= norm[..., None]
    return out


def distance(a, b):
    return np.linalg.norm(a - b, axis=-1).max()


def closure(model, poses):
    def points(body, offset):
        if body == 0:
            return offset
        q = poses[:, body - 1]
        t = 2 * np.cross(q[:, 3:6], offset)
        return q[:, :3] + offset + q[:, 6:] * t + np.cross(q[:, 3:6], t)

    gap = max(distance(points(a, p), points(b, c)) for a, b, p, c in geometry(model)[1])
    if model == "inline_four":
        for i in range(4):
            piston = poses[:, 2 + 2 * i, :3]
            gap = max(gap, distance(piston[:, [0, 2]], [0, .1 * (i - 1.5)]))
    return gap


def errors(a, b):
    translation = distance(a[..., :3], b[..., :3])
    q, r = a[..., 3:], b[..., 3:]
    chord = np.minimum(np.linalg.norm(q - r, axis=-1), np.linalg.norm(q + r, axis=-1))
    return translation, 4 * math.asin(chord.max() / 2)


def timing(rows, worlds, *, aggregate):
    if not rows:
        return None
    if aggregate:
        if len(rows) != 1 or int(rows[0]["trials"]) != 3:
            raise ValueError("Expected one median over three trials")
    elif sorted(int(r["trial"]) for r in rows) != [0, 1, 2]:
        raise ValueError("Incomplete timing triplet")
    steps = int(rows[0]["steps"])
    if any(int(r["steps"]) != steps or int(r["worlds"]) != worlds for r in rows):
        raise ValueError("Inconsistent rollout length or batch")
    # Four-bar's world_steps_per_second includes transfers. Use stepping wall time everywhere.
    ms = median(float(r["wall_ms"]) for r in rows)
    if not 0 < ms < math.inf:
        raise ValueError("Invalid timing")
    return worlds * steps * 1000 / ms


def compare(directory, *, all_pairs=False):
    gpu, size, group = directory.parts[-3:]
    worlds = int(size)
    steel = list(read(directory / "steel.csv"))
    poses = load_poses(directory)
    if group == "foot":
        cases = [(name, case) for name in FOOT for case in ("support", "landing")]
    else:
        names = ("four_bar",) if group == "joint" else TREES + LOOPS
        if group == "robot" and worlds > 16384:
            # Older large batches and the 65,536 sweep only ran G1.
            # A partial Steel run must not hide the other Rapide cases.
            measured = {row["model"] for row in steel}
            measured.update(key[1] for key in poses)
            if measured == {"g1"}:
                names = ("g1",)
        cases = [(name, "loop" if group == "joint" else "joints") for name in names]
        pairs = [("default", "default"), ("tuned", "tuned")]
    for name, case in cases:
        measures = [s for s in steel if s["model"] == name and s["case"] == case]
        presets = list(dict.fromkeys(s["preset"] for s in measures))
        if group == "foot":
            counts = presets or ["reuse12", "i12", "i32", "i64", "i128"]
            pairs = [("default", "default")] + [
                (r, s) for r in ("tuned", "relaxed") for s in counts if s != "default"
            ]
        if all_pairs:
            rapide = ["default", "tuned"]
            # Older robot archives predate the sparse mixed solver.
            if group == "joint" or (
                group == "robot" and (directory / "rapide-mixed.csv").exists()
            ):
                rapide.append("mixed")
            # The friction sweep keeps the 1e-8 tolerance for both presets.
            if group == "foot" and any(directory.glob("rapide-relaxed.csv*")):
                rapide.append("relaxed")
            if not presets:
                raise ValueError(f"Missing Steel timings for {directory}/{name}/{case}")
            trials = [(rp, sp) for rp in rapide for sp in presets]
        else:
            extra = [("tuned", s) for s in presets
                     if s not in ("default", "tuned") and name == "payload"]
            trials = pairs + extra
        for rp, sp in trials:
            rr = [r for r in read(directory / f"rapide-{rp}.csv")
                  if r.get("model", name) == name and r.get("case", case) == case]
            ss = [s for s in measures if s["preset"] == sp]
            r = timing(rr, worlds, aggregate=group != "foot")
            s = timing(ss, worlds, aggregate=False)
            if r and s and rr[0]["steps"] != ss[0]["steps"]:
                raise ValueError("Rapide and Steel ran different rollout lengths")
            prefix = [gpu, worlds, name, case, rp, sp, r, s]
            if not r or not s:
                yield prefix + [None] * 7 + [False, False]
                continue
            if group == "joint":
                rg = float(rr[0]["max_gap"])
                sg = max(float(row["joint_gap_m"]) for row in ss)
                angle = max(float(rr[0]["max_angle"]), *(float(row["angle_error_rad"]) for row in ss))
                pos = None
                ok = max(rg, sg, angle) <= 1e-4
                tight = max(rg, sg, angle) <= 5e-5
            else:
                a = poses["rapide", name, case, rp]
                b = poses["steel", name, case, sp]
                rg, sg = closure(name, a), closure(name, b)
                pos, angle = errors(a, b)
                ok = pos <= 5e-4 and angle <= .005
                tight = pos <= 5e-5 and angle <= .0005
            pen_r = pen_s = 0
            if group == "foot":
                pen_r = max(0, -min(float(row["min_gap_m"]) for row in rr))
                pen_s = max(0, -min(float(row["min_gap_m"]) for row in ss))
            gap = max(rg, sg, pen_r, pen_s)
            yield prefix + [r / s, rg, sg, pen_r, pen_s, pos, angle,
                            ok and gap <= 1e-4, tight and gap <= 5e-5]


def best_passing(rows):
    """Use the fastest passing Steel result, then the fastest compatible Rapide run."""
    best = {}
    for row in rows:
        key = tuple(row[:4])
        preset, _, rapide, steel = row[4:8]
        passed, _ = row[-2:]
        best.setdefault(key, None)
        if not rapide or not steel:
            raise ValueError(f"Incomplete sweep for {key}, presets {row[4:6]}")
        # Keep Rapide's 1e-8 physical and impulse tolerances.
        if preset == "relaxed" or not passed:
            continue
        speed = (steel, rapide)
        if best[key] is None or speed > best[key][0]:
            best[key] = speed, row
    for key, result in best.items():
        if result is None:
            raise ValueError(f"No passing preset pair for {key}")
        yield result[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-pairs", action="store_true",
                      help="Check all combinations from --study best")
    mode.add_argument("--best", action="store_true",
                      help="Select fastest passing Steel then Rapide at 1e-8 from --study best")
    args = parser.parse_args()
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["gpu", "worlds", "model", "case", "rapide", "steel", "rapide_steps_s",
                     "steel_steps_s", "rapide_over_steel", "rapide_gap_m", "steel_gap_m",
                     "rapide_penetration_m", "steel_penetration_m", "max_position_m",
                     "max_angle_rad", "pass", "tight"])
    groups = [p for p in sorted(args.path.glob("*/*/*")) if p.is_dir()
              and p.parent.name.isdecimal() and p.name in ("joint", "foot", "robot")]
    if not groups:
        parser.error("No benchmark directories found under GPU/worlds/group")
    for directory in groups:
        results = compare(directory, all_pairs=args.all_pairs or args.best)
        if args.best:
            results = best_passing(results)
        for row in results:
            output.writerow([f"{v:.9g}" if isinstance(v, float) else v for v in row])


if __name__ == "__main__":
    main()
