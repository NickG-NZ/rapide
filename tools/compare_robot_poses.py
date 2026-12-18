"""Compare per-link final authored frames for the five shared robot cases."""

import argparse
import csv
import math
from pathlib import Path


def load(path):
    poses = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row["model"], int(row["worlds"]), int(row["world"]), int(row["body"])
            pose = [float(row[field]) for field in ("x", "y", "z", "qx", "qy", "qz", "qw")]
            norm = math.hypot(*pose[3:])
            if key in poses or not all(map(math.isfinite, pose)) or abs(norm - 1) > 1e-4:
                raise ValueError(f"Invalid or duplicate pose {key} in {path}")
            poses[key] = pose[:3], [x / norm for x in pose[3:]]
    return poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rapide", type=Path)
    parser.add_argument("steel", type=Path)
    args = parser.parse_args()
    first, second = load(args.rapide), load(args.steel)
    print("model,poses,max_translation_m,max_rotation_rad")
    for model, links in [("fr3", 7), ("anymal_c", 13), ("g1_arms", 14), ("h1", 20), ("g1", 24)]:
        position = angle = 0
        for world in range(8):
            for body in range(1, links + 1):
                key = model, 4096, world, body
                (a, q), (b, r) = first[key], second[key]
                position = max(position, math.dist(a, b))
                chord = min(math.dist(q, r), math.dist(q, [-x for x in r]))
                angle = max(angle, 4 * math.asin(chord / 2))
        print(f"{model},{8 * links},{position:.9g},{angle:.9g}")


if __name__ == "__main__":
    main()
