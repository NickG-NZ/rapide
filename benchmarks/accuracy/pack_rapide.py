"""Convert accuracy_rollout's .bin/.meta/.csv output into the .npz layout compare.py reads.

    python benchmarks/accuracy/pack_rapide.py build/accuracy/cpu build/accuracy/gpu rapide-cpu
"""

import sys
from pathlib import Path

import numpy as np

source, destination, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
destination.mkdir(parents=True, exist_ok=True)
for path in sorted(source.glob("*.meta")):
    meta = dict(line.split(None, 1) for line in path.read_text().splitlines())
    frames = np.fromfile(path.with_suffix(".bin")).reshape(
        int(meta["frames"]), int(meta["worlds"]), int(meta["bodies"]), 13)
    np.savez_compressed(
        destination / f"{path.stem}.{label}.npz", frames=frames, dt=float(meta["dt"]), record=int(meta["record"]),
        wall=float(meta["wall"]), failure=meta["failure"], steps=path.with_suffix(".csv").read_text(),
        relaxed=path.with_suffix(".relaxed.csv").read_text(),
        options=" ".join(f"{k}={meta[k]}" for k in ("joint_baumgarte", "contact_baumgarte", "penalty", "tolerance", "iterations", "fallback", "friction")))
    print(path.stem, meta["failure"][:80])
