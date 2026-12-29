"""Plot root trajectories and cross-engine separation for the accuracy scenarios.

    python benchmarks/accuracy/plot.py build/accuracy/scenarios build/accuracy/gpu --output build/accuracy/report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import difference, load

# Fixed colour per engine so a missing engine never repaints the others.
ENGINES = {
    "rapide": ("Rapide (CUDA)", "#257de0"),
    "steel": ("Steel, 32 it.", "#f47230"),
    "mujoco": ("MuJoCo", "#00b894"),
    "kamino": ("Kamino", "#6a4ce2"),
}
INK, MUTED = "#191919", "#666666"


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xlabel("time [s]", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")


def figure(name, engines, world, output):
    present = [e for e in ENGINES if e in engines]
    if "rapide" not in present or len(present) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), constrained_layout=True)
    for column, (axis, label) in enumerate(((2, "root height [m]"), (0, "root forward position [m]"))):
        for e in present:
            run = engines[e]
            axes[column].plot(run.time, run.origin[:, world, 0, axis], color=ENGINES[e][1], linewidth=1.6,
                              label=ENGINES[e][0], linestyle="-" if e == "rapide" else "--")
        style(axes[column], f"{name}, world {world}", label)
    axes[0].legend(fontsize=8, frameon=False)
    reference = engines["rapide"]
    for e in present[1:]:
        d = difference(reference, engines[e])
        axes[2].plot(reference.time[: len(d)], 1e3 * np.median(d, axis=1), color=ENGINES[e][1], linewidth=1.6,
                     label=f"Rapide vs {ENGINES[e][0]}")
    others = present[1:]
    for i, x in enumerate(others):
        for y in others[i + 1:]:
            d = difference(engines[x], engines[y])
            axes[2].plot(engines[x].time[: len(d)], 1e3 * np.median(d, axis=1), color="#9c9c9c", linewidth=1.0,
                         label="between Newton solvers" if (i, y) == (0, others[1]) else None)
    axes[2].set_yscale("log")
    style(axes[2], "median link separation, 8 worlds", "separation [mm]")
    axes[2].legend(fontsize=8, frameon=False)
    fig.savefig(output / f"{name}.png", dpi=130, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world", type=int, default=0)
    parser.add_argument("--rapide", default="rapide", help="label of the Rapide run to plot")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, engines in load(args.scenarios, args.results).items():
        engines = {("rapide" if k == args.rapide else k): v for k, v in engines.items()
                   if k == args.rapide or not k.startswith("rapide")}
        figure(name, engines, args.world, args.output)
        print(name)


if __name__ == "__main__":
    main()
