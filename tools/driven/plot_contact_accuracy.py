"""Make the accuracy-versus-throughput figure from the validated CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext

INK = "#142d42"
TEAL = "#00786e"
ORANGE = "#a94614"
BLUE = "#415eb3"


def plot(csv_file, output):
    with csv_file.open() as f:
        data = {row["engine"]: row for row in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.1), sharey=True)
    fig.subplots_adjust(left=.085, bottom=.245, top=.755, right=.975, wspace=.12)
    fig.text(.03, .915, "ANYmal C   /   Walking throughput and contact response",
             fontsize=16, color=INK, weight="bold")
    fig.text(.03, .852, "RTX PRO 6000     •     1 ms timestep     •     50 Hz controller     •     "
             "Higher points are faster. Points farther left are closer to the rigid target.",
             fontsize=9.7, color="#405c70")
    for i, (ax, key, title, bounds, ticks) in enumerate(zip(
            axes, ("peak_mm", "impulse_rms_Ns"),
            ("Peak penetration during walking (mm)", "One-step net impulse RMS error (N·s)"),
            ((5e-6, 60), (2e-5, 40)), (range(-5, 2), range(-4, 2)), strict=True)):
        ax.set_xscale("log")
        ax.set_xlim(*bounds)
        ax.set_ylim(6.8, 14.15)
        ax.set_yticks(range(7, 15))
        ax.xaxis.set_major_locator(FixedLocator([10.**j for j in ticks]))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.minorticks_off()
        ax.grid(color="#dce5e9", lw=.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
        ax.set_xlabel(title, labelpad=6, fontsize=10, weight="bold", color=INK)
        if not i:
            ax.set_ylabel("Million world-steps/s with control", fontsize=10, color=INK)
        for name, color, marker, label, dx, dy in [
                ("aba32", TEAL, "o", "Rapide FP32", 9, 0),
                ("aba64", TEAL, "o", "FP64  10⁻⁴", 9, 6),
                ("aba", TEAL, "o", "FP64  10⁻⁸", 9, -7),
                ("steel8", ORANGE, "s", "Steel 8", -9, 0),
                ("steel32", ORANGE, "s", "Steel 32", -9, 0),
                ("mjw10", BLUE, "D", "", 0, 0),
                ("mjw100", BLUE, "D", "MuJoCo Warp", -9, 0)]:
            x, y = float(data[name][key]), float(data[name]["combined_M_s"])
            ax.scatter(x, y, c=color, marker=marker, edgecolor="white", linewidths=.8, s=66, zorder=3)
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right", va="center", color=color,
                        size=9.2, weight="bold")
    fig.text(.03, .078, "Throughput uses 4,096 worlds. Depth uses eight separate 10,000-step walks. "
             "Impulse error uses eight prescribed states and a rigid reference.", color=INK, fontsize=9)
    fig.text(.03, .035, "MuJoCo Warp 10/10 and 100/50 overlap at this scale. Its compliant model spreads the impact over time. "
             "The 10/10 setting issued line-search warnings.", color=INK, fontsize=9)
    fig.savefig(output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.csv_file, args.output)
