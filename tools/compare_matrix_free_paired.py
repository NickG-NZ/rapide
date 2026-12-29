"""Compare paired MatrixFree, existing Rapide, and Steel v0.4.0 runs with pose verification.

Reuses the exact geometry, joint closure, pose error, and pass/tight criteria from
tools/compare_homogeneous.py.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

from tools.compare_homogeneous import closure, errors, geometry, load_poses, read


def mf_timing(rows, worlds, *, aggregate):
    if not rows:
        return None
    if aggregate:
        if len(rows) != 1 or int(rows[0]["trials"]) != 3:
            raise ValueError(f"Expected 1 aggregate row over 3 trials, got {len(rows)}")
    elif sorted(int(r["trial"]) for r in rows) != [0, 1, 2]:
        raise ValueError("Incomplete MatrixFree timing triplet")
    ms = median(float(r["wall_ms"]) for r in rows)
    return worlds * 50 * 1000 / ms


def steel_timing(rows, worlds):
    if not rows:
        return None
    if sorted(int(r["trial"]) for r in rows) != [0, 1, 2]:
        raise ValueError("Incomplete Steel timing triplet")
    ms = median(float(r["wall_ms"]) for r in rows)
    return worlds * 50 * 1000 / ms


def rapide_timing(rows, worlds, *, aggregate):
    if not rows:
        return None
    if aggregate:
        if len(rows) != 1:
            raise ValueError(f"Expected 1 aggregate row, got {len(rows)}")
    elif sorted(int(r["trial"]) for r in rows) != [0, 1, 2]:
        raise ValueError("Incomplete Rapide timing triplet")
    ms = median(float(r["wall_ms"]) for r in rows)
    return worlds * 50 * 1000 / ms


def compare_dir(directory: Path):
    gpu, size, group = directory.parts[-3:]
    worlds = int(size)
    mf_rows = list(read(directory / "matrixfree.csv"))
    steel_rows = list(read(directory / "steel.csv"))
    poses = load_poses(directory)

    cases = sorted(
        {(r["model"], r["case"]) for r in mf_rows},
        key=lambda x: (
            ["four_bar", "fr3", "anymal_c", "g1_arms", "h1", "g1", "payload", "inline_four"].index(x[0]),
            x[1],
        ),
    )
    for model, case in cases:
        # Fastest passing Steel preset (verified against rapide-tuned or rapide-default!).
        s_model = [r for r in steel_rows if r["model"] == model and r["case"] == case]
        s_presets = list(dict.fromkeys(r["preset"] for r in s_model))
        mf_model = [r for r in mf_rows if r["model"] == model and r["case"] == case]
        mf_presets = list(dict.fromkeys(r["preset"] for r in mf_model))

        # Reference Rapide preset for pose comparison & speed comparison.
        r_best_name, r_best_wsps = None, 0.0
        r_ref_preset = "tuned" if (directory / "rapide-tuned.csv").exists() else "default"
        for rp in ("default", "tuned", "mixed"):
            p = directory / f"rapide-{rp}.csv"
            if not p.exists():
                continue
            rr = [r for r in read(p) if r.get("model", model) == model and r.get("case", case) == case]
            if not rr:
                continue
            ws = rapide_timing(rr, worlds, aggregate=(group != "foot"))
            if ws and ws > r_best_wsps:
                r_best_wsps = ws
                r_best_name = rp

        r_tuned_wsps = None
        if (directory / f"rapide-{r_ref_preset}.csv").exists():
            rr = [
                r
                for r in read(directory / f"rapide-{r_ref_preset}.csv")
                if r.get("model", model) == model and r.get("case", case) == case
            ]
            if rr:
                r_tuned_wsps = rapide_timing(rr, worlds, aggregate=(group != "foot"))

        # Pick fastest passing Steel preset (matched to Rapide within compare_homogeneous criteria).
        best_steel = None
        for sp in s_presets:
            ss = [r for r in s_model if r["preset"] == sp]
            sw = steel_timing(ss, worlds)
            if not sw:
                continue
            if group == "joint":
                sg = max(float(r["joint_gap_m"]) for r in ss)
                sa = max(float(r["angle_error_rad"]) for r in ss)
                ok = max(sg, sa) <= 1e-4
                pen_s = 0.0
            else:
                a = poses["rapide", model, case, r_ref_preset]
                b = poses["steel", model, case, sp]
                sg = closure(model, b)
                pos, ang = errors(a, b)
                pen_s = max(0.0, -min(float(r["min_gap_m"]) for r in ss)) if group == "foot" else 0.0
                ok = pos <= 5e-4 and ang <= 0.005 and max(sg, pen_s) <= 1e-4
            if ok and (best_steel is None or sw > best_steel[1]):
                best_steel = (sp, sw, sg, pen_s)

        for mp in mf_presets:
            mm = [r for r in mf_model if r["preset"] == mp]
            mw = mf_timing(mm, worlds, aggregate=(group != "foot"))
            mem_mb = int(mm[0]["workspace_bytes"]) / (1024 * 1024)
            max_res = max(float(r["max_residual"]) for r in mm)
            fb = max(float(r["fallback_frac"]) for r in mm)
            pen_m = max(0.0, -min(float(r["min_gap_m"]) for r in mm)) if group == "foot" else 0.0
            if group == "joint":
                mg = float(mm[0]["max_gap"])
                ma = float(mm[0]["max_angle"])
                pos_r = ang_r = pos_s = ang_s = None
                pass_r = max(mg, ma) <= 1e-4
                pass_s = bool(best_steel) and pass_r
            else:
                qm = poses["matrixfree", model, case, mp]
                qr = poses["rapide", model, case, r_ref_preset]
                mg = closure(model, qm)
                pos_r, ang_r = errors(qm, qr)
                pass_r = pos_r <= 5e-4 and ang_r <= 0.005 and max(mg, pen_m) <= 1e-4
                if best_steel:
                    qs = poses["steel", model, case, best_steel[0]]
                    pos_s, ang_s = errors(qm, qs)
                    pass_s = pos_s <= 5e-4 and ang_s <= 0.005 and max(mg, best_steel[2], pen_m, best_steel[3]) <= 1e-4
                else:
                    pos_s = ang_s = None
                    pass_s = False

            sp_name = best_steel[0] if best_steel else "NONE"
            s_wsps = best_steel[1] if best_steel else None
            mf_over_s = (mw / s_wsps) if (mw and s_wsps) else None
            mf_over_r_tuned = (mw / r_tuned_wsps) if (mw and r_tuned_wsps) else None
            mf_over_r_best = (mw / r_best_wsps) if (mw and r_best_wsps) else None
            yield [
                gpu, worlds, group, model, case, mp, sp_name, r_best_name,
                mw, s_wsps, r_tuned_wsps, r_best_wsps,
                mf_over_s, mf_over_r_tuned, mf_over_r_best,
                mem_mb, max_res, fb, mg, pen_m,
                pos_r, ang_r, pos_s, ang_s, pass_r, pass_s,
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow([
        "gpu", "worlds", "group", "model", "case", "mf_preset", "steel_preset", "rapide_best_preset",
        "mf_wsps", "steel_wsps", "rapide_tuned_wsps", "rapide_best_wsps",
        "mf_over_steel", "mf_over_rapide_tuned", "mf_over_rapide_best",
        "mf_mem_mb", "mf_max_res", "mf_fallback", "mf_gap_m", "mf_pen_m",
        "pos_vs_rapide_m", "ang_vs_rapide_rad", "pos_vs_steel_m", "ang_vs_steel_rad",
        "pass_vs_rapide", "pass_vs_steel",
    ])
    dirs = [
        p
        for p in sorted(args.path.glob("*/*/*"))
        if p.is_dir() and p.parent.name.isdecimal() and p.name in ("joint", "robot", "foot")
    ]
    for d in dirs:
        for row in compare_dir(d):
            out.writerow([f"{v:.6g}" if isinstance(v, float) else ("" if v is None else v) for v in row])


if __name__ == "__main__":
    main()
