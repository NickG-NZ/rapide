"""Recompute paired mixed throughput, diagnostics and 50 ms pose checks."""

import csv
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from tools import compare_homogeneous as compare


def rows(path, worlds, steps):
    result = {r["model"]: r for r in compare.read(path)}
    for model, r in result.items():
        if (int(r["worlds"]) != worlds or int(r["steps"]) != steps or
                int(r["trials"]) != 3 or not 0 < float(r["min_ms"]) <=
                float(r["wall_ms"]) <= float(r["max_ms"]) or
                not float(r["max_residual"]) <= 1e-8 or
                not float(r["max_state_error"]) <= 1e-8):
            raise ValueError((model, path))
    return result


def write(name, header, results):
    with (HERE / name).open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header.split())
        for row in results:
            out.writerow(f"{value:.10g}" if isinstance(value, float) else value for value in row)


def sustained(gpu, n):
    d = HERE / "check" / gpu / str(n)
    modes = ("control", "curvature", "project")
    runs = {m: [rows(f, n, 250) for f in sorted(d.glob(f"*-{m}.csv"))] for m in modes}
    if any(len(r) != 2 for r in runs.values()):
        raise ValueError(d)
    for model in ("fr3", "g1_arms"):
        rates = []
        for m in modes:
            samples = [r[model] for r in runs[m]]
            rates.append(n * 250 * 1000 / mean(float(r["wall_ms"]) for r in samples))
            if m != "control" and any(max(float(r["max_gap"]), float(r["max_angle"])) >
                                      1e-4 for r in samples):
                raise ValueError((gpu, n, m, model))
        yield gpu, n, model, *rates, rates[1] / rates[0] - 1, rates[2] / rates[0] - 1


def short(gpu, n):
    d = HERE / "production" / gpu / str(n)
    base, new = (rows(d / f"{x}.csv", n, 50) for x in ("base", "new"))
    poses = compare.load_poses(d / "robot")
    final = HERE / "long" / gpu / str(n)
    chosen = rows(final / "short.csv", n, 50)
    last = compare.load_poses(final / "robot")
    prior = compare.load_poses(HERE.parent / "hinge-jacobian" / "confirm" / gpu / str(n) / "robot")
    for model in compare.TREES + compare.LOOPS:
        a = float(base[model]["world_steps_per_second"])
        b = float(new[model]["world_steps_per_second"])
        q = last["short", model, "joints", "mixed"]
        position_02 = poses["new", model, "joints", "mixed"]
        if model not in ("g1_arms", "fr3") and compare.errors(q, position_02)[0] > 1e-10:
            raise ValueError(("Unexpected change", gpu, n, model))
        p = prior["steel", model, "joints", "tuned"]
        delta, angle = compare.errors(p, q)
        gap = compare.closure(model, q)
        yield (gpu, n, model, a, b, b / a - 1, float(chosen[model]["world_steps_per_second"]),
               int(chosen[model]["fallback_world_steps"]),
               gap, delta, angle, max(delta, gap, compare.closure(model, p)) <= 5e-5 and angle <= 5e-4)


if __name__ == "__main__":
    configs = [(gpu, n) for gpu in ("rtx-pro-6000", "l4") for n in (4096, 32768)]
    write("sustained.csv", "gpu worlds model standard_steps_s curvature_steps_s "
          "projected_steps_s curvature_gain projected_gain",
          (r for c in configs for r in sustained(*c)))
    for gpu, n in configs:
        d = HERE / "long" / gpu / str(n)
        long = rows(d / "long.csv", n, 1000)
        if set(long) != {"g1_arms"} or "fr3 CPU trajectory mismatch" not in (d / "long.log").read_text():
            raise ValueError(("Unexpected long run", gpu, n))
        r = long["g1_arms"]
        if max(float(r["max_gap"]), float(r["max_angle"])) > 1e-4:
            raise ValueError(("Closure", gpu, n))
        diagnostics = list(compare.read(HERE / "precision" / gpu / "precision.csv"))
        selected = [r for r in diagnostics if r["mode"] == "curvature_beta1" and r["steps"] == "1000"]
        if len(selected) != 1 or selected[0]["pass"] != "1" or int(selected[0]["retries"]) != 0:
            raise ValueError(("Trajectory", gpu))
    write("short.csv", "gpu worlds model previous_steps_s beta02_steps_s beta02_gain final_steps_s retries "
          "gap_m delta_vs_steel_m angle_vs_steel_rad tight",
          (r for c in configs for r in short(*c)))
