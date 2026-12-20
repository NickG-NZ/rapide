"""Recompute the Blackwell profile with the project's existing endpoint checks."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean, mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
from compare_homogeneous import closure, errors, load_poses, read, timing

MODELS = ("fr3", "g1", "payload", "inline_four")
SIZES = (4096, 32768)
ENGINES = ("rapide", "steel")
WINDOW = range(5, 49)
MASKS = {0: "control", 1: "rows", 2: "matrix", 4: "solve", 8: "apply",
         24: "prediction+apply", 32: "fallback", 6: "matrix+solve", 3: "rows+matrix",
         7: "rows+matrix+solve", 31: "all five stages"}


def save(name, rows):
    with (HERE / name).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})


def kernel_steps(directory, engine):
    data = list(read(directory / (engine + ".csv")))
    events = sorted((int(r["start"]), int(r["end"]), int(r["stream"]), r["name"])
                    for r in data if r["kind"] == "kernel")
    assert sum(r["kind"] == "step" for r in data) == 50
    count, remainder = divmod(len(events), 50)
    assert not remainder and count
    steps = [events[i:i + count] for i in range(0, len(events), count)]
    pattern = Counter(e[2:] for e in steps[0])
    prior = 0
    for step in steps:
        assert Counter(e[2:] for e in step) == pattern
        assert step[0][0] > prior
        prior = max(e[1] for e in step)
        assert all(a < b for a, b, _, _ in step)
    return steps


def interval(steps, i):
    """Sweep half-open kernel intervals. Host timestamps never assign GPU events."""
    start = steps[i][0][0]
    period = steps[i + 1][0][0] - start
    edges = Counter()
    prior = defaultdict(int)
    duplicate = 0
    for a, b, stream, _ in steps[i]:
        # Count each stream once even when its CUPTI spans touch or overlap.
        first = max(a, prior[stream])
        assert first < b
        duplicate += first - a
        prior[stream] = b
        edges[first] += 1
        edges[b] -= 1
    active, prev, hist = 0, start, Counter()
    for stamp, change in sorted(edges.items()):
        if stamp > prev:
            hist[active] += stamp - prev
        active += change
        prev = stamp
    span = prev - start
    covered = span - hist[0]
    summed = sum(b - a for a, b, _, _ in steps[i])
    assert active == 0 and period >= span and summed - duplicate == sum(k * v for k, v in hist.items())
    return dict(period_us=period / 1000, kernel_union_us=covered / 1000,
                inside_gap_us=hist[0] / 1000, between_steps_us=(period - span) / 1000,
                overlapping_us=(covered - hist[1]) / 1000, sum_stream_us=(summed - duplicate) / 1000,
                within_stream_overlap_us=duplicate / 1000,
                peak_streams=max(hist))


def rapide_overlap(steps):
    """Elapsed time by active stage set, in microseconds per step."""
    totals = Counter()
    for i in WINDOW:
        changes = defaultdict(Counter)
        for start, end, _, name in steps[i]:
            if "assemble_packed" in name:
                phase = "matrix"
            elif "solve_sparse" in name:
                phase = "solve"
            else:
                assert any(k in name for k in ("predict_bodies", "assemble_joint_rows",
                                                "apply_joint_impulses"))
                phase = "other"
            changes[start][phase] += 1
            changes[end][phase] -= 1
        active = Counter()
        previous = steps[i][0][0]
        for time, updates in sorted(changes.items()):
            phases = [k for k in ("matrix", "solve", "other") if active[k]]
            if phases:
                totals["_".join(phases) + "_us"] += time - previous
            active.update(updates)
            previous = time
    return {k: totals[k] / (1000 * len(WINDOW)) for k in
            ("matrix_us", "solve_us", "other_us", "matrix_solve_us", "matrix_other_us",
             "solve_other_us", "matrix_solve_other_us")}


def prior_suite():
    """Check that holding presets fixed also reproduces the earlier seven-model trend."""
    rows = list(read(HERE.parent / "world-groups" / "pairs.csv"))
    selected = {}
    for r in rows:
        model, worlds = r["model"], int(r["worlds"])
        if r["gpu"] != "rtx-pro-6000" or worlds not in SIZES or r["rapide"] != "mixed":
            continue
        preset = {"inline_four": "eps0.001", "payload": "reuse1"}.get(model, "tuned")
        if r["steel"] == preset:
            assert r["tight"] == "True" and (model, worlds) not in selected
            selected[model, worlds] = r
    assert len(selected) == 14
    for field in ("rapide_steps_s", "steel_steps_s", "rapide_over_steel"):
        a, b = (geometric_mean(float(r[field]) for (_, w), r in selected.items() if w == n)
                for n in SIZES)
        print("Prior suite", field, a, b, b/a)


def steel_groups(steps):
    """Combine only name variants of the same operation across sizes."""
    groups = defaultdict(list)
    for i in WINDOW:
        step = steps[i]
        for j, (a, b, _, name) in enumerate(step):
            # One stream. Allocate any timestamp overlap equally to neighbors.
            assert j < 2 or a >= step[j - 2][1]
            duration = b - a
            if j:
                duration -= max(0, step[j - 1][1] - a) / 2
            if j + 1 < len(step):
                duration -= max(0, b - step[j + 1][0]) / 2
            assert duration > 0
            if name.startswith("pgs_solve_mf_gs_"):
                name = "pgs_solve_mf_gs"
            elif name.startswith("memcpy"):
                name = "memcpy"
            groups[name].append(duration / 1000)
    return groups


def steel_scaling(model, groups):
    small, big = [groups[n] for n in SIZES]
    assert small.keys() == big.keys()
    rows = []
    for name, x in small.items():
        y = big[name]
        assert len(x) == len(y)
        a, b = sum(x) / len(WINDOW), sum(y) / len(WINDOW)
        rows.append(dict(model=model, kernel=name, launches=len(x) // len(WINDOW),
                         short=mean(x) <= 5, us_4096=a, us_32768=b, saved_per_4096_us=a - b / 8))
    return sorted(rows, key=lambda r: -r["saved_per_4096_us"])


def frozen():
    values = defaultdict(list)
    for row in read(HERE / "frozen.csv"):
        key = row["model"], int(row["worlds"]), int(row["mask"])
        assert float(row["impulse_diff"]) == 0
        assert (row["state_diff"] == "") == bool(key[2] & 8)
        assert float(row["state_diff"] or 0) == 0
        values[key].append(float(row["step_us"]))
    rows = []
    for model in MODELS:
        for n in SIZES:
            control = median(values[model, n, 0])
            for mask, label in MASKS.items():
                trials = values[model, n, mask]
                assert len(trials) == (3 if mask else 6)
                rows.append(dict(model=model, worlds=n, mask=mask, omitted=label,
                                 median_us=median(trials), min_us=min(trials), max_us=max(trials),
                                 saved_fraction=1 - median(trials) / control))
    save("stages.csv", rows)


def main():
    summaries, intervals, scaling, kernels, endpoints = [], [], [], [], []
    overlap = []
    for model in MODELS:
        times, groups = {}, {}
        for worlds in SIZES:
            directory = HERE / "paired" / str(worlds) / model
            poses = {k[0]: v for k, v in load_poses(directory).items()}
            a, b = (poses[e] for e in ENGINES)
            pos, angle = errors(a, b)
            ga, gb = closure(model, a), closure(model, b)
            assert max(ga, gb, pos) <= 5e-5 and angle <= 5e-4
            endpoints.append(dict(model=model, worlds=worlds, rapide_gap_m=ga, steel_gap_m=gb,
                                  max_position_m=pos, max_angle_rad=angle))
            for engine in ENGINES:
                key = dict(model=model, worlds=worlds, engine=engine)
                trials = list(read(directory / f"{engine}-times.csv"))
                rate = timing(trials, worlds, aggregate=engine == "rapide")
                wall = times[engine, worlds] = worlds * 1e6 / rate
                steps = kernel_steps(directory, engine)
                stats = [interval(steps, i) for i in WINDOW]
                intervals.extend(dict(**key, step=i, **s) for i, s in zip(WINDOW, stats))
                avg = {k: mean(s[k] for s in stats) for k in stats[0] if k != "peak_streams"}
                peak = max(s["peak_streams"] for s in stats)
                if engine == "steel":
                    assert peak == 1
                    groups[worlds] = steel_groups(steps)
                    spent = sum(sum(g) for g in groups[worlds].values()) / len(WINDOW)
                    assert abs(spent - avg["kernel_union_us"]) < 1e-6
                else:
                    parts = rapide_overlap(steps)
                    assert abs(sum(parts.values()) - avg["kernel_union_us"]) < 1e-6
                    overlap.append(dict(model=model, worlds=worlds, **parts))
                union = avg["kernel_union_us"]
                summaries.append(dict(**key, preset=trials[0].get("preset", "mixed"),
                                      wall_us=wall, world_steps_s=rate, launches=len(steps[0]),
                                      streams=len({e[2] for e in steps[0]}), **avg, peak_streams=peak,
                                      coverage=union / avg["period_us"],
                                      overlap_fraction=avg["overlapping_us"] / union,
                                      mean_concurrency=avg["sum_stream_us"] / union))
        detail = steel_scaling(model, groups)
        kernels.extend(detail)
        a, b, c, d = (times[e, n] for e in ENGINES for n in SIZES)
        savings = sum(k["saved_per_4096_us"] for k in detail)
        short = sum(k["saved_per_4096_us"] for k in detail if k["short"])
        scaling.append(dict(model=model, ratio_4096=c / a, ratio_32768=d / b,
                            rapide_rate_factor=8 * a / b, steel_rate_factor=8 * c / d,
                            rapide_saved_per_4096_us=a - b / 8, steel_saved_per_4096_us=c - d / 8,
                            steel_kernel_saved_per_4096_us=savings, short_saved_per_4096_us=short,
                            short_share=short / savings, required_time_cut_32768=1 - d / b))
    save("endpoints.csv", endpoints)
    save("summary.csv", summaries)
    save("intervals.csv", intervals)
    save("scaling.csv", scaling)
    save("steel-kernels.csv", kernels)
    save("rapide-overlap.csv", overlap)
    frozen()
    prior_suite()
    for k in ("ratio_4096", "ratio_32768", "rapide_rate_factor", "steel_rate_factor"):
        print(k, geometric_mean(r[k] for r in scaling))


if __name__ == "__main__":
    main()
