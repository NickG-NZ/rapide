"""Regenerate the paired hold comparisons, including all timing triplets."""
import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_homogeneous import closure, errors, geometry

MODELS = ("fr3", "anymal_c", "h1", "g1")
ENGINES = ("aba", "maximal", "steel")


def expected_keys(engine, pilot):
    for model, driven in itertools.product(MODELS, (0, 1)):
        presets = (1,)
        if model != "fr3":
            if engine == "steel":
                presets = (12, 32) if pilot else (1, 2, 4, 8, 12, 16, 24, 32, 64)
            elif engine == "maximal" and (model, driven) != ("g1", 1):
                presets = (1, 0.03)
        for preset in presets:
            yield model, driven, preset


def load(folder, engine):
    path = folder / f"{engine}-poses.csv"
    poses = {}
    with (path.open() if path.exists() else gzip.open(path.with_suffix(".csv.gz"), "rt")) as f:
        for name, size, driven, preset, world, link, *coords in csv.reader(f):
            assert int(size) == int(folder.name) and len(coords) == 7
            key = (name, int(driven), float(preset))
            if key not in poses:
                poses[key] = np.full((8, geometry(name)[0], 7), np.nan)
            assert 0 <= int(world) < 8 and 1 <= int(link) <= poses[key].shape[1]
            slot = poses[key][int(world), int(link) - 1]
            assert np.isnan(slot).all()
            slot[:] = coords
    records = {}
    pending = set(expected_keys(engine, int(folder.name) <= 64))
    with (folder / f"{engine}.csv").open() as f:
        for name, size, driven, preset, *row in csv.reader(f):
            assert len(row) == 9 and int(size) == int(folder.name)
            key = (name, int(driven), float(preset))
            if key not in pending:
                raise ValueError(f"Unexpected or duplicate result for {folder}/{engine} {key}")
            pending.remove(key)
            if engine == "maximal" and key == ("g1", 1, 1):
                log = (folder / "maximal.log").read_text()
                if row[-1] != "failed" or "Joint rows and drive rows exceed 128 scalar rows" not in log:
                    raise ValueError("Recheck G1 capacity before excluding the maximal result")
                continue
            if row[-1] != "ok":
                raise ValueError(f"Unsuccessful result for {folder}/{engine} {key}")
            r1, r2, r3, depth, gap, count, tracking, iterations = map(float, row[:-1])
            p = poses[key]
            length = np.linalg.norm(p[..., 3:], axis=-1)
            assert np.isfinite(p).all() and np.max(abs(length - 1)) < 1e-4
            p[..., 3:] /= length[..., None]
            gap = max(gap, closure(name, p))
            assert min(r1, r2, r3) > 0 and np.isfinite([r1, r2, r3, depth, gap, count, tracking, iterations]).all()
            assert (name == "fr3") == (count == 0)
            assert (int(driven) == 1) == (tracking > 0)
            records[key] = dict(rate=median((r1, r2, r3)), minimum=min(r1, r2, r3),
                                maximum=max(r1, r2, r3), gap=gap, penetration=depth,
                                points=count, tracking=tracking, iterations=iterations,
                                preset=preset, poses=p)
    if pending or records.keys() != poses.keys():
        raise ValueError(f"Incomplete data for {folder}/{engine}, missing {pending}")
    return records


def pairs(folder):
    data = {engine: load(folder, engine) for engine in ENGINES}
    for name, driven in itertools.product(MODELS, (0, 1)):
        engines = [e for e in ENGINES if not (e == "maximal" and name == "g1" and driven)]
        groups = [[r for k, r in data[e].items() if k[:2] == (name, driven)] for e in engines]
        if not all(groups):
            raise ValueError(f"Missing successful solver for {folder}/{name}/{driven}")
        for selection in itertools.product(*groups):
            row = dict(model=name, worlds=int(folder.name), driven=driven)
            for engine, rec in zip(engines, selection):
                row.update({engine + "_" + k: v for k, v in rec.items() if k != "poses"})
            for a, b in itertools.combinations(ENGINES, 2):
                pos = angle = ""
                if a in engines and b in engines:
                    pos, angle = errors(selection[engines.index(a)]["poses"], selection[engines.index(b)]["poses"])
                row[a + "_" + b + "_m"] = pos
                row[a + "_" + b + "_rad"] = angle
            # Table A1 of the report uses the tighter limits on joint-only scenes.
            def passes(gap, position, angle):
                return (all(max(r["gap"], r["penetration"]) <= gap for r in selection)
                        and all(v == "" or v <= (position if k.endswith("_m") else angle)
                                for k, v in row.items() if k.endswith(("_m", "_rad"))))

            row["tight"] = int(passes(5e-5, 5e-5, 5e-4))
            row["valid"] = row["tight"] if name == "fr3" else int(passes(1e-4, 5e-4, 5e-3))
            for engine in ("aba", "maximal"):
                row[engine + "_over_steel"] = (row[engine + "_rate"] / row["steel_rate"]
                                               if engine in engines else "")
            yield row


def analyze(path):
    rows = list(pairs(path))
    for (name, driven), candidates in itertools.groupby(rows, key=lambda r: (r["model"], r["driven"])):
        cases = list(candidates)
        valid = [r for r in cases if r["valid"]]
        if not valid:
            print(path.name, name, driven, "no valid pair", min(r["aba_steel_m"] for r in cases),
                  min(r["aba_steel_rad"] for r in cases))
            continue
        r = max(valid, key=lambda r: (r["steel_rate"], r.get("maximal_rate", 0)))
        print(path.name, name, driven, r["steel_preset"], r.get("maximal_preset", "-"),
              *(round(r.get(e + "_rate", 0)/1e6, 3) for e in ENGINES),
              f'dp={r["aba_steel_m"]*1000:.4f}mm, da={r["aba_steel_rad"]*1000:.4f}mrad')
    return rows


def write(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_trace(folder):
    """Count predictor, PGS and redistribution paths in the untimed replay."""
    with (folder / "trace.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = []
    expected = set(itertools.product(range(1, 51), range(8)))
    for model, driven in itertools.product(MODELS[1:], ("0", "1")):
        group = [r for r in rows if (r["model"], r["driven"]) == (model, driven)]
        assert len(group) == len(expected)
        assert {(int(r["step"]), int(r["pattern"])) for r in group} == expected
        assert all((int(r["pgs"]) > 0) != (int(r["sticking"]) > 0) for r in group)
        fallbacks = [r for r in group if int(r["admm"]) > 0]
        assert all(int(r["pgs"]) > 0 for r in fallbacks)
        sticking = sum(int(r["sticking"]) > 0 for r in group)
        admm = [int(r["admm"]) for r in fallbacks]
        result.append(dict(
            model=model, driven=driven, observations=len(group),
            min_points=min(int(r["points"]) for r in group),
            max_points=max(int(r["points"]) for r in group),
            sticking=sticking, pgs_only=len(group) - sticking - len(fallbacks),
            pgs_then_admm=len(fallbacks), steps_with_admm=len({r["step"] for r in fallbacks}),
            mean_pgs=sum(int(r["pgs"]) for r in group) / len(group),
            mean_admm=sum(admm) / len(group),
            mean_admm_on_fallback=sum(admm) / len(admm) if admm else "",
            max_admm=max(admm, default=0)))
    assert len(rows) == sum(r["observations"] for r in result)
    write(folder / "summary.csv", result)


def summary(root):
    """One common passing preset per solver and workload across allocations."""
    allocations = ("a", "b")
    for file in ("binaries.txt", "newton.txt"):
        assert (root / "a" / file).read_bytes() == (root / "b" / file).read_bytes()
    all_pairs, selected = [], []
    for n in (4096, 16384, 32768):
        by_case = {}
        for run in allocations:
            folder = root / run / str(n)
            for row in pairs(folder):
                key = (row["model"], row["driven"])
                presets = (int(row["steel_preset"]), row.get("maximal_preset", ""))
                all_pairs.append(dict(allocation=run, **row))
                by_case.setdefault(key, {}).setdefault(presets, {})[run] = row
        for name, driven in itertools.product(MODELS, (0, 1)):
            complete = by_case[name, driven]
            options = {p: reps for p, reps in complete.items()
                       if len(reps) == len(allocations) and all(r["valid"] for r in reps.values())}
            if not options:
                raise ValueError(f"No common passing configuration at {n} for {name}, driven={driven}")

            def mean(reps, k):
                return geometric_mean(r[k] for r in reps.values())

            def score(p):
                reps = options[p]
                return (mean(reps, "steel_rate"), mean(reps, "maximal_rate") if p[1] else 0.)

            preset = max(options, key=score)
            chosen = options[preset]
            fastest = max(complete, key=lambda p: mean(complete[p], "steel_rate"))
            record = dict(model=name, worlds=n, driven=driven, steel_iterations=preset[0],
                          maximal_penalty=preset[1], passing_steel_presets=len({p[0] for p in options}),
                          selected_passes_tight=int(all(r["tight"] for r in chosen.values())),
                          tight_steel_presets=len({p[0] for p, reps in options.items()
                                                  if all(r["tight"] for r in reps.values())}),
                          unfiltered_steel_iterations=fastest[0],
                          unfiltered_steel_rate=mean(complete[fastest], "steel_rate"))
            for e in ENGINES:
                for metric in ("rate", "over_steel"):
                    if e == "steel" and metric == "over_steel":
                        continue
                    k = f"{e}_{metric}"
                    vals = [r.get(k, "") for r in chosen.values()]
                    record[k] = geometric_mean(vals) if all(vals) else ""
                    for run in allocations:
                        record[f"{k}_{run}"] = chosen[run].get(k, "")
            for left, right in itertools.combinations(ENGINES, 2):
                for unit in ("m", "rad"):
                    key = f"{left}_{right}_{unit}"
                    record[key] = max(r[key] for r in chosen.values())
            for metric in ("gap", "penetration"):
                record["max_" + metric] = max(
                    r.get(e + "_" + metric, 0) for r in chosen.values() for e in ENGINES)
            selected.append(record)
            print(n, name, "driven" if driven else "passive",
                  *(f'{record[e + "_rate"]/1e6:.3f}' if record[e + "_rate"] else "-" for e in ENGINES),
                  "Steel iterations", preset[0])
    write(root / "pairs.csv", all_pairs)
    write(root / "selected.csv", selected)
    if (root / "trace/trace.csv").exists():
        summarize_trace(root / "trace")
    page = root.parent.parent / "technical-report" / f"{root.name}.html"
    if page.is_file():
        # Keep the chart usable offline, including under file://.
        marker = '<script id="results" type="application/json">\n'
        before, rest = page.read_text().split(marker)
        _, after = rest.split("</script>", 1)
        data = ",\n".join(json.dumps(r, allow_nan=False) for r in selected)
        page.write_text(before + marker + "[\n" + data + "\n]\n</script>" + after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if (args.folder / "a").exists():
        summary(args.folder)
    elif (args.folder / "trace.csv").exists():
        summarize_trace(args.folder)
    else:
        analyze(args.folder)
