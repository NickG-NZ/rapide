"""Rebuild the publication scorecard offline from synchronized timings and poses."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import geometric_mean

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "validation"
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from compare_homogeneous import best_passing, compare, read

GPUS = ("h100", "rtx-pro-6000", "l4")
SIZES = (4096, 16384, 32768)
FIELDS = ("gpu worlds model case rapide steel rapide_steps_s steel_steps_s "
          "rapide_over_steel rapide_gap_m steel_gap_m rapide_penetration_m "
          "steel_penetration_m max_position_m max_angle_rad pass tight").split()


def screened(row):
    """Reproduce the older fixed choices in homogeneous-steel/protocol.md."""
    model, case = row[2:4]
    if case in ("support", "landing"):
        return row[4:6] == ["tuned", "i32" if model == "h1" else "i12"]
    return row[4:6] == (["default"] * 2 if model == "payload" else ["tuned"] * 2)


def trials(path, row):
    model, case, rp, sp = row[2:6]
    r = [v for v in read(path / f"rapide-{rp}.csv")
         if v.get("model", model) == model and v.get("case", case) == case]
    s = [v for v in read(path / "steel.csv")
         if (v["model"], v["case"], v["preset"]) == (model, case, sp)]
    if "trials" in r[0]:
        rt = [float(r[0].get(k, r[0].get(k.replace("_ms", "_wall_ms"))))
              for k in ("min_ms", "max_ms")]
    else:
        rt = [float(v["wall_ms"]) for v in r]
    st = [float(v["wall_ms"]) for v in s]
    # Extremes across the three trials provide a sensitivity check, not a CI.
    return min(st) / max(rt), max(st) / min(rt)


def collect(series, source, revision, gpu, sizes, groups, selected, run=None, rows=None):
    historical = series == "Early grid"
    saved = [r for r in read(ARCHIVE / selected)
             if r["gpu"] == gpu and r.get("run") == run
             and r.get("rows") == rows]
    for size in sizes:
        for group in groups:
            path = ARCHIVE / source / gpu / str(size) / group
            options = list(compare(path, all_pairs=not historical))
            if historical:
                chosen = [r for r in options if screened(r)]
            else:
                tight = group == "robot" and series == "Primary"
                chosen = list(best_passing(r for r in options if not tight or r[-1]))
            expected = {"robot": 1 if size == 65536 else 7, "foot": 6, "joint": 1}
            if len(chosen) != expected[group]:
                raise ValueError(f"Incomplete selection in {path}")
            for r in chosen:
                r[-2:] = [bool(v) for v in r[-2:]]
                # Validate both rates, presets and screens against the frozen tables.
                match = [v for v in saved if int(v["worlds"]) == size and
                         [v[k] for k in FIELDS[2:6]] == r[2:6]]
                if len(match) != 1 or not r[-2] or r[4] == "relaxed":
                    raise ValueError(f"Invalid pair in {path}: {r[:6]}")
                for key, value in zip(FIELDS[6:], r[6:]):
                    old = match[0][key]
                    if isinstance(value, bool) or value is None:
                        ok = old == ("" if value is None else str(value))
                    else:
                        ok = math.isclose(float(old), value, rel_tol=2e-7, abs_tol=1e-12)
                    if not ok:
                        raise ValueError(f"{path} {r[:6]} {key}: {old} vs {value}")
                low, high = trials(path, r)
                yield dict(series=series, **dict(zip(FIELDS, r)), min_ratio=low,
                           max_ratio=high, rapide_commit=revision,
                           archive=str(path.relative_to(ARCHIVE)), selection=selected)


def scorecard():
    for gpu in GPUS:
        if gpu == "h100":
            yield from collect("Primary", "hinge-refinement/paired", "1ae2d33",
                               gpu, SIZES, ["robot"], "hinge-refinement/tight.csv")
        else:
            yield from collect("Primary", "hinge-jacobian/confirm", "b6dd3e3",
                               gpu, SIZES, ["robot"], "hinge-jacobian/tight.csv")
        for width, label, revision in (("224", "Primary", "f4d39a1"),
                                       ("1024", "1,024 rows", "f4d39a1 + wide.patch")):
            yield from collect(label, f"foot-16k/runs/{width}", revision, gpu,
                               [16384], ["foot"], "foot-16k/best.csv", rows=width)
        if gpu == "rtx-pro-6000":
            yield from collect("Primary", "transfer-rtx/final/reference", "920d108",
                               gpu, SIZES[::2], ["foot"], "transfer-rtx/final/best.csv")
        label = "Draft RTX" if gpu == "rtx-pro-6000" else "Primary"
        yield from collect(label, "contact-throughput/confirm", "c85ec65",
                           gpu, SIZES[::2], ["foot"], "contact-throughput/best.csv", "confirm")
    for gpu in ("a100", "l4"):
        groups = ["robot", "joint", "foot"]
        yield from collect("Loop study", "closed-loops/paired", "82a038c",
                           gpu, [4096], groups, "closed-loops/best.csv")
        for size in (1024, 4096, 16384, 65536):
            yield from collect("Early grid", "homogeneous-steel", "23af5ad",
                               gpu, [size], ["robot"] if size == 65536 else groups,
                               "homogeneous-steel/comparison.csv")


def summarize(rows):
    for gpu in GPUS:
        for size in SIZES:
            subset = [r for r in rows if r["series"] == "Primary" and
                      r["gpu"] == gpu and r["worlds"] == size]
            for title, group in [
                ("joint", [r for r in subset if r["case"] == "joints"]),
                ("feet", [r for r in subset if r["case"] != "joints"]),
                ("all", subset if len(subset) == 13 else []),
            ]:
                if group:
                    means = [geometric_mean(r[k] for r in group)
                             for k in ("rapide_steps_s", "steel_steps_s", "rapide_over_steel")]
                    print(f"{gpu:12} {size:5} {title:5} {means[0]/1e6:5.2f} {means[1]/1e6:5.2f}"
                          f" {means[2]:.4f}x {sum(r['rapide_over_steel']>1 for r in group)}/{len(group)}")


if __name__ == "__main__":
    pairs = list(scorecard())
    keys = {(r["series"], r["gpu"], r["worlds"], r["model"], r["case"]) for r in pairs}
    if len(keys) != len(pairs) or len(keys) != 117 + 18 + 12 + 28 + 86:
        raise ValueError("Incomplete or duplicate benchmark grid")
    summarize(pairs)
    with (HERE / "scorecard.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=pairs[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    # Embed just the fields used by the offline chart. Preserve its layout.
    page = HERE / "scorecard.html"
    start = '<script id="pairs" type="application/json">\n'
    before, data = page.read_text().split(start)
    _, after = data.split("</script>", 1)
    columns = ["series", *FIELDS[:9], "tight", "min_ratio", "max_ratio", "rapide_commit"]
    values = [columns, *([r[k] for k in columns] for r in pairs)]
    page.write_text(before + start + "[\n" + ",\n".join(map(json.dumps, values)) +
                    "\n]\n</script>" + after)
