"""Check repeatability and report step-weighted costs from times.csv."""

import csv
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import median

groups = defaultdict(list)
source = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("times.csv")
)
with source.open() as f:
    for r in csv.DictReader(f):
        groups[r["task"], r["mode"], r["fabric"]].append(r)
assert len(groups) == 36

for task in ("flinging", "bending"):
    for mode in ("baseline", "control", "measured"):
        cases = [g for (t, m, _), g in groups.items() if t == task and m == mode]
        assert len(cases) == 6
        for g in cases:
            assert [int(r["repeat"]) for r in g] == [1, 2, 3]
            for name in (
                "steps",
                "iterations",
                "projected",
                "static_iterations",
                "rmse_mm",
            ):
                assert len({r[name] for r in g}) == 1
            if mode == "control":
                assert float(g[0]["max_delta_mm"]) < 1e-6

        steps = sum(int(g[0]["steps"]) for g in cases)
        iterations = sum(int(g[0]["iterations"]) for g in cases)
        projected = sum(int(g[0]["projected"]) for g in cases)
        cost = sum(median(float(r["step_total_s"]) for r in g) for g in cases)
        repeats = [sum(float(g[i]["step_total_s"]) for g in cases) for i in range(3)]
        frames = [1 + int(g[0]["steps"]) // 4 for g in cases]
        error = sqrt(
            sum(
                n * float(g[0]["rmse_mm"]) ** 2
                for g, n in zip(cases, frames, strict=True)
            )
            / sum(frames)
        )
        print(
            task,
            mode,
            steps,
            iterations,
            projected,
            iterations / steps,
            1000 * cost / steps,
            "ms/step",
            error,
            "mm",
            "repeats",
            [round(1000 * x / steps, 4) for x in repeats],
            "ms/step",
        )
        print("max marker change (mm)", max(float(g[0]["max_delta_mm"]) for g in cases))
