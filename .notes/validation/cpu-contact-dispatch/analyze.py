"""Verify the recorded rollouts and compare only completed trajectories."""
import csv
import sys
from pathlib import Path
from statistics import geometric_mean, median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


runs = read("rollout.csv")
endpoints = read("endpoints.csv")
assert len(runs) == 108 and len(endpoints) == 36
for row in runs:
    assert (row["steps"] == row["completed"]) == (not row["failure"])
    assert float(row["error"]) <= 1e-8
    if row["mode"] in {"dense", "no_newton"}:
        assert int(row["attempts"]) == 0
    if row["mode"] == "dense":
        assert not int(row["eliminated"]) and not int(row["seeded"])
    if row["mode"] == "auto":
        assert int(row["eliminated"]) and not int(row["fallback"])

ratios = []
for robot in ("anymal_c", "g1", "h1"):
    for scene in ("support", "landing"):
        times = []
        for mode in ("dense", "auto"):
            trials = [r for r in runs if (r["robot"], r["scene"], r["mode"]) ==
                      (robot, scene, mode)]
            assert [int(t["trial"]) for t in trials] == list(range(6))
            assert all(int(t["completed"]) == 50 for t in trials)
            assert max(float(t[k]) for t in trials
                       for k in ("closure", "penetration")) < 1e-4
            times.append(median(float(t["ms"]) for t in trials))
        ratios.append(times[0] / times[1])
        print(robot, scene, "ms dense/auto and ratio", *[round(t, 4) for t in times],
              round(ratios[-1], 4))
print("Geometric mean", geometric_mean(ratios))
for field in ("position", "velocity", "angular_velocity"):
    print("Maximum endpoint difference", field, max(float(r[field]) for r in endpoints))

for scenario, n in (("grid", 14), ("slide", 4)):
    for mode in ("auto", "no_newton"):
        cases = [r for r in runs if r["scene"] == scenario and r["mode"] == mode]
        assert len(cases) == n
        passed = [r for r in cases if not r["failure"]]
        if mode == "auto":
            assert len(passed) == n
        print(scenario, mode, len(passed), "/", n, "complete")
        for k in ("peak_it", "penetration", "closure"):
            if passed:
                print(k, max(float(r[k]) for r in passed))
