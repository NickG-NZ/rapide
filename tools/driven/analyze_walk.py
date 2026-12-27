"""Verify policy inputs and aggregate closed-loop timing checkpoints."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

ENGINES = ("aba", "steel8", "steel12", "mjw10", "mjw100")


def validate(directory, engine, reference):
    log = (directory / f"{engine}.log").read_text()
    if not log.rstrip().endswith("exit=0"):
        raise ValueError(f"{directory}/{engine} failed")
    targets = next(line for line in log.splitlines() if " first targets " in line)
    initial = [float(v) for v in targets.split(" first targets ")[1].split()]
    assert len(initial) == 8 * 12 and all(map(math.isfinite, initial))
    if reference is None:
        reference = initial
    delta = max(abs(a - b) for a, b in zip(initial, reference, strict=True))
    if delta > 1e-5:
        raise ValueError(f"{directory}/{engine} initial targets differ by {delta}")
    with (directory / f"{engine}.csv").open() as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert all(all(map(math.isfinite, r.values())) for r in rows)
    assert [r["step"] for r in rows] == list(range(100, 10001, 100))
    for k in ("physics_s", "control_s"):
        assert rows[0][k] > 0 and all(b[k] > a[k] for a, b in zip(rows, rows[1:]))
    return reference, delta, rows


def summarize(root):
    reference = None
    results = []
    for device in ("rtx", "h100"):
        directory = root / device
        for engine in ENGINES:
            reference, delta, rows = validate(directory, engine, reference)
            for start, end in ((0, 2000), (0, 10000), (500, 10000)):
                samples = [r for r in rows if start < r["step"] <= end]
                previous = rows[start // 100 - 1] if start else {}
                last = samples[-1]
                physics = last["physics_s"] - previous.get("physics_s", 0.)
                control = last["control_s"] - previous.get("control_s", 0.)
                n = 4096 * (end - start)
                record = dict(gpu=device, engine=engine, worlds=4096, start=start, end=end,
                              physics_s=physics, control_s=control,
                              physics_rate=n / physics, combined_rate=n / (physics + control),
                              mean_x=last["mean_x"], mean_abs_speed_error=mean(
                                  s["mean_abs_speed_error"] for s in samples),
                              min_up=min(s["min_up"] for s in samples),
                              peak_fallen=int(max(s["fallen"] for s in samples)),
                              depth_mm=1000 * max(s["max_depth"] for s in samples),
                              initial_target_delta=delta)
                results.append(record)
                if start == 0 and end == 10000:
                    print(device, engine, f"{n/physics/1e6:.3f}M physics",
                          f"{n/(physics+control)/1e6:.3f}M combined",
                          f"{last['mean_x']:.3f}m", record["peak_fallen"], "fallen")
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
