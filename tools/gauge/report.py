"""Pool marker errors, compare to a gravity-only baseline and check repeatability."""

import argparse
import csv
from pathlib import Path

import numpy as np


def catenary(start, end):
    """Seven equally spaced material points of a 400 mm chain, per frame."""
    delta = end - start
    d = np.linalg.norm(delta[:, :2], axis=1)
    h = delta[:, 2]
    t = np.arange(1, 8) / 8
    # Stretched or taut spans reduce to straight lines.
    result = start[:, None, :] + t[None, :, None] * delta[:, None, :]
    slack = np.linalg.norm(delta, axis=1) < 400 - 1e-7
    d, h = d[slack], h[slack]
    # With a the catenary scale, solve sinh(u)/u for u = d/(2a).
    ratio = np.sqrt(400**2 - h**2) / d
    lo, hi = np.zeros_like(d), np.full_like(d, 10)
    for _ in range(50):
        u = (lo + hi) / 2
        small = np.sinh(u) / u < ratio
        lo = np.where(small, u, lo)
        hi = np.where(small, hi, u)
    a = d / (2 * u)
    origin = np.arctanh(h / 400) - u
    # Arc length from the lowest point is a*sinh(x/a).
    x = np.arcsinh(np.sinh(origin[:, None]) + 400 * t / a[:, None])
    along = (x - origin[:, None]) / (2 * u[:, None])
    offset = along[:, :, None] * delta[slack, None, :]
    offset[:, :, 2] = a[:, None] * (np.cosh(x) - np.cosh(origin[:, None]))
    result[slack] = start[slack, None, :] + offset
    return result


def baseline(edges):
    if edges.shape[1] == 4:
        return np.concatenate(
            [catenary(edges[:, i], edges[:, i + 2]) for i in (0, 1)], axis=1
        )
    # Straight down from the rod, with no swing.
    pins = edges[:, :1] + np.arange(1, 8)[None, :, None] / 8 * (
        edges[:, 1:] - edges[:, :1]
    )
    grid = np.tile(pins, (1, 9, 1))
    grid[:, :, 2] -= np.repeat(np.arange(1, 10) * 50, 7)
    return grid


def aligned(truth, drive, bending):
    if not bending:
        # One recording starts ~0.6 s earlier. Align repeats only, using
        # rod travel, never the observed cloth or the simulated response.
        distance = drive[0] - drive
        i = np.argmax(distance >= 20)
        if i == 0:
            raise ValueError("Rod did not cross 20 mm")
        t = (20 - distance[i - 1]) / (distance[i] - distance[i - 1])
        indices = i + np.arange(151)
        if indices[-1] >= len(truth):
            raise ValueError("Less than five seconds after the trigger")
        return (1 - t) * truth[indices - 1] + t * truth[indices]
    # Compare repeated sweeps at the first crossing of each 10 mm rod gap.
    gaps = np.arange(390, 100, -10)
    i = np.argmax(drive[:, None] <= gaps, axis=0)
    if np.any(i == 0):
        raise ValueError("Incomplete sweep for estimating repeatability")
    t = (drive[i - 1] - gaps) / (drive[i - 1] - drive[i])
    return truth[i - 1] + t[:, None, None] * (truth[i] - truth[i - 1])


def marker_rms(residual):
    return np.sqrt(np.mean(np.sum(residual**2, axis=-1)))


def summarize(folder, reference=None, first_trial=1):
    with (folder / "trials.csv").open() as stream:
        rows = [
            row for row in csv.DictReader(stream) if int(row["trial"]) >= first_trial
        ]
    if not rows:
        raise ValueError("No trials to summarize")
    bending = rows[0]["task"] == "bending"
    loaded = {}
    for row in rows:
        path = f"{row['fabric']}-{row['trial']}.npz"
        with np.load(folder / path) as data:
            truth, pred, edges = data["truth"], data["prediction"], data["edges"]
            repeats = aligned(truth, data["drive"], bending)
            residuals = {
                "model": pred - truth,
                "baseline": baseline(edges) - truth,
                "initial": pred[:1] - truth[:1],
            }
            if reference:
                with np.load(reference / path) as ref:
                    if not np.array_equal(truth, ref["truth"]):
                        raise ValueError("Unmatched observations")
                    residuals["change"] = pred - ref["prediction"]
        loaded.setdefault(row["fabric"], []).append((residuals, repeats))
    groups = {}
    for key, records in loaded.items():
        repeat = np.stack([r for _, r in records])
        values = {
            k: np.concatenate([item[k] for item, _ in records]) for k in records[0][0]
        }
        if len(records) > 1:
            values["repeat"] = repeat - repeat.mean(axis=0)
        groups[key] = values
    groups["all"] = {
        k: np.concatenate([group[k] for group in groups.values()])
        for k in next(iter(groups.values()))
        if all(k in g for g in groups.values())
    }
    for key, values in groups.items():
        yield dict(
            fabric=key,
            frames=len(values["model"]),
            **{f"{k}_rmse_mm": marker_rms(v) for k, v in values.items()},
            max_mm=np.linalg.norm(values["model"], axis=-1).max(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--first-trial",
        type=int,
        default=1,
        help="exclude earlier calibration trials of each fabric",
    )
    args = parser.parse_args()
    results = list(summarize(args.folder, args.reference, args.first_trial))
    name = (
        "summary.csv"
        if args.first_trial == 1
        else f"summary-from-{args.first_trial}.csv"
    )
    with (args.folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(
            row["fabric"],
            *(f"{key}={value:.3f}" for key, value in list(row.items())[1:]),
        )
