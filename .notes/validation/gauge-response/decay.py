"""Explore the trade-off between the full trajectory and late motion."""

import csv
from itertools import product

from fetch import FABRICS, trials
from measure import OUT, run, settings, simulate
from run import metrics


def evaluate(job):
    key, n, response = job
    p, truth, edges = simulate("flinging", key, n, response)
    scores = metrics(p, truth, edges)
    return {
        "fabric": key,
        "trial": n,
        "ratio": response[1],
        "rate": response[2],
        "rmse_mm": scores["rmse_mm"],
        "last_range_mm": scores["predicted_last_second_range_mm"],
        "measured_range_mm": scores["measured_last_second_range_mm"],
    }


if __name__ == "__main__":
    fits, _ = settings()
    rates = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 9, 12)
    jobs = [(k, 1, (*fits[k][:2], rate)) for k, rate in product(FABRICS, rates)]
    grid = run("decay-grid", evaluate, jobs, 5)
    with (OUT / "flinging.csv").open() as src:
        previous = list(csv.DictReader(src))
    jobs = []
    for k in FABRICS:
        reference = next(r for r in previous if r["fabric"] == k and r["trial"] == "1")
        close = [
            r
            for r in grid
            if r["fabric"] == k
            and r["rmse_mm"] <= 1.1 * float(reference["fit_rmse_mm"])
        ]
        chosen = min(
            close, key=lambda r: abs(r["last_range_mm"] - r["measured_range_mm"])
        )
        print(k, chosen, flush=True)
        jobs.extend(
            (k, n, (*fits[k][:2], chosen["rate"]))
            for n in trials("flinging", k, 25)
            if n > 1
        )
    run("decay", evaluate, jobs, 5)
