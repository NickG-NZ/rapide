"""Run the CPU reference and record convergence for every trajectory."""

import csv
import subprocess
from pathlib import Path

OUT = Path("build/rigid-cloth")
SRC = Path(__file__).parent


def sweep():
    for mode in ("node", "triangle", "surface", "shell"):
        for n in (8, 9):
            for hz in (240, 480, 960, 1920, 3840):
                yield mode, n, hz
    # Finer grid for the synthetic impact. Same surface mass density.
    for n in (16, 17):
        for mode in ("node", "surface"):
            yield mode, n, 960


def run(mode, n, hz):
    path = OUT / f"{mode}_{n}_{hz}_0.bin"
    steps = hz // 4
    job = subprocess.run(
        [OUT / "impact", mode, str(n), str(hz), str(steps), path],
        text=True,
        capture_output=True,
        check=False,
    )
    row = {
        "method": mode,
        "cells": n,
        "hz": hz,
        "status": job.stderr.strip() if job.returncode else "ok",
    }
    if not job.returncode:
        seconds, it, projected, residual, balance = job.stdout.split()
        row.update(
            step_ms=1000 * float(seconds) / steps,
            solves=int(it),
            projections=int(projected),
            max_residual_N=float(residual),
            max_internal_imbalance_N=float(balance),
        )
    print(row, flush=True)
    return row


if __name__ == "__main__":
    subprocess.run([OUT / "impact", "--test"], check=True)
    data = [run(*job) for job in sweep()]
    with (SRC / "convergence.csv").open("w", newline="") as f:
        columns = dict.fromkeys(key for row in data for key in row)
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    if any(row["status"] != "ok" for row in data):
        raise SystemExit("Incomplete reference trajectories, see convergence.csv")
