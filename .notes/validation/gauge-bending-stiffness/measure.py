"""Reproduce the GAUGE hinge sweep from the original bending and drag caches.

From the repo root, run with PYTHONPATH=tools/gauge and the viewer group.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fetch import FABRICS, FLING_TRIALS, REVISION
from run import predict, shell_material

OUT = Path(__file__).parent
BUILD = Path("build")
CLIPS = [("flinging", "nylon"), ("flinging", "oxford"), ("bending", "nylon")]


def rms(points):
    return np.sqrt(np.mean(np.sum(points**2, axis=-1)))


def errors(pred, truth):
    # Fit a translation and proper rotation separately in each frame.
    a = pred - pred.mean(axis=1, keepdims=True)
    b = truth - truth.mean(axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(a.transpose(0, 2, 1) @ b)
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return {
        "world_mm": rms(pred - truth),
        "centered_mm": rms(a - b),
        "shape_mm": rms(a @ (u @ vt) - b),
    }


def bow(points, bending):
    if bending:
        curves = points.reshape(len(points), 2, 7, 3)
    else:
        curves = points.reshape(len(points), 9, 7, 3).mean(axis=2)[:, None]
    chord = curves[:, :, -1:] - curves[:, :, :1]
    offset = curves[:, :, 1:-1] - curves[:, :, :1]
    return np.linalg.norm(np.cross(chord, offset), axis=-1) / np.linalg.norm(
        chord, axis=-1
    )


def evaluate(job):
    task, key, cells, substeps = job
    bending = task == "bending"
    source = "bend8" if bending else "air-effective"
    with np.load(BUILD / source / f"{key}-2.npz") as recording:
        edges, truth, original = (
            recording[k] for k in ("edges", "truth", "prediction")
        )
    metadata = BUILD / "gauge" / REVISION / task / "metadata.json"
    m = json.loads(metadata.read_bytes())["assets"]["textile"]["material"][key]
    density, mu, lam, stiffness = shell_material(m)
    scales = [1, 0.1]
    if (cells, substeps) == (8, 4):
        scales.extend([0, 10])
        if (task, key) in CLIPS:
            scales.append(1000)
    rows = []
    for factor in scales:
        if (cells, substeps, factor) == (8, 4, 1):
            pred = original
        else:
            pred = predict(
                BUILD / "Release/gauge_cloth",
                edges,
                (density, mu, lam, stiffness * factor),
                cells,
                substeps,
                0 if bending else 4.8,
            )
        if factor == 1:
            reference = pred
        measured = bow(truth, bending)
        simulated = bow(pred, bending)
        row = {
            "task": task,
            "fabric": key,
            "trial": 2,
            "cells": cells,
            "substeps": substeps,
            "bend_scale": factor,
            "delta_mm": rms(pred - reference),
            **errors(pred, truth),
            "measured_bow_rms_mm": np.sqrt(np.mean(measured**2)),
            "simulated_bow_rms_mm": np.sqrt(np.mean(simulated**2)),
        }
        if not bending:
            for name, positions, curve in (
                ("measured", truth, measured),
                ("simulated", pred, simulated),
            ):
                row[name + "_bow_at_2s_mm"] = curve[60, 0, 3]
                row[name + "_lag_at_2s_mm"] = (
                    positions[60, -7:, 1].mean() - edges[60, :, 1].mean()
                )
        rows.append(row)
    return rows


def write(filename, rows):
    with (OUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = []
    for key in FABRICS:
        for trial in range(2, FLING_TRIALS[key] + 1):
            with np.load(BUILD / "air-effective" / f"{key}-{trial}.npz") as d:
                rows.append(
                    {
                        "fabric": key,
                        "trial": trial,
                        **errors(d["prediction"], d["truth"]),
                    }
                )
    write("shape.csv", rows)
    jobs = [(t, k, 8, 4) for t in ("flinging", "bending") for k in FABRICS]
    jobs.extend((t, k, n, h) for t, k in CLIPS for n, h in [(8, 8), (16, 4)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        write(
            "sweep.csv", [row for result in pool.map(evaluate, jobs) for row in result]
        )
