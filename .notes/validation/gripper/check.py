"""Geometry controls and numerical acceptance checks on the Rapide trajectories."""

import csv

import numpy as np
from cases import SRC, newton_cases, rapide_cases, strip
from score import material_at_center, normal_clearance


def check_geometry():
    x, faces, edges = strip()
    # Slide by 3 mm and stretch uniformly. Invert the material map analytically.
    q = x.copy()
    q[:, 0] = 1.05 * q[:, 0] - 0.003
    np.testing.assert_allclose(
        material_at_center(x, q[None], faces), (0.08 + 0.003) / 1.05 - 0.08
    )
    # A tilted sheet comes closest at the edge of the pad, between vertices.
    pose = np.array([[[0.08, 0, 0.0062, 0, 0, 0, 1], [0.08, 0, -0.0062, 0, 0, 0, 1]]])
    q[:, 2] = 0.01 * (q[:, 0] - 0.08)
    np.testing.assert_allclose(
        normal_clearance(q[None], pose, edges), 0.00005, atol=1e-12
    )


def check_data():
    with (SRC / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    jobs = [*rapide_cases(), *newton_cases()]
    assert len(rows) == len(jobs)
    for a, job in zip(rows, jobs, strict=True):
        assert (
            a["method"],
            float(a["load_N"]),
            float(a["speed_m_s"]),
            int(a["hz"]),
            float(a["mu"]),
            int(a["refine"]),
        ) == job
        method, load, _, _, mu, _ = job
        if method.startswith(("vbd", "steel")):
            continue
        assert a["status"] == "ok"
        # A changing vertex count changes pad stiffness in the penalty
        # control. Its instantaneous normal load includes jaw acceleration.
        # score.py checks that force against the measured change in momentum.
        assert abs(float(a["grip_N"])) <= 2 * mu * float(a["normal_N"]) + 1e-5
        if method != "node":
            assert abs(float(a["normal_N"]) - load) < 0.01
            assert float(a["min_gap_mm"]) >= -1e-8
            assert abs(float(a["grip_N"]) - 2 * mu * load) < 0.01
        if mu == 0:
            assert abs(float(a["grip_N"])) < 1e-5
        assert float(a["release_gap_mm"]) > 8.0
    print("Geometry checks and Rapide acceptance checks passed")


if __name__ == "__main__":
    check_geometry()
    check_data()
