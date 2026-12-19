"""Sensitivity to internal damping, holding the fitted air response fixed."""

from itertools import product

import numpy as np
from measure import FABRICS, run, settings, simulate
from probe import probe


def measure(job):
    task, key, n, response, tau = job
    if task == "stretching":
        r = probe((n, response[1], response[2], tau))
        rms, motion = r["fit_rmse_mm"], r["fit_motion_rmse_mm"]
    else:
        p, truth, _ = simulate(task, key, n, (*response, tau))
        d = p - truth
        rms = np.sqrt(np.sum(d**2, axis=-1).mean())
        motion = np.sqrt(np.sum((d - d[0]) ** 2, axis=-1).mean())
        if not tau:
            with np.load(f"build/response/{task}-{key}-{n}-4.npz") as old:
                np.testing.assert_allclose(p, old["prediction"], rtol=0, atol=1e-6)
    return {
        "task": task,
        "fabric": key,
        "trial": n,
        "tau_s": tau,
        "rmse_mm": rms,
        "motion_rmse_mm": motion,
    }


if __name__ == "__main__":
    fit, _ = settings()
    jobs = []
    for tau in (0, 0.001, 0.01):
        jobs.extend(
            (task, key, 2, fit[key], tau)
            for task, key in product(("flinging", "bending"), FABRICS)
        )
        jobs.extend(("stretching", "oxford", n, fit["oxford"], tau) for n in (1, 2))
    run("membrane", measure, jobs, 4)
