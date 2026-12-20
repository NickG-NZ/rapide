"""Run the C++ Rapide experiment and retain convergence diagnostics."""

import csv
import subprocess

import numpy as np
from cases import OUT, SRC, key, rapide_cases, schedule, strip


def run(method, load, speed, hz, mu, refine):
    name = key(method, load, speed, hz, mu, refine)
    path = OUT / (name + ".bin")
    inputs = schedule(hz, speed, load)
    job = subprocess.run(
        [OUT / "grip", method, str(hz), str(mu), str(refine), path],
        input="".join(" ".join(map(str, line)) + "\n" for line in inputs),
        capture_output=True,
        check=False,
        text=True,
    )
    state = np.fromfile(path, dtype=np.float64).reshape(
        -1, 35 + 6 * len(strip(refine)[0])
    )
    print(
        name,
        len(state),
        job.returncode,
        job.stderr.strip(),
        job.stdout.strip(),
        flush=True,
    )
    np.save(OUT / (name + ".npy"), state)
    if job.returncode:
        return [name, len(state), job.stderr.strip()]
    np.testing.assert_allclose(inputs, state[:, :3])
    return [name, len(state), "ok", *job.stdout.split()]


if __name__ == "__main__":
    subprocess.run([OUT / "grip", "--test"], check=True)
    with (SRC / "convergence.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "name",
                "steps",
                "status",
                "iterations",
                "residual_N",
                "balance_N",
                "guide_m",
                "guide_rad",
                "guide_reaction_error_N",
            ]
        )
        for job in rapide_cases():
            writer.writerow(run(*job))
            f.flush()
