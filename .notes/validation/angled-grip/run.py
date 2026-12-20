"""Run Rapide for each requested pose history, retaining failures."""

import csv
import subprocess
import sys

import numpy as np
from protocol import OUT, SRC, motion, name, reference, strip


def run(method, elev, pitch, hz, load, mu, r):
    label = name(method, elev, pitch, hz, load, mu, r)
    path = OUT / (label + ".bin")
    t, _, cmd, p, _, angle = motion(elev, pitch, hz, load)
    data = np.c_[p, angle, cmd]
    job = subprocess.run(
        [OUT / "peel", method, str(hz), str(mu), str(r), path],
        text=True,
        input="".join(" ".join(map(str, row)) + "\n" for row in data),
        capture_output=True,
        check=False,
    )
    a = np.fromfile(path, dtype=float).reshape(-1, 24 + strip(r)[0].size)
    np.save(OUT / (label + ".npy"), a)
    status = job.stderr.strip() if job.returncode else "ok"
    print(label, len(a), status, job.stdout.strip(), flush=True)
    if not job.returncode:
        assert len(a) == len(t)
    diagnostics = job.stdout.split() if not job.returncode else [""] * 5
    assert len(diagnostics) == 5
    return [label, len(a), status, *diagnostics]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for m in sys.argv[1:]:
            run(m, 30, 20, 1000, 2, 0.5, 1)
    else:
        with (SRC / "convergence.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "case",
                    "steps",
                    "status",
                    "linear_solves",
                    "max_residual_N",
                    "max_balance_N",
                    "max_torque_balance_Nm",
                    "guide_error",
                ]
            )
            for j in reference():
                w.writerow(run(*j))
                f.flush()
