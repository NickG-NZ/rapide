"""Summarize paired ANYmal timings, endpoint agreement and first-step errors."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from compare_homogeneous import MODELS, closure, distance, errors, read, rotation


def cross_matrix(r):
    x, y, z = r
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def sticking_reference(count):
    """Dense generalized-coordinate projection for the initial instant at rest."""
    # Each body has linear and angular Jacobians in world axes. The first
    # six columns are the base origin twist. Subsequent columns are hinges.
    lines = (MODELS / "anymal_c.txt").read_text().splitlines()
    cols = 6 + len(lines) - 1
    mass = np.zeros((cols, cols))
    origins, spins, frames, twists = {}, {}, {}, []
    for i, line in enumerate(lines, 1):
        _, parent, *raw = line.split()
        parent = int(parent)
        data = np.array(raw, dtype=float)
        if parent < 0:
            origins[i], spins[i] = np.eye(cols)[:3], np.eye(cols)[3:6]
            frames[i] = np.eye(3)
        else:
            arm = frames[parent] @ data[10:13]
            origins[i] = origins[parent] - cross_matrix(arm) @ spins[parent]
            axis_frame = frames[parent] @ rotation(data[13:17])
            frames[i] = axis_frame @ rotation(data[17:21]).T
            spins[i] = spins[parent].copy()
            spins[i][:, i + 4] = axis_frame[:, 2]
        com = origins[i] - cross_matrix(frames[i] @ data[1:4]) @ spins[i]
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = data[4:10]
        inertia += np.triu(inertia, 1).T
        local = frames[i].T @ spins[i]
        mass += data[0] * com.T @ com + local.T @ inertia @ local
        twists.append(np.vstack((com, spins[i])))

    rows = []
    feet = np.loadtxt(MODELS / "anymal_c.feet", skiprows=1)
    for body, x, y, z, radius in feet[:count]:
        i = int(body)
        offset = frames[i] @ [x, y, z] - [0, 0, radius]
        rows.append(origins[i] - cross_matrix(offset) @ spins[i])
    j = np.vstack(rows)
    v = np.zeros(cols)
    v[2] = -.00981
    response = np.linalg.solve(mass, j.T)
    impulse = np.linalg.solve(j @ response, -j @ v)
    points = impulse.reshape(count, 3)
    if not np.all(np.linalg.norm(points[:, :2], axis=1) < .6 * points[:, 2]):
        raise ValueError("Sticking assumption invalid")
    v += response @ impulse
    if np.max(np.abs(j @ v)) > 1e-12:
        raise ValueError("Dense reference residual too large")
    return np.array(twists) @ v


def summarize(path, output):
    times = defaultdict(list)
    states = defaultdict(lambda: np.full((8, 13, 13), np.nan))
    for engine in ("rapide", "steel"):
        for r in read(path / f"{engine}.csv"):
            times[r["case"], r["solver"]].append(r)
        for r in read(path / f"{engine}-state.csv"):
            record = states[r["case"], r["solver"]][int(r["world"]), int(r["body"]) - 1]
            if np.isfinite(record).any():
                raise ValueError("Duplicate body sample")
            record[:] = [float(r[col]) for col in
                         "x y z qx qy qz qw vx vy vz wx wy wz".split()]
    for key, array in states.items():
        q = array[..., 3:7]
        lens = np.linalg.norm(q, axis=-1)
        if not np.isfinite(array).all() or abs(lens - 1).max() > 1e-4:
            raise ValueError(f"Missing or invalid states for {key}")
        q /= lens[..., None]

    writer = csv.writer(output, lineterminator="\n")
    writer.writerow("case,solver,median_ms,p25_ms,p75_ms,world_steps_s,final_iters,"
                    "penetration_m,closure_m,pos_vs_aba_m,angle_vs_aba_rad,"
                    "max_linear_error_m_s,max_angular_error_rad_s".split(","))
    for case in ("one", "four", "support", "landing"):
        cold = case in ("one", "four")
        reference = sticking_reference(1 if case == "one" else 4) if cold else None
        base = states[case, "aba"]
        for solver in ("auto", "tuned", "aba", "steel4", "steel12", "steel32", "steel64", "steel128"):
            key = case, solver
            rows = times[key]
            if sorted(int(r["trial"]) for r in rows) != list(range(21 if cold else 5)):
                raise ValueError(f"Incomplete trials for {key}")
            if any(int(r["steps"]) != (1 if cold else 50) or
                   float(r["contacts"]) != (1 if case == "one" else 4) for r in rows):
                raise ValueError(f"Inconsistent workload for {key}")
            ms = np.array([float(r["ms_per_step"]) for r in rows])
            if not np.all(np.isfinite(ms) & (ms > 0)):
                raise ValueError(f"Invalid timings for {key}")
            lo, median, hi = np.percentile(ms, [25, 50, 75])
            iters = np.median([float(r["iterations"]) for r in rows])
            depth = max(0., -min(float(r["min_gap_m"]) for r in rows))
            current = states[key]
            pos, angle = errors(base[..., :7], current[..., :7])
            gap = closure("anymal_c", current[..., :7])
            speed = spin = ""
            if cold:
                speed = distance(current[..., 7:10], reference[..., :3])
                spin = distance(current[..., 10:13], reference[..., 3:])
            writer.writerow([case, solver, median, lo, hi, 4096000 / median, iters,
                             depth, gap, pos, angle, speed, spin])


def trajectories(path, output):
    """Check coverage and report step latency separately from sampled states."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow("case,solver,steps,mean_ms,p50_ms,p95_ms,p99_ms,max_ms,"
                    "world_steps_s,mean_sampled_contacts,max_sampled_residual,"
                    "end_penetration_m,end_closure_m,end_pos_vs_aba_m,"
                    "end_angle_vs_aba_rad".split(","))
    baseline = {}
    for engine, solver in (("rapide", "aba"), ("steel", "steel12")):
        times = list(read(path / f"{engine}-trajectory.csv"))
        ends = list(read(path / f"{engine}-long.csv"))
        states = list(read(path / f"{engine}-long-state.csv"))
        for case in ("support", "landing"):
            group = [r for r in times if r["case"] == case and r["solver"] == solver]
            if [int(r["step"]) for r in group] != list(range(1, 2001)):
                raise ValueError(f"Incomplete trajectory for {case} {solver}")
            ms = np.array([float(r["ms"]) for r in group])
            samples = [r for r in group if r["contacts"]]
            counts = np.array([float(r["contacts"]) for r in samples])
            if (not np.all(np.isfinite(ms) & (ms > 0))
                    or [int(r["step"]) for r in samples] != [1, *range(100, 2001, 100)]
                    or not np.all((counts >= 0) & (counts <= 4))):
                raise ValueError(f"Invalid measurements for {case} {solver}")
            residual = ""
            if engine == "rapide":
                residual = np.max([float(r["max_residual"]) for r in samples])
                if not 0 <= residual <= 1e-8:
                    raise ValueError(f"Invalid residual for {case}")
            end, = [r for r in ends if r["case"] == case and r["solver"] == solver]
            if (int(end["steps"]) != len(ms)
                    or not np.isclose(ms.mean(), float(end["ms_per_step"]))
                    or counts[-1] != float(end["contacts"])):
                raise ValueError(f"Summary mismatch for {case} {solver}")
            poses = np.full((8, 13, 7), np.nan)
            for r in states:
                if r["case"] == case and r["solver"] == solver:
                    poses[int(r["world"]), int(r["body"]) - 1] = [
                        float(r[k]) for k in "x y z qx qy qz qw".split()]
            q = poses[..., 3:]
            norm = np.linalg.norm(q, axis=-1)
            if not np.isfinite(poses).all() or abs(norm - 1).max() > 1e-4:
                raise ValueError(f"Invalid pose for {case} {solver}")
            q /= norm[..., None]
            pos, angle = errors(baseline.setdefault(case, poses), poses)
            writer.writerow([case, solver, len(ms), ms.mean(),
                             *np.percentile(ms, [50, 95, 99]), ms.max(),
                             4096000 / ms.mean(), counts.mean(), residual,
                             max(0., -float(end["min_gap_m"])),
                             closure("anymal_c", poses), pos, angle])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--long", action="store_true", help="Analyze two-second trajectories")
    args = parser.parse_args()
    (trajectories if args.long else summarize)(args.directory, sys.stdout)
