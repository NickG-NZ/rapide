"""Compare recorded rollouts of the accuracy scenarios across engines.

Every metric is computed from link poses and twists alone, with the same code
for every engine, so no engine grades itself with its own diagnostics.

    python benchmarks/accuracy/compare.py build/accuracy/scenarios build/accuracy/gpu --output build/accuracy/report
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from newton_rollout import Controller, parse, rotate

G = 9.81


def rotation(q):
    return np.stack([rotate(q, e) for e in np.eye(3)], axis=-1)


class Run:
    def __init__(self, path, s):
        data = np.load(path, allow_pickle=False)
        self.frames = data["frames"].astype(float)
        self.failure = str(data["failure"]) if "failure" in data else "none"
        self.wall = float(data["wall"])
        self.requested = s["steps"] * s["dt"]
        # Steps Rapide accepted only after relaxing its tolerance: (step, tolerance).
        rows = str(data["relaxed"]).splitlines()[1:] if "relaxed" in data else []
        self.relaxed = np.array([row.split(",") for row in rows], dtype=float).reshape(-1, 2)
        rows = str(data["steps"]).splitlines()[1:] if "steps" in data else []
        self.diagnostics = np.array([row.split(",") for row in rows], dtype=float).reshape(-1, 7)
        self.interval = float(data["dt"]) * int(data["record"])
        self.dt = float(data["dt"])
        self.time = np.arange(len(self.frames)) * self.interval
        self.s = s
        links = s["links"]
        self.mass = np.array([d[0] for _, _, d in links])
        self.local_com = np.array([d[1:4] for _, _, d in links])
        self.inertia = np.zeros((len(links), 3, 3))
        for i, (_, _, d) in enumerate(links):
            self.inertia[i][np.triu_indices(3)] = d[4:10]
            self.inertia[i] += np.triu(self.inertia[i], 1).T
        f = self.frames
        self.origin, self.q, self.v, self.w = f[..., :3], f[..., 3:7], f[..., 7:10], f[..., 10:13]
        self.com = self.origin + rotate(self.q, self.local_com)

    @property
    def total_mass(self):
        return self.mass.sum()

    def center(self):
        return (self.mass[:, None] * self.com).sum(2) / self.total_mass

    def momentum(self):
        return (self.mass[:, None] * self.v).sum(2)

    def world_inertia(self):
        r = rotation(self.q)
        return np.einsum("fwbij,bjk,fwblk->fwbil", r, self.inertia, r)

    def angular_momentum(self):
        c = self.center()[:, :, None]
        spin = np.einsum("fwbij,fwbj->fwbi", self.world_inertia(), self.w)
        return (np.cross(self.com - c, self.mass[:, None] * self.v) + spin).sum(2)

    def kinetic(self):
        linear = 0.5 * (self.mass * (self.v**2).sum(-1)).sum(2)
        return linear + 0.5 * np.einsum("fwbi,fwbij,fwbj->fw", self.w, self.world_inertia(), self.w)

    def energy(self):
        return self.kinetic() + G * (self.mass * self.com[..., 2]).sum(2)

    def joint_gap(self):
        """Largest hinge separation [m] and axis misalignment [rad] over the run."""
        gap = angle = 0.0
        for i, (_, parent, d) in enumerate(self.s["links"]):
            if parent == -1:
                continue
            p = parent - 1
            anchor = self.origin[:, :, p] + rotate(self.q[:, :, p], d[10:13])
            gap = max(gap, np.linalg.norm(self.origin[:, :, i] - anchor, axis=-1).max())
            za = rotate(self.q[:, :, p], rotate(d[13:17], np.array([0, 0, 1.0])))
            zb = rotate(self.q[:, :, i], rotate(d[17:21], np.array([0, 0, 1.0])))
            angle = max(angle, np.linalg.norm(np.cross(za, zb), axis=-1).max())
        return gap, angle

    def sphere_gaps(self):
        """Signed ground clearance of every collision sphere, shape (F,W,S)."""
        gaps = []
        for body, x, y, z, radius in self.s["spheres"]:
            center = self.origin[:, :, body - 1] + rotate(self.q[:, :, body - 1], np.array([x, y, z]))
            gaps.append(center[..., 2] - radius)
        return np.stack(gaps, axis=-1)

    def ground_force(self):
        """Net ground reaction from momentum change between recorded frames,
        after removing gravity and the scripted push. Shape (F-1,W,3)."""
        rate = np.diff(self.momentum(), axis=0) / self.interval
        rate[..., 2] += self.total_mass * G
        controller = Controller(self.s)
        mid = self.time[:-1, None]
        active = (controller.push_window[:, 0] <= mid) & (mid < controller.push_window[:, 1])
        return rate - active[..., None] * controller.push_force

    def joint_angles(self):
        controller = Controller(self.s)
        f, w = self.frames.shape[:2]
        angle, _, _ = controller.angles(self.q.reshape(f * w, -1, 4), self.w.reshape(f * w, -1, 3))
        return angle.reshape(f, w, -1)


def load(scenarios, results):
    runs = {}
    for path in sorted(Path(results).glob("*.npz")):
        name, engine = path.stem.split(".", 1)
        scenario = Path(scenarios) / f"{name}.txt"
        if scenario.exists():
            runs.setdefault(name, {})[engine] = Run(path, parse(scenario))
    return runs


def invariants(run):
    """Checks with a known answer, in physical units."""
    s, out = run.s, {}
    kind = s["name"].rsplit("_", 1)[-1]
    out["joint_gap_mm"], out["hinge_misalignment_mrad"] = (1e3 * x for x in run.joint_gap())
    world = np.array(s["worlds_data"])
    if s["spheres"]:
        gaps = run.sphere_gaps()
        out["penetration_mm"] = 1e3 * max(0.0, -gaps.min())
        out["final_penetration_mm"] = 1e3 * max(0.0, -gaps[-1].min())
    if kind == "tumble":
        t = run.time[:, None, None]
        c, p = run.center(), run.momentum()
        # Semi-implicit Euler reference: velocity updates before position.
        reference = c[0] + p[0] / run.total_mass * t + np.array([0, 0, -0.5 * G]) * t * (t + run.dt)
        out["com_error_mm"] = 1e3 * np.abs(c - reference).max()
        horizontal = np.abs(p[..., :2] - p[0, :, :2]).max()
        vertical = np.abs(p[..., 2] - p[0, :, 2] + run.total_mass * G * run.time[:, None]).max()
        out["momentum_error_pct"] = 100 * max(horizontal, vertical) / np.linalg.norm(p[0], axis=-1).min()
        spin = run.angular_momentum()
        out["angular_momentum_drift_pct"] = 100 * (
            np.linalg.norm(spin - spin[0], axis=-1) / np.linalg.norm(spin[0], axis=-1)).max()
        # Kinetic energy about the COM is unaffected by uniform gravity.
        internal = run.kinetic() - 0.5 * (p**2).sum(-1) / run.total_mass
        out["internal_energy_drift_pct"] = 100 * (np.abs(internal - internal[0]) / internal[0]).max()
    if kind == "slide":
        speed = world[:, 7]
        distance = run.origin[-1, :, 0, 0] - run.origin[0, :, 0, 0]
        # Discrete stopping distance: speed falls by mu g dt before each move.
        exact = speed**2 / (2 * s["mu"] * G) - speed * run.dt / 2
        out["stop_distance_error_pct"] = 100 * np.abs(distance / exact - 1).max()
        out["stop_distance_error_mm"] = 1e3 * np.abs(distance - exact).max()
        out["final_speed_mm_s"] = 1e3 * np.abs(run.v[-1]).max()
        out["yaw_mrad"] = 1e3 * 2 * np.abs(run.q[-1, :, 0, 2]).max()
    if kind == "push" and s["robot"] == "brick":
        force = world[:, 14]
        limit = s["mu"] * run.total_mass * G
        t = run.time[-1]
        expected = np.where(force > limit, 0.5 * (force / run.total_mass - s["mu"] * G) * t * (t + run.dt), 0.0)
        distance = run.origin[-1, :, 0, 0] - run.origin[0, :, 0, 0]
        stick = force < limit
        out["stick_creep_mm"] = 1e3 * np.abs(distance[stick]).max()
        out["slide_distance_error_pct"] = 100 * np.abs(distance[~stick] / expected[~stick] - 1).max()
        out["slide_distance_error_mm"] = 1e3 * np.abs(distance[~stick] - expected[~stick]).max()
    if s["robot"] == "brick" and kind == "drop":
        out["rest_height_error_mm"] = 1e3 * np.abs(run.origin[-1, :, 0, 2] - 0.05).max()
        out["final_speed_mm_s"] = 1e3 * np.abs(run.v[-1]).max()
        out["rest_tilt_mrad"] = 1e3 * 2 * np.linalg.norm(run.q[-1, :, 0, :2], axis=-1).max()
    if kind == "stand":
        force = run.ground_force()
        tail = run.time[:-1] >= run.time[-1] - 1.0
        out["support_force_error_pct"] = 100 * np.abs(force[tail, :, 2].mean(0) / (run.total_mass * G) - 1).max()
        out["root_drop_mm"] = 1e3 * np.abs(run.origin[tail.nonzero()[0][0]:, :, 0, 2].mean(0) - run.origin[0, :, 0, 2]).max()
        out["root_sway_mm"] = 1e3 * np.abs(run.origin[:, :, 0, :2] - run.origin[0, :, 0, :2]).max()
        out["final_speed_mm_s"] = 1e3 * np.linalg.norm(run.v[-1], axis=-1).max()
    return out


def outcomes(run):
    """Scenario-level results per world, for comparing what happened rather than when."""
    root = run.origin[:, :, 0]
    start = root[0, :, 2]
    fallen = root[..., 2] < 0.6 * start
    fall_time = np.where(fallen.any(0), run.time[fallen.argmax(0)], np.nan)
    energy = run.energy()
    return {
        "final_root_x": root[-1, :, 0], "final_root_y": root[-1, :, 1], "final_root_z": root[-1, :, 2],
        "fall_time": fall_time, "final_kinetic": run.kinetic()[-1],
        "energy_change": energy[-1] - energy[0],
        "peak_ground_force_bw": (run.ground_force()[..., 2].max(0) / (run.total_mass * G)
                                 if run.s["spheres"] and len(run.frames) > 1 else np.zeros(root.shape[1])),
    }


def difference(a, b):
    """Mean link-origin separation per frame and world [m], shape (F,W)."""
    n = min(len(a.frames), len(b.frames))
    return np.linalg.norm(a.origin[:n] - b.origin[:n], axis=-1).mean(-1)


def horizon(diff, time, threshold):
    """Median over worlds of the first time the separation exceeds threshold."""
    above = diff > threshold
    first = np.where(above.any(0), time[: len(diff)][above.argmax(0)], time[len(diff) - 1])
    return float(np.median(first)), float((~above.any(0)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", default="rapide")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = load(args.scenarios, args.results)
    with open(args.output / "completion.csv", "w") as file:
        writer = csv.writer(file)
        writer.writerow(["scenario", "engine", "requested_s", "simulated_s", "failure", "relaxed_steps",
                         "loosest_tolerance", "mean_admm_iterations", "max_admm_iterations", "wall_s"])
        for name, engines in runs.items():
            for engine, run in engines.items():
                d = run.diagnostics
                writer.writerow([
                    name, engine, f"{run.requested:.3f}", f"{run.time[-1]:.3f}", run.failure, len(run.relaxed),
                    f"{run.relaxed[:, 1].max():.0e}" if len(run.relaxed) else "",
                    f"{d[:, 4].mean():.0f}" if len(d) else "", f"{d[:, 4].max():.0f}" if len(d) else "",
                    f"{run.wall:.1f}"])
    with open(args.output / "invariants.csv", "w") as a, open(args.output / "pairs.csv", "w") as b, \
            open(args.output / "outcomes.csv", "w") as c:
        checks, pairs, results = csv.writer(a), csv.writer(b), csv.writer(c)
        checks.writerow(["scenario", "engine", "metric", "value", "simulated_s", "wall_s", "failure"])
        pairs.writerow(["scenario", "a", "b", "mean_mm_0.25s", "mean_mm_0.5s", "mean_mm_1s", "mean_mm_2s",
                        "mean_mm_end", "max_mm_end", "horizon_1cm_s", "worlds_within_1cm", "horizon_10cm_s",
                        "worlds_within_10cm"])
        results.writerow(["scenario", "engine", "world", "final_root_x", "final_root_y", "final_root_z",
                          "fall_time", "final_kinetic", "energy_change", "peak_ground_force_bw"])
        for name, engines in runs.items():
            for engine, run in engines.items():
                # A run rejected within its first frames has nothing to measure.
                for metric, value in (invariants(run) if len(run.frames) > 2 else {}).items():
                    checks.writerow([name, engine, metric, f"{value:.6g}", f"{run.time[-1]:.3f}",
                                     f"{run.wall:.1f}", run.failure])
                o = outcomes(run)
                for w in range(run.frames.shape[1]):
                    results.writerow([name, engine, w] + [f"{o[k][w]:.6g}" for k in o])
            order = sorted(engines)
            for i, x in enumerate(order):
                for y in order[i + 1:]:
                    d = difference(engines[x], engines[y])
                    time = engines[x].time

                    def at(t):
                        k = min(int(round(t / engines[x].interval)), len(d) - 1)
                        return f"{1e3 * np.median(d[k]):.4g}"

                    h1, w1 = horizon(d, time, 0.01)
                    h10, w10 = horizon(d, time, 0.1)
                    pairs.writerow([name, x, y, at(0.25), at(0.5), at(1), at(2), f"{1e3 * np.median(d[-1]):.4g}",
                                    f"{1e3 * d[-1].max():.4g}", f"{h1:.3f}", f"{w1:.2f}", f"{h10:.3f}", f"{w10:.2f}"])
    print("wrote", args.output)


if __name__ == "__main__":
    main()
