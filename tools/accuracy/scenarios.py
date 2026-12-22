"""Engine-neutral scenarios for accuracy comparisons between Rapide and Newton solvers.

Each scenario is written as a plain text file that both the C++ rollout
(examples/accuracy_rollout.cpp) and the Newton rollout (newton_rollout.py) read,
so neither side re-derives initial conditions, gains or collision geometry.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOTS = ROOT / "examples/models/robots"
GRAVITY = 9.81


# Quaternions are xyzw throughout, matching the fixtures and Newton.
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qrot(q, v):
    u = np.asarray(q[:3])
    t = 2 * np.cross(u, v)
    return np.asarray(v) + q[3] * t + np.cross(u, t)


def qaxis(axis, angle):
    axis = np.asarray(axis, dtype=float)
    return np.append(np.sin(angle / 2) * axis / np.linalg.norm(axis), np.cos(angle / 2))


def qmat(q):
    return np.column_stack([qrot(q, e) for e in np.eye(3)])


@dataclass
class Link:
    name: str
    parent: int  # 1-based body index, 0 world, -1 floating root
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # about the COM in link axes
    p: np.ndarray  # joint attachment in the parent frame
    qa: np.ndarray
    qb: np.ndarray


def brick_links():
    # A 2 kg, 0.3 x 0.2 x 0.1 m block for analytic friction and impact checks.
    m, (a, b, c) = 2.0, (0.3, 0.2, 0.1)
    inertia = np.diag([b * b + c * c, a * a + c * c, a * a + b * b]) * m / 12
    identity = np.array([0, 0, 0, 1.0])
    return [Link("brick", -1, m, np.zeros(3), inertia, np.zeros(3), identity, identity)]


def load_links(robot):
    if robot == "brick":
        return brick_links()
    links = []
    for line in (ROBOTS / f"{robot}.txt").read_text().splitlines():
        name, parent, *data = line.split()
        v = np.asarray(data, dtype=float)
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = v[4:10]
        inertia = inertia + np.triu(inertia, 1).T
        links.append(Link(name, int(parent), v[0], v[1:4], inertia, v[10:13], v[13:17], v[17:21]))
    return links


def fk(links, root_p, root_q, q):
    """Link origin poses. q[i] is the hinge angle of link i (ignored for the root)."""
    poses = []
    for i, link in enumerate(links):
        if link.parent == -1:
            poses.append((np.asarray(root_p, dtype=float), np.asarray(root_q, dtype=float)))
            continue
        pp, pq = poses[link.parent - 1]
        orientation = qmul(qmul(qmul(pq, link.qa), qaxis([0, 0, 1], q[i])), qconj(link.qb))
        poses.append((pp + qrot(pq, link.p), orientation))
    return poses


def subtree_inertia(links, joint):
    """Composite inertia of the child subtree about the hinge axis at the zero pose."""
    poses = fk(links, np.zeros(3), np.array([0, 0, 0, 1.0]), np.zeros(len(links)))
    members = {joint}
    for i, link in enumerate(links):
        if link.parent - 1 in members:
            members.add(i)
    origin, orientation = poses[joint]
    axis = qrot(qmul(orientation, links[joint].qb), [0, 0, 1])
    total = 0.0
    for i in members:
        p, q = poses[i]
        r = p + qrot(q, links[i].com) - origin
        rotation = qmat(q)
        total += axis @ (rotation @ links[i].inertia @ rotation.T) @ axis
        total += links[i].mass * (r @ r - (axis @ r) ** 2)
    return total


def foot_spheres(robot):
    if robot == "brick":
        return [(1, sx * 0.13, sy * 0.08, -0.03, 0.02) for sx in (-1, 1) for sy in (-1, 1)]
    rows = (ROBOTS / f"{robot}.feet").read_text().splitlines()[1:]
    return [tuple(float(x) if i else int(x) for i, x in enumerate(row.split())) for row in rows]


def body_spheres(links, feet, stance):
    """One sphere per link at its COM, sized from the radius of gyration.

    The fixtures carry no collision meshes. These blobs give every link a
    contact surface for falls, identically in all engines. Spheres that would
    touch the ground in the standing pose shrink to clear it by 1 cm.
    """
    covered = {int(s[0]) for s in feet}
    poses = fk(links, np.zeros(3), np.array([0, 0, 0, 1.0]), stance)
    floor = min(p[2] + qrot(q, s[1:4])[2] - s[4] for s in feet for p, q in [poses[int(s[0]) - 1]])
    spheres = []
    for i, link in enumerate(links, 1):
        if i in covered:
            continue
        gyration = np.sqrt(np.trace(link.inertia) / (2 * link.mass))
        radius = float(np.clip(0.8 * gyration, 0.03, 0.09))
        p, q = poses[i - 1]
        clearance = p[2] + qrot(q, link.com)[2] - floor
        radius = min(radius, clearance - 0.01)
        if radius >= 0.02:
            spheres.append((i, *link.com, round(radius, 4)))
    return spheres


STANCE = {
    # Knees bent with level soles; angles are hinge coordinates of the named link.
    "g1": {"hip_pitch": -0.25, "knee": 0.5, "ankle_pitch": -0.25, "shoulder_roll": (0.2, -0.2), "elbow": 0.6},
    "h1": {"hip_pitch": -0.25, "knee": 0.5, "ankle": -0.25, "elbow": 0.3},
    "anymal_c": {"THIGH": (0.5, 0.5, -0.5, -0.5), "SHANK": (-1.0, -1.0, 1.0, 1.0)},
    "brick": {},
}


def stance_angles(robot, links):
    q = np.zeros(len(links))
    for key, value in STANCE[robot].items():
        matches = [i for i, link in enumerate(links) if key in link.name]
        values = value if isinstance(value, tuple) else (value,) * len(matches)
        assert len(matches) == len(values), (robot, key, matches)
        q[matches] = values
    return q


def com_offset(links, spheres, q, root_q):
    """Horizontal COM position relative to the centre of the foot spheres."""
    poses = fk(links, np.zeros(3), root_q, q)
    mass = sum(link.mass for link in links)
    com = sum(link.mass * (p + qrot(o, link.com)) for link, (p, o) in zip(links, poses)) / mass
    feet = np.mean([p + qrot(o, s[1:4]) for s in spheres for p, o in [poses[int(s[0]) - 1]]], axis=0)
    return (com - feet)[0]


def balanced_stance(robot, links):
    """Stance angles and root pitch that put a biped's COM over its feet.

    The whole body leans about the ankles while the soles stay level.
    """
    q = stance_angles(robot, links)
    identity = np.array([0, 0, 0, 1.0])
    if robot not in ("g1", "h1"):
        return q, identity
    spheres = foot_spheres(robot)
    key = "ankle_pitch" if robot == "g1" else "ankle"
    ankles = [i for i, link in enumerate(links) if key in link.name]

    def lean(angle):
        tilted = q.copy()
        tilted[ankles] -= angle
        return tilted, qaxis([0, 1, 0], angle)

    lo, hi = -0.3, 0.3
    for _ in range(60):
        mid = (lo + hi) / 2
        if com_offset(links, spheres, *lean(mid)) > 0:
            hi = mid
        else:
            lo = mid
    q, root = lean((lo + hi) / 2)
    poses = fk(links, np.zeros(3), root, q)
    z = [p[2] + qrot(o, s[1:4])[2] for s in spheres for p, o in [poses[int(s[0]) - 1]]]
    assert np.ptp(z) < 1e-9 and abs(com_offset(links, spheres, q, root)) < 1e-9, robot
    return q, root


def ground_height(links, spheres, q, root_q):
    poses = fk(links, np.zeros(3), root_q, q)
    return -min(p[2] + qrot(o, s[1:4])[2] - s[4] for s in spheres for p, o in [poses[int(s[0]) - 1]])


@dataclass
class Scenario:
    name: str
    robot: str
    steps: int
    worlds: int
    dt: float = 0.001
    record: int = 5
    mu: float = 0.6
    ramp: float = 0.25  # seconds over which the gait amplitude grows
    gain_scale: float = 1.0
    ground: bool = True
    body_contacts: bool = True
    description: str = ""
    q0: np.ndarray = None
    qd0: np.ndarray = None
    amplitude: dict = field(default_factory=dict)  # link-name key -> (amp, freq, phase) or tuple per match
    roots: list = field(default_factory=list)  # per world: p(3) q(4) v(3) w(3)
    pushes: list = field(default_factory=list)  # per world: body fx fy fz t0 t1

    def write(self, path, dt=None):
        links = load_links(self.robot)
        n = len(links)
        dt = dt or self.dt
        scale = round(self.dt / dt)
        assert abs(scale * dt - self.dt) < 1e-12
        feet = foot_spheres(self.robot) if self.ground else []
        spheres = list(feet)
        if self.ground and self.body_contacts and self.robot != "brick":
            spheres += body_spheres(links, feet, stance_angles(self.robot, links))
        q0 = np.zeros(n) if self.q0 is None else self.q0
        qd0 = np.zeros(n) if self.qd0 is None else self.qd0
        lines = [
            f"name {self.name}", f"robot {self.robot}", f"dt {dt!r}", f"steps {self.steps * scale}",
            f"record {self.record * scale}", f"worlds {self.worlds}", f"mu {self.mu!r}", f"ramp {self.ramp!r}",
            f"gravity 0 0 {-GRAVITY!r}",
        ]
        for link in links:
            lines.append(" ".join(map(repr, [
                "link", link.name, link.parent, float(link.mass), *map(float, link.com),
                *map(float, link.inertia[np.triu_indices(3)]), *map(float, link.p), *map(float, link.qa),
                *map(float, link.qb),
            ])).replace("'", ""))
        for s in spheres:
            lines.append("sphere " + " ".join(repr(float(x)) if i else str(int(x)) for i, x in enumerate(s)))
        # Explicit PD, identical in every engine. Stiffness is 600 N m/rad,
        # reduced on light links to 0.1 I/dt^2 at 1 ms (I is the hinge's
        # child-subtree inertia) so the explicit torque stays stable. Damping
        # ratio 0.3 keeps kd*dt/I below 0.2, leaving margin for poses where
        # the effective inertia is lower. Torque saturates at 0.3 rad of error.
        gait = np.zeros((n, 3))
        for key, value in self.amplitude.items():
            matches = [i for i, link in enumerate(links) if key in link.name]
            values = value if isinstance(value[0], tuple) else (value,) * len(matches)
            assert len(matches) == len(values), (self.name, key)
            gait[matches] = values
        for i, link in enumerate(links):
            if link.parent == -1:
                continue
            inertia = subtree_inertia(links, i)
            kp = self.gain_scale * min(600.0, 1e5 * inertia)
            kd = 0.6 * np.sqrt(kp * inertia)
            lines.append(" ".join(["joint", str(i + 1)] + [repr(float(x)) for x in (
                q0[i], qd0[i], kp, kd, gait[i, 0], gait[i, 1], gait[i, 2], 0.3 * kp)]))
        for w in range(self.worlds):
            push = self.pushes[w] if self.pushes else (1, 0, 0, 0, 0, 0)
            lines.append("world " + " ".join(repr(float(x)) for x in self.roots[w])
                         + f" {int(push[0])} " + " ".join(repr(float(x)) for x in push[1:]))
        Path(path).write_text("\n".join(lines) + "\n")


def standing_roots(robot, q, worlds, *, lift=None, tilt=None, velocity=None, spin=None, ground=True, lean=None):
    links = load_links(robot)
    spheres = foot_spheres(robot)
    roots = []
    for w in range(worlds):
        orientation = np.array([0, 0, 0, 1.0]) if lean is None else lean
        if tilt is not None:
            pitch, roll = tilt(w)
            orientation = qmul(qmul(qaxis([0, 1, 0], pitch), qaxis([1, 0, 0], roll)), orientation)
        height = ground_height(links, spheres, q, orientation) if ground else 1.0
        z = height + (lift(w) if lift else 0.0)
        v = velocity(w) if velocity else (0, 0, 0)
        s = spin(w) if spin else (0, 0, 0)
        roots.append([0, 0, z, *orientation, *v, *s])
    return roots


def scenarios():
    out = []

    # --- Analytic references on a single block ------------------------------------
    mass = 2.0
    brick = np.zeros(1)
    # Sliding to rest: stopping distance v^2 / (2 mu g) for eight launch speeds.
    out.append(Scenario(
        "brick_slide", "brick", 1500, 8, mu=0.5,
        description="Block launched at 0.5-4 m/s on mu=0.5; stops after v^2/(2 mu g).",
        roots=standing_roots("brick", brick, 8, velocity=lambda w: (0.5 * (w + 1), 0, 0)),
    ))
    # Stick/slip threshold under a constant horizontal force at the COM.
    ratios = (0.5, 0.9, 0.98, 1.02, 1.1, 1.5, 2.0, 3.0)
    out.append(Scenario(
        "brick_push", "brick", 1000, 8, mu=0.5,
        description="Constant horizontal force at 0.5-3x the friction limit; a = F/m - mu g.",
        roots=standing_roots("brick", brick, 8),
        pushes=[(1, r * 0.5 * mass * GRAVITY, 0, 0, 0, 10) for r in ratios],
    ))
    # Inelastic drops with tilted first contact on corners and edges.
    out.append(Scenario(
        "brick_drop", "brick", 1500, 8, mu=0.5,
        description="Block dropped from 0.05-0.4 m with up to 0.35 rad tilt; must rest flat.",
        roots=standing_roots("brick", brick, 8, lift=lambda w: 0.05 * (w + 1),
                             tilt=lambda w: (0.05 * w, 0.03 * (w % 3))),
    ))

    for robot in ("g1", "h1", "anymal_c"):
        links = load_links(robot)
        n = len(links)
        q, lean = balanced_stance(robot, links)
        torso = next((i for i, link in enumerate(links, 1) if "torso" in link.name), 1)
        weight = sum(link.mass for link in links) * GRAVITY

        # Free flight: no ground or drives. COM follows a parabola; linear and
        # angular momentum about the COM and total energy are conserved.
        rates = np.array([0.6 * (((i * 3) % 9) - 4) / 4 for i in range(n)])
        out.append(Scenario(
            f"{robot}_tumble", robot, 1000, 8, ground=False, gain_scale=0.0,
            description="Unactuated free flight with joint speeds up to 0.6 rad/s and root spin.",
            q0=q, qd0=rates,
            roots=standing_roots(robot, q, 8, ground=False, velocity=lambda w: (0.3, 0, 1.0),
                                 spin=lambda w: (0.2 * (w % 4), 0.5 + 0.1 * w, 0.3)),
        ))
        # Quiet standing under PD: ground reaction equals weight, no drift.
        out.append(Scenario(
            f"{robot}_stand", robot, 2000, 8,
            description="PD holds the stance pose on flat ground for 2 s from 0-0.7 mm above it.",
            q0=q, roots=standing_roots(robot, q, 8, lean=lean, lift=lambda w: 0.0001 * w),
        ))
        # Drop and oblique landing with the PD holding the stance pose.
        out.append(Scenario(
            f"{robot}_drop", robot, 1500, 8,
            description="Dropped from 5-40 cm with 0.3 m/s forward speed and small tilts, PD holding stance.",
            q0=q, roots=standing_roots(robot, q, 8, lean=lean, lift=lambda w: 0.05 * (w + 1),
                                       tilt=lambda w: (0.02 * (w % 3 - 1), 0.02 * (w % 2)),
                                       velocity=lambda w: (0.3, 0, 0)),
        ))
        # Pushed over: a 0.2 s shove at the torso in eight directions.
        pushes = []
        for w in range(8):
            angle = 2 * np.pi * w / 8
            force = (0.6 + 0.05 * w) * weight
            pushes.append((torso, force * np.cos(angle), force * np.sin(angle), 0, 0.1, 0.3))
        out.append(Scenario(
            f"{robot}_fall", robot, 3000, 8,
            description="Standing robot shoved at the torso for 0.2 s with 0.6-0.95x body weight; falls and settles.",
            q0=q, roots=standing_roots(robot, q, 8, lean=lean), pushes=pushes,
        ))
        # Collapse: drives at 2% stiffness, so the robot crumples under gravity.
        out.append(Scenario(
            f"{robot}_collapse", robot, 3000, 8, gain_scale=0.02,
            description="Drives at 2% stiffness; the robot crumples from standing with a slight lean.",
            q0=q, roots=standing_roots(robot, q, 8, lean=lean, tilt=lambda w: (0.02 * (w - 3.5), 0.01 * (w % 3 - 1))),
        ))

    # Open-loop gaits: a sinusoidal joint-space pattern tracked by PD.
    for robot, pitch, knee, ankle in (("g1", "hip_pitch", "knee", "ankle_pitch"), ("h1", "hip_pitch", "knee", "ankle")):
        links = load_links(robot)
        q, lean = balanced_stance(robot, links)
        f = 1.2
        gait = {
            pitch: ((0.25, f, 0.0), (0.25, f, np.pi)),
            knee: ((0.3, f, np.pi / 2), (0.3, f, 3 * np.pi / 2)),
            ankle: ((0.12, f, np.pi), (0.12, f, 0.0)),
            "shoulder_pitch": ((0.3, f, np.pi), (0.3, f, 0.0)),
        }
        out.append(Scenario(
            f"{robot}_walk", robot, 4000, 8, amplitude=gait,
            description="Open-loop 1.2 Hz stepping pattern (hip, knee, ankle, arm swing) tracked by PD for 4 s.",
            q0=q, roots=standing_roots(robot, q, 8, lean=lean, lift=lambda w: 0.0001 * w),
        ))
    links = load_links("anymal_c")
    q = stance_angles("anymal_c", links)
    f = 1.6
    # Trot: LF+RH swing together, RF+LH half a cycle later.
    phases = (0.0, np.pi, np.pi, 0.0)
    out.append(Scenario(
        "anymal_c_walk", "anymal_c", 4000, 8,
        amplitude={
            "THIGH": tuple((0.22 * s, f, p) for s, p in zip((1, 1, -1, -1), phases)),
            "SHANK": tuple((0.35 * s, f, p + np.pi / 2) for s, p in zip((-1, -1, 1, 1), phases)),
        },
        description="Open-loop 1.6 Hz trot (diagonal leg pairs) tracked by PD for 4 s.",
        q0=q, roots=standing_roots("anymal_c", q, 8, lift=lambda w: 0.0001 * w),
    ))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dt", type=float, nargs="*", default=[0.001])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for scenario in scenarios():
        for dt in args.dt:
            suffix = "" if dt == scenario.dt else f"@{round(dt * 1e6)}us"
            scenario.write(args.output / f"{scenario.name}{suffix}.txt", dt)
            print(scenario.name + suffix)
