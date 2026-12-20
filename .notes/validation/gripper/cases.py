"""SI units. Strip slides to the left, with the jaws fixed in x."""

from pathlib import Path

import numpy as np

SRC = Path(__file__).parent
OUT = Path("build/gripper")
OUT.mkdir(exist_ok=True, parents=True)
JAW_MASS = 0.05
X = 0.08
HALF = np.array([0.015, 0.025, 0.005])
SKIN = 0.001
CLEARANCE = 0.0001
K = 300.0
DENSITY = 0.9
DRAG = 8.0


def strip(refine=1):
    n, m = 12 * refine, 4 * refine
    x = np.array(
        [
            (0.12 * i / n, 0.04 * j / m - 0.02, 0.0)
            for j in range(m + 1)
            for i in range(n + 1)
        ]
    )
    f = []
    for j in range(m):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            f.extend(
                [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
            )
    f = np.array(f, dtype=np.int32)
    edges = np.unique(
        np.sort(np.vstack([f[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0
    )
    return x, f, edges


def schedule(hz, speed, load):
    # Smooth starts and stops. 10 ms linear velocity ramps around constant pull.
    duration = 0.024 / speed + 0.01
    t = np.arange(1, round((0.10 + duration) * hz) + 1) / hz
    u = t - 0.05
    r = np.clip(u, 0, 0.01)
    d = speed * (0.5 * r * r / 0.01 + np.clip(u - 0.01, 0, duration - 0.02))
    s = np.clip(u - duration + 0.01, 0, 0.01)
    d += speed * (s - 0.5 * s * s / 0.01)
    release = t > 0.07 + duration + 1e-10
    command = np.where(release, -1.5, load * np.minimum(t / 0.02, 1))
    assert abs(d[-1] - 0.024) < 1e-10
    return np.c_[t, d, command]


def key(method, load, speed, hz, mu, refine):
    return f"{method}_{load:g}_{speed:g}_{hz}_{mu:g}_{refine}"


def campaigns(methods):
    for method in methods:
        for load in (1, 2, 4):
            for speed in (0.12, 0.24):
                yield method, load, speed, 1000, 0.5, 1
        yield method, 2, 0.24, 1000, 0.0, 1
        yield method, 2, 0.24, 2000, 0.5, 1


def newton_cases():
    yield from campaigns(("vbd", "steel", "vbd-surface", "steel-surface"))
    for m in ("vbd-iter", "vbd-sharp", "vbd-surface-iter", "steel-surface-iter"):
        yield m, 2, 0.24, 1000, 0.5, 1

    yield from checks()


def checks():
    # Repeat the high-load release and the slow Steel surface failure at half dt.
    for m in ("vbd", "steel", "vbd-surface", "steel-surface"):
        yield m, 4, 0.24, 2000, 0.5, 1
    yield "steel-surface", 2, 0.12, 2000, 0.5, 1
    yield "vbd", 4, 0.12, 2000, 0.5, 1


def rapide_cases():
    yield from campaigns(("node", "surface", "oxford"))
    for method in ("surface", "oxford"):
        yield method, 2, 0.24, 1000, 0.5, 2
        yield method, 2, 0.24, 4000, 0.5, 1
        for option in ("hard", "sharp"):
            yield method + "-" + option, 2, 0.24, 1000, 0.5, 1
