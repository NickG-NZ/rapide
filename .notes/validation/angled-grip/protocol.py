"""Angled pull. SI internally, degrees for the two input angles."""

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC.parent / "gripper"))
from cases import DENSITY, DRAG, HALF, JAW_MASS, SKIN, K, X, schedule, strip  # noqa: F401

OUT = Path("build/angled-grip")
OUT.mkdir(exist_ok=True, parents=True)
CENTER = np.array([X, 0.0, 0.0])
SUPPORT = 2000.0
SPEED = 0.24


def motion(elevation, pitch, hz, load):
    t, d, command = schedule(hz, SPEED, load).T
    a, b = np.deg2rad([elevation, pitch])
    angles = d / 0.024 * b
    path = CENTER + d[:, None] * np.array([np.cos(a), 0.0, np.sin(a)])
    rot = np.zeros((len(t), 3, 3))
    rot[:, 1, 1] = 1
    rot[:, 0, 0] = rot[:, 2, 2] = np.cos(angles)
    rot[:, 0, 2] = np.sin(angles)
    rot[:, 2, 0] = -np.sin(angles)
    return t, d, command, path, rot, angles


def name(method, elevation, pitch, hz, load, mu, r):
    return f"{method}_e{elevation}_p{pitch}_{hz}_{load:g}_{mu:g}_{r}"


def comparators():
    for method in ("vbd", "steel", "vbd-surface", "steel-surface"):
        for elev, tilt, hz in [
            (0, 0, 1000),
            (30, 20, 1000),
            (30, 20, 2000),
            (30, 0, 2000),
        ]:
            yield method, elev, tilt, hz, 2, 0.5, 1


def reference():
    for mat in ("spring", "oxford"):
        for a, b in [
            (0, 0),
            (30, 0),
            (0, 20),
            (30, 20),
            (30, -20),
            (-30, -20),
            (15, 10),
        ]:
            yield mat, a, b, 1000, 2, 0.5, 1
        for hz in (2000, 4000):
            yield mat, 30, 20, hz, 2, 0.5, 1
        for force in (1, 4):
            yield mat, 30, 20, 1000, force, 0.5, 1
        yield mat, 30, 20, 1000, 2, 0.0, 1
        yield mat, 30, 20, 1000, 2, 0.5, 2
    for mat in ("soft", "stiff", "membrane"):
        yield mat, 30, 20, 1000, 2, 0.5, 1

    yield from sensitivity()


def sensitivity():
    for tilt in (-15, -10, -7, -5, 5, 10, 15):
        yield "oxford", 30, tilt, 1000, 2, 0.5, 1
    for tilt in (-7, 0):
        yield "oxford", 30, tilt, 1000, 2, 0.5, 2
    yield "oxford", 30, 20, 2000, 2, 0.5, 2
    yield "oxford", 30, 20, 1000, 2, 0.5, 3
    yield "oxford", 30, -7, 1000, 2, 0.5, 3
    for m in ("soft", "stiff", "membrane"):
        yield m, 30, 20, 1000, 2, 0.5, 2
    yield "membrane", 30, 20, 2000, 2, 0.5, 2
    for hz in (1000, 2000):
        for m in ("membrane-20um", "oxford-20um"):
            yield m, 30, 20, hz, 2, 0.5, 2
