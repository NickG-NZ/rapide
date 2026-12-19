"""Compare the simulated rises with the unadjusted Oxford ball tracks."""

import json
from pathlib import Path

import numpy as np


def metrics(z, hz):
    # Maximum rise from any earlier low, independent of constant height offsets.
    return -np.diff(z).min() * hz, (z - np.minimum.accumulate(z)).max()


def simulated(name):
    root = Path("build/drop")
    data, energy = [
        np.loadtxt(root / f"{name}{suffix}.csv", delimiter=",", skiprows=1)
        for suffix in ("", "-energy")
    ]
    assert len(data) == len(energy)
    take = data[:, 0] >= 0
    d = data[take]
    e = energy[take, 1:]
    z = d[:, 3] * 1000
    trough = z.argmin()
    # Ball radius 70 mm. Board top z = 185 mm.
    print(name, "lowest and final depth (mm)", 255 - z[[trough, -1]])
    print("maximum rise (mm)", metrics(z, 120)[1])
    if name == "gradual":
        print("maximum rise once fully released (mm)", metrics(z[d[:, 0] >= 0.5], 120)[1])
    print("30 Hz peak descent (mm/s) and max rise (mm)", metrics(z[::4], 30))
    print("minimum ball to board gap (mm)", 1000 * d[:, 7].min())
    print("increase at lowest sample (J), membrane and bending", e[trough] - e[0])


def recorded():
    folder = Path("build/oxford/data/textile/funnel/json/Oxford fabric")
    for i in range(1, 24):
        trial = json.loads((folder / f"{i}.json").read_bytes())
        assert trial["FPS"] == 30 and trial["translation unit"] == "mm"
        z = np.array(trial["ball"]["z"])
        start = np.flatnonzero(z <= z[0] - 50)[0]
        down, _ = metrics(z, 30)
        _, rise = metrics(z[start:], 30)
        print(i, "peak descent (mm/s)", down, "max rise after 50 mm (mm)", rise)


if __name__ == "__main__":
    for name in ("main", "refined", "low", "gradual"):
        simulated(name)
    recorded()
