"""Run GAUGE textile trials with Rapide and score free markers in mm."""

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fetch import FABRICS, REVISION, trials


def shell_material(m):
    # GAUGE Appendix A.2.2, plane stress. Match measured uniaxial stiffness
    # even where the measured shear is incompatible with this isotropic plate.
    stretch = m["stretch stiffness"]
    nu = stretch / (2 * m["shear stiffness"]) - 1
    if not 0 <= nu < 0.5:
        nu = 0.30
    mu = stretch / (2 * (1 + nu))
    lam = stretch * nu / (1 - nu**2)
    # For an axial hinge of this square grid, |e|^2 / (A1 + A2) = 1.
    return m["density"], mu, lam, m["bend stiffness"]


def columns(record, names):
    result = np.column_stack([record[key] for key in names]).astype(float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite motion capture")
    return result


def endpoints(rod, v):
    # Rotate the two attachment points with the recorded xyzw quaternions.
    xyz = columns(rod, "xyz")
    q = columns(rod, ("qx", "qy", "qz", "qw"))
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(abs(norms - 1) > 1e-4):
        raise ValueError("Invalid rod rotation")
    q /= norms
    u = q[:, None, :3]
    t = 2 * np.cross(u, v)
    return xyz[:, None, :] + v + q[:, None, 3:] * t + np.cross(u, t)


def markers(textile, task):
    # IDs run around the perimeter in different directions in different
    # captures. Assign once, before motion, without tracking by proximity.
    p = np.stack([columns(track, "xyz") for track in textile.values()], axis=1)
    bending = task == "bending"
    row_count = 2 if bending else 9
    if p.shape[1:] != (row_count * 7, 3):
        raise ValueError("Unexpected marker count")
    coordinate = p[0, :, 1] if bending else -p[0, :, 2]
    rows = np.argsort(coordinate).reshape(row_count, 7)
    pitch = 400 if bending else 50
    if np.any(abs(np.diff(coordinate[rows].mean(axis=1)) - pitch) > 20):
        raise ValueError("Unexpected initial row spacing")
    order = np.take_along_axis(rows, np.argsort(p[0, rows, 0]), axis=1)
    if np.any(abs(np.diff(p[0, order, 0], axis=1) - 50) > 15):
        raise ValueError("Unexpected initial marker spacing")
    return p[:, order.flatten()]


def recording(data, task):
    if data["translation unit"] != "mm" or data["FPS"] != 30:
        raise ValueError("Unexpected recording units or sample rate")
    truth = markers(data["textile"], task)
    if task == "flinging":
        edges = endpoints(data["rod"], [[-200, 0, 0], [200, 0, 0]])
        if len(edges) != len(truth) or len(edges) < 181:
            raise ValueError("Incomplete flinging motion")
        # Score the same six seconds, including swing after the rod stops.
        return edges[:181], truth[:181], edges[:181, :, 1].mean(axis=1)

    # 410 mm nominal rod-centre separation for a 400 mm swatch.
    moving = endpoints(data["rod_move"], [[5, -200, 0], [5, 200, 0]])
    fixed = endpoints(data["rod_fixed"], [[-5, -200, 0], [-5, 200, 0]])
    edges = np.concatenate([moving, fixed], axis=1)
    if len(edges) != len(truth):
        raise ValueError("Inconsistent track lengths")
    gap = columns(data["rod_fixed"], "x")[:, 0] - columns(data["rod_move"], "x")[:, 0]
    # Once the rods nearly overlap, folds/contact confound the bending test.
    stop = np.flatnonzero(gap < 100)
    if not len(stop) or stop[0] < 2:
        raise ValueError("Incomplete open-span motion")
    return edges[: stop[0]], truth[: stop[0]], gap[: stop[0]]


def predict(
    binary,
    edges,
    material,
    cells,
    substeps,
    drag=0.0,
    added_mass_ratio=0.0,
    normal_damping_rate=0.0,
    membrane_damping_time=0.0,
    shear_modulus=None,
):
    sides = edges.shape[1] // 2
    params = (sides, cells, substeps, len(edges), 30, *material, drag)
    payload = " ".join(map(str, params)) + "\n"
    payload += " ".join(map(str, (edges / 1000).flatten()))
    command = [binary]
    if (
        added_mass_ratio
        or normal_damping_rate
        or membrane_damping_time
        or shear_modulus is not None
    ):
        command.extend([str(added_mass_ratio), str(normal_damping_rate)])
        if membrane_damping_time or shear_modulus is not None:
            command.append(str(membrane_damping_time))
        if shear_modulus is not None:
            command.append(str(shear_modulus))
    result = subprocess.run(
        command, check=False, input=payload, text=True, capture_output=True
    )
    if result.returncode:
        raise RuntimeError(
            f"Solver failed ({result.returncode}) {result.stderr.strip()}"
        )
    prediction = np.fromstring(result.stdout, sep=" ").reshape(
        len(edges), 14 if sides == 2 else 63, 3
    )
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite solver output")
    return 1000 * prediction


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def metrics(prediction, truth, edges):
    distances = np.linalg.norm(prediction - truth, axis=-1)
    values = {
        "frames": len(truth),
        "rmse_mm": rms(distances),
        "max_mm": distances.max(),
        "initial_rmse_mm": rms(distances[0]),
    }
    if edges.shape[1] == 4:
        # Mean sag of the two free edge midpoints below the midpoint of the pins.
        chord = edges[:, :, 2].mean(axis=1)
        measured = chord - truth[:, [3, 10], 2].mean(axis=1)
        predicted = chord - prediction[:, [3, 10], 2].mean(axis=1)
        values.update(
            sag_rmse_mm=rms(predicted - measured),
            initial_measured_sag_mm=measured[0],
            initial_predicted_sag_mm=predicted[0],
            peak_measured_sag_mm=measured.max(),
            peak_predicted_sag_mm=predicted.max(),
        )
    else:
        # Lowest marker row, relative to the rod along the direction of travel.
        rod_y = edges[:, :, 1].mean(axis=1)
        for name, points in (("measured", truth), ("predicted", prediction)):
            lag = points[:, -7:, 1].mean(axis=1) - rod_y
            values[f"{name}_peak_lag_mm"] = lag.max()
            values[f"{name}_last_second_range_mm"] = np.ptp(lag[-31:])
        values["last_second_rmse_mm"] = rms(distances[-31:])
    return values


def trial(args, materials, key, n):
    data = json.loads(
        (args.cache / REVISION / args.task / key / f"{n}.json").read_bytes()
    )
    edges, truth, drive = recording(data, args.task)
    density, mu, lam, bend = shell_material(materials[key])
    if args.slide_mm:
        # Shift both moving pins by the same distance along the rod axis.
        edges[:, :2] += (args.slide_mm / 400) * (edges[:, 1:2] - edges[:, :1])
    material = (density, mu, lam, bend * args.bend_scale)
    shear = materials[key]["shear stiffness"] if args.measured_shear else None
    prediction = predict(
        args.binary,
        edges,
        material,
        args.cells,
        args.substeps,
        args.drag,
        args.added_mass_ratio,
        args.normal_damping_rate,
        args.membrane_damping_time,
        shear,
    )
    np.savez_compressed(
        args.out / f"{key}-{n}.npz",
        prediction=prediction,
        truth=truth,
        edges=edges,
        drive=drive,
    )
    return dict(
        task=args.task,
        fabric=key,
        trial=n,
        cells=args.cells,
        substeps=args.substeps,
        slide_mm=args.slide_mm,
        bend_scale=args.bend_scale,
        drag=args.drag,
        added_mass_ratio=args.added_mass_ratio,
        normal_damping_rate=args.normal_damping_rate,
        membrane_damping_time=args.membrane_damping_time,
        measured_shear=args.measured_shear,
        shear_modulus=mu if shear is None else shear,
        **metrics(prediction, truth, edges),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=Path("build/Release/gauge_cloth")
    )
    parser.add_argument("--task", choices=["bending", "flinging"], default="bending")
    parser.add_argument("--fabric", choices=FABRICS, action="append")
    parser.add_argument("--trials", type=int, default=25, choices=range(1, 26))
    parser.add_argument(
        "--cells", type=int, default=8, help="cells across 400 mm (multiple of 8)"
    )
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--slide-mm",
        type=float,
        default=0.0,
        help="sensitivity to moving attachment offset along the rod",
    )
    parser.add_argument(
        "--bend-scale", type=float, default=1.0, help="sensitivity to bending stiffness"
    )
    parser.add_argument(
        "--drag",
        type=float,
        default=0.0,
        help="dimensionless normal drag coefficient in still air (1.2 kg/m³)",
    )
    parser.add_argument(
        "--added-mass-ratio",
        type=float,
        default=0.0,
        help="extra normal inertia as a fraction of dry cloth mass",
    )
    parser.add_argument(
        "--normal-damping-rate",
        type=float,
        default=0.0,
        help="linear normal air damping divided by dry mass (1/s)",
    )
    parser.add_argument(
        "--membrane-damping-time",
        type=float,
        default=0.0,
        help="in-plane Kelvin-Voigt viscosity divided by stiffness (s)",
    )
    parser.add_argument(
        "--measured-shear",
        action="store_true",
        help="use recorded shear stiffness independently of the stretch stiffness",
    )
    args = parser.parse_args()
    meta = json.loads(
        (args.cache / REVISION / args.task / "metadata.json").read_bytes()
    )
    materials = meta["assets"]["textile"]["material"]
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "trials.csv").exists():
        parser.error("Choose a new output directory for this run")
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {
            (key, n): pool.submit(trial, args, materials, key, n)
            for key in args.fabric or FABRICS
            for n in trials(args.task, key, args.trials)
        }
        for (key, n), future in pending.items():
            try:
                row = future.result()
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"{key}/{n} failed: {exc}", flush=True)
                continue
            print(f"{key}/{n} {row['rmse_mm']:.3f} mm", flush=True)
            results.append(row)
    if len(results) != len(pending):
        raise SystemExit("Incomplete run, refusing to report pooled metrics")
    with (args.out / "trials.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
