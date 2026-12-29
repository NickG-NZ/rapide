"""Reduce six tests from saved measurements. No simulator or GPU required."""
import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_walk import summarize
from contact_accuracy import DT, G, HEIGHT, MU, rotate
from contact_reference import observed_gaps, reference

ENGINES = ("aba", "aba64", "aba32", "steel8", "steel32", "mjw10", "mjw100")


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sphere(state):
    assert state.shape == (401, 2, 1, 13)
    assert np.isfinite(state).all()
    z, v = state[:, :, 0, 2], state[:, :, 0, 9]
    # Unit mass, observed ground reaction averaged over the last 100 ms.
    force = np.diff(v[:, 0])/DT + G
    # At t=200 ms an ideal inelastic landing transfers m*g*t. Integrate
    # from release, then remove the weight carried after nominal touchdown.
    np.testing.assert_allclose(z[0], [.125, .125 + .5 * G * .2**2], atol=1e-7)
    np.testing.assert_allclose(v[150, 1], -.15 * G, atol=5e-6)
    impulse = v[:, 1] - v[0, 1] + G*.2
    return dict(rest_depth_mm=1000*max(0., .125-z[-1, 0]),
                support_N=force[-100:].mean(), support_rms_error_N=np.sqrt(np.mean((force[-100:]-G)**2)),
                impact_5ms_Ns=impulse[205], impact_200ms_Ns=impulse[400],
                impact_error_5ms_Ns=abs(impulse[205] - G*.2),
                impact_error_200ms_Ns=abs(impulse[400] - G*.2),
                drop_depth_mm=1000*max(0., .125-z[:, 1].min()))


def block(engine, s, rows, detail):
    assert s.shape == (501, 22, 1, 13)
    assert np.isfinite(s[:, 0]).all()
    v0 = rows[0, 1]
    # At 1 ms the ideal trajectory stops after exactly 200 updates.
    analytic = v0**2/(2*MU*G)
    discrete = np.maximum(v0 - MU*G*DT*np.arange(1, 501), 0).sum()*DT
    dist = s[-1, 0, 0, 0] - s[0, 0, 0, 0]
    assert abs(s[-1, 0, 0, 7]) < 1e-4
    angles = np.degrees(np.arctan2(rows[1:, 3], G-rows[1:, 4]))
    assert np.all(np.diff(angles) > 0)
    vx = s[:, 1:, 0, 7]
    late = vx[251:].mean(axis=0)
    acceleration = (vx[-1] - vx[250])/.25
    for i, angle in enumerate(angles):
        valid = np.isfinite(s[:, i+1]).all(axis=(1, 2))
        assert np.all(np.diff(valid.astype(int)) <= 0)
        assert valid[0] and np.isnan(s[~valid, i+1]).all()
        accel = max(rows[i+1, 3] - MU*(G-rows[i+1, 4]), 0.)
        detail.append(dict(engine=engine, angle_deg=round(angle, 4),
                           status="ok" if valid.all() else "rejected",
                           steps=valid.sum()-1, late_vx_m_s=late[i],
                           late_accel_m_s2=acceleration[i], predicted_m_s2=accel))
    # Report the measured bracket. Do not interpolate over a rejected angle.
    def bracket(cutoff):
        below = angles[np.abs(late) <= cutoff]
        above = angles[np.abs(late) > cutoff]
        assert len(below) and len(above) and below.max() < above.min()
        return round(below.max(), 4), round(above.min(), 4)
    lo, hi = bracket(.001)
    return dict(stop_mm=1000*dist, stop_error_mm=1000*abs(dist-analytic),
                stop_discrete_error_mm=1000*abs(dist-discrete),
                incline_lo_deg=lo, incline_hi_deg=hi,
                lo_0p5mm_s=bracket(.0005)[0], hi_0p5mm_s=bracket(.0005)[1],
                lo_2mm_s=bracket(.002)[0], hi_2mm_s=bracket(.002)[1],
                incline_rejected=np.isnan(late).sum())


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return np.sqrt(np.mean(norm(x)**2))


def robot(engine, s, rows, feet, exact, detail):
    assert s.shape == (2, 8, 13, 13)
    assert np.isfinite(s).all()
    mass, pos, R, vel, impulse = exact
    expected_pos = pos + (rows[:, 0, None, None]-HEIGHT)*[0, 0, 1]
    start_error = norm(s[0, :, :, :3]-expected_pos)
    assert start_error.max() < 2e-7
    frames = rotate(s[0, :, :, None, 3:7], np.eye(3))
    assert np.max(abs(frames-R.swapaxes(-1, -2))) < 1e-6
    assert np.max(abs(s[0, :, :, 10:])) < 1e-7
    change = s[1, :, :, 7:10] - s[0, :, :, 7:10] + [0, 0, G*DT]
    net = (change * mass[:, None]).sum(axis=1)
    dv, dw = np.split(s[1, :, :, 7:] - vel, 2, axis=2)
    # Sensitivity only. Change just the normal bias, keeping the independently
    # assembled inertia and Jacobians. The primary target is shared by all.
    gaps = observed_gaps(s[0], feet)
    gap_shift = abs(gaps - (rows[:, 0, None] - HEIGHT)).max()
    assert gap_shift < 2e-7
    _, _, _, adjusted_v, adjusted_p = reference(rows, gaps)
    assert norm(net[-1]) < 1e-4 and norm(impulse[-1]) < 1e-10
    for i, (z, vx, vz, _, _) in enumerate(rows):
        detail.append(dict(engine=engine, world=i, gap_mm=round((z-HEIGHT)*1000, 5),
                           vx=vx, vz=vz, start_max_m=start_error[i].max(),
                           dv_rms_m_s=rms(dv[i]), dw_rms_rad_s=rms(dw[i]),
                           impulse_error_Ns=norm(net[i]-impulse[i]),
                           **{f"{kind}_{axis}_Ns": vector[j] for kind, vector in
                              [("measured", net[i]), ("reference", impulse[i])]
                              for j, axis in enumerate("xyz")}))
    return dict(dv_rms_m_s=rms(dv), dw_rms_rad_s=rms(dw), impulse_rms_Ns=rms(net-impulse),
                dv_touch_m_s=rms(dv[:6]), impulse_touch_Ns=rms((net-impulse)[:6]),
                max_gap_shift_m=gap_shift,
                dv_adjusted_m_s=rms(s[1, :, :, 7:10]-adjusted_v[:, :, :3]),
                impulse_adjusted_Ns=rms(net-adjusted_p))


def walk(data):
    gap, slip = data["gap"][1:].astype(float), data["slip"][1:].astype(float)
    assert gap.shape == slip.shape == (10000, 8, 4)
    assert np.isfinite(gap).all() and np.isfinite(slip).all()
    ground = np.diff(data["momentum"], axis=0)/(DT*G*data["mass"]) + [0, 0, 1]
    assert ground.shape == (10000, 8, 3) and np.isfinite(ground).all()
    depth = np.maximum(-gap.min(axis=-1), 0.)*1000
    close = gap <= .0001
    # Keep transitions in the primary measure. Also test sustained contact.
    interior = close[1:-1] & close[2:] & close[:-2]
    return dict(travel_m=data["travel"].mean(), peak_mm=depth.max(),
                p99_mm=np.quantile(depth, .99), mean_mm=depth.mean(),
                over_0p1mm=(depth > .1).mean(), near_samples=close.sum(),
                mean_slip_mm_s=1000*slip[close].mean(), p95_slip_mm_s=1000*np.quantile(slip[close], .95),
                interior_slip_mm_s=1000*slip[1:-1][interior].mean(),
                wider_slip_mm_s=1000*slip[gap <= .0005].mean(),
                vertical_mean_bw=ground[..., 2].mean(),
                vertical_p99_bw=np.quantile(ground[..., 2], .99),
                vertical_peak_bw=ground[..., 2].max(),
                horizontal_rms_bw=rms(ground[..., :2]))


def analyze(root):
    replay = root / "replay"
    assert (root/"rtx/revisions.txt").read_bytes() == (replay/"revisions.txt").read_bytes()
    assert int((root/"rtx/worlds.txt").read_text()) == 4096
    summarize(root, devices=["rtx"], engines=ENGINES)
    with (root / "summary.csv").open() as f:
        speeds = {r["engine"]: float(r["combined_rate"])/1e6
                  for r in csv.DictReader(f) if r["start"] == "500" and r["peak_fallen"] == "0"}
    results, inclines, steps = [], [], []
    shared = {}
    for engine in ENGINES:
        log = (replay / f"{engine}-sphere-block-robot-walk.log").read_text()
        if not log.rstrip().endswith("exit=0"):
            raise ValueError(f"Replay incomplete for {engine}")
        row = dict(engine=engine, combined_M_s=speeds[engine])
        for case in ("sphere", "block", "robot", "walk"):
            with np.load(replay / f"{engine}-{case}.npz") as data:
                if case == "walk":
                    row.update(walk(data))
                    continue
                for key in ("rows", "inertia", "feet"):
                    np.testing.assert_array_equal(data[key], shared.setdefault((case, key), data[key]))
                s = data["state"].astype(float)
                if case == "sphere":
                    row.update(sphere(s))
                elif case == "block":
                    row.update(block(engine, s, data["rows"], inclines))
                else:
                    if not results:
                        exact = reference(data["rows"])
                    row.update(robot(engine, s, data["rows"], data["feet"], exact, steps))
        assert row["incline_rejected"] == log.count("Rejected load")
        results.append(row)
    write(root / "inclines.csv", inclines)
    write(root / "one-step.csv", steps)
    write(root / "accuracy.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
