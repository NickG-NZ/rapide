"""Check ablation invariants and summarize frozen replay timings (stdlib)."""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent


def read(path):
    with path.open() as data:
        return list(csv.DictReader(data))


def write(file, rows):
    if not rows:
        return
    with (output / file).open("w") as data:
        out = csv.DictWriter(data, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def key(r):
    return r["case"], int(r["k"]), float(r["rho"]), r["arm"]


def collect(run):
    result = []
    for f in sorted(run.glob("*/results.csv")):
        timing = defaultdict(list)
        for r in read(f.with_name("trials.csv")):
            timing[key(r)].append(float(r["ms"]))
        reports = read(f)
        tagged = {}
        for r in reports:
            if int(r["profile"]):
                continue
            case, k, rho, arm = key(r)
            ms = timing.pop(key(r))
            assert len(ms) == 6
            assert float(r["max_accepted_error"]) <= 1e-8
            assert int(r["with_contacts"]) <= int(r["n"])
            if arm in ("full", "reduced", "admm"):
                assert int(r["attempts"]) == 0
            if arm == "newton":
                assert not int(r["it"])
                # Empty systems count a zero-size factor call only.
                assert int(r["factors"]) == int(r["n"])-int(r["with_contacts"])
                assert int(r["attempts"]) >= int(r["with_contacts"])
            assert int(r["reduced"]) == (0 if arm == "full" else int(r["n"]))
            if arm in ("admm", "newton", "hybrid"):
                assert tagged.setdefault((case, k, rho), r["input_tag"]) == r["input_tag"]
            result.append(dict(run=run.name, case=case, k=k, rho=rho, arm=arm,
                               worlds=r["n"], failed=r["failed"], peak_it=r["peak_it"],
                               attempts=r["attempts"], evals=r["evals"],
                               median_ms=round(st.median(ms), 7), worst_ms=max(ms)))
        assert not timing
    return result


def summarize(rows):
    grouped = defaultdict(dict)
    for r in rows:
        grouped[(r["run"],r["case"],r["k"],r["rho"])][r["arm"]] = r
    ratios = []
    for (run, case, k, rho), arms in grouped.items():
        for a,b in (("admm","hybrid"),("newton","hybrid"),("full","reduced")):
            if a not in arms:
                continue
            x,y = arms[a],arms[b]
            ok = not (int(x["failed"]) or int(y["failed"]))
            ratios.append(dict(run=run,case=case,k=k,rho=rho,baseline=a,variant=b,
                               baseline_failed=x["failed"],variant_failed=y["failed"],
                               baseline_ms=x["median_ms"],variant_ms=y["median_ms"],
                               speedup=round(x["median_ms"]/y["median_ms"],5) if ok else "",
                               saved_ms=round(x["median_ms"]-y["median_ms"],7) if ok else ""))
    return ratios


def live_pairs(run):
    rows = []
    for f in sorted(run.glob("*/live.csv")):
        arms = defaultdict(list)
        for r in read(f):
            arms[(r["case"],float(r["rho"]),r["arm"])].append(r)

        def trial_set(case, rho, arm):
            series = arms[(case, rho, arm)]
            grid = case == "h1_grid"
            steps = 200 if grid else 50
            assert [int(r["trial"]) for r in series] == list(range(len(series)))
            assert not any(int(r["refused"]) for r in series[:-1])
            if not int(series[-1]["refused"]):
                assert len(series) == (1 if grid else 3)
            ok = all(int(r["geometry_ok"]) and int(r["completed"]) == steps and
                     not int(r["refused"]) for r in series)
            return (round(st.median(float(r["wall_ms"]) for r in series), 7) if ok else "",
                    min(int(r["completed"]) for r in series),
                    max(float(r["worst_step_ms"]) for r in series))

        for case, rho, arm in sorted(arms):
            if arm in ("hybrid", "live_reduced"):
                continue
            other = "live_reduced" if arm == "live_full" else "hybrid"
            a, ka, wa = trial_set(case, rho, arm)
            b, kb, wb = trial_set(case, rho, other)
            rows.append(dict(run=run.name, case=case, rho=rho, baseline=arm, variant=other,
                             baseline_steps=ka, variant_steps=kb, baseline_ms=a, variant_ms=b,
                             baseline_worst_step_ms=wa, variant_worst_step_ms=wb,
                             speedup=round(a/b, 5) if a and b else ""))
    return rows


def check_audit(run):
    for f in sorted(run.glob("*/audit.csv")):
        tol = 1e-10 if f.parent.name == "tight" else 1e-8
        seen = {}
        for r in read(f):
            step = r["k"], r["rho"]
            shared = r["tag"], r["world"], r["body"], r["dv"]
            assert seen.setdefault(step, shared) == shared
            for field in ("joint_error", "momentum_error", "report_error"):
                assert float(r[field]) <= tol
        assert len(seen) == (1 if tol == 1e-10 else 3)
        for r in read(f.with_name("points.csv")):
            for field in ("feasibility", "pn_vn", "disk_error"):
                assert float(r[field]) <= tol, (f, r)


def summarize_work(runs):
    groups = defaultdict(list)
    for run in runs:
        for f in sorted(run.glob("*/results.csv")):
            gpu = run.name.rsplit("-", 1)[0]
            for r in read(f):
                if not int(r["profile"]):
                    groups[gpu, r["case"].split("_")[-1], r["arm"]].append(r)
    rows = []
    for (gpu, case, arm), chunk in sorted(groups.items()):
        row = dict(gpu=gpu, case=case, arm=arm, batches=len(chunk),
                   refused_batches=sum(bool(int(r["failed"])) for r in chunk))
        for field in ("n","failed","it","attempts","evals","successes","corrected",
                      "factors","penalty_changes"):
            row[field] = sum(int(r[field]) for r in chunk)
        for field in ("peak_it","peak_eval","bytes"):
            row[field] = max(int(r[field]) for r in chunk)
        row["max_accepted_error"] = max(float(r["max_accepted_error"]) for r in chunk)
        rows.append(row)
    return rows


def table(rows, live=False):
    groups = defaultdict(list)
    for r in rows:
        gpu = r["run"].rsplit("-", 1)[0]
        case = r["case"].split("_")[-1]
        category = case if case in ("grid", "slide") else "ordinary"
        groups[gpu, category, r["baseline"], r["variant"]].append(r)
    for (gpu, category, baseline, variant), group in sorted(groups.items()):
        ratios = [r["speedup"] for r in group if r["speedup"] != ""]
        def count(arm):
            if live:
                return sum(r[arm+"_ms"] != "" for r in group)
            return sum(int(r[arm+"_failed"]) == 0 for r in group)
        yield dict(gpu=gpu, experiment="live" if live else "snapshot", category=category,
                   baseline=baseline, variant=variant, pairs=len(group),
                   baseline_pass=count("baseline"), variant_pass=count("variant"),
                   paired_pass=len(ratios), speedup=round(st.geometric_mean(ratios), 5)
                   if ratios else "")


def check_set(runs):
    # Detect partial downloads before printing publication aggregates.
    assert len(runs) == 4
    for phase in ("frozen", "stress", "touchdown", "live", "deployed", "audit", "tight"):
        ids = set()
        binaries = set()
        for run in runs:
            if phase in ("audit", "tight") and run.name.endswith("-2"):
                continue
            path = run / phase
            assert (path / "run.log").read_text().startswith("exit=0\n")
            assert not (path / "reference.csv").exists()
            info = (path / "device.txt").read_text().splitlines()
            uuid = info[1].split(",")[1].strip()
            assert uuid not in ids, (phase, uuid)
            ids.add(uuid)
            binaries.add(info[2].split()[0])
            if phase in ("frozen", "stress", "touchdown"):
                reports = read(path / "results.csv")
                n = {"frozen":60, "stress":54, "touchdown":30}[phase]
                assert len(reports) == 2*n
                for r, p in zip(reports[:n], reports[n:]):
                    assert key(r) == key(p) and (r["profile"], p["profile"]) == ("0", "1")
                    assert all(r[k] == p[k] for k in ("failed","it","attempts","evals","factors"))
            elif phase in ("live","deployed"):
                data = read(path / "live.csv")
                assert len({(r["case"],r["rho"],r["arm"]) for r in data}) == (
                    42 if phase == "live" else 12)
            else:
                checks = read(path / "audit.csv")
                assert len(checks) == (6 if phase == "audit" else 2)
                assert len(read(path / "points.csv")) == len(checks)*8
                if phase == "tight":
                    reference = read(run / "audit" / "audit.csv")[0]
                    for r in checks:
                        assert r["world"] == reference["world"] and r["tag"] == reference["tag"]
                        targets = [x for x in read(path / "refusals.csv")
                                   if x["world"] == r["world"] and x["arm"] == r["arm"]]
                        assert len(targets) == 1 and targets[0]["status"] == "0"
                        assert targets[0]["tag"] == r["tag"]
        assert len(binaries) == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=root, help="directory containing runs/")
    output = parser.parse_args().directory
    runs = sorted((output / "runs").glob("*-*"))
    check_set(runs)
    tests = [row for run in runs for row in collect(run)]
    for run in runs:
        check_audit(run)
    live = [row for run in runs for row in live_pairs(run)]
    write("live-ratios.csv", live)
    write("work.csv", summarize_work(runs))
    write("summary.csv", tests)
    ratios = summarize(tests)
    write("ratios.csv", ratios)
    write("comparisons.csv", [*table(ratios), *table(live, True)])
    stats = defaultdict(list)
    for r in ratios:
        gpu = r["run"].rsplit("-",1)[0]
        case = r["case"].split("_")[-1]
        stats[(gpu,case,r["baseline"])].append(r)
    for key_, parts in sorted(stats.items()):
        wins = [r["speedup"] for r in parts if r["speedup"] != ""]
        print(*key_, "pairs",len(parts),"accepted",len(wins),"geo",
              round(st.geometric_mean(wins),3) if wins else "--",
              "failed baseline/variant",
              sum(bool(int(r["baseline_failed"])) for r in parts),
              sum(bool(int(r["variant_failed"])) for r in parts))
