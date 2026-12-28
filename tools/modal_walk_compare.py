"""Run a paired, closed-loop ANYmal walk on one GPU per invocation."""
import gzip
import os
from pathlib import Path
import subprocess

import modal

from tools.modal_driven import REMOTE, ROOT, build, configure, gpu, libraries
from tools.modal_steel import revision

app = modal.App("rapide-aba-walk")
newton = "31c3d9bbfee3068c5315f74d7f3b11084db5fd22"
image = libraries.run_commands(
    "uv venv /opt/mjw",
    f"uv pip install --python /opt/mjw/bin/python 'newton[sim] @ git+https://github.com/newton-physics/newton.git@{newton}' "
    "mujoco-warp==4.1.0 warp-lang==1.20.0 numpy==2.5.5",
)
image = image.add_local_dir(ROOT / "examples/models", f"{REMOTE}/examples/models", copy=True)
for name in ("foot_ground.hpp", "foot_collision.hpp", "foot_collision.cu"):
    image = image.add_local_file(ROOT / "examples" / name, f"{REMOTE}/examples/{name}", copy=True)
for name in ("walk.cpp", "walk.cmake"):
    image = image.add_local_file(ROOT / "tools/driven" / name, f"{REMOTE}/driven/{name}", copy=True)
image = image.run_commands(
    "echo 'include(walk.cmake)' >> driven/CMakeLists.txt", configure,
    f"{build} walk_aba walk_policy",
)
for name in ("steel_robots", "steel_benchmark", "walk_compare"):
    image = image.add_local_file(ROOT / "examples/newton_contacts" / f"{name}.py",
                                 f"{REMOTE}/examples/newton_contacts/{name}.py")


@app.function(image=image, gpu=gpu, cpu=4, memory=32768, timeout=1800)
def measure(worlds: int, steps: int, engines: list[str]):
    data = {"gpu.txt": subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv"], text=True), "revisions.txt": f"steel {revision}\nnewton {newton}\n"}
    print(data["gpu.txt"], flush=True)
    for name in engines:
        cmd = ["build/Release/walk_aba"]
        if name != "aba":
            venv = "steel" if name.startswith("steel") else "mjw"
            cmd = [f"/opt/{venv}/bin/python", "examples/newton_contacts/walk_compare.py", name]
        print("Starting", name, worlds, steps, flush=True)
        result = subprocess.run([*cmd, str(worlds), str(steps)], cwd=REMOTE,
                                text=True, capture_output=True, timeout=700)
        rows, logs = [], []
        for line in result.stdout.splitlines():
            (rows if line.startswith(("step,", "sample,")) else logs).append(line.removeprefix("sample,"))
        data[name + ".csv"] = "\n".join(rows) + "\n"
        logs.extend(result.stderr.splitlines())
        logs.append(f"exit={result.returncode}")
        data[name + ".log"] = "\n".join(logs) + "\n"
        print(name, result.returncode, rows[-1:] or "-", flush=True)
        if result.returncode:
            print(result.stderr[-960:], flush=True)
    return data


@app.local_entrypoint()
def main(output_dir: str, worlds: int = 4096, steps: int = 10000,
         engines: str = "aba,mjw10,steel8,mjw100,steel12"):
    assert worlds > 0 and worlds % 8 == 0 and steps > 0 and steps % 100 == 0
    names = engines.split(",")
    if not set(names) <= {"aba", "steel8", "steel12", "mjw10", "mjw100"} or len(set(names)) != len(names):
        raise ValueError("Choose each of aba, steel8, steel12, mjw10, mjw100 at most once")
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    data = measure.remote(worlds, steps, names)
    for name, text in data.items():
        (dest / name).write_text(text)
    failed = [name for name in names if not data[name + ".log"].rstrip().endswith("exit=0")]
    if failed:
        raise RuntimeError(f"Check the logs in {dest} for {failed}")


@app.function(image=image, gpu=gpu, cpu=4, memory=32768, timeout=1800)
def diagnose():
    result = {
        "gpu.txt": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"]
        ),
        "cpu.txt": subprocess.check_output(["lscpu"]),
    }
    # Repeat ABA on each side of the competitors to detect time/order effects.
    jobs = [("profile", e) for e in ("aba1", "steel8", "aba2", "mjw100", "aba3")]
    jobs += [("geometry", e) for e in ("aba", "steel8", "steel12", "steel64", "mjw100")]
    for mode, name in jobs:
        cmd = ["build/Release/walk_aba"]
        if not name.startswith("aba"):
            venv = "steel" if name.startswith("steel") else "mjw"
            cmd = [f"/opt/{venv}/bin/python", "examples/newton_contacts/walk_compare.py", name]
        sizes = ["4096", "2000"] if mode == "profile" else ["8", "10000"]
        print("Starting", mode, name, flush=True)
        run = subprocess.run(cmd + sizes, env={**os.environ, "WALK_" + mode.upper(): "1"},
                             cwd=REMOTE, text=True, capture_output=True, timeout=700)
        data = run.stdout + "\n" + run.stderr + f"\nexit={run.returncode}\n"
        result[f"{mode}-{name}.log.gz"] = gzip.compress(data.encode(), mtime=0)
        print(name, run.returncode, run.stdout[-190:], flush=True)
        if run.returncode:
            print(run.stderr[-700:], flush=True)
    return result


@app.local_entrypoint()
def audit(output_dir: str = "build/walk-audit"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = diagnose.remote()
    for name, blob in data.items():
        (out / name).write_bytes(blob)
    for name, blob in data.items():
        if name.endswith(".log.gz") and not gzip.decompress(blob).rstrip().endswith(b"exit=0"):
            raise RuntimeError(f"Check {out / name}")
