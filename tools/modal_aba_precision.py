"""Validate and compare the two CUDA articulated precisions on one allocation."""
import gzip
import os
from pathlib import Path
import subprocess

import modal

from tools.modal_device_control import ROOT, REMOTE, bench, image, python

app = modal.App("rapide-aba-precision")
out = ROOT / ".notes/validation/aba-precision"


@app.function(image=image, gpu="H100!", cpu=4, memory=16384, timeout=900)
def validate():
    logs = []
    for command in (["build/Release/test_articulated"], ["build/Release/test_cuda"],
                    [python, "python/test_controller.py", "-v"]):
        p = subprocess.run(command, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH="build/Release/python"))
        logs.append(f"{' '.join(command)}\n{p.stdout}{p.stderr}exit={p.returncode}")
        print(logs[-1][-2600:], flush=True)
        p.check_returncode()
    return "\n".join(logs)


@app.local_entrypoint()
def test():
    log = validate.remote()
    out.mkdir(parents=True, exist_ok=True)
    (out / "tests.log").write_text("\n".join(line.rstrip() for line in log.splitlines()) + "\n")


# Reuse the same native library, build the existing drive harness alongside it.
benchmark = (
    image.add_local_file(ROOT / "tools/driven/run.cpp", f"{REMOTE}/run.cpp", copy=True)
    .run_commands(
        """printf '%s\\n' \
        'add_executable(precision_hold run.cpp examples/foot_collision.cu)' \
        'target_compile_definitions(precision_hold PRIVATE ENGINE_aba)' \
        'target_link_libraries(precision_hold PRIVATE rapide_cuda CUDA::cudart)' \
        'set_target_properties(precision_hold PROPERTIES CUDA_STANDARD 20)' >> CMakeLists.txt""",
        "uv run --no-sync cmake --build build/Release --parallel 2 --target precision_hold",
    )
    .add_local_file(ROOT / "tools/driven/device_walk.py", f"{REMOTE}/device_walk.py")
)


@app.function(image=benchmark, gpu="H100!", cpu=4, memory=16384, timeout=1100)
def measure():
    data = {"gpu.txt": subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv"], text=True)}
    print(data["gpu.txt"], flush=True)
    cases = (("fp64", "1e-8"), ("fp32", "1e-5"), ("fp64", "1e-5"),
             ("fp32", "1e-8"), ("fp64", "1e-4"), ("fp32", "1e-4"))
    for precision, tol in cases:
        tag = f"{precision}-{tol}"
        poses = f"{tag}-poses.csv"
        holds = subprocess.run(["build/Release/precision_hold", "4096", "50", poses,
                                precision, tol], capture_output=True, text=True)
        holds.check_returncode()
        data[tag + "-holds.csv"] = holds.stdout
        data[poses] = Path(poses).read_text()
        print(tag, "holds", holds.stdout.count(",ok"), "of 8", flush=True)
        run = (f"from device_walk import run; run('aba', 4096, 10000, "
               f"precision='{precision}', tolerance={tol})")
        p = subprocess.run([python, "-c", run], env=dict(os.environ,
                           PYTHONPATH="build/Release/python:python"),
                           text=True, capture_output=True, timeout=150)
        rows, logs = [], []
        for line in p.stdout.splitlines():
            (rows if line.startswith(("step,", "sample,")) else logs).append(line.removeprefix("sample,"))
        data[tag + ".csv"] = "\n".join(rows) + "\n"
        logs.extend((holds.stderr + p.stderr).splitlines())
        logs.append(f"exit={p.returncode}")
        data[tag + ".log"] = "\n".join(line.rstrip() for line in logs) + "\n"
        print(tag, "walk", p.returncode, rows[-1:] or "-", p.stderr[-440:], flush=True)
    return data


@app.local_entrypoint()
def run(gpu: str):
    hardware = {"h100": "H100!", "rtx": "RTX-PRO-6000"}[gpu]
    data = measure.with_options(gpu=hardware).remote()
    dest = out / gpu
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in data.items():
        if name.endswith("-poses.csv"):
            (dest / (name + ".gz")).write_bytes(gzip.compress(value.encode(), mtime=0))
        else:
            (dest / name).write_text(value)


@app.function(image=image, gpu="H100!", timeout=300)
def probe_hold():
    src = """
import torch
import rapide_cuda as rp
m, feet = rp.anymal_c()
drives=[rp.Drive(j, kp=150, kd=5, armature=.06) for j in range(12)]
for prec in ['fp64', 'fp32']:
    for tol in [1e-8,1e-5,1e-4]:
        sim = rp.Batch(m, 17, drives, spheres=feet, precision=prec, tolerance=tol)
        target = sim.observe().joint_pos + .01
        for i in range(20):
            before = sim.observe()
            try:
                sim.step(target)
            except RuntimeError as err:
                assert all(torch.equal(a,b) for a,b in zip(before,sim.observe()))
                print(prec,tol,'rejected at',i+1,'rollback ok',err)
                break
        else:
            print(prec,tol,'ok')
            if prec == 'fp64' and tol == 1e-8:
                reference = sim.observe()
            if 'reference' in globals():
                print('max diff',[(a-b).abs().max().item() for a,b in zip(reference,sim.observe())])
"""
    return subprocess.check_output([python, "-c", src], text=True,
                                   env=dict(os.environ, PYTHONPATH="build/Release/python"))


@app.local_entrypoint()
def probe():
    log = probe_hold.remote()
    print(log)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.log").write_text(log)


@app.function(image=bench, gpu="RTX-PRO-6000", cpu=4, memory=32768, timeout=1200)
def compare():
    from tools.modal_device_control import measure as walk
    return walk.local(["aba64", "steel8", "aba32", "mjw100"], 4096, 10000)


@app.local_entrypoint()
def paired():
    data = compare.remote()
    dest = out / "paired/rtx"
    dest.mkdir(parents=True, exist_ok=True)
    for name, value in data.items():
        (dest / name).write_text(value)
    if any(not v.endswith("exit=0\n") for k, v in data.items() if k.endswith(".log")):
        raise RuntimeError("Incomplete walk. Inspect the paired logs.")
