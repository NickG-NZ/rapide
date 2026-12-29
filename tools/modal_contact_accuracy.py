"""Run timing and accuracy separately on the same model revisions."""
import os
from pathlib import Path
import subprocess

import modal

from tools.modal_device_control import ROOT, REMOTE, image, bench as timing_image, python, newton, revision

app = modal.App("rapide-contact-accuracy")
out = ROOT / ".notes/validation/contact-accuracy"
order = "steel8,aba32,mjw100,aba,steel32,aba64,mjw10"


@app.function(image=timing_image, gpu="RTX-PRO-6000", cpu=4, memory=32768, timeout=1800)
def timed():
    from tools.modal_device_control import measure
    return measure.local(order.split(","), 4096, 10000)


@app.local_entrypoint()
def time_walks():
    data = timed.remote()
    dest = out / "rtx"
    dest.mkdir(parents=True, exist_ok=True)
    for name, contents in data.items():
        (dest / name).write_text(contents)
    if any(not data[name + ".log"].endswith("exit=0\n") for name in order.split(",")):
        raise RuntimeError("Incomplete walks. Inspect the logs.")


bench = image.add_local_file(ROOT / "tools/driven/contact_probe.cpp",
                             f"{REMOTE}/contact_probe.cpp", copy=True).run_commands(
    """printf '%s\\n' \
    'add_executable(contact_probe contact_probe.cpp examples/foot_collision.cu)' \
    'target_link_libraries(contact_probe PRIVATE rapide_cuda CUDA::cudart)' \
    'set_target_properties(contact_probe PROPERTIES CUDA_STANDARD 20)' >> CMakeLists.txt""",
    "uv run --no-sync cmake --build build/Release --parallel 2 --target contact_probe",
)
for name in ("device_walk", "contact_accuracy"):
    bench = bench.add_local_file(ROOT / f"tools/driven/{name}.py", f"{REMOTE}/{name}.py")
for name in ("steel_robots", "steel_benchmark", "walk_compare"):
    bench = bench.add_local_file(ROOT / f"examples/newton_contacts/{name}.py",
                                 f"{REMOTE}/examples/newton_contacts/{name}.py")


@app.function(image=bench, gpu="RTX-PRO-6000", cpu=4, memory=32768, timeout=1800)
def replay(names: list[str], cases: str):
    data = {"gpu.txt": subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv"]), "revisions.txt": f"steel {revision}\nnewton {newton}\n".encode()}
    for engine in names:
        path = "build/Release/python:python:examples/newton_contacts"
        if not engine.startswith("aba"):
            path += ":/opt/steel" if engine.startswith("steel") else ":/opt/mjw"
        print("Starting", engine, cases, flush=True)
        p = subprocess.run([python, "contact_accuracy.py", engine, cases],
                           env=dict(os.environ, PYTHONPATH=path), text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=500)
        lines = [s.rstrip() for s in p.stdout.splitlines()]
        label = cases.replace(",", "-")
        data[f"{engine}-{label}.log"] = ("\n".join(lines) + f"\nexit={p.returncode}\n").encode()
        for case in cases.split(","):
            file = Path(f"{engine}-{case}.npz")
            if not file.exists() and p.returncode:
                continue
            data[file.name] = file.read_bytes()
        print(engine, p.returncode, p.stdout[-1050:], flush=True)
    return data


@app.local_entrypoint()
def run(engines: str = order, cases: str = "sphere,block,robot,walk"):
    names = engines.split(",")
    if len(set(names)) != len(names) or not set(names) <= set(order.split(",")) or not set(cases.split(",")) <= {
            "sphere", "block", "robot", "walk"}:
        raise ValueError("Unknown engine or case")
    data = replay.remote(names, cases)
    dest = out / "replay"
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        (dest / name).write_bytes(content)
    if any(not v.endswith(b"exit=0\n") for k, v in data.items() if k.endswith(".log")):
        raise RuntimeError("Incomplete replay. Inspect logs.")
