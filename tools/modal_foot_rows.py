"""Run both contact budgets and the Steel friction sweep on one GPU per device."""

import gzip
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from tools.modal_cuda import CONTACT_ROWS, REMOTE, ROOT, UV, image
from tools.modal_steel import revision

app = modal.App("rapide-foot-rows")
study = ROOT / "build/foot-16k"
image = image.run_commands(
    "uv venv /opt/steel",
    "uv pip install --python /opt/steel/bin/python "
    f"'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
    "warp-lang==1.20.0 numpy==2.5.5",
).run_commands(
    # Check the cached control before copying it under the 224-row label.
    "grep -qx 'RAPIDE_GPU_CONTACT_ROWS:STRING=224' build/Release/CMakeCache.txt",
    "cp build/Release/gpu_foot_benchmark /opt/foot-224",
    "cp build/Release/test_cuda /opt/test-224",
    f"{UV} cmake -S . -B build/Release -DRAPIDE_GPU_CONTACT_ROWS=1024",
    f"{UV} cmake --build build/Release --parallel 2 --target gpu_foot_benchmark test_cuda",
    "cp build/Release/gpu_foot_benchmark /opt/foot-1024",
    "cp build/Release/test_cuda /opt/test-1024",
)
for script in ("steel_homogeneous", "steel_benchmark", "steel_feet", "steel_robots"):
    path = f"examples/newton_contacts/{script}.py"
    image = image.add_local_file(ROOT / path, f"{REMOTE}/{path}")


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=1800)
def measure():
    yield "device.txt", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
         "--format=csv"], text=True)
    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "newton.txt", revision + "\n"
    yield "binaries.txt", subprocess.check_output(
        ["sha256sum", "/opt/foot-224", "/opt/foot-1024"], text=True)
    yield "cmake.txt", "\n".join(
        line for line in Path("build/Release/CMakeCache.txt").read_text().splitlines()
        if line.startswith(("RAPIDE_GPU_CONTACT_ROWS:", "CMAKE_CUDA_ARCHITECTURES:"))) + "\n"
    for first, width in ((True, 224), (True, 1024), (False, 1024), (False, 224)):
        prefix = f"{width if first else 'repeat-' + str(width)}/16384/foot/"
        for preset in (["default", "tuned"] if first else ["tuned"]):
            name = f"rapide-{preset}"
            with tempfile.TemporaryDirectory() as tmp:
                pose = f"{name}-poses.csv"
                proc = subprocess.run([f"/opt/foot-{width}", pose, "16384", preset],
                                      cwd=tmp, capture_output=True, text=True)
                yield prefix + name + ".csv", proc.stdout
                if proc.returncode or proc.stderr:
                    yield prefix + name + ".log", f"exit={proc.returncode}\n" + proc.stderr
                if (Path(tmp) / pose).exists():
                    yield prefix + pose, (Path(tmp) / pose).read_text()
    with tempfile.TemporaryDirectory() as tmp:
        script = f"{REMOTE}/examples/newton_contacts/steel_homogeneous.py"
        proc = subprocess.run(
            ["/opt/steel/bin/python", script, "16384", "g1_feet_sweep",
             "anymal_c_feet_sweep", "h1_feet_sweep"], cwd=tmp, capture_output=True, text=True)
        if proc.returncode or "Traceback" in proc.stderr or "Traceback" in proc.stdout:
            yield "steel.log", f"exit={proc.returncode}\n" + proc.stdout + proc.stderr
        for path in Path(tmp).glob("*.csv"):
            yield "224/16384/foot/" + path.name, path.read_text()
    for width in (224, 1024):
        p = subprocess.run([f"/opt/test-{width}"], capture_output=True, text=True)
        yield f"cuda-{width}.txt", f"exit={p.returncode}\n" + p.stdout + p.stderr


def run(gpu):
    device = "H100!" if gpu == "H100" else gpu
    for name, content in measure.with_options(gpu=device).remote_gen():
        which, sep, rest = name.partition("/")
        root = study / "runs"
        out = root / which / gpu.lower() / rest if sep else root / "checks" / gpu.lower() / name
        out.parent.mkdir(parents=True, exist_ok=True)
        print(gpu, name, len(content), flush=True)
        if name.endswith("-poses.csv"):
            out.with_suffix(".csv.gz").write_bytes(gzip.compress(content.encode(), mtime=0))
        else:
            out.write_text(content)


@app.local_entrypoint()
def main(gpus: str = "L4,H100,RTX-PRO-6000"):
    if CONTACT_ROWS != 224:
        raise ValueError("Use RAPIDE_GPU_CONTACT_ROWS=224 for the control build")
    devices = gpus.split(",")
    if not set(devices) <= {"L4", "RTX-PRO-6000", "H100"} or len(set(devices)) != len(devices):
        raise ValueError("Choose L4, H100 or RTX-PRO-6000 once each")
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(run, devices))
