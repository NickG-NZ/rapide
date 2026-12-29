"""Reproduce the contact solver ablation on isolated CUDA builds."""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from tools.modal_cuda import ROOT, REMOTE, UV, source_image

study = ROOT / ".notes/validation/contact-newton"
app = modal.App("rapide-contact-ablation")
base = source_image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
    "-DRAPIDE_GPU_CONTACT_ROWS=224 '-DCMAKE_CUDA_ARCHITECTURES=90;120'",
    f"{UV} cmake --build build/Release --parallel 4 --target gpu_foot_benchmark",
)

instrumented = base.add_local_file(
    study / "instrument.py", f"{REMOTE}/instrument.py", copy=True
).run_commands(
    "python instrument.py",
    ".venv/bin/cmake --build build/Release --parallel 4 --target rapide_cuda",
)

image = instrumented.add_local_file(
    study / "bench.cpp", f"{REMOTE}/examples/gpu_foot_benchmark.cpp", copy=True
).run_commands(
    "touch examples/gpu_foot_benchmark.cpp",
    ".venv/bin/cmake --build build/Release --parallel 2 --target gpu_foot_benchmark",
)


@app.function(image=image, gpu="RTX-PRO-6000", cpu=4, memory=24576,
              timeout=1200, single_use_containers=True)
def measure(phases: str):
    import tempfile

    exe = f"{REMOTE}/build/Release/gpu_foot_benchmark"
    yield "device.txt", subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit",
        "--format=csv"], text=True) + subprocess.check_output(["sha256sum", exe], text=True)
    for phase in phases.split(","):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run([exe, phase], text=True, capture_output=True, cwd=tmp,
                                  timeout=750)
            yield f"{phase}/run.log", f"exit={proc.returncode}\n" + proc.stdout + proc.stderr
            for file in sorted(Path(tmp).glob("*.csv")):
                if file.stat().st_size and len(file.read_text().splitlines()) > 1:
                    yield f"{phase}/{file.name}", file.read_text()
            proc.check_returncode()


@app.local_entrypoint()
def main(gpus: str = "H100,RTX-PRO-6000", phases: str = "stress,frozen,live",
         allocations: int = 2, out: str = "replay/runs"):
    assert set(phases.split(",")) <= {"smoke", "stress", "frozen", "live", "deployed", "audit", "tight", "touchdown"}
    assert set(gpus.split(",")) <= {"H100", "RTX-PRO-6000"}
    assert allocations in (1, 2)

    def run(task):
        gpu, idx = task
        device = "H100!" if gpu == "H100" else gpu
        root = study / out / f"{gpu.lower()}-{idx}"
        for name, text in measure.with_options(gpu=device).remote_gen(phases):
            if name == "device.txt":
                for phase in phases.split(","):
                    target = root / phase / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text)
                print(root.name, name, text[:190], flush=True)
                continue
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(root.name, name, len(text), text[:190] if name.endswith(("txt", "log")) else "", flush=True)

    tasks = [(g, i) for i in range(1, allocations+1) for g in gpus.split(",")]
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        list(executor.map(run, tasks))
