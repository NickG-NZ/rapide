"""Fast Modal runner for MatrixFree CUDA validation and benchmarks."""

import json
import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/workspace/rapide"
UV = "uv run --locked --only-group build"

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

app = modal.App("rapide-matrix-free")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("g++", "git", "ca-certificates")
    .uv_pip_install("uv==0.9.7")
    .env({"UV_DEFAULT_INDEX": "https://pypi.org/simple"})
    .workdir(REMOTE)
)

for name in ("pyproject.toml", "uv.lock", ".python-version"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
image = image.run_commands("uv sync --locked --only-group build")
for name in ("conanfile.py", "conan.lock"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
image = image.add_local_dir(
    ROOT / "conan/profiles", f"{REMOTE}/conan/profiles", copy=True
).run_commands(
    f"{UV} conan profile detect --force",
    f"{UV} conan install . -pr:h=conan/profiles/release -pr:b=default "
    "-o '&:with_coal=False' -o '&:with_tests=True' --build=missing",
)
for name in ("CMakeLists.txt", "tools/gauge/replay.cpp"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
for directory in ("rapide", "examples", "test"):
    image = image.add_local_dir(
        ROOT / directory,
        f"{REMOTE}/{directory}",
        copy=True,
        ignore=lambda p: "__pycache__" in p.parts
        or p.suffix == ".pyc"
        or "newton_contacts" in p.parts,
    )
image = image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
    "'-DCMAKE_CUDA_ARCHITECTURES=80;89;90;120'",
    f"{UV} cmake --build build/Release --parallel 4 "
    "--target test_gpu_packing test_cuda test_robot_models gpu_matrix_free_benchmark",
)


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=1800)
def run_suite(
    run_tests: bool = True,
    run_bench: bool = False,
    worlds: int = 4096,
    steps: int = 50,
    mode: str = "all",
) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    commands: dict[str, list[str]] = {
        "gpu.txt": ["nvidia-smi"],
        "device.txt": [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
            "--format=csv",
        ],
    }
    if run_tests:
        commands["packing.txt"] = [f"{REMOTE}/build/Release/test_gpu_packing"]
        commands["ctest.txt"] = [
            "uv",
            "run",
            "--locked",
            "--only-group",
            "build",
            "ctest",
            "--test-dir",
            f"{REMOTE}/build/Release",
            "-L",
            "cuda",
            "--output-on-failure",
            "-V",
        ]
        # Direct invocation ensures exit 77 (skip) fails the run.
        commands["cuda.txt"] = [f"{REMOTE}/build/Release/test_cuda"]
    if run_bench:
        commands["benchmark.csv"] = [
            f"{REMOTE}/build/Release/gpu_matrix_free_benchmark",
            str(worlds),
            str(steps),
            mode,
        ]
    for name, cmd in commands.items():
        print(f"=== {name} (running) ===", flush=True)
        lines: list[str] = []
        with subprocess.Popen(
            cmd,
            cwd=REMOTE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                lines.append(line)
            rc = proc.wait(timeout=1500)
        print(f"=== {name} (rc={rc}) ===", flush=True)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd, "".join(lines))
        artifacts[name] = "".join(lines)
    return artifacts


@app.local_entrypoint()
def main(
    gpu: str = "L4",
    output_dir: str = "build/modal-mf",
    tests: bool = True,
    bench: bool = False,
    worlds: int = 4096,
    steps: int = 50,
    mode: str = "all",
):
    if gpu not in ("L4", "A100", "H100", "RTX-PRO-6000"):
        raise ValueError("Supported GPUs: L4, A100, H100, RTX-PRO-6000")
    request = "H100!" if gpu == "H100" else gpu
    artifacts = run_suite.with_options(gpu=request).remote(
        run_tests=tests, run_bench=bench, worlds=worlds, steps=steps, mode=mode
    )
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (dest / name).write_text(content)
    (dest / "result.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "gpu": gpu,
                "tests": tests,
                "bench": bench,
                "worlds": worlds,
                "steps": steps,
                "mode": mode,
                "artifacts": list(artifacts),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved results to {dest.resolve()}")
