"""Run the L4 solver comparison with modal run -m tools.modal_articulated."""

from pathlib import Path
import subprocess

import modal

from tools.modal_cuda import REMOTE, UV, source_image


app = modal.App("rapide-aba-pgs")
image = source_image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
    "'-DCMAKE_CUDA_ARCHITECTURES=89'",
    f"{UV} cmake --build build/Release --parallel 2 "
    "--target test_articulated gpu_articulated_benchmark gpu_foot_benchmark test_cuda",
)


@app.function(image=image, gpu="L4", cpu=2, memory=8192, timeout=1200)
def validate(tests_only: bool = False) -> dict[str, str]:
    results = {}
    commands = {
        "gpu.txt": "nvidia-smi",
        "articulated.txt": f"{REMOTE}/build/Release/test_articulated",
        "cuda.txt": f"{REMOTE}/build/Release/test_cuda",
    }
    if not tests_only:
        commands["articulated.csv"] = f"{REMOTE}/build/Release/gpu_articulated_benchmark"
    for name, command in commands.items():
        result = subprocess.run([command], cwd=REMOTE, capture_output=True, text=True)
        print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
            results[name + ".log"] = result.stderr
        result.check_returncode()
        results[name] = result.stdout
    if tests_only:
        return results
    for name, args in (
        ("humanoid", ["--humanoid-pgs"]),
        ("anymal", ["--anymal", "rapide-state.csv"]),
        ("anymal-long", ["--anymal", "rapide-long-state.csv", "rapide-trajectory.csv"]),
    ):
        run = subprocess.run(["build/Release/gpu_foot_benchmark", *args], cwd=REMOTE,
                             text=True, capture_output=True)
        print(name, run.stdout, run.stderr, flush=True)
        run.check_returncode()
        results[name + ".csv"] = run.stdout
        if run.stderr:
            results[name + ".log"] = run.stderr
    for name in ("rapide-state.csv", "rapide-long-state.csv", "rapide-trajectory.csv"):
        results[name] = Path(REMOTE, name).read_text()
    return results


@app.local_entrypoint()
def main(output_dir: str = "build/modal-articulated", tests_only: bool = False):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in validate.remote(tests_only).items():
        (destination / name).write_text(data)
