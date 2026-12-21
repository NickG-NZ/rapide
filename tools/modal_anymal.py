"""Run both engines on one L4 with modal run -m tools.modal_anymal."""

import subprocess
from pathlib import Path

import modal

from tools.modal_cuda import REMOTE, UV, source_image
from tools.modal_steel import revision


app = modal.App("rapide-anymal-steel")
image = source_image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89",
    f"{UV} cmake --build build/Release --parallel 3 --target gpu_foot_benchmark "
    "gpu_articulated_benchmark test_cuda test_articulated",
    "uv venv /opt/steel",
    "uv pip install --python /opt/steel/bin/python "
    f"'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
    "warp-lang==1.20.0 numpy==2.5.5",
)


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=900)
def paired():
    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "newton.txt", revision + "\n"
    for target in ("test_articulated", "test_cuda", "gpu_articulated_benchmark"):
        result = subprocess.run([f"build/Release/{target}"], cwd=REMOTE,
                                capture_output=True, text=True)
        print(result.stdout, result.stderr, flush=True)
        yield target + (".csv" if target.startswith("gpu") else ".txt"), result.stdout
        if result.stderr:
            yield target + ".log", result.stderr
        result.check_returncode()
    probe = subprocess.run(["build/Release/gpu_foot_benchmark", "--humanoid-pgs"],
                           cwd=REMOTE, capture_output=True, text=True, check=True)
    print(probe.stdout, probe.stderr, flush=True)
    yield "humanoid.csv", probe.stdout
    if probe.stderr:
        yield "humanoid.log", probe.stderr
    for name, args in (
        ("rapide", ["build/Release/gpu_foot_benchmark", "--anymal", "rapide-state.csv"]),
        ("rapide-long", ["build/Release/gpu_foot_benchmark", "--anymal",
                         "rapide-state.csv", "rapide-trajectory.csv"]),
        ("steel", ["/opt/steel/bin/python", "examples/steel_anymal.py"]),
        ("steel-long", ["/opt/steel/bin/python", "examples/steel_anymal.py", "--long"]),
    ):
        print(f"Running {name}", flush=True)
        run = subprocess.run(args, cwd=REMOTE, text=True, stdout=subprocess.PIPE)
        engine = name.split("-")[0]
        if engine == "rapide":
            yield name + ".csv", run.stdout
        else:
            print(run.stdout, flush=True)
            if Path(REMOTE, "steel.csv").exists():
                yield name + ".csv", Path(REMOTE, "steel.csv").read_text()
        if name.endswith("-long"):
            trajectory = engine + "-trajectory.csv"
            yield trajectory, Path(REMOTE, trajectory).read_text()
        run.check_returncode()
        yield name + "-state.csv", Path(REMOTE, engine + "-state.csv").read_text()


@app.local_entrypoint()
def main(output_dir: str = "build/anymal-steel"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in paired.remote_gen():
        (out / name).write_text(data)
        print(name, flush=True)
