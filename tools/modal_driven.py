"""Pair both Rapide solvers with Steel on H100 or RTX PRO 6000."""

import os
from pathlib import Path
import subprocess

import modal

from tools.modal_cuda import REMOTE, ROOT, UV, dependency_image
from tools.modal_steel import revision
from tools.driven.prepare import prepare as maximal_source

app = modal.App("rapide-driven")
# Choose the hardware and its native CUDA target together at image construction.
gpu = os.environ.get("RAPIDE_DRIVEN_GPU", "H100!")
architecture = {"H100!": 90, "RTX-PRO-6000": 120}[gpu]
maximal_dir = ROOT / "build/driven-maximal/rapide"
if modal.is_local():
    # Only the submitting checkout has Git metadata. The remote image
    # already contains the verified sources and compiled libraries.
    maximal_source(maximal_dir)
configure = (
    f"{UV} cmake -S driven -B build/Release -G Ninja "
    f"-DCMAKE_TOOLCHAIN_FILE={REMOTE}/build/Release/generators/conan_toolchain.cmake "
    f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={architecture}"
)
build = f"{UV} cmake --build build/Release --parallel 3 --target"
maximal = (
    dependency_image.run_commands(
        "uv venv /opt/steel",
        "uv pip install --python /opt/steel/bin/python "
        f"'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
        "warp-lang==1.20.0 numpy==2.5.5",
    )
    .add_local_file(ROOT / "tools/driven/CMakeLists.txt", f"{REMOTE}/driven/CMakeLists.txt", copy=True)
    .add_local_dir(maximal_dir, f"{REMOTE}/maximal/rapide", copy=True)
    .run_commands(configure, f"{build} maximal")
)


libraries = (
    maximal.add_local_dir(ROOT / "rapide", f"{REMOTE}/aba/rapide", copy=True)
    .run_commands(configure, f"{build} aba")
)


@app.function(image=libraries)
def prepared():
    return subprocess.check_output(["ls", "-lh", "build/Release/libmaximal.a",
                                    "build/Release/libaba.a"], text=True)


@app.local_entrypoint()
def prepare():
    print(prepared.remote())


bench = libraries.add_local_dir(ROOT / "examples/models", f"{REMOTE}/examples/models", copy=True)
for name in ("foot_ground.hpp", "foot_collision.hpp", "foot_collision.cu"):
    bench = bench.add_local_file(ROOT / "examples" / name, f"{REMOTE}/examples/{name}", copy=True)
bench = (
    bench.add_local_file(ROOT / "tools/driven/run.cpp", f"{REMOTE}/driven/run.cpp", copy=True)
    .run_commands(configure, f"{build} run_aba run_maximal")
)


@app.function(image=bench, gpu=gpu, cpu=4, memory=32768, timeout=300)
def smoke():
    for engine in ("maximal", "aba"):
        result = subprocess.run([f"build/Release/run_{engine}", "64", "50", f"{engine}.csv"],
                                capture_output=True, text=True)
        print(engine, result.returncode, result.stdout, result.stderr, flush=True)
        yield engine + ".csv", result.stdout
        yield engine + ".log", result.stderr
        if Path(f"{engine}.csv").exists():
            yield engine + "-poses.csv", Path(f"{engine}.csv").read_text()


@app.local_entrypoint()
def check():
    dest = ROOT / "build/driven-check"
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in smoke.remote_gen():
        (dest / name).write_text(data)


paired = bench
for name in ("steel_benchmark", "steel_feet", "steel_robots", "steel_homogeneous", "steel_driven"):
    file = f"examples/newton_contacts/{name}.py"
    paired = paired.add_local_file(ROOT / file, f"{REMOTE}/{file}")


@app.function(image=paired, gpu=gpu, cpu=4, memory=49152, timeout=2400)
def compare(pilot: bool, reverse: bool):
    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "device.txt", subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv"], text=True)
    yield "binaries.txt", subprocess.check_output(
        ["sha256sum", "build/Release/run_aba", "build/Release/run_maximal"], text=True)
    yield "newton.txt", revision + "\n"
    commands = {
        "aba": ["build/Release/run_aba"],
        "maximal": ["build/Release/run_maximal"],
        "steel": ["/opt/steel/bin/python", "examples/newton_contacts/steel_driven.py"],
    }
    sizes = [64] if pilot else [4096, 16384, 32768]
    engines = list(commands)
    for i, n in enumerate(sizes):
        order = engines[i:] + engines[:i]
        if reverse:
            order.reverse()
        for engine in order:
            print(f"Starting {engine} {n}", flush=True)
            pose = f"{engine}-{n}.csv"
            run = subprocess.run([*commands[engine], str(n), "50", pose],
                                 cwd=REMOTE, text=True, capture_output=True, timeout=900)
            print(run.stdout[-450:], run.stderr[-800:], flush=True)
            # Warp may print initialization and compilation messages on stdout.
            rows, logs = [], []
            for line in run.stdout.splitlines(keepends=True):
                (rows if line.rstrip().endswith((",ok", ",failed")) else logs).append(line)
            yield f"{n}/{engine}.log", "".join(logs) + run.stderr
            yield f"{n}/{engine}.csv", "".join(rows)
            if Path(REMOTE, pose).exists():
                yield f"{n}/{engine}-poses.csv", Path(REMOTE, pose).read_text()
            run.check_returncode()


@app.local_entrypoint()
def sweep(output_dir: str, pilot: bool = False, reverse: bool = False):
    for name, data in compare.remote_gen(pilot, reverse):
        path = Path(output_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
        print("saved", name, flush=True)
