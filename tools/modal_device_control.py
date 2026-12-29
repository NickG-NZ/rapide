"""Build and test the public CUDA controller API, then run a paired walk."""
import os
import subprocess

import modal

from tools.modal_cuda import ROOT, REMOTE, dependency_image
from tools.modal_steel import revision

app = modal.App("rapide-device-control")
newton = "31c3d9bbfee3068c5315f74d7f3b11084db5fd22"
# Keep the two Newton revisions out of the Rapide environment.
runtime = dependency_image.run_commands(
    "uv pip install --python .venv/bin/python pybind11==3.0.1 numpy==2.5.5",
    "uv pip install --python .venv/bin/python torch==2.8.0",
    "uv pip install --target /opt/steel "
    f"'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
    "warp-lang==1.20.0 numpy==2.5.5",
    "uv pip install --target /opt/mjw "
    f"'newton[sim] @ git+https://github.com/newton-physics/newton.git@{newton}' "
    "mujoco-warp==4.1.0 warp-lang==1.20.0 numpy==2.5.5",
)
configure = (
    "uv run --no-sync cmake -S . -B build/Release -G Ninja "
    f"-DCMAKE_TOOLCHAIN_FILE={REMOTE}/build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_COAL=OFF -DRAPIDE_WITH_CUDA=ON "
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON '-DCMAKE_CUDA_ARCHITECTURES=90;120'"
)
compile_cmd = "uv run --no-sync cmake --build build/Release --parallel 3 --target"
native = runtime.add_local_file(ROOT / "CMakeLists.txt", f"{REMOTE}/CMakeLists.txt", copy=True)
for directory in ("rapide", "examples", "test"):
    native = native.add_local_dir(
        ROOT / directory, f"{REMOTE}/{directory}", copy=True,
        ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc" or "newton_contacts" in p.parts,
    )
native = native.run_commands(configure, f"{compile_cmd} rapide_cuda test_cuda test_articulated")


image = native.add_local_dir(
    ROOT / "python", f"{REMOTE}/python", copy=True, ignore=["__pycache__", "*.pyc"]
).run_commands(
    configure + " -DRAPIDE_WITH_PYTHON=ON "
    "-Dpybind11_DIR=$(.venv/bin/python -m pybind11 --cmakedir) "
    f"-DPython_EXECUTABLE={REMOTE}/.venv/bin/python",
    f"{compile_cmd} _rapide_cuda",
)
python = ".venv/bin/python"


@app.function(image=image, gpu="H100!", cpu=4, memory=16384, timeout=900)
def check():
    logs = []
    for command in (["build/Release/test_articulated"], ["build/Release/test_cuda"],
                    [python, "python/test_controller.py", "-v"]):
        p = subprocess.run(command, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH="build/Release/python"))
        logs.append(f"{' '.join(command)}\n{p.stdout}{p.stderr}exit={p.returncode}")
        print(logs[-1][-2200:], flush=True)
        p.check_returncode()
    return "\n".join(logs)


@app.local_entrypoint()
def test():
    log = check.remote()
    path = ROOT / ".notes/validation/device-control"
    path.mkdir(parents=True, exist_ok=True)
    (path / "tests.log").write_text("\n".join(line.rstrip() for line in log.splitlines()) + "\n")


bench = image.add_local_file(ROOT / "tools/driven/device_walk.py", f"{REMOTE}/device_walk.py")
for name in ("steel_robots", "steel_benchmark", "walk_compare"):
    bench = bench.add_local_file(ROOT / f"examples/newton_contacts/{name}.py",
                                 f"{REMOTE}/examples/newton_contacts/{name}.py")


@app.function(image=bench, gpu="H100!", cpu=4, memory=32768, timeout=1800)
def measure(names: list[str], worlds: int, steps: int):
    data = {"gpu.txt": subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
        "--format=csv"], text=True), "revisions.txt": f"steel {revision}\nnewton {newton}\n"}
    data["worlds.txt"] = f"{worlds}\n"
    print(data["gpu.txt"], flush=True)
    for engine in names:
        path = "build/Release/python:python:examples/newton_contacts"
        if not engine.startswith("aba"):
            path += ":/opt/steel" if engine.startswith("steel") else ":/opt/mjw"
        print("Starting", engine, worlds, steps, flush=True)
        result = subprocess.run([python, "device_walk.py", engine, str(worlds), str(steps)],
                                env=dict(os.environ, PYTHONPATH=path),
                                text=True, capture_output=True, timeout=700)
        rows, logs = [], []
        for line in result.stdout.splitlines():
            (rows if line.startswith(("step,", "sample,")) else logs).append(line.removeprefix("sample,"))
        data[engine + ".csv"] = "\n".join(rows) + "\n"
        logs.extend(result.stderr.splitlines())
        logs.append(f"exit={result.returncode}")
        data[engine + ".log"] = "\n".join(line.rstrip() for line in logs) + "\n"
        print(engine, result.returncode, rows[-1:] or "-", flush=True)
        if result.returncode:
            print(result.stderr[-1600:], flush=True)
    return data


@app.local_entrypoint()
def walk(gpu: str, worlds: int = 4096, steps: int = 10000,
         engines: str = "aba,mjw10,steel8,mjw100,steel12", repeat: bool = False):
    names = engines.split(",")
    if not set(names) <= {"aba", "steel8", "steel12", "mjw10", "mjw100"}:
        raise ValueError("Unknown engine")
    if worlds < 8 or worlds % 8 or steps < 100 or steps % 100:
        raise ValueError("Use multiples of 8 worlds and 100 steps")
    hardware = {"h100": "H100!", "rtx": "RTX-PRO-6000"}[gpu]
    data = measure.with_options(gpu=hardware).remote(names, worlds, steps)
    dest = ROOT / ".notes/validation/device-control"
    if repeat:
        dest = dest / "repeat"
    dest = dest / gpu
    dest.mkdir(parents=True, exist_ok=True)
    for name, contents in data.items():
        (dest / name).write_text(contents)
    if any(not data[name + ".log"].endswith("exit=0\n") for name in names):
        raise RuntimeError("Incomplete run. Inspect engine logs.")


# Test a real installed wheel, with no source tree in the interpreter search path.
installed = image.apt_install("libeigen3-dev").run_commands(
    "CUDAARCHS='90;120' uv pip install --python .venv/bin/python --no-deps ./python",
)


@app.function(image=installed, gpu="H100!", timeout=300)
def installed_tests():
    p = subprocess.run([python, "-I", "python/test_controller.py", "-v"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(p.stdout, flush=True)
    p.check_returncode()
    return p.stdout


@app.local_entrypoint()
def wheel():
    log = installed_tests.remote()
    path = ROOT / ".notes/validation/device-control"
    path.mkdir(parents=True, exist_ok=True)
    (path / "wheel-tests.log").write_text(log)
