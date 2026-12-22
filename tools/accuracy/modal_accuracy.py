"""Run accuracy scenarios on one Modal GPU with Rapide's CUDA backend and Newton's solvers.

    uv run --locked --group modal modal run -m tools.accuracy.modal_accuracy \
        --scenarios build/accuracy/scenarios --output build/accuracy/gpu

Each scenario runs in its own container. Engines run sequentially on that
container's GPU and write one compressed trajectory each.
"""

import io
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "/workspace/rapide"
UV = "uv run --locked --only-group build"
NEWTON = "31c3d9bbfee3068c5315f74d7f3b11084db5fd22"  # Matches pyproject.toml.

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

app = modal.App("rapide-accuracy")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("g++", "git", "ca-certificates")
    .uv_pip_install("uv==0.9.7")
    .env({"UV_DEFAULT_INDEX": "https://pypi.org/simple"})
    .workdir(REMOTE)
)
for name in ("pyproject.toml", "uv.lock", ".python-version"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
image = image.run_commands(
    "uv sync --locked --only-group build",
    "uv venv /opt/newton --python 3.12",
    f"uv pip install --python /opt/newton/bin/python "
    f"'newton[sim] @ git+https://github.com/newton-physics/newton.git@{NEWTON}' warp-lang==1.20.0 'numpy<3'",
)
for name in ("conanfile.py", "conan.lock"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
image = image.add_local_dir(ROOT / "conan/profiles", f"{REMOTE}/conan/profiles", copy=True).run_commands(
    f"{UV} conan profile detect --force",
    f"{UV} conan install . -pr:h=conan/profiles/release -pr:b=default "
    "-o '&:with_coal=False' -o '&:with_tests=False' --build=missing",
)
image = image.add_local_file(ROOT / "CMakeLists.txt", f"{REMOTE}/CMakeLists.txt", copy=True)
# The root CMakeLists.txt declares this target, so its source must exist.
image = image.add_local_file(ROOT / "tools/gauge/replay.cpp", f"{REMOTE}/tools/gauge/replay.cpp", copy=True)
for directory in ("rapide", "examples"):
    image = image.add_local_dir(
        ROOT / directory, f"{REMOTE}/{directory}", copy=True,
        ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc" or "newton_contacts" in p.parts,
    )
image = image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON -DBUILD_TESTING=OFF "
    "'-DCMAKE_CUDA_ARCHITECTURES=80;89;120'",
    f"{UV} cmake --build build/Release --parallel 2 --target accuracy_rollout_cuda accuracy_rollout",
).add_local_dir(ROOT / "tools/accuracy", f"{REMOTE}/tools/accuracy", copy=True, ignore=["__pycache__", "*.pyc", "_probe.py"])


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=5400, max_containers=12)
def rollout(job: tuple[str, str, list[str]]) -> dict[str, bytes]:
    """Engines are 'rapide', 'rapide:<jb>:<cb>:<penalty>:<tol>', 'rapide-cpu',
    'steel', 'steel:<iterations>', 'mujoco', 'mujoco:<cone>' or 'kamino'."""
    name, text, engines = job
    work = Path("/tmp/accuracy")
    work.mkdir(exist_ok=True)
    scenario = work / f"{name}.txt"
    scenario.write_text(text)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip()
    artifacts = {f"{name}.gpu.txt": gpu.encode()}
    for engine in engines:
        kind, *options = engine.split(":")
        label = engine.replace(":", "-")
        log = ""
        try:
            if kind.startswith("rapide"):
                raw = work / label
                raw.mkdir(exist_ok=True)
                binary = "accuracy_rollout" if kind == "rapide-cpu" else "accuracy_rollout_cuda"
                result = subprocess.run([f"{REMOTE}/build/Release/{binary}", str(scenario), str(raw / name), *options],
                                        capture_output=True, text=True, timeout=5000)
                log = result.stdout + result.stderr
                result.check_returncode()
                subprocess.run(["/opt/newton/bin/python", f"{REMOTE}/tools/accuracy/pack_rapide.py", str(raw),
                                str(work), label], check=True, capture_output=True)
                artifacts[f"{name}.{label}.npz"] = (work / f"{name}.{label}.npz").read_bytes()
            else:
                output = work / f"{name}.{label}.npz"
                command = ["/opt/newton/bin/python", f"{REMOTE}/tools/accuracy/newton_rollout.py", str(scenario), kind,
                           str(output), "--device", "cuda:0"]
                if options:
                    command += ["--option", options[0]]
                result = subprocess.run(command, capture_output=True, text=True, timeout=5000)
                log = result.stdout + result.stderr
                if output.exists():
                    artifacts[output.name] = output.read_bytes()
                else:
                    result.check_returncode()
        except Exception as error:  # Keep other engines' results.
            artifacts[f"{name}.{label}.error.txt"] = f"{error}\n{log}".encode()
        print(name, engine, log.strip().splitlines()[-1] if log.strip() else "", flush=True)
    return artifacts


@app.local_entrypoint()
def main(scenarios: str = "build/accuracy/scenarios", output: str = "build/accuracy/gpu",
         engines: str = "rapide,steel,steel:12,mujoco,kamino", only: str = ""):
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    jobs = [(path.stem, path.read_text(), engines.split(","))
            for path in sorted(Path(scenarios).glob("*.txt")) if not only or any(k in path.stem for k in only.split(","))]
    for artifacts in rollout.map(jobs, return_exceptions=True):
        if isinstance(artifacts, Exception):
            print("FAILED", artifacts)
            continue
        for name, content in artifacts.items():
            (destination / name).write_bytes(content)
            print(name, len(content))
