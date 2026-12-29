"""Build and validate the CUDA backend on Modal; see docs/development.md."""

import json
import os
from pathlib import Path
import subprocess

import modal


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/workspace/rapide"
UV = "uv run --locked --only-group build"

# Older workspaces may still default to a builder unsupported by this SDK.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

# Rows per world in the contact solve, fixed when the image is built. Set the
# environment variable before `modal run`; tools/contact_rows.py picks a value.
CONTACT_ROWS = int(os.environ.get("RAPIDE_GPU_CONTACT_ROWS", "224"))

app = modal.App("rapide-cuda")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("g++", "git", "ca-certificates")
    .uv_pip_install("uv==0.9.7")
    # Match the registry recorded in uv.lock rather than Modal's mirror default.
    .env({"UV_DEFAULT_INDEX": "https://pypi.org/simple"})
    .workdir(REMOTE)
)

# Cache Python and native dependencies independently of simulation source changes.
# Explicit inputs keep local environments, build outputs and credentials out.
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
dependency_image = image
# CMake checks the sources of all declared targets during configuration.
for name in ("CMakeLists.txt", "tools/gauge/replay.cpp"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
for directory in ("rapide", "examples", "test"):
    image = image.add_local_dir(
        ROOT / directory,
        f"{REMOTE}/{directory}",
        copy=True,
        ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc"
        or "newton_contacts" in p.parts or "newton" in p.parts
        or p.name.startswith("test_newton_"),
    )
source_image = image
image = source_image.run_commands(
    # Conan runs before CMakeLists.txt is copied, so no root preset is generated.
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
    f"-DRAPIDE_GPU_CONTACT_ROWS={CONTACT_ROWS} "
    "'-DCMAKE_CUDA_ARCHITECTURES=80;89;90;120'",
    f"{UV} cmake --build build/Release --parallel 2 "
    "--target test_gpu_packing test_cuda test_robot_models gpu_batch_rollout gpu_joint_benchmark gpu_robot_benchmark gpu_foot_benchmark gpu_contact_capacity",
)

newton_image = image.run_commands("uv sync --locked --group newton-prototype")
for directory in ("rapide/collision/newton", "examples/newton_contacts"):
    newton_image = newton_image.add_local_dir(
        ROOT / directory, f"{REMOTE}/{directory}",
        copy=True, ignore=["__pycache__", "*.pyc"],
    )
NEWTON_TESTS = ("contacts", "complex", "admm", "shapes")
for test in NEWTON_TESTS:
    newton_image = newton_image.add_local_file(
        ROOT / f"test/test_newton_{test}.cpp", f"{REMOTE}/test/test_newton_{test}.cpp", copy=True
    )
newton_image = newton_image.run_commands(
    "uv run --locked --group newton-prototype cmake -S . -B build/Release "
    "-DRAPIDE_WITH_NEWTON_CONTACTS=ON "
    f"-DPython3_EXECUTABLE={REMOTE}/.venv/bin/python",
    "uv run --locked --group newton-prototype cmake --build build/Release "
    "--parallel 2 --target " + " ".join(f"test_newton_{test}" for test in NEWTON_TESTS) + " gpu_contact_benchmark gpu_h1_walk",
)


@app.function(image=newton_image, gpu="L4", cpu=2, memory=8192, timeout=1800)
def validate_newton(benchmark: bool = False, warm_start: bool = False) -> dict[str, str]:
    """Exercise Newton-generated kernels from a native executable on a real GPU."""
    artifacts = {}
    binary = f"{REMOTE}/build/Release/test_newton_contacts"
    for name, command in {
        "gpu.txt": ["nvidia-smi"],
        "native-dependencies.txt": ["ldd", binary],
        "newton.txt": [binary],
        "complex-dependencies.txt": ["ldd", binary.replace("test_newton_contacts", "test_newton_complex")],
        "complex.txt": [binary.replace("test_newton_contacts", "test_newton_complex")],
        "cuda.txt": [f"{REMOTE}/build/Release/test_cuda"],
        "admm.txt": [binary.replace("test_newton_contacts", "test_newton_admm")],
        "shapes.txt": [binary.replace("test_newton_contacts", "test_newton_shapes")],
    }.items():
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
        result.check_returncode()
        artifacts[name] = result.stdout
    if benchmark:
        command = [f"{REMOTE}/build/Release/examples/newton_contacts/gpu_contact_benchmark"]
        if warm_start:
            command.append("--warm-start")
        result = subprocess.run(
            command,
            capture_output=True, text=True, timeout=1500,
        )
        print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
        result.check_returncode()
        artifacts["contact-benchmark.csv"] = result.stdout
    return artifacts


@app.function(image=newton_image, gpu="L4", cpu=4, memory=16384, timeout=3600)
def h1_walk(arguments: list[str]) -> dict[str, str]:
    """Unitree H1 walking and falling with whole-body ground contact."""
    poses = Path("/tmp/h1-walk.poses")
    proc = subprocess.run(
        [f"{REMOTE}/build/Release/examples/newton_contacts/gpu_h1_walk", *arguments[:4],
         str(poses), *arguments[4:]],
        capture_output=True, text=True)
    print(proc.stdout[-4000:], proc.stderr[-4000:], flush=True)
    return {"h1-walk.csv": proc.stdout,
            "h1-walk.log": f"exit={proc.returncode}\n" + proc.stderr,
            **({"h1-walk.poses": poses.read_text()} if poses.exists() else {})}


@app.function(image=image, gpu="L4", cpu=2, memory=8192, timeout=1200)
def validate(benchmark: bool = False, robots: bool = False, large: bool = False,
             feet: bool = False, extended_feet: bool = False,
             distinct_heights: bool = False, capacity: bool = False) -> dict[str, str]:
    """Run real-device tests and return logs plus the batched rollout CSV."""
    artifacts = {}
    commands = {
        "gpu.txt": ["nvidia-smi"],
        "models.txt": [f"{REMOTE}/build/Release/test_robot_models"],
        "packing.txt": [f"{REMOTE}/build/Release/test_gpu_packing"],
        # Invoke directly: CTest considers exit 77 a skip, but we require a GPU.
        "cuda.txt": [f"{REMOTE}/build/Release/test_cuda"],
        "rollout.csv": [f"{REMOTE}/build/Release/gpu_batch_rollout"],
    }
    if benchmark:
        commands["cpu.txt"] = ["lscpu"]
        commands["benchmark.csv"] = [f"{REMOTE}/build/Release/gpu_joint_benchmark"]
    if large:
        commands["scale.csv"] = [f"{REMOTE}/build/Release/gpu_joint_benchmark", "--large"]
    if robots:
        commands["robots.csv"] = [f"{REMOTE}/build/Release/gpu_robot_benchmark", "poses.csv"]
    if feet:
        commands["feet.csv"] = [f"{REMOTE}/build/Release/gpu_foot_benchmark"]
    if extended_feet:
        commands["feet-extended.csv"] = [f"{REMOTE}/build/Release/gpu_foot_benchmark", "--extended"]
    if distinct_heights:
        commands["feet-distinct.csv"] = [
            f"{REMOTE}/build/Release/gpu_foot_benchmark", "--distinct-heights"
        ]
    for name, command in commands.items():
        result = subprocess.run(
            command,
            cwd=REMOTE,
            capture_output=True,
            text=True,
            timeout=3300 if name == "capacity.csv"
            else 900 if name.endswith(".csv") and name != "rollout.csv" else 120,
        )
        if name != "rollout.csv" or result.returncode:
            print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
        # Includes the no-device skip code: absence of CUDA is a failed run.
        result.check_returncode()
        artifacts[name] = result.stdout
    if robots:
        artifacts["poses.csv"] = Path(REMOTE, "poses.csv").read_text()
    if capacity:
        # Wide builds can be slow. Stream the rows and keep those that finish.
        import threading

        process = subprocess.Popen(
            [f"{REMOTE}/build/Release/gpu_contact_capacity", "40", "64"],
            cwd=REMOTE, stdout=subprocess.PIPE, text=True,
        )
        timer = threading.Timer(2700, process.kill)
        timer.start()
        rows = []
        for line in process.stdout:
            print(line, end="", flush=True)
            rows.append(line)
        code = process.wait()
        timer.cancel()
        if code:
            rows.append(f"# stopped with exit status {code}; later cases did not run\n")
        artifacts["capacity.csv"] = "".join(rows)
    return artifacts


@app.local_entrypoint()
def main(output_dir: str = "build/modal", gpu: str = "L4", benchmark: bool = False,
         newton: bool = False, warm_start: bool = False, robots: bool = False,
         large: bool = False, feet: bool = False, extended_feet: bool = False,
         distinct_heights: bool = False, capacity: bool = False, h1_walk_args: str = ""):
    """Run validation on a selected GPU and download its artifacts."""
    if gpu not in ("L4", "A100", "H100", "RTX-PRO-6000"):
        raise ValueError("Supported GPU choices are L4, A100, H100 and RTX-PRO-6000")
    # Modal otherwise permits an H200 substitution, which changes the benchmark.
    request = "H100!" if gpu == "H100" else gpu
    if newton and (robots or large or feet or extended_feet or distinct_heights or capacity):
        raise ValueError("Run robot, scaling and foot benchmarks separately from --newton")
    if warm_start and not (newton and benchmark):
        raise ValueError("--warm-start requires --newton --benchmark")
    if h1_walk_args:
        # Seconds, worlds, shove time, contact slots and optionally
        # "limited" for servo effort limits: "10 64 3 64".
        artifacts = h1_walk.with_options(gpu=request).remote(h1_walk_args.split())
    elif newton:
        artifacts = validate_newton.with_options(gpu=request).remote(
            benchmark=benchmark, warm_start=warm_start
        )
    else:
        artifacts = validate.with_options(gpu=request, timeout=3600 if capacity else 1200).remote(
            benchmark=benchmark, robots=robots, large=large, feet=feet,
            extended_feet=extended_feet, distinct_heights=distinct_heights,
            capacity=capacity,
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (destination / name).write_text(content)
    (destination / "result.json").write_text(
        json.dumps({"status": "passed", "gpu": gpu, "contact_rows": CONTACT_ROWS,
                    "capacity": capacity, "newton": newton, "benchmark": benchmark,
                    "robots": robots, "large": large, "feet": feet, "extended_feet": extended_feet,
                    "distinct_heights": distinct_heights, "warm_start": warm_start,
                    "h1_walk_args": h1_walk_args,
                    "artifacts": list(artifacts)}, indent=2)
        + "\n"
    )
    print(f"CUDA validation passed. Results saved to {destination.resolve()}")
