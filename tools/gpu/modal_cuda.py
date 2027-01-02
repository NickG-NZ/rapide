"""Build and validate the CUDA backend on Modal; see docs/development.md."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal

from tools.gpu.modal_build import (
    BUILD_JOBS,
    CACHE_MOUNT,
    CACHE_VOLUME_NAME,
    GPU_ARCHITECTURES,
    REMOTE,
    ROOT,
    build_cuda as build_baked_cuda,
    build_in_volume,
    cuda_dependencies,
    make_cache_key,
    prepare_runtime_build,
    with_mounted_sources,
    with_sources,
)

# Rows per world in the contact solve. Set the environment variable before
# `modal run`; tools/gpu/constraint_rows.py picks a value.
CONSTRAINT_ROWS = int(os.environ.get("RAPIDE_GPU_CONSTRAINT_ROWS", "224"))
JOINT_ROWS = int(os.environ.get("RAPIDE_GPU_JOINT_ROWS", "128"))
if "RAPIDE_GPU_CONTACT_ROWS" in os.environ:
    raise SystemExit("RAPIDE_GPU_CONTACT_ROWS is now RAPIDE_GPU_CONSTRAINT_ROWS")
NEWTON_TESTS = ("contacts", "complex", "admm", "shapes")


def _include_newton() -> bool:
    """Register Newton functions only when requested, deploying, or running remotely."""
    if not modal.is_local():
        return True
    args = sys.argv[1:]
    if any(arg == "deploy" for arg in args):
        return True
    return any(
        arg in ("--newton", "--h1-walk-args")
        or arg.startswith("--h1-walk-args=")
        or arg.endswith(("::validate_newton", "::build_newton", "::h1_walk"))
        for arg in args
    )


def _targets_for_validate(*, benchmark: bool = False, robots: bool = False, large: bool = False,
                          feet: bool = False, extended_feet: bool = False,
                          distinct_heights: bool = False, capacity: bool = False) -> list[str]:
    targets = ["test_robot_models", "test_gpu_packing", "test_cuda", "gpu_batch_rollout"]
    if benchmark or large:
        targets.append("gpu_joint_benchmark")
    if robots:
        targets.append("gpu_robot_benchmark")
    if feet or extended_feet or distinct_heights:
        targets.append("gpu_foot_benchmark")
    if capacity:
        targets.append("gpu_contact_capacity")
    return targets


def _targets_for_newton(*, benchmark: bool = False) -> list[str]:
    targets = ["test_cuda", *(f"test_newton_{test}" for test in NEWTON_TESTS)]
    if benchmark:
        targets.append("gpu_contact_benchmark")
    return targets


app = modal.App("rapide-cuda")
build_cache = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)

dependency_image = cuda_dependencies(tests=True)
# Lazy baked images retained for benchmarks (modal_homogeneous, etc.) that import image.
source_image = with_sources(dependency_image, tests=True)
image = build_baked_cuda(
    source_image,
    "test_gpu_packing test_cuda test_robot_models gpu_batch_rollout gpu_joint_benchmark "
    "gpu_robot_benchmark gpu_foot_benchmark gpu_contact_capacity",
    tests=True, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
)

# Mount-only images for incremental builds: local edits upload via content-addressed
# mounts (copy=False) without rebuilding any Modal image layer.
source_mount_image = with_mounted_sources(dependency_image, tests=True, include_newton=False)
newton_dependency_image = dependency_image.run_commands("uv sync --locked --group newton-prototype")
newton_source_mount_image = with_mounted_sources(
    newton_dependency_image, tests=True, include_newton=True
)


@app.function(
    image=source_mount_image,
    volumes={CACHE_MOUNT: build_cache},
    cpu=BUILD_JOBS,
    memory=24576,
    timeout=1800,
)
def build_cuda_targets(
    cache_key: str,
    arch: str,
    constraint_rows: int,
    joint_rows: int,
    targets: list[str],
    clean: bool = False,
) -> dict[str, object]:
    """Incrementally build selected CUDA targets into the persistent build volume."""
    return build_in_volume(
        build_cache,
        cache_key=cache_key,
        arch=arch,
        constraint_rows=constraint_rows, joint_rows=joint_rows,
        targets=targets,
        tests=True,
        newton=False,
        clean=clean,
    )


@app.function(
    image=dependency_image,
    volumes={CACHE_MOUNT: build_cache},
    gpu="L4",
    cpu=2,
    memory=8192,
    timeout=1200,
)
def validate(benchmark: bool = False, robots: bool = False, large: bool = False,
             feet: bool = False, extended_feet: bool = False,
             distinct_heights: bool = False, capacity: bool = False,
             build_dir: str = "", build_id: str = "",
             cuda_filter: str = "") -> dict[str, str]:
    """Run real-device tests and return logs plus the batched rollout CSV."""
    if not build_dir:
        info = build_cuda_targets.remote(
            cache_key=make_cache_key(
                Path(REMOTE), arch=GPU_ARCHITECTURES["L4"], constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS, newton=False
            ),
            arch=GPU_ARCHITECTURES["L4"],
            constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
            targets=_targets_for_validate(
                benchmark=benchmark, robots=robots, large=large, feet=feet,
                extended_feet=extended_feet, distinct_heights=distinct_heights,
                capacity=capacity,
            ),
        )
        build_dir = str(info["build_dir"])
        build_id = str(info["build_id"])

    binary_dir = prepare_runtime_build(build_cache, build_dir, build_id)
    artifacts = {}
    cuda_cmd = [str(binary_dir / "test_cuda")]
    if cuda_filter:
        cuda_cmd.append(cuda_filter)
    commands = {
        "gpu.txt": ["nvidia-smi"],
        "models.txt": [str(binary_dir / "test_robot_models")],
        "packing.txt": [str(binary_dir / "test_gpu_packing")],
        # Invoke directly: CTest considers exit 77 a skip, but we require a GPU.
        "cuda.txt": cuda_cmd,
        "rollout.csv": [str(binary_dir / "gpu_batch_rollout")],
    }
    if benchmark:
        commands["cpu.txt"] = ["lscpu"]
        commands["benchmark.csv"] = [str(binary_dir / "gpu_joint_benchmark")]
    if large:
        commands["scale.csv"] = [str(binary_dir / "gpu_joint_benchmark"), "--large"]
    if robots:
        commands["robots.csv"] = [str(binary_dir / "gpu_robot_benchmark"), "poses.csv"]
    if feet:
        commands["feet.csv"] = [str(binary_dir / "gpu_foot_benchmark")]
    if extended_feet:
        commands["feet-extended.csv"] = [str(binary_dir / "gpu_foot_benchmark"), "--extended"]
    if distinct_heights:
        commands["feet-distinct.csv"] = [
            str(binary_dir / "gpu_foot_benchmark"), "--distinct-heights"
        ]
    with tempfile.TemporaryDirectory(prefix="rapide-validate-") as run_dir:
        for name, command in commands.items():
            result = subprocess.run(
                command,
                cwd=run_dir,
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
            artifacts["poses.csv"] = Path(run_dir, "poses.csv").read_text()
        if capacity:
            # Wide builds can be slow. Stream the rows and keep those that finish.
            import threading

            process = subprocess.Popen(
                [str(binary_dir / "gpu_contact_capacity"), "40", "64"],
                cwd=run_dir, stdout=subprocess.PIPE, text=True,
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


if _include_newton():
    @app.function(
        image=newton_source_mount_image,
        volumes={CACHE_MOUNT: build_cache},
        cpu=BUILD_JOBS,
        memory=24576,
        timeout=1800,
    )
    def build_newton(
        cache_key: str,
        arch: str,
        constraint_rows: int,
        joint_rows: int,
        targets: list[str],
        clean: bool = False,
    ) -> dict[str, object]:
        """Incrementally build Newton-contact CUDA targets into the persistent volume."""
        return build_in_volume(
            build_cache,
            cache_key=cache_key,
            arch=arch,
            constraint_rows=constraint_rows, joint_rows=joint_rows,
            targets=targets,
            tests=True,
            newton=True,
            clean=clean,
        )

    @app.function(
        image=newton_dependency_image,
        volumes={CACHE_MOUNT: build_cache},
        gpu="L4",
        cpu=2,
        memory=8192,
        timeout=1800,
    )
    def validate_newton(
        benchmark: bool = False,
        warm_start: bool = False,
        build_dir: str = "",
        build_id: str = "",
        cuda_filter: str = "",
    ) -> dict[str, str]:
        """Exercise Newton-generated kernels from a native executable on a real GPU."""
        if not build_dir:
            info = build_newton.remote(
                cache_key=make_cache_key(
                    Path(REMOTE), arch=GPU_ARCHITECTURES["L4"],
                    constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS, newton=True,
                ),
                arch=GPU_ARCHITECTURES["L4"],
                constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
                targets=_targets_for_newton(benchmark=benchmark),
            )
            build_dir = str(info["build_dir"])
            build_id = str(info["build_id"])

        binary_dir = prepare_runtime_build(build_cache, build_dir, build_id)
        artifacts = {}
        binary = str(binary_dir / "test_newton_contacts")
        cuda_cmd = [str(binary_dir / "test_cuda")]
        if cuda_filter:
            cuda_cmd.append(cuda_filter)
        for name, command in {
            "gpu.txt": ["nvidia-smi"],
            "native-dependencies.txt": ["ldd", binary],
            "newton.txt": [binary],
            "complex-dependencies.txt": ["ldd", str(binary_dir / "test_newton_complex")],
            "complex.txt": [str(binary_dir / "test_newton_complex")],
            "cuda.txt": cuda_cmd,
            "admm.txt": [str(binary_dir / "test_newton_admm")],
            "shapes.txt": [str(binary_dir / "test_newton_shapes")],
        }.items():
            result = subprocess.run(command, capture_output=True, text=True, timeout=120)
            print(result.stdout, end="", flush=True)
            if result.stderr:
                print(result.stderr, end="", flush=True)
            result.check_returncode()
            artifacts[name] = result.stdout
        if benchmark:
            command = [str(binary_dir / "examples/newton_contacts/gpu_contact_benchmark")]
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

    @app.function(
        image=newton_dependency_image,
        volumes={CACHE_MOUNT: build_cache},
        gpu="L4",
        cpu=4,
        memory=16384,
        timeout=3600,
    )
    def h1_walk(arguments: list[str], build_dir: str = "", build_id: str = "") -> dict[str, str]:
        """Unitree H1 walking and falling with whole-body ground contact."""
        if not build_dir:
            info = build_newton.remote(
                cache_key=make_cache_key(
                    Path(REMOTE), arch=GPU_ARCHITECTURES["L4"],
                    constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS, newton=True,
                ),
                arch=GPU_ARCHITECTURES["L4"],
                constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
                targets=["gpu_h1_walk"],
            )
            build_dir = str(info["build_dir"])
            build_id = str(info["build_id"])

        binary_dir = prepare_runtime_build(build_cache, build_dir, build_id)
        poses = Path("/tmp/h1-walk.poses")
        proc = subprocess.run(
            [str(binary_dir / "examples/newton_contacts/gpu_h1_walk"), *arguments[:4],
             str(poses), *arguments[4:]],
            capture_output=True, text=True)
        print(proc.stdout[-4000:], proc.stderr[-4000:], flush=True)
        return {"h1-walk.csv": proc.stdout,
                "h1-walk.log": f"exit={proc.returncode}\n" + proc.stderr,
                **({"h1-walk.poses": poses.read_text()} if poses.exists() else {})}


@app.local_entrypoint()
def main(output_dir: str = "build/modal", gpu: str = "L4", benchmark: bool = False,
         newton: bool = False, warm_start: bool = False, robots: bool = False,
         large: bool = False, feet: bool = False, extended_feet: bool = False,
         distinct_heights: bool = False, capacity: bool = False, h1_walk_args: str = "",
         clean: bool = False, cuda_architectures: str = "", cuda_filter: str = ""):
    """Build incrementally for the selected GPU, run validation, and save artifacts."""
    if gpu not in GPU_ARCHITECTURES:
        raise ValueError("Supported GPU choices are L4, A100, H100 and RTX-PRO-6000")
    # Modal otherwise permits an H200 substitution, which changes the benchmark.
    request = "H100!" if gpu == "H100" else gpu
    if newton and (robots or large or feet or extended_feet or distinct_heights or capacity):
        raise ValueError("Run robot, scaling and foot benchmarks separately from --newton")
    if warm_start and not (newton and benchmark):
        raise ValueError("--warm-start requires --newton --benchmark")

    arch = cuda_architectures or os.environ.get("RAPIDE_CUDA_ARCHITECTURES", "") or GPU_ARCHITECTURES[gpu]
    use_newton = bool(h1_walk_args or newton)
    cache_key = make_cache_key(ROOT, arch=arch, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS, newton=use_newton)

    if h1_walk_args:
        # Seconds, worlds, shove time, contact slots and optionally
        # "limited" for servo effort limits: "10 64 3 64".
        build_info = build_newton.remote(
            cache_key=cache_key, arch=arch, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
            targets=["gpu_h1_walk"], clean=clean,
        )
        artifacts = h1_walk.with_options(gpu=request).remote(
            h1_walk_args.split(),
            build_dir=str(build_info["build_dir"]),
            build_id=str(build_info["build_id"]),
        )
    elif newton:
        build_info = build_newton.remote(
            cache_key=cache_key, arch=arch, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
            targets=_targets_for_newton(benchmark=benchmark), clean=clean,
        )
        artifacts = validate_newton.with_options(gpu=request).remote(
            benchmark=benchmark,
            warm_start=warm_start,
            build_dir=str(build_info["build_dir"]),
            build_id=str(build_info["build_id"]),
            cuda_filter=cuda_filter,
        )
    else:
        build_info = build_cuda_targets.remote(
            cache_key=cache_key, arch=arch, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS,
            targets=_targets_for_validate(
                benchmark=benchmark, robots=robots, large=large, feet=feet,
                extended_feet=extended_feet, distinct_heights=distinct_heights,
                capacity=capacity,
            ),
            clean=clean,
        )
        artifacts = validate.with_options(gpu=request, timeout=3600 if capacity else 1200).remote(
            benchmark=benchmark, robots=robots, large=large, feet=feet,
            extended_feet=extended_feet, distinct_heights=distinct_heights,
            capacity=capacity,
            build_dir=str(build_info["build_dir"]),
            build_id=str(build_info["build_id"]),
            cuda_filter=cuda_filter,
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (destination / name).write_text(content)
    (destination / "result.json").write_text(
        json.dumps({"status": "passed", "gpu": gpu, "cuda_architectures": arch,
                    "constraint_rows": CONSTRAINT_ROWS, "joint_rows": JOINT_ROWS, "build_seconds": build_info["build_seconds"],
                    "cache_key": cache_key, "cuda_filter": cuda_filter,
                    "capacity": capacity, "newton": newton, "benchmark": benchmark,
                    "robots": robots, "large": large, "feet": feet, "extended_feet": extended_feet,
                    "distinct_heights": distinct_heights, "warm_start": warm_start,
                    "h1_walk_args": h1_walk_args,
                    "artifacts": list(artifacts)}, indent=2)
        + "\n"
    )
    print(
        f"CUDA validation passed (build {build_info['build_seconds']}s, sm_{arch}). "
        f"Results saved to {destination.resolve()}"
    )
