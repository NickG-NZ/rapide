"""Paired Rapide vs MatrixFree vs Steel v0.4.0 runs on the same Modal GPU allocation.

Invoke with:
  modal run tools/modal_matrix_free_paired.py --gpu L4 --worlds 4096,16384 --output-dir .notes/validation/matrix-free-maximal/paired
"""

import os
from pathlib import Path
import subprocess

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/workspace/rapide"
UV = "uv run --locked --only-group build"
# Exact Steel v0.4.0 Newton revision matching tools/modal_steel.py & tools/modal_homogeneous.py.
STEEL_REVISION = "4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b"

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

app = modal.App("rapide-matrix-free-paired")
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
    "-o '&:with_coal=False' -o '&:with_tests=False' --build=missing",
)
# Install Steel v0.4.0 isolated venv BEFORE copying source so it caches across rebuilds!
image = image.run_commands(
    "uv venv /opt/steel",
    "uv pip install --python /opt/steel/bin/python "
    f"'newton @ git+https://github.com/skild-ai/newton.git@{STEEL_REVISION}' "
    "warp-lang==1.20.0 numpy==2.5.5",
)
for name in ("CMakeLists.txt", "tools/gauge/replay.cpp"):
    image = image.add_local_file(ROOT / name, f"{REMOTE}/{name}", copy=True)
for directory in ("rapide", "examples"):
    image = image.add_local_dir(
        ROOT / directory,
        f"{REMOTE}/{directory}",
        copy=True,
        ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc",
    )
image = image.run_commands(
    f"{UV} cmake -S . -B build/Release -G Ninja "
    "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
    "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
    "'-DCMAKE_CUDA_ARCHITECTURES=80;89;90;120'",
    f"{UV} cmake --build build/Release --parallel 4 "
    "--target gpu_joint_benchmark gpu_robot_benchmark gpu_foot_benchmark gpu_matrix_free_benchmark",
)


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=3600)
def benchmark(sizes: list[int], groups: list[str]):
    import tempfile

    root = Path(REMOTE)
    steel_python = Path("/opt/steel/bin/python")
    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "device.txt", subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
            "--format=csv",
        ],
        text=True,
    )
    yield "newton.txt", STEEL_REVISION + "\n"

    all_groups = (
        ("joint", ["four_bar_study"]),
        (
            "robot",
            ["fr3", "anymal_c", "g1_arms", "h1", "g1", "payload_study", "inline_four_study"],
        ),
        ("foot", ["g1_feet_study", "anymal_c_feet_study", "h1_feet_study"]),
    )
    for worlds in sizes:
        for group, steel_names in all_groups:
            if group not in groups:
                continue
            prefix = f"{worlds}/{group}/"
            with tempfile.TemporaryDirectory() as tmp:
                # 1. Existing Rapide baselines on this exact GPU allocation.
                rapide_presets = (
                    ["default", "tuned", "mixed"]
                    if group in ("joint", "robot")
                    else ["default", "tuned"]
                )
                for preset in rapide_presets:
                    print(prefix, "Rapide", preset, flush=True)
                    args = [str(root / "build/Release" / f"gpu_{group}_benchmark")]
                    if group != "joint":
                        args.append(f"rapide-{preset}-poses.csv")
                    proc = subprocess.run(
                        args + [str(worlds), preset],
                        cwd=tmp,
                        text=True,
                        capture_output=True,
                    )
                    yield prefix + f"rapide-{preset}.csv", proc.stdout
                    if proc.returncode or proc.stderr:
                        print(proc.stderr[-400:], flush=True)
                        yield prefix + f"rapide-{preset}.log", f"exit={proc.returncode}\n" + proc.stderr

                # 2. MatrixFree on this exact GPU allocation (with poses).
                print(prefix, "MatrixFree", flush=True)
                mf_args = [
                    str(root / "build/Release/gpu_matrix_free_benchmark"),
                    str(worlds),
                    "50",
                    f"paired_{group}",
                ]
                if group != "joint":
                    mf_args.append("matrixfree-poses.csv")
                proc = subprocess.run(
                    mf_args, cwd=tmp, text=True, capture_output=True
                )
                yield prefix + "matrixfree.csv", proc.stdout
                if proc.returncode or proc.stderr:
                    print(proc.stderr[-400:], flush=True)
                    yield prefix + "matrixfree.log", f"exit={proc.returncode}\n" + proc.stderr

                # 3. Steel v0.4.0 on this exact GPU allocation (with poses).
                print(prefix, "Steel", flush=True)
                s_args = [
                    str(steel_python),
                    str(root / "examples/newton_contacts/steel_homogeneous.py"),
                    str(worlds),
                    *steel_names,
                ]
                with subprocess.Popen(
                    s_args,
                    cwd=tmp,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                ) as sproc:
                    assert sproc.stdout is not None
                    log = []
                    for line in sproc.stdout:
                        print(line, end="", flush=True)
                        log.append(line)
                if sproc.returncode:
                    yield prefix + "steel.log", f"exit={sproc.returncode}\n" + "".join(log)

                for path in sorted(Path(tmp).glob("*.csv")):
                    yield prefix + path.name, path.read_text()


@app.local_entrypoint()
def main(
    gpu: str = "L4",
    worlds: str = "4096,16384",
    groups: str = "joint,robot,foot",
    output_dir: str = ".notes/validation/matrix-free-maximal/paired",
):
    sizes = [int(n) for n in worlds.split(",")]
    group_list = [g.strip() for g in groups.split(",") if g.strip()]
    request = "H100!" if gpu.upper() == "H100" else gpu
    dest = Path(output_dir) / gpu.lower()
    failures = []
    for name, content in benchmark.with_options(gpu=request).remote_gen(
        sizes, group_list
    ):
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if name.endswith(".log") and not content.startswith("exit=0\n"):
            failures.append(name)
    print(f"Saved paired results to {dest.resolve()}")
    if failures:
        raise RuntimeError(f"Partial failures in {dest}: {failures}")
