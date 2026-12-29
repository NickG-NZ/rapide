"""Build Rapide's CUDA targets for Modal tests and benchmarks."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "/workspace/rapide"
UV = "uv run --locked --only-group build"

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")


def cuda_dependencies(*, tests: bool) -> modal.Image:
    """Cache the compiler and locked dependencies independently of Rapide sources."""
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
        .entrypoint([])
        .apt_install("g++", "git", "ca-certificates")
        .uv_pip_install("uv==0.9.7")
        # Match the registry recorded in uv.lock.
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
        f"-o '&:with_coal=False' -o '&:with_tests={tests}' --build=missing",
    )
    # Modal can launch a single file or a benchmark in a different package.
    return image.add_local_python_source("tools.gpu", copy=True)


def with_sources(image: modal.Image, *, tests: bool) -> modal.Image:
    """Copy native inputs explicitly. The optional Newton targets are layered separately."""
    image = image.add_local_file(ROOT / "CMakeLists.txt", f"{REMOTE}/CMakeLists.txt", copy=True)
    directories = ("rapide", "examples", "test") if tests else ("rapide", "examples")
    for directory in directories:
        image = image.add_local_dir(
            ROOT / directory, f"{REMOTE}/{directory}", copy=True,
            ignore=lambda p: "__pycache__" in p.parts or p.suffix == ".pyc"
            or "newton_contacts" in p.parts or "newton" in p.parts
            or p.name.startswith("test_newton_"),
        )
    return image


def build_cuda(image: modal.Image, targets: str, *, tests: bool, parallel: int = 2,
               contact_rows: int = 224, architectures: str = "80;89;90;120") -> modal.Image:
    # Conan runs before CMakeLists.txt is copied, so no root preset is generated.
    return image.run_commands(
        f"{UV} cmake -S . -B build/Release -G Ninja "
        "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
        "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
        f"-DBUILD_TESTING={'ON' if tests else 'OFF'} -DRAPIDE_GPU_CONTACT_ROWS={contact_rows} "
        f"'-DCMAKE_CUDA_ARCHITECTURES={architectures}'",
        f"{UV} cmake --build build/Release --parallel {parallel} --target {targets}",
    )
