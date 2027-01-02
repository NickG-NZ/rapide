"""Build Rapide's CUDA targets for Modal tests and benchmarks."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "/workspace/rapide"
STAGED_SRC = "/src"
CACHE_MOUNT = "/cache"
UV = "uv run --locked --only-group build"
CUDA_IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
BUILD_JOBS = int(os.environ.get("RAPIDE_MODAL_BUILD_JOBS", "8"))
CACHE_VOLUME_NAME = os.environ.get("RAPIDE_MODAL_BUILD_CACHE", "rapide-cuda-build-cache")

GPU_ARCHITECTURES = {
    "L4": "89",
    "A100": "80",
    "H100": "90",
    "RTX-PRO-6000": "120",
}
DEP_FILES = ("pyproject.toml", "uv.lock", ".python-version", "conanfile.py", "conan.lock")

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")


def _ignore_non_newton(path: Path) -> bool:
    return (
        "__pycache__" in path.parts
        or path.suffix == ".pyc"
        or "newton_contacts" in path.parts
        or "newton" in path.parts
        or path.name.startswith("test_newton_")
    )


def _ignore_pyc(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix == ".pyc"


def cuda_dependencies(*, tests: bool) -> modal.Image:
    """Cache the compiler and locked dependencies independently of Rapide sources."""
    image = (
        modal.Image.from_registry(CUDA_IMAGE, add_python="3.12")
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
            ignore=_ignore_non_newton,
        )
    return image


def with_mounted_sources(
    image: modal.Image, *, tests: bool, include_newton: bool = False
) -> modal.Image:
    """Mount native inputs at startup (copy=False) for incremental volume builds."""
    image = image.add_local_file(ROOT / "CMakeLists.txt", f"{STAGED_SRC}/CMakeLists.txt", copy=False)
    directories = ("rapide", "examples", "test") if tests else ("rapide", "examples")
    ignore = _ignore_pyc if include_newton else _ignore_non_newton
    for directory in directories:
        image = image.add_local_dir(
            ROOT / directory, f"{STAGED_SRC}/{directory}", copy=False, ignore=ignore
        )
    return image


def build_cuda(image: modal.Image, targets: str, *, tests: bool, parallel: int = 2,
               constraint_rows: int = 224, joint_rows: int = 128, architectures: str = "80;89;90;120") -> modal.Image:
    # Conan runs before CMakeLists.txt is copied, so no root preset is generated.
    return image.run_commands(
        f"{UV} cmake -S . -B build/Release -G Ninja "
        "-DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake "
        "-DCMAKE_BUILD_TYPE=Release -DRAPIDE_WITH_CUDA=ON "
        f"-DBUILD_TESTING={'ON' if tests else 'OFF'} -DRAPIDE_GPU_CONSTRAINT_ROWS={constraint_rows} -DRAPIDE_GPU_JOINT_ROWS={joint_rows} "
        f"'-DCMAKE_CUDA_ARCHITECTURES={architectures}'",
        f"{UV} cmake --build build/Release --parallel {parallel} --target {targets}",
    )


def dependency_fingerprint(root: Path) -> str:
    """Hash dependency inputs so toolchain or lockfile updates use a fresh cache."""
    digest = hashlib.sha256()
    digest.update(CUDA_IMAGE.encode())
    for name in DEP_FILES:
        path = root / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    profiles = root / "conan/profiles"
    for path in sorted(p for p in profiles.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def make_cache_key(root: Path, *, arch: str, constraint_rows: int, joint_rows: int, newton: bool) -> str:
    arch_tag = arch.replace(";", "_")
    kind = "newton" if newton else "cuda"
    return f"{kind}-sm{arch_tag}-rows{constraint_rows}-joints{joint_rows}-{dependency_fingerprint(root)}"


def _max_mtime_ns(root: Path) -> int:
    newest = 0
    if not root.exists():
        return newest
    for dirpath, _, filenames in os.walk(root):
        for filename in filenames:
            try:
                mtime = os.stat(os.path.join(dirpath, filename)).st_mtime_ns
                if mtime > newest:
                    newest = mtime
            except FileNotFoundError:
                pass
    return newest


def sync_sources(src_root: Path, dst_root: Path, build_dir: Path) -> tuple[int, int, int]:
    """Mirror mounted sources by content so unchanged files keep their mtimes."""
    staged: dict[Path, Path] = {}
    for dirpath, _, filenames in os.walk(src_root):
        base = Path(dirpath)
        for filename in filenames:
            full = base / filename
            staged[full.relative_to(src_root)] = full

    removed = 0
    if dst_root.exists():
        for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False):
            base = Path(dirpath)
            for filename in filenames:
                full = base / filename
                if full.relative_to(dst_root) not in staged:
                    full.unlink()
                    removed += 1
            for dirname in dirnames:
                sub = base / dirname
                try:
                    sub.rmdir()
                except OSError:
                    pass

    # Guard against minor clock skew across Modal workers so newly synced files
    # are strictly newer than any existing Ninja outputs.
    max_build = _max_mtime_ns(build_dir)
    now = time.time_ns()
    if max_build and now <= max_build:
        time.sleep(min(5.0, (max_build - now) / 1e9 + 0.05))

    changed = 0
    for rel, src_path in staged.items():
        dst_path = dst_root / rel
        data = src_path.read_bytes()
        mode = src_path.stat().st_mode & 0o777
        if dst_path.exists() and not dst_path.is_symlink():
            st = dst_path.stat()
            if st.st_size == len(data) and dst_path.read_bytes() == data:
                if (st.st_mode & 0o777) != mode:
                    os.chmod(dst_path, mode)
                continue
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(data)
        os.chmod(dst_path, mode)
        changed += 1
    return changed, removed, len(staged)


def build_in_volume(
    volume: modal.Volume,
    *,
    cache_key: str,
    arch: str,
    constraint_rows: int,
    joint_rows: int,
    targets: list[str],
    tests: bool = True,
    newton: bool = False,
    clean: bool = False,
) -> dict[str, object]:
    """Incrementally configure and build selected CUDA targets in a Modal Volume."""
    started = time.monotonic()
    volume.reload()
    workspace = Path(CACHE_MOUNT) / "workspaces" / cache_key
    src_dir = workspace / "src"
    build_dir = workspace / "build"
    if clean and workspace.exists():
        shutil.rmtree(workspace)
    src_dir.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    changed, removed, total = sync_sources(Path(STAGED_SRC), src_dir, build_dir)
    cmake = f"{REMOTE}/.venv/bin/cmake"
    ninja = f"{REMOTE}/.venv/bin/ninja"
    toolchain = f"{REMOTE}/build/Release/generators/conan_toolchain.cmake"
    env = {**os.environ, "PATH": f"{REMOTE}/.venv/bin:{os.environ.get('PATH', '')}"}

    configure_cmd = [
        cmake, "-S", str(src_dir), "-B", str(build_dir), "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DRAPIDE_WITH_CUDA=ON",
        f"-DBUILD_TESTING={'ON' if tests else 'OFF'}",
        f"-DRAPIDE_GPU_CONSTRAINT_ROWS={constraint_rows}",
        f"-DRAPIDE_GPU_JOINT_ROWS={joint_rows}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
    ]
    if newton:
        configure_cmd += [
            "-DRAPIDE_WITH_NEWTON_CONTACTS=ON",
            f"-DPython3_EXECUTABLE={REMOTE}/.venv/bin/python",
        ]

    config_stamp = build_dir / ".cmake_config.json"
    expected_config = json.dumps({"configure_cmd": configure_cmd}, sort_keys=True)
    needs_configure = (
        not (build_dir / "build.ninja").exists()
        or not config_stamp.exists()
        or config_stamp.read_text() != expected_config
    )

    dirty = clean or changed > 0 or removed > 0 or needs_configure
    build_id = uuid.uuid4().hex
    try:
        if needs_configure:
            print(f"[build] configuring {cache_key} (sm_{arch}, rows={constraint_rows}, joint rows={joint_rows})", flush=True)
            subprocess.run(configure_cmd, cwd=REMOTE, env=env, check=True)
            config_stamp.write_text(expected_config)

        build_cmd = [
            cmake, "--build", str(build_dir),
            "--parallel", str(BUILD_JOBS),
            "--target", *targets,
        ]
        print(
            f"[build] key={cache_key} synced={changed}/{total} removed={removed} "
            f"targets={' '.join(targets)}",
            flush=True,
        )
        lines: list[str] = []
        with subprocess.Popen(
            build_cmd, cwd=REMOTE, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                lines.append(line)
            code = proc.wait()
        if code:
            raise subprocess.CalledProcessError(code, build_cmd)
        no_work = any("ninja: no work to do." in line for line in lines)
        if not no_work:
            dirty = True

        id_file = build_dir / ".build_id"
        if dirty or not id_file.exists():
            id_file.write_text(build_id + "\n")
            dirty = True
        else:
            build_id = id_file.read_text().strip()
    finally:
        # Persist even partial .o progress on compile failures so the next fix is incremental.
        if dirty:
            volume.commit()

    elapsed = round(time.monotonic() - started, 2)
    print(f"[build] finished in {elapsed:.2f}s (dirty={dirty})", flush=True)
    return {
        "cache_key": cache_key,
        "build_dir": str(build_dir),
        "build_id": build_id,
        "build_seconds": elapsed,
        "synced_files": changed,
        "removed_files": removed,
        "total_files": total,
    }


def prepare_runtime_build(volume: modal.Volume, build_dir: str, build_id: str) -> Path:
    volume.reload()
    path = Path(build_dir)
    if build_id:
        actual = (path / ".build_id").read_text().strip()
        if actual != build_id:
            raise RuntimeError(
                f"Build cache mismatch in {build_dir}: expected {build_id}, found {actual}"
            )
    return path
