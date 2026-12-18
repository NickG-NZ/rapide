"""Compare the two joint solvers in one Modal L4 allocation."""

from pathlib import Path
import subprocess
import sys

import modal

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from modal_cuda import REMOTE, UV, image

app = modal.App("rapide-joint-retry")

# The production image already contains the current CUDA library and tests.
# Build the same harness twice, changing only the four solver sources.
baseline = ROOT / "build/retry-baseline"
if modal.is_local():
    baseline.mkdir(parents=True, exist_ok=True)
    for name in ("batch.cpp", "kernels.cu", "kernels.hpp", "joints.hpp"):
        source = subprocess.check_output(
            ["git", "show", f"2ea60f6:rapide/gpu/{name}"], cwd=ROOT
        )
        (baseline / name).write_bytes(source)

build = f"{UV} cmake --build build/Release --parallel 2 --target retry"
paired = (
    image.add_local_file(
        Path(__file__).with_name("retry.cpp"), f"{REMOTE}/retry.cpp", copy=True
    )
    .run_commands(
        "printf '\\nadd_executable(retry retry.cpp)\\n"
        "target_link_libraries(retry PRIVATE rapide_cuda CUDA::cudart CUDA::cusolver)\\n"
        "target_link_options(retry PRIVATE -Wl,--wrap=cusolverDnDsyevjBatched)\\n' "
        ">> CMakeLists.txt",
        f"{UV} cmake -S . -B build/Release",
        build,
        "cp build/Release/retry after",
    )
    .add_local_dir(baseline, f"{REMOTE}/before-src", copy=True)
    .run_commands(
        "cp before-src/* rapide/gpu/",
        build,
        "cp build/Release/retry before",
    )
)


@app.function(image=paired, gpu="L4", cpu=2, memory=8192, timeout=1200, serialized=True)
def measure() -> dict[str, str]:
    def run(*args):
        result = subprocess.run(args, capture_output=True, text=True, timeout=300)
        print(result.stdout, result.stderr, flush=True)
        result.check_returncode()
        return result.stdout

    # Only the retry executable is relinked with the old library.
    artifacts = {
        "gpu.txt": run("nvidia-smi"),
        "packing.txt": run("build/Release/test_gpu_packing"),
        "cuda.txt": run("build/Release/test_cuda"),
    }
    rows = []
    for index, worlds in enumerate((4096, 8192, 16384, 32768, 65536)):
        rounds = 4 if worlds == 4096 else 1
        for pair in range(rounds):
            order = ("before", "after")
            if (index + pair) % 2:
                order = order[::-1]
            for version in order:
                data = run(f"./{version}", version, str(worlds)).splitlines()
                if not rows:
                    rows.append("pair," + data[0])
                rows.extend(f"{pair + 1},{line}" for line in data[1:])
    artifacts["retry.csv"] = "\n".join(rows) + "\n"
    return artifacts


@app.local_entrypoint()
def main(output_dir: str = "build/retry-l4"):
    destination = Path(output_dir)
    destination.mkdir(exist_ok=True, parents=True)
    for name, text in measure.remote().items():
        (destination / name).write_text(text)
