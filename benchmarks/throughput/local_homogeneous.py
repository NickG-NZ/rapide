"""Run the sparse paired suite on one local NVIDIA GPU without a Modal account."""

import argparse
from pathlib import Path
import re
import subprocess

from benchmarks.throughput.homogeneous import revision, run_benchmarks, save_results

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steel-python", type=Path, required=True,
                        help="Python in the dedicated Steel virtual environment")
    parser.add_argument("--output-dir", type=Path, default=Path("build/homogeneous/sparse"))
    parser.add_argument("--worlds", default="32768,4096,16384")
    args = parser.parse_args()
    sizes = [int(n) for n in args.worlds.split(",")]
    if any(n < 8 or n % 8 or n > 32768 for n in sizes):
        parser.error("Use multiples of eight from 8 to 32768")
    names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(names) != 1:
        parser.error("Run on a host or container exposing exactly one GPU")
    gpu = names[0].removeprefix("NVIDIA ").removeprefix("GeForce ")
    output = args.output_dir / re.sub(r"[^a-z0-9]+", "-", gpu.lower()).strip("-")
    if output.exists():
        parser.error(f"Choose a fresh output directory to avoid mixing results in {output}")
    if not (ROOT / "build/Release/gpu_robot_benchmark").is_file():
        parser.error("Build the Release gpu_robot_benchmark CUDA target first")
    # Preserve the venv symlink when changing the child process's working directory.
    python = args.steel_python.absolute()
    check = """import importlib.metadata as m, json
source = json.loads(m.distribution("newton").read_text("direct_url.json"))
print(source["vcs_info"]["commit_id"], m.version("warp-lang"), m.version("numpy"))
"""
    versions = subprocess.check_output([python, "-c", check], text=True).strip()
    if versions != f"{revision} 1.20.0 2.5.5":
        parser.error(f"Unexpected Newton, Warp or NumPy version: {versions}")
    save_results(output, run_benchmarks(sizes, "sparse", ROOT, python))


if __name__ == "__main__":
    main()
