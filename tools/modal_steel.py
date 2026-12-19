"""Run the Steel reference separately from Rapide's native build."""

import os
import subprocess
from pathlib import Path

import modal

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
root = Path(__file__).resolve().parents[1]
app = modal.App("rapide-steel-reference")
# Match github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml.
# Isolate the fork from the Newton source used to generate Rapide's kernels.
revision = "4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ca-certificates")
    .uv_pip_install("uv==0.9.7")
    .env({"UV_DEFAULT_INDEX": "https://pypi.org/simple"})
    .workdir("/benchmark")
    .run_commands(
        "uv venv .venv",
        f"uv pip install 'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
        "warp-lang==1.20.0 numpy==2.5.5",
    )
).add_local_file(
    root / "examples/newton_contacts/steel_benchmark.py", "/benchmark/newton_contacts/steel_benchmark.py"
).add_local_file(
    root / "examples/newton_contacts/steel_robots.py", "/benchmark/newton_contacts/steel_robots.py"
).add_local_file(
    root / "examples/newton_contacts/steel_feet.py", "/benchmark/newton_contacts/steel_feet.py"
).add_local_dir(root / "examples/models/robots", "/benchmark/models/robots")


@app.function(image=image, gpu="L4", cpu=2, memory=8192, timeout=900)
def benchmark(robots: bool = False, large: bool = False, feet: bool = False):
    gpu = subprocess.check_output(["nvidia-smi"], text=True)
    if feet:
        subprocess.run([".venv/bin/python", "newton_contacts/steel_feet.py"], check=True)
        return {"gpu.txt": gpu, "feet.csv": Path("feet.csv").read_text(), "newton.txt": revision + "\n"}
    script = "steel_robots.py" if robots else "steel_benchmark.py"
    command = [".venv/bin/python", f"newton_contacts/{script}"]
    if large:
        command.append("--large")
    subprocess.run(command, check=True)
    if large and not robots:
        return {"gpu.txt": gpu, "four-bar.csv": Path("four-bar.csv").read_text(),
                "newton.txt": revision + "\n"}
    if robots:
        return {"gpu.txt": gpu, "robots.csv": Path("robots.csv").read_text(),
                "poses.csv": Path("poses.csv").read_text(), "newton.txt": revision + "\n"}
    return {
        "gpu.txt": gpu,
        "steel.csv": Path("steel.csv").read_text(),
        "four-bar.csv": Path("four-bar.csv").read_text(),
        "newton.txt": revision + "\n",
    }


@app.local_entrypoint()
def main(output_dir: str = "build/modal-steel-040", robots: bool = False, large: bool = False, feet: bool = False):
    # The CPU-side model builder materializes 1.57M links for the largest G1 batch.
    target = benchmark.with_options(memory=24576) if large and robots else benchmark
    if feet and (robots or large):
        raise ValueError("--feet is a separate benchmark")
    artifacts = target.remote(robots, large, feet)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (destination / name).write_text(content)
        if name != "poses.csv":
            print(content)
