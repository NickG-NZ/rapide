"""Run the 4096-world Steel reference separately from Rapide's native build."""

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
    root / "examples/newton_contacts/steel_benchmark.py", "/benchmark/steel_benchmark.py"
)


@app.function(image=image, gpu="L4", cpu=2, memory=8192, timeout=900)
def benchmark():
    gpu = subprocess.check_output(["nvidia-smi"], text=True)
    subprocess.run([".venv/bin/python", "steel_benchmark.py"], check=True)
    return {
        "gpu.txt": gpu,
        "steel.csv": Path("steel.csv").read_text(),
        "four-bar.csv": Path("four-bar.csv").read_text(),
        "newton.txt": revision + "\n",
    }


@app.local_entrypoint()
def main(output_dir: str = "build/modal-steel-040"):
    artifacts = benchmark.remote()
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (destination / name).write_text(content)
        print(content)
