"""Run accuracy scenarios on one Modal GPU with Rapide's CUDA backend and Newton's solvers.

    uv run --locked --group modal modal run -m benchmarks.accuracy.modal_accuracy \
        --scenarios build/accuracy/scenarios --output build/accuracy/gpu

Each scenario runs in its own container. Engines run sequentially on that
container's GPU and write one compressed trajectory each.
"""

import subprocess
from pathlib import Path

import modal

from tools.gpu.modal_build import REMOTE, ROOT, build_cuda, cuda_dependencies, with_sources

NEWTON = "31c3d9bbfee3068c5315f74d7f3b11084db5fd22"  # Matches pyproject.toml.

app = modal.App("rapide-accuracy")
image = cuda_dependencies(tests=False).run_commands(
    "uv venv /opt/newton --python 3.12",
    f"uv pip install --python /opt/newton/bin/python "
    f"'newton[sim] @ git+https://github.com/newton-physics/newton.git@{NEWTON}' warp-lang==1.20.0 'numpy<3'",
)
image = build_cuda(
    with_sources(image, tests=False), "accuracy_rollout_cuda accuracy_rollout",
    tests=False, architectures="80;89;120",
).add_local_dir(
    ROOT / "benchmarks/accuracy", f"{REMOTE}/benchmarks/accuracy",
    copy=True, ignore=["__pycache__", "*.pyc", "_probe.py"],
)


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
                subprocess.run(["/opt/newton/bin/python", f"{REMOTE}/benchmarks/accuracy/pack_rapide.py", str(raw),
                                str(work), label], check=True, capture_output=True)
                artifacts[f"{name}.{label}.npz"] = (work / f"{name}.{label}.npz").read_bytes()
            else:
                output = work / f"{name}.{label}.npz"
                command = ["/opt/newton/bin/python", f"{REMOTE}/benchmarks/accuracy/newton_rollout.py", str(scenario), kind,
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
