"""Paired, single-model throughput runs. Invoke with modal run -m tools.modal_homogeneous."""

from pathlib import Path
import subprocess

import modal

from tools.modal_cuda import REMOTE, ROOT, image
from tools.modal_steel import revision

app = modal.App("rapide-homogeneous")
image = image.run_commands(
    "uv venv /opt/steel",
    "uv pip install --python /opt/steel/bin/python "
    f"'newton @ git+https://github.com/skild-ai/newton.git@{revision}' "
    "warp-lang==1.20.0 numpy==2.5.5",
).add_local_dir(
    ROOT / "examples/newton_contacts", f"{REMOTE}/examples/newton_contacts",
    ignore=["__pycache__", "*.pyc"],
)


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=3600)
def benchmark(sizes: list[int], study: str, steps: int = 50):
    yield from run_benchmarks(sizes, study, Path(REMOTE), Path("/opt/steel/bin/python"), steps)


def run_benchmarks(sizes: list[int], study: str, root: Path, steel_python: Path,
                   steps: int = 50):
    """Return completed measurements incrementally, even if a later case runs out of memory."""
    import tempfile

    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "device.txt", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total,power.limit",
         "--format=csv"], text=True,
    )
    yield "newton.txt", revision + "\n"
    for worlds in sizes:
        for group, names in (
            ("joint", ["four_bar"]),
            ("robot", ["fr3", "anymal_c", "g1_arms", "h1", "g1", "payload", "inline_four"]),
            ("foot", ["g1_feet", "anymal_c_feet", "h1_feet"]),
        ):
            if study in ("contacts", "friction"):
                if group != "foot":
                    continue
                suffix = "_study" if study == "contacts" else "_sweep"
                names = [name + suffix for name in names]
            if study == "joints" and group == "foot":
                continue
            if study == "joints" and group == "robot":
                names[names.index("payload")] = "payload_study"
            if study == "sparse" and group != "robot":
                continue
            if study in ("best", "sparse"):
                loops = {"four_bar", "payload", "inline_four"}
                names = [name + "_study" if group == "foot" or name in loops else name
                         for name in names]
            if worlds > 16384 and group != "robot" and study != "friction":
                continue
            if worlds > 32768:
                names = ["g1"]
            prefix = f"{worlds}/{group}/"
            with tempfile.TemporaryDirectory() as tmp:
                presets = ["default", "tuned"]
                if group == "foot" and study != "friction":
                    presets.append("relaxed")
                if group in ("joint", "robot") and study in ("best", "sparse"):
                    presets.append("mixed")
                for preset in presets:
                    print(prefix, "Rapide", preset, flush=True)
                    args = [str(root / "build/Release" / f"gpu_{group}_benchmark")]
                    if group != "joint":
                        args.append(f"rapide-{preset}-poses.csv")
                    # Only the foot benchmark takes a rollout length.
                    length = [str(steps)] if steps != 50 else []
                    proc = subprocess.run(args + [str(worlds), preset] + length, cwd=tmp,
                                          text=True, capture_output=True)
                    yield prefix + f"rapide-{preset}.csv", proc.stdout
                    if proc.returncode or proc.stderr:
                        print(proc.stderr[-400:], flush=True)
                        yield prefix + f"rapide-{preset}.log", f"exit={proc.returncode}\n" + proc.stderr
                print(prefix, "Steel", flush=True)
                args = [str(steel_python), str(root / "examples/newton_contacts/steel_homogeneous.py"),
                        str(worlds), f"--steps={steps}", *names]
                with subprocess.Popen(args, cwd=tmp, text=True, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT) as proc:
                    log = []
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        log.append(line)
                if proc.returncode:
                    yield prefix + "steel.log", f"exit={proc.returncode}\n" + "".join(log)
                for path in Path(tmp).glob("*.csv"):
                    yield prefix + path.name, path.read_text()


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=3600)
def diagnose(sizes: list[int], steps: int):
    """Trace each foot rollout step and retry the first refused step."""
    yield "device.txt", subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv"],
        text=True)
    for worlds in sizes:
        for preset in ("default", "tuned"):
            print(worlds, preset, flush=True)
            proc = subprocess.run(
                [f"{REMOTE}/build/Release/gpu_foot_benchmark", "--diagnose", str(steps),
                 str(worlds), preset], text=True, capture_output=True)
            yield f"{worlds}/{preset}.csv", proc.stdout
            yield f"{worlds}/{preset}-trace.txt", proc.stderr


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=3600)
def replay(states: dict[str, str]):
    """Repeat saved steps with increasing iteration limits."""
    import tempfile

    for preset, text in states.items():
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
            file.write(text)
            file.flush()
            proc = subprocess.run(
                [f"{REMOTE}/build/Release/gpu_foot_benchmark", "--replay", file.name, preset],
                text=True, capture_output=True)
        yield f"{preset}.csv", proc.stdout + proc.stderr


@app.function(image=image, gpu="L4", cpu=4, memory=49152, timeout=3600)
def walk(seconds: float, sizes: list[int], limits: list[str]):
    """ANYmal C walking under a pretrained policy, per servo torque limit."""
    for worlds in sizes:
        for limit in limits:
            proc = subprocess.run(
                [f"{REMOTE}/build/Release/gpu_foot_benchmark", "--walk", str(seconds),
                 str(worlds), *limit.split(":")], text=True, capture_output=True)
            yield f"walk-{worlds}-{limit}.csv", proc.stdout
            yield f"walk-{worlds}-{limit}.log", f"exit={proc.returncode}\n" + proc.stderr


@app.local_entrypoint()
def main(gpu: str = "L4", worlds: str = "4096,1024,16384,65536",
         output_dir: str = "build/homogeneous", study: str = "", steps: int = 50,
         trace: bool = False, replay_dir: str = "", walk_seconds: float = 0,
         walk_limits: str = "inf"):
    sizes = [int(n) for n in worlds.split(",")]
    if walk_seconds:
        save_results(Path(output_dir) / "walk" / gpu.lower(),
                     walk.with_options(gpu=gpu).remote_gen(walk_seconds, sizes,
                                                           walk_limits.split(",")))
        return
    if replay_dir:
        # Saved pre-step states, one file per preset: default.txt, tuned.txt.
        states = {p.stem: p.read_text() for p in Path(replay_dir).glob("*.txt")}
        save_results(Path(replay_dir) / "sweep",
                     replay.with_options(gpu=gpu).remote_gen(states))
        return
    if trace:
        output = Path(output_dir) / f"diagnose-{steps}" / gpu.lower()
        save_results(output, diagnose.with_options(gpu=gpu).remote_gen(sizes, steps))
        return
    if any(n < 8 or n % 8 or n > 65536 for n in sizes):
        raise ValueError("Use multiples of eight from 8 to 65536")
    output = Path(output_dir) / gpu.lower()
    if study:
        folders = {"joints": "repeat", "contacts": "repeat-contact", "friction": "friction",
                   "best": "best", "sparse": "sparse"}
        if study not in folders:
            raise ValueError("Use --study joints, contacts, friction, best or sparse")
        limit = 32768 if study in ("sparse", "friction") else 16384
        if max(sizes) > limit:
            raise ValueError(f"Use --study {study} up to {limit} worlds")
        output = output.parent / folders[study] / output.name
    if steps != 50:
        # Longer rollouts compare contact solvers once the first impact has passed.
        if study != "friction" or steps < 50 or steps % 2:
            raise ValueError("Use an even --steps above 50 with --study friction")
        output = output.parent.with_name(f"friction-{steps}") / output.name
    # Pin the exact GPU. Modal can otherwise upgrade H100 requests to H200.
    request = "H100!" if gpu.upper() == "H100" else gpu
    save_results(output, benchmark.with_options(gpu=request, timeout=3600 * max(1, steps // 500))
                 .remote_gen(sizes, study, steps))


def save_results(output: Path, results):
    failures = []
    for name, content in results:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if name.endswith(".log") and not content.startswith("exit=0\n"):
            failures.append(name)
    if failures:
        raise RuntimeError(f"See partial results and diagnostics in {output}: {failures}")
