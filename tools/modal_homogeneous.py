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
def benchmark(sizes: list[int], study: str):
    """Return completed measurements incrementally, even if a later case runs out of memory."""
    import tempfile

    yield "gpu.txt", subprocess.check_output(["nvidia-smi"], text=True)
    yield "newton.txt", revision + "\n"
    for worlds in sizes:
        for group, names in (
            ("joint", ["four_bar"]),
            ("robot", ["fr3", "anymal_c", "g1_arms", "h1", "g1", "payload", "inline_four"]),
            ("foot", ["g1_feet", "anymal_c_feet", "h1_feet"]),
        ):
            if study == "contacts":
                if group != "foot":
                    continue
                names = [name + "_study" for name in names]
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
            if worlds > 16384 and group != "robot":
                continue
            if worlds > 32768:
                names = ["g1"]
            prefix = f"{worlds}/{group}/"
            with tempfile.TemporaryDirectory() as tmp:
                presets = ["default", "tuned"]
                if group == "foot":
                    presets.append("relaxed")
                if group in ("joint", "robot") and study in ("best", "sparse"):
                    presets.append("mixed")
                for preset in presets:
                    print(prefix, "Rapide", preset, flush=True)
                    args = [f"{REMOTE}/build/Release/gpu_{group}_benchmark"]
                    if group != "joint":
                        args.append(f"rapide-{preset}-poses.csv")
                    proc = subprocess.run(args + [str(worlds), preset], cwd=tmp,
                                          text=True, capture_output=True)
                    yield prefix + f"rapide-{preset}.csv", proc.stdout
                    if proc.returncode or proc.stderr:
                        print(proc.stderr[-400:], flush=True)
                        yield prefix + f"rapide-{preset}.log", f"exit={proc.returncode}\n" + proc.stderr
                print(prefix, "Steel", flush=True)
                args = ["/opt/steel/bin/python", f"{REMOTE}/examples/newton_contacts/steel_homogeneous.py",
                        str(worlds), *names]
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


@app.local_entrypoint()
def main(gpu: str = "L4", worlds: str = "4096,1024,16384,65536",
         output_dir: str = "build/homogeneous", study: str = ""):
    sizes = [int(n) for n in worlds.split(",")]
    if any(n < 8 or n % 8 or n > 65536 for n in sizes):
        raise ValueError("Use multiples of eight from 8 to 65536")
    output = Path(output_dir) / gpu.lower()
    if study:
        folders = {"joints": "repeat", "contacts": "repeat-contact",
                   "best": "best", "sparse": "sparse"}
        if study not in folders:
            raise ValueError("Use --study joints, contacts, best or sparse")
        limit = 32768 if study == "sparse" else 16384
        if max(sizes) > limit:
            raise ValueError(f"Use --study {study} up to {limit} worlds")
        output = output.parent / folders[study] / output.name
    failures = []
    for name, content in benchmark.with_options(gpu=gpu).remote_gen(sizes, study):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if name.endswith(".log") and not content.startswith("exit=0\n"):
            failures.append(name)
    if failures:
        raise RuntimeError(f"See partial results and diagnostics in {output}: {failures}")
