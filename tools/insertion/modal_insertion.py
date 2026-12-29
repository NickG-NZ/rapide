"""Run insertion.py cases on Modal GPUs, one container per case.

    uv run --locked --group modal modal run -m tools.insertion.modal_insertion --output build/insertion/grid
"""

import json
from pathlib import Path
import subprocess

import modal

from tools.accuracy.modal_accuracy import REMOTE, ROOT, UV, image as base

app = modal.App("rapide-insertion")
image = base.run_commands(
    f"{UV} cmake --build build/Release --parallel 2 --target contact_insertion",
    "uv pip install --python /opt/newton/bin/python usd-core==25.11",
).add_local_dir(ROOT / "tools/insertion", f"{REMOTE}/tools/insertion", copy=True, ignore=["__pycache__", "*.pyc"])


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=1800, max_containers=8)
def run(job: tuple[str, str, list[str]]) -> tuple[list[dict], dict[str, bytes]]:
    part, phase, cases = job
    work = Path("/tmp/insertion")
    work.mkdir(exist_ok=True)
    results = []
    for case in cases:
        try:
            out = subprocess.run(
                ["/opt/newton/bin/python", f"{REMOTE}/tools/insertion/insertion.py",
                 f"{REMOTE}/build/Release/contact_insertion", str(work), part, phase, *case.split()],
                capture_output=True, text=True, timeout=600)
            line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
            result = json.loads(line[-1][7:]) if line else dict(
                part=part, phase=phase, case=case, failure="crash: " + (out.stdout + out.stderr)[-3000:])
        except subprocess.TimeoutExpired:
            result = dict(part=part, phase=phase, case=case, failure="timeout after 600 s")
        results.append(result)
        print(json.dumps(result), flush=True)
    return results, {p.name: p.read_bytes() for p in work.glob("*.npz")}


@app.local_entrypoint()
def main(output: str = "build/insertion/grid", only: str = "", caps: str = "10,20,32,64", extra: str = ""):
    """`only` filters part-phase names. `extra` adds option=value pairs to every case."""
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    names = only.split(",") if only else ["peg-hold", "peg-insert", "rj45-hold", "rj45-insert"]
    # `extra` may hold several variants separated by semicolons.
    jobs = [(*name.split("-"), [f"cap={c} {variant}".strip()])
            for name in names for c in caps.split(",") for variant in extra.split(";")]
    results = []
    for item in run.map(jobs, return_exceptions=True):
        if isinstance(item, Exception):
            print("FAILED", item)
            continue
        results += item[0]
        for name, content in item[1].items():
            (destination / name).write_bytes(content)
    (destination / "results.json").write_text(json.dumps(results, indent=1) + "\n")
