"""Build once, then run the CUDA suite in parallel parts, one GPU each."""
from pathlib import Path
import os
import subprocess
import time

from tools.gpu.modal_build import CACHE_MOUNT, GPU_ARCHITECTURES, ROOT, make_cache_key, prepare_runtime_build
from tools.gpu.modal_cuda import (
    CONSTRAINT_ROWS, JOINT_ROWS, app, build_cache, build_cuda_targets, dependency_image,
)

TARGETS = ["test_robot_models", "test_gpu_packing", "test_cuda", "gpu_batch_rollout"]


@app.function(image=dependency_image, volumes={CACHE_MOUNT: build_cache}, gpu="L4", cpu=2,
              memory=8192, timeout=1200)
def part(name: str, commands: list[list[str]], build_dir: str, build_id: str):
    binaries = prepare_runtime_build(build_cache, build_dir, build_id)
    out, code, start = "", 0, time.time()
    for command in commands:
        try:
            r = subprocess.run([str(binaries / command[0]), *command[1:]], capture_output=True,
                               text=True, timeout=600)
            out += r.stdout + r.stderr
            code = code or r.returncode
        except subprocess.TimeoutExpired as e:
            out += (e.stdout or b"").decode() + "\nTIMEOUT\n"
            code = code or 124
    return name, code, time.time() - start, out


@app.local_entrypoint()
def shards(output_dir: str, count: int = 4, only: str = ""):
    arch = GPU_ARCHITECTURES["L4"]
    start = time.time()
    info = build_cuda_targets.remote(
        cache_key=make_cache_key(ROOT, arch=arch, constraint_rows=CONSTRAINT_ROWS,
                                 joint_rows=JOINT_ROWS, newton=False),
        arch=arch, constraint_rows=CONSTRAINT_ROWS, joint_rows=JOINT_ROWS, targets=TARGETS)
    print(f"build {time.time() - start:.0f}s", flush=True)
    jobs = {"scene": [["test_cuda", "[scene]", "--durations", "yes"]],
            "other": [["test_robot_models"], ["test_gpu_packing"], ["gpu_batch_rollout"]]}
    for i in range(count):
        jobs[f"suite{i}"] = [["test_cuda", "~[scene]", "--shard-count", str(count),
                              "--shard-index", str(i), "--durations", "yes"]]
    if only:
        jobs = {k: v for k, v in jobs.items() if k in only.split(",")}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    args = [(k, v, str(info["build_dir"]), str(info["build_id"])) for k, v in jobs.items()]
    bad = []
    for name, code, seconds, text in part.starmap(args, order_outputs=False):
        (out / f"{name}.txt").write_text(text)
        if code:
            bad.append(name)
        shown = text if code else text[-300:]
        print(f"=== {name}: exit {code}, {seconds:.0f}s\n{shown[-6000:] if name != 'other' or code else ''}", flush=True)
    raise SystemExit(f"failed: {bad}" if bad else 0)
