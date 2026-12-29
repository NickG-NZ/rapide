"""Untimed ABA iteration counts on the paired benchmark's GPU build."""
import subprocess

import modal

from tools.modal_driven import REMOTE, ROOT, bench, build, configure, gpu

app = modal.App("rapide-hold-replay")
image = (
    bench.add_local_file(ROOT / "tools/driven/trace.cpp", f"{REMOTE}/driven/trace.cpp", copy=True)
    .run_commands(
        "printf '\\n%s\\n' 'add_executable(trace trace.cpp ../examples/foot_collision.cu)' "
        "'target_include_directories(trace PRIVATE ..)' "
        "'target_link_libraries(trace PRIVATE aba)' >> driven/CMakeLists.txt",
        configure, f"{build} trace",
    )
)


@app.function(image=image, gpu=gpu, cpu=2, timeout=180)
def measure():
    return {
        "gpu.txt": subprocess.check_output(["nvidia-smi"], text=True),
        "library.txt": subprocess.check_output(["sha256sum", "build/Release/libaba.a"], text=True),
        "trace.csv": subprocess.check_output(["build/Release/trace"], text=True),
    }


@app.local_entrypoint()
def main(output_dir: str = "build/driven-trace"):
    out = ROOT / output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, text in measure.remote().items():
        (out / name).write_text(text)
        print(name, flush=True)
