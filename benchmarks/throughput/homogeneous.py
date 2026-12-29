"""Paired throughput measurements shared by the local and Modal runners."""

from pathlib import Path
import subprocess

# Match github.com/skild-ai/steel/blob/v0.4.0/examples/pyproject.toml.
# Isolate the fork from the Newton source used to generate Rapide's kernels.
revision = "4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b"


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
