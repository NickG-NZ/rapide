"""Cache only the motion capture and metadata for GAUGE textile trials."""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

REVISION = "db3efbc0f4a912fa48557cabc95270cab7fc2495"
ROOT = f"https://huggingface.co/datasets/introvoyz042/GAUGE-Dataset/resolve/{REVISION}"
FABRICS = {
    "oxford": "Oxford fabric",
    "leather": "synthetic leather",
    "nylon": "nylon taslan",
    "satin": "satin",
    "suit": "uniform cloth",
    "cotton": "rayon",
}


FLING_TRIALS = {
    "oxford": 25,
    "leather": 25,
    "nylon": 22,
    "satin": 21,
    "suit": 22,
    "cotton": 20,
}


def trials(task, key, limit):
    count = 20 if task == "bending" else FLING_TRIALS[key]
    return range(1, min(count, limit) + 1)


def fetch(cache, remote, name):
    path = cache / name
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / "file.json"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--max-time",
                "90",
                f"{ROOT}/{quote(remote)}",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        json.loads(tmp.read_bytes())
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--task", choices=["bending", "flinging"], default="bending")
    parser.add_argument("--fabric", choices=FABRICS, action="append")
    parser.add_argument("--trials", type=int, default=25, choices=range(1, 26))
    args = parser.parse_args()
    cache = args.cache / REVISION / args.task
    fetch(cache, f"metadata/textile/textile {args.task}.json", "metadata.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        requests = [
            pool.submit(
                fetch,
                cache,
                f"data/textile/textile {args.task}/json/{FABRICS[key]}/{n}.json",
                f"{key}/{n}.json",
            )
            for key in args.fabric or FABRICS
            for n in trials(args.task, key, args.trials)
        ]
        for request in requests:
            request.result()


if __name__ == "__main__":
    main()
