"""Materialize the measured six-row solver without touching a controller worktree."""
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BASE = "f4d39a18dbdc0df478a9cfe12e64780e6d15d617"
PATCH = ROOT / ".notes/validation/driven-h100/maximal.patch.gz"
EXPECTED = "2fee93e632de2253b6d41b7ddf6aaa6729ac770b626a9c631a46c5a3a2ad53e9"


def verify(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != EXPECTED:
        raise ValueError(f"Unexpected maximal source in {folder}. Preserve it before rebuilding.")


def prepare(dest):
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
            stage = Path(scratch)
            archive = subprocess.check_output(["git", "archive", BASE, "rapide"], cwd=ROOT)
            subprocess.run(["tar", "-xf", "-"], cwd=stage, input=archive, check=True)
            subprocess.run(
                ["git", "apply", "--whitespace=nowarn",
                 "--directory=" + stage.relative_to(ROOT).as_posix(), "-"],
                cwd=ROOT, input=gzip.decompress(PATCH.read_bytes()), check=True,
            )
            verify(stage / "rapide")
            (stage / "rapide").rename(dest)
    verify(dest)
    return dest


if __name__ == "__main__":
    print(prepare(ROOT / "build/driven-maximal/rapide"))
