"""Pick the CUDA row limits for a scene and, if asked, build with them.

Rapide sets two limits at compile time. RAPIDE_GPU_JOINT_ROWS holds the joint
rows of one world. RAPIDE_GPU_CONSTRAINT_ROWS holds those plus one row per point
if all contacts are frictionless, or three per point if any contact has
friction. Use the smallest limits that fit.

    uv run --locked python tools/gpu/constraint_rows.py --robot anymal_c --contacts 100
    uv run --locked python tools/gpu/constraint_rows.py --hinges 12 --servos --contacts 100 --build
    uv run --locked python tools/gpu/constraint_rows.py --contacts 300 --build gpu_contact_capacity

Run from the repository root. See docs/development.md.
"""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT, MAXIMUM = 224, 1024
JOINT_DEFAULT, JOINT_MAXIMUM = 128, 384
REDUCED_CONTACTS = 32  # Above this, a world with eliminated joints uses the full solve.


def robot_hinges(name: str) -> int:
    """Revolute joints of a fixture in examples/models/robots."""
    path = ROOT / "examples/models/robots" / f"{name}.txt"
    if not path.exists():
        names = sorted(p.stem for p in path.parent.glob("*.txt"))
        raise SystemExit(f"Unknown robot {name!r}; choose from {', '.join(names)}")
    links = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return sum(1 for link in links if int(link[1]) >= 0)


def required(joint_rows: int, contacts: int, frictionless: bool) -> int:
    return joint_rows + contacts * (1 if frictionless else 3)


def limit_for(rows: int, default: int) -> int:
    """The smallest allowed build value that holds this many rows."""
    return max(default, -(-rows // 32) * 32)


def bytes_per_world(rows: int, limit: int) -> int:
    """Approximate device memory of the contact workspace for one world.

    Two dense rows-by-rows matrices dominate. Each of the two contact reports
    stores one impulse per row of the build limit.
    """
    return 2 * 8 * rows * rows + 200 * rows + 2 * (8 * limit + 80)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    joints = parser.add_mutually_exclusive_group()
    joints.add_argument("--robot", help="fixture in examples/models/robots, such as g1, h1 or anymal_c")
    joints.add_argument("--hinges", type=int, help="number of revolute joints (five rows each)")
    joints.add_argument("--joint-rows", type=int, help="joint rows per world, if not all joints are revolute")
    parser.add_argument("--servos", action="store_true", help="a servo on every revolute joint (one more row each)")
    parser.add_argument("--contacts", type=int, required=True, help="most contacts in one world in one step")
    parser.add_argument("--frictionless", action="store_true", help="every contact has zero friction (one row each)")
    parser.add_argument("--worlds", type=int, default=4096, help="worlds, for the memory estimate (default 4096)")
    parser.add_argument("--build", nargs="*", metavar="TARGET",
                        help="configure and build with the chosen value; optional targets")
    parser.add_argument("--preset", default="conan-release", help="CMake preset (default conan-release)")
    args = parser.parse_args()

    if args.servos and not args.robot and args.hinges is None:
        raise SystemExit("--servos needs --robot or --hinges; include servo rows in --joint-rows")
    if args.robot or args.hinges is not None:
        joint_rows = (6 if args.servos else 5) * (robot_hinges(args.robot) if args.robot else args.hinges)
    else:
        joint_rows = args.joint_rows or 0
    if joint_rows < 0 or args.contacts < 0 or args.worlds < 1:
        raise SystemExit("Counts must not be negative")
    if joint_rows > JOINT_MAXIMUM:
        raise SystemExit(f"{joint_rows} joint rows exceed the {JOINT_MAXIMUM} the CUDA backend supports")

    rows = required(joint_rows, args.contacts, args.frictionless)
    per_contact = 1 if args.frictionless else 3
    print(f"Joint rows per world:   {joint_rows}")
    print(f"Contact rows per world: {args.contacts} x {per_contact} = {args.contacts * per_contact}")
    print(f"Rows needed:            {rows}")
    if rows > MAXIMUM:
        most = (MAXIMUM - joint_rows) // per_contact
        print(f"\nThis exceeds the largest build value, {MAXIMUM}: a CUDA block has at most 1024 threads.")
        print(f"With {joint_rows} joint rows the most contacts per world is {most}.")
        return 1
    joint_limit = limit_for(joint_rows, JOINT_DEFAULT)
    # The build keeps room for 32 frictional contacts beside the joint limit.
    limit = max(limit_for(rows, DEFAULT), joint_limit + 3 * REDUCED_CONTACTS)
    print(f"RAPIDE_GPU_JOINT_ROWS:      {joint_limit}" + (" (the default)" if joint_limit == JOINT_DEFAULT else ""))
    print(f"RAPIDE_GPU_CONSTRAINT_ROWS: {limit}" + (" (the default)" if limit == DEFAULT else ""))
    # Batch reserves space for tangents before it knows the friction values.
    # Grouped launches reuse matrix storage across groups of worlds.
    stride = min(limit, max(1, joint_rows + 3 * args.contacts))
    memory = bytes_per_world(stride, limit) * args.worlds
    print(f"Contact workspace:      about {memory / 2**30:.2f} GiB for {args.worlds} worlds without grouping")
    if joint_rows and args.contacts > REDUCED_CONTACTS and not args.frictionless:
        print(f"\nNote: with more than {REDUCED_CONTACTS} frictional contacts a world with joints does not use the")
        print("reduced solve that eliminates its joints first; it solves all rows together, which is slower.")

    configure = ["cmake", "--preset", args.preset, "-DRAPIDE_WITH_CUDA=ON",
                 f"-DRAPIDE_GPU_CONSTRAINT_ROWS={limit}", f"-DRAPIDE_GPU_JOINT_ROWS={joint_limit}"]
    build = ["cmake", "--build", "--preset", args.preset, "-j", "2"]
    if args.build:
        build += ["--target", *args.build]
    if args.build is None:
        print("\nTo build with it (after `conan install`, see docs/development.md):")
        print("  uv run --locked " + " ".join(configure))
        print("  uv run --locked " + " ".join(build))
        print("or add --build to this command. On Modal:")
        print(f"  RAPIDE_GPU_CONSTRAINT_ROWS={limit} RAPIDE_GPU_JOINT_ROWS={joint_limit} uv run --locked --group modal modal run tools/gpu/modal_cuda.py")
        return 0
    for command in (configure, build):
        print("\n$ " + " ".join(command), flush=True)
        code = subprocess.run(command, cwd=ROOT).returncode
        if code:
            return code
    print(f"\nBuilt with RAPIDE_GPU_CONSTRAINT_ROWS={limit} and RAPIDE_GPU_JOINT_ROWS={joint_limit}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
