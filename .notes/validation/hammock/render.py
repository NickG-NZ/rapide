"""Render saved timesteps at 60 fps, export a 20 fps loop and slow replay."""

import csv
import shutil
import subprocess as sp
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parent
OUT = Path("build/hammock")
CASES = {"original": 60, "oxford": 120, "sliding": 120}
FF = ["ffmpeg", "-y", "-loglevel", "error", "-xerror"]
H264 = [
    "-c:v",
    "libx264",
    "-crf",
    "15",
    "-pix_fmt",
    "yuv420p",
    "-movflags",
    "+faststart",
]


def frames(case, start=0, stop=120, fps=60, *, high=False):
    folder = OUT / case
    with (folder / "scene.txt").open() as f:
        _, _, hz = map(int, f.readline().split())
    assert hz % fps == 0
    step = hz // fps
    render = [OUT / "view", folder, str(step * start), str(step * stop), str(step)]
    if high:
        render.append("--high")
        folder = folder / "high"
        folder.mkdir(exist_ok=True)
    command = [
        *FF,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1680",
        "-i",
        "-",
        "-vf",
        "scale=960:840:flags=lanczos",
        "-start_number",
        str(start),
        folder / "%03d.png",
    ]
    with sp.Popen(render, stdout=sp.PIPE) as process:
        sp.run(command, stdin=process.stdout, check=True)
        if process.wait():
            raise RuntimeError(case)


def export(case="sliding", stem="drop", fps=60, *, seconds=2, destination=SRC):
    source = OUT / case / "%03d.png"
    assert fps % 60 == 0
    rate = [*FF, "-framerate", str(fps), "-i", source]
    movie = f"select='not(mod(n,{fps // 60}))',setpts=N/(60*TB)"
    sp.run(
        [
            *rate,
            "-frames:v",
            str(seconds * 60 + 1),
            "-vf",
            movie,
            "-r",
            "60",
            *H264,
            destination / (stem + ".mp4"),
        ],
        check=True,
    )
    # Do not duplicate the loop boundary in the GIF.
    graph = (
        f"select='not(mod(n,{fps // 20}))*lt(n,{seconds * fps})',setpts=N/(20*TB),"
        "scale=480:420:flags=lanczos,split[a][b];"
        "[a]palettegen=stats_mode=full:max_colors=256[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    sp.run(
        [
            *rate,
            "-filter_complex",
            graph,
            "-r",
            "20",
            "-loop",
            "0",
            destination / (stem + ".gif"),
        ],
        check=True,
    )


def font(size, bold=False):
    for name in (
        ("Arial Bold.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("Arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans")


def verify():
    initial = None
    for case, hz in CASES.items():
        folder = OUT / case
        with (folder / "steps.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * hz + 1
        assert (folder / "xyz.bin").stat().st_size == len(rows) * 1229 * 3 * 8
        with (folder / "xyz.bin").open("rb") as f:
            frame0 = f.read(1229 * 3 * 8)
            if initial is None:
                initial = frame0
            assert frame0 == initial
        for k, r in enumerate(rows):
            assert int(r["step"]) == k
            assert abs(float(r["time_s"]) - k / hz) < 1e-8
            assert int(r["intersections"]) == 0
            assert float(r["update_m_s"]) <= 1.0e-4
            if int(r["contacts"]):
                assert 0 < float(r["min_distance_mm"]) < 3.0
        peak = min(rows, key=lambda r: float(r["hammock_low_mm"]))
        print(
            case,
            "maximum sag in mm",
            -float(peak["hammock_low_mm"]),
            "at",
            peak["time_s"],
            "s",
        )
        shutil.copyfile(folder / "steps.csv", SRC / (case + ".csv"))


def compare():
    labels = [
        ("Original setup", "Light cloth   /   60 Hz"),
        ("Oxford with air", "Free sliding   /   120 Hz"),
        ("Oxford with air and friction", "Friction coefficient 0.3   /   120 Hz"),
    ]
    depth = {}
    for case, hz in CASES.items():
        with (OUT / case / "steps.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * hz + 1
        depth[case] = [-float(r["hammock_low_mm"]) for r in rows[:: hz // 60]]
    title, small, number = font(27, True), font(21), font(23, True)
    ink = "#182f46"
    muted = "#506473"
    command = [
        *FF,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x720",
        "-r",
        "15",
        "-i",
        "-",
        *H264,
        SRC / "compare.mp4",
    ]
    with sp.Popen(command, stdin=sp.PIPE) as enc:
        for k in range(121):
            frame = Image.new("RGB", (1920, 720), "#ffffff")
            draw = ImageDraw.Draw(frame)
            for j, (case, (label, detail)) in enumerate(
                zip(CASES, labels, strict=True)
            ):
                x = j * 640
                with Image.open(OUT / case / f"{k:03d}.png") as im:
                    frame.paste(
                        im.resize((640, 560), Image.Resampling.LANCZOS), (x, 96)
                    )
                draw.text((x + 26, 31), label, ink, title, anchor="lm")
                draw.text((x + 26, 68), detail, muted, small, anchor="lm")
                draw.text(
                    (x + 612, 68),
                    f"{depth[case][k]:.0f} mm sag" if k else "0 mm sag",
                    ink,
                    number,
                    anchor="rm",
                )
                if j:
                    draw.line((x, 0, x, 656), "#d7dbdc", width=2)
            draw.rectangle((0, 656, 1920, 720), fill=ink)
            draw.text(
                (25, 688), "Rapide    /    Hammock drop", "white", number, anchor="lm"
            )
            draw.text(
                (960, 688),
                "Sag measures the lowest point of the hammock below its anchors.",
                "#e5edf3",
                small,
                anchor="mm",
            )
            draw.text(
                (1892, 688),
                f"¼ speed     /     {k / 60:.2f} s",
                "white",
                number,
                anchor="rm",
            )
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Comparison encoding failed")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in CASES:
        frames(sys.argv[1], *map(int, sys.argv[2:]))
    elif sys.argv[1:] in ([], ["export"]):
        verify()
        if len(sys.argv) == 1:
            for case in CASES:
                frames(case)
        export()
        compare()
    else:
        raise SystemExit("render.py [original|oxford|sliding [start stop] | export]")
