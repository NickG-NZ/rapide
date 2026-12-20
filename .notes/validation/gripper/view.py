"""Perspective replay of the saved trajectories. No resimulation or retiming by state."""

import subprocess
import sys
from functools import lru_cache

import numpy as np
from cases import OUT, SRC, key
from PIL import Image, ImageDraw, ImageFont
from score import analyze

W, H = 1440, 840
ink = "#122c3d"
muted = "#466073"
grid = "#d5e2e8"
colors = ["#007465", "#395caa"]
series = []
for method in ["surface", "oxford"]:
    job = (method, 2, 0.24, 1000, 0.5, 1)
    a = np.load(OUT / (key(*job) + ".npy"))
    _, trace = analyze(*job)
    series.append((a, trace))


@lru_cache(None)
def font(size, bold):
    for family in (
        ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["Arial.ttf", "DejaVuSans.ttf"]
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    raise ValueError("Missing Arial or DejaVu Sans")


def unit(v):
    return v / np.linalg.norm(v)


target = np.array([0.047, 0, 0])
eye = target + np.array([0.075, -0.30, 0.17])
forward = unit(target - eye)
right = unit(np.cross(forward, [0, 0, 1]))
up = unit(np.cross(right, forward))
camera = np.array([right, -up, forward]).T


def frame(i):
    im = Image.new("RGB", (W, H), "#f5f8fa")
    draw = ImageDraw.Draw(im)

    def text(x, y, s, size=18, c=ink, b=False, anchor="lm"):
        draw.text((x, y), s, fill=c, font=font(size, b), anchor=anchor)

    t = i + 1
    phase = (
        "Close"
        if t < 21
        else "Settle"
        if t <= 50
        else "Pull"
        if t <= 160
        else "Hold"
        if t <= 180
        else "Release"
    )
    text(44, 47, "Cloth pull test", 36, ink, True)
    text(
        44,
        91,
        "Rapide simulation    /    2 N per jaw    /    Friction coefficient 0.5    /    240 mm/s",
        21,
        muted,
    )
    text(W - 44, 48, phase + "   ·   " + str(t) + " ms", 26, ink, True, "rm")
    text(
        W - 44, 91, f"Travel   {series[0][1][i, 1]:.1f} / 24 mm", 20, muted, False, "rm"
    )
    for j, (a, trace) in enumerate(series):
        cx = 370 + j * 700
        color = colors[j]
        draw.rounded_rectangle(
            (cx - 330, 129, cx + 330, 490),
            radius=16,
            fill="white",
            outline=grid,
            width=2,
        )
        text(cx - 304, 168, ["Spring mesh", "Oxford shell"][j], 25, color, True)

        # Supersample the projected geometry before compositing labels.
        layer = Image.new("RGB", (644 * 3, 221 * 3), "white")
        scene = ImageDraw.Draw(layer)

        def project(p):
            q = (np.array(p) - eye) @ camera
            return (
                ((np.array([322, 110]) + 1320 * q[..., :2] / q[..., 2:]) * 3)
                .round()
                .astype(int)
            )

        def poly(p, c, edge=None, scene=scene):
            scene.polygon(list(map(tuple, project(p))), fill=c, outline=edge)

        def line(p, c, width, scene=scene):
            scene.line(
                list(map(tuple, project(p))), fill=c, width=3 * width, joint="curve"
            )

        def box(x, z, dx, dy, dz, clamp=False):
            rect = np.array(
                [[-dx, -dy, 0], [dx, -dy, 0], [dx, dy, 0], [-dx, dy, 0]]
            ) + [x, 0, z]
            high = rect + [0, 0, dz]
            low = rect - [0, 0, dz]
            fill, front, side = (
                ("#d8e3e9", "#869daa", "#526c7b")
                if not clamp
                else ("#ffd296", "#d78530", "#98521d")
            )
            poly([high[1], high[2], low[2], low[1]], side)
            poly([high[0], high[1], low[1], low[0]], front)
            poly(high, fill, "#718893" if not clamp else "#a86224")
            if not clamp:
                for offset in (-0.006, 0.006):
                    line(
                        [[x + offset, -dy, z - 0.002], [x + offset, -dy, z + 0.002]],
                        side,
                        2,
                    )

        # A narrow orange bar marks the kinematic boundary.
        bottom, top = a[i, 12], a[i, 5]
        box(0.08, bottom, 0.015, 0.025, 0.005)
        q = a[i, 29:224].reshape(5, 13, 3)
        z = np.array([0, 0, 0.001])
        for k in range(12):
            poly(
                [q[0, k] + z, q[0, k + 1] + z, q[0, k + 1] - z, q[0, k] - z],
                ["#05443f", "#182c58"][j],
            )
        poly([q[0, -1] + z, q[-1, -1] + z, q[-1, -1] - z, q[0, -1] - z], ink)
        for r in range(3, -1, -1):
            for k in range(12):
                poly(
                    [
                        q[r, k] + z,
                        q[r, k + 1] + z,
                        q[r + 1, k + 1] + z,
                        q[r + 1, k] + z,
                    ],
                    color,
                )
        for row in q:
            line(row + z, ["#36a99b", "#6d91de"][j], 1)
        for k in range(13):
            line(
                q[:, k] + z,
                "#ffd06b" if k in (3, 7, 10) else "#c5e9ed",
                4 if k in (3, 7, 10) else 1,
            )
        box(0.08, top, 0.015, 0.025, 0.005)
        box(q[0, 0, 0], 0, 0.002, 0.022, 0.003, True)
        im.paste(layer.resize((644, 221), Image.Resampling.LANCZOS), (cx - 322, 192))
        slip = trace[min(i, 179), 5]
        text(cx - 300, 448, "Friction", 18, muted)
        text(cx - 193, 448, f"{abs(trace[i, 3]):.2f} N", 23, color, True)
        text(cx + 2, 448, "Slip" if t <= 180 else "Slip at opening", 18, muted)
        text(cx + 300, 448, f"{slip:.2f} mm", 23, color, True, "rm")

    def panel(cx, title, column, maxy):
        l, r = cx - 251, cx + 282
        top, bottom = 575, 739
        text(cx - 300, 538, title, 21, ink, True)

        def xy(ms, value):
            return (
                round(l + (r - l) * ms / 210),
                round(bottom - (bottom - top) * value / maxy),
            )

        for val in [0, maxy / 2, maxy]:
            _, y = xy(0, val)
            draw.line((l, y, r, y), fill=grid, width=2)
            text(l - 12, y, f"{val:g}", 16, muted, False, "rm")
        for tick in [0, 50, 100, 150, 200]:
            x, y = xy(tick, 0)
            text(x, y + 22, f"{tick}", 16, muted, False, "mm")
        for j, (_, trace) in enumerate(series):
            pts = [
                xy(ms, val)
                for ms, val in zip(
                    trace[: i + 1, 0], trace[: i + 1, column], strict=True
                )
                if np.isfinite(val)
            ]
            if len(pts) > 1:
                draw.line(pts, colors[j], width=4, joint="curve")
            x, y = pts[-1]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=colors[j])
        x, y = xy(t, 0)
        draw.line((x, top, x, bottom), fill="#a8b6c0", width=1)

    panel(370, "Tangential jaw reaction (N)", 3, 2.5)
    panel(1070, "Material slip at the jaw center (mm)", 5, 24)
    text(
        720,
        807,
        "Time (ms)    ·    The gold stripes follow the cloth. Slip tracking ends when the jaws open.",
        17,
        muted,
        False,
        "mm",
    )
    return im


if __name__ == "__main__":
    frame(159).save(SRC / "pull.png")
    if "--video" in sys.argv:
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-r",
                "30",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-movflags",
                "+faststart",
                str(SRC / "pull.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        for i in (
            [0] * 14
            + list(range(160))
            + [159] * 25
            + list(range(160, 210))
            + [209] * 18
        ):
            process.stdin.write(frame(i).tobytes())
        process.stdin.close()
        if process.wait():
            raise SystemExit("ffmpeg failed")
