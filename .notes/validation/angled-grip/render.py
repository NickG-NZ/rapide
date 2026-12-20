"""Perspective and orthographic views of measured 3D trajectories, SI to mm."""

import subprocess
import sys
from functools import lru_cache

import numpy as np
from measure import score, world
from PIL import Image, ImageDraw, ImageFont
from protocol import OUT, SRC, motion, name

W, H = 1520, 940
ink = "#122e41"
muted = "#496275"
top = "#3c649e"
lower = "#bf601e"
teal = "#017464"
light = "#d9e5eb"
S = 2
cases = []
for pitch in (20, -7):
    args = ("oxford", 30, pitch, 1000, 2, 0.5, 2)
    raw = np.load(OUT / (name(*args) + ".npy"))
    _, dist, _, path, rot, angle = motion(30, pitch, 1000, 2)
    cloth = world(raw[:, 14:-10].reshape(len(raw), -1, 3), path, rot)
    pose = raw[:, :14].reshape(-1, 2, 7)
    jaw = world(pose[:, :, :3], path, rot)
    row, trace = score(args)
    cases.append((cloth.reshape(len(raw), 9, 25, 3) * 1000, jaw * 1000, rot, trace))


@lru_cache(None)
def font(sz, bold):
    for family in (
        ["Arial Bold.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["Arial.ttf", "DejaVuSans.ttf"]
    ):
        try:
            return ImageFont.truetype(family, S * sz)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans")


def unit(v):
    return np.array(v) / np.linalg.norm(v)


target = np.array([61.0, 0, 6])
eye = target + np.array([-68.0, -340.0, 104.0])
direction = unit(target - eye)
right = unit(np.cross(direction, [0, 0, 1]))
basis = np.array([right, -unit(np.cross(right, direction)), direction]).T


def project(points, x, y, side):
    if side:
        a = points - target
        offset = a[..., [0, 2]] * [4.95, -4.95]
    else:
        p = (points - eye) @ basis
        offset = 1690 * p[..., :2] / p[..., 2:]
    return np.rint(S * (offset + [x, y])).astype(int)


def cuboid(c, size, R):
    return (
        c
        + np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        * size
        @ R.T
    )


def scene(draw, cx, cy, cloth, jaws, R, side):
    def proj(a):
        return project(a, cx, cy, side)

    def poly(p, col, edge=None):
        draw.polygon(list(map(tuple, p)), col, outline=edge)

    def line(p, col, width=1):
        draw.line(list(map(tuple, p)), col, width=round(S * width), joint="curve")

    def box(c, half, rotation, k):
        palette = [
            ("#7899c8", "#b8d1ed", "#456797"),
            ("#eb9b5b", "#ffd9af", "#b65a19"),
            ("#5e7184", "#9eb1c1", "#354c61"),
        ][k]
        vert = proj(cuboid(c, half, rotation))
        front, cap, shade = palette
        if not side:
            u = (eye - c) @ rotation
            poly(vert[[0, 3, 7, 4] if u[0] < 0 else [1, 2, 6, 5]], shade)
            poly(vert[[4, 5, 6, 7] if u[2] > 0 else [0, 1, 2, 3]], cap, shade)
        poly(vert[[0, 1, 5, 4]], front, shade)
        if k < 2:
            for s in [-8.0, 8.0]:
                line(
                    proj(
                        c
                        + np.array([[s, -half[1], -2.7], [s, -half[1], 2.7]])
                        @ rotation.T
                    ),
                    shade,
                    1.7,
                )

    if side:
        for left in np.arange(-2, 124, 4):
            line(proj(np.array([[left, 0, 0], [left + 2, 0, 0]])), light, 1)
    box(jaws[1], [15, 25, 5], R, 1)
    tangents = np.gradient(cloth, axis=1)
    normal = np.cross(tangents, np.gradient(cloth, axis=0))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True).clip(1.0e-12)
    upper, base = proj(cloth + normal), proj(cloth - normal)
    row = 4 if side else 0
    for k in range(24):
        poly(
            [upper[row, k], upper[row, k + 1], base[row, k + 1], base[row, k]],
            teal if side else "#08534b",
        )
    if not side:
        for j in reversed(range(8)):
            for k in range(24):
                poly(
                    [
                        upper[j, k],
                        upper[j, k + 1],
                        upper[j + 1, k + 1],
                        upper[j + 1, k],
                    ],
                    "#0e8678" if j % 2 else "#168f80",
                )
        for path in upper[::2]:
            line(path, "#50af9e", 0.6)
        for k in range(0, 25, 2):
            line(upper[:, k], "#a4ddd2", 0.7)
    for k in [4, 8, 12, 16, 20, 24]:
        if not side:
            line(upper[:, k], "#ffdf88", 2.8)
        line([upper[row, k], base[row, k]], "#ffdf88", 2.4)
    box(jaws[0], [15, 25, 5], R, 0)
    box(np.zeros(3), [1.7, 22.0, 3.6], np.eye(3), 2)


def frame(i):
    im = Image.new("RGB", (S * W, S * H), "#f2f6f8")
    draw = ImageDraw.Draw(im)

    def label(x, y, s, size=18, col=ink, b=False, anchor="lm"):
        draw.text((S * x, S * y), s, col, font=font(size, b), anchor=anchor)

    def line(x, y, ex, ey, c, width=1):
        draw.line((S * x, S * y, S * ex, S * ey), fill=c, width=S * width)

    t = i + 1
    phase = (
        "Close"
        if t <= 20
        else "Settle"
        if t <= 50
        else "Pull"
        if t <= 160
        else "Hold"
        if t <= 180
        else "Release"
    )
    label(42, 44, "Angled pull on Oxford cloth", 34, ink, True)
    label(
        42,
        84,
        "Rapide simulation    /    24 mm stroke at 30° above horizontal    /    2 N per jaw    /    Friction coefficient 0.5",
        20,
        muted,
    )
    label(W - 42, 44, f"{phase}   ·   {t} ms", 25, ink, True, "rm")
    label(W - 42, 84, f"{dist[i] * 1000:.1f} mm travel", 19, muted, False, "rm")
    for j, (cloth, jaw, R, trace) in enumerate(cases):
        cx = 390 + j * 740
        draw.rounded_rectangle(
            ((cx - 356) * S, 118 * S, (cx + 356) * S, 868 * S),
            16 * S,
            fill="#ffffff",
            outline=light,
            width=2 * S,
        )
        label(cx - 328, 159, ["20° down", "7° up"][j], 27, ink, True)
        label(cx + 328, 159, "Final jaw pitch", 17, muted, False, "rm")
        scene(draw, cx, 308, cloth[i], jaw[i], R[i], False)
        line(cx - 330, 442, cx + 330, 442, light)
        label(cx - 328, 469, "SIDE PROFILE", 14, muted, True)
        scene(draw, cx, 595, cloth[i], jaw[i], R[i], True)
        line(cx - 330, 691, cx + 330, 691, light)
        for k, col in enumerate((top, lower)):
            x = cx - 328 + 342 * k
            label(x, 724, ["Upper jaw", "Lower jaw"][k], 18, col, True)
            value = max(0.0, trace[i, 5 + k])
            label(x + 306, 724, f"{value:.2f} N", 21, col, True, "rm")
            line(x, 750, x + 306, 750, "#e8eef3", 7)
            if value > 0.001:
                line(x, 750, x + 306 * min(value / 3.5, 1.0), 750, col, 7)
        label(cx - 328, 794, "Contact torque", 18, muted)
        label(cx - 23, 794, f"{abs(trace[i, 7]):.1f} N·mm", 20, ink, True, "rm")
        label(cx + 14, 794, "Slip" if t <= 180 else "Slip at opening", 18, muted)
        label(cx + 328, 794, f"{trace[min(179, i), 8]:.2f} mm", 20, ink, True, "rm")
        label(cx - 328, 836, "Current pitch", 17, muted)
        a = trace[i, 2]
        label(
            cx - 23,
            836,
            f"{abs(a):.1f}° " + ("down" if a > 0 else "up" if a < 0 else ""),
            18,
            ink,
            True,
            "rm",
        )
        label(cx + 14, 836, "Wrist lift", 17, muted)
        label(cx + 328, 836, f"{dist[i] * 500:.1f} mm", 18, ink, True, "rm")
    label(
        W / 2,
        903,
        "Gold marks follow the cloth. The gray end stays fixed. The bars show contact force along each jaw’s sliding axis.",
        18,
        muted,
        False,
        "mm",
    )
    return im.resize((W, H), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    frame(159).save(SRC / "angle.png")
    for t in [0, 140, 209]:
        frame(t).save(OUT / f"view{t}.png")
    if "--video" in sys.argv:
        with subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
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
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(SRC / "angle.mp4"),
            ],
            stdin=subprocess.PIPE,
        ) as process:
            for i in range(210):
                n = 16 if i == 0 else 36 if i == 159 else 24 if i == 209 else 1
                data = frame(i).tobytes()
                for _ in range(n):
                    process.stdin.write(data)
            process.stdin.close()
            if process.wait():
                raise SystemExit("ffmpeg failed")
