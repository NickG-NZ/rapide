"""Plot the 9-cell impact from score.py traces, using Pillow."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path("build/rigid-cloth")
SRC = Path(__file__).parent
S = 3
ink = "#132f40"
muted = "#476172"
grid = "#d5e1e8"
white = "#ffffff"
canvas = Image.new("RGB", (1040 * S, 726 * S), white)
draw = ImageDraw.Draw(canvas)


def font(size, bold):
    for family in (
        ("Arial Bold.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("Arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(family, S * size)
        except OSError:
            continue
    raise RuntimeError("Install Arial or DejaVu Sans")


def label(x, y, s, size=15, color=ink, bold=False, anchor="lm"):
    draw.text((x * S, y * S), s, fill=color, font=font(size, bold), anchor=anchor)


def line(x, y, u, v, color, width=1):
    draw.line((x * S, y * S, u * S, v * S), fill=color, width=round(width * S))


series = [
    ("xpbd-staggered", "Steel + XPBD", "vertices", "#af4c1a"),
    ("soft-vbd-surface-staggered", "Steel + VBD", "surface, 2 kN/m", "#3d63b6"),
    ("surface", "Rapide prototype", "surface, barrier", "#007665"),
]
label(42, 38, "Sphere impact on a pinned sheet", 29, bold=True)
label(
    42,
    73,
    "9 × 9 cells   /   960 Hz   /   100 g sphere at 1 m/s   /   Both Steel runs use staggered coupling",
    16,
    muted,
)
traces = []
for j, (key, name, detail, color) in enumerate(series):
    it = 0 if key == "surface" else 10
    data = np.loadtxt(OUT / f"{key}_9_960_{it}.txt")
    assert data.shape == (241, 3)
    traces.append(data)
    x = 76 + 326 * j
    line(x, 113, x + 27, 113, color, 4)
    label(x + 38, 113, name, 17, color, True)
    label(x + 38, 135, detail, 15, muted)


def panel(top, height, title, lo, hi, ticks, data, annotate):
    left, right = 78, 835

    def xx(ms):
        return left + (right - left) * ms / 250

    def yy(value):
        return top + height * (hi - value) / (hi - lo)

    label(42, top - 24, title, 17, bold=True)
    for ms in range(0, 251, 50):
        x = xx(ms)
        line(x, top, x, top + height, grid)
        label(x, top + height + 18, str(ms), 14, muted, anchor="mm")
    for value in ticks:
        y = yy(value)
        line(left, y, right, y, grid if value else "#7d93a0", 1 if value else 1.5)
        label(left - 12, y, str(value), 14, muted, anchor="rm")
    label(865, top + height + 18, "Time (ms)", 14, muted)
    for (_, _, _, color), a, dy in zip(series, data, annotate, strict=True):
        coords = [(xx(i * 1000 / 960) * S, yy(val) * S) for i, val in enumerate(a)]
        layer = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(layer).line(coords, fill=color, width=S * 3, joint="curve")
        strip = layer.crop((left * S, top * S, right * S, (top + height) * S))
        canvas.paste(strip, (left * S, top * S), strip)
        label(865, top + dy, f"{a.min():+.2f} mm", 16, color, True)
    label(865, top - 24, "Minimum", 15, muted, True)


panel(
    198,
    161,
    "Sphere center above the sheet’s original plane (mm)",
    0,
    120,
    range(0, 121, 30),
    [a[:, 0] for a in traces],
    [136, 98, 60],
)
panel(
    451,
    175,
    "Closest surface gap (mm)   •   Negative values indicate overlap",
    -10,
    4,
    range(-10, 5, 2),
    [a[:, 1] for a in traces],
    [146, 76, 36],
)
label(
    42,
    691,
    "Gap uses every triangle and a 1 mm contact offset. The lower plot clips gaps above 4 mm.",
    15,
    muted,
)
canvas.resize((1560, 1089), Image.Resampling.LANCZOS).save(SRC / "impact.png")
