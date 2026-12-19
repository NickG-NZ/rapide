"""Plot measured and simulated bottom-row motion on the same spatial scale."""

from pathlib import Path

import numpy as np
from fetch import FABRICS

width, height = 1120, 866
svg = [
    (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">'
    ),
    "<title>GAUGE fling trial 2, bottom marker row along the drive axis</title>",
    '<rect width="100%" height="100%" fill="#fafbf9"/>',
    '<g font-family="Helvetica Neue,Helvetica,Arial,sans-serif">',
]


def text(x, y, label, size=14, color="#435569", weight=400, anchor="start"):
    svg.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}">{label}</text>'
    )


def line(x, y, u, v, color, stroke=1):
    svg.append(
        f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{stroke}"/>'
    )


text(36, 43, "How closely does the cloth follow the rod?", 28, "#142943", 700)
text(
    36,
    74,
    "Bottom row relative to the rod in mm   ·   Positive values trail the rod   ·   Trial 2",
    16,
)
series = [
    ("truth", "Measured", "#132c4d"),
    ("base", "Shared drag", "#d47229"),
    ("prediction", "Fitted response", "#008474"),
]
for i, (_, label, color) in enumerate(series):
    x = 36 + i * 185
    line(x, 103, x + 26, 103, color, 3)
    text(x + 34, 108, label, 15, color, 600)
text(1084, 108, "Shading marks the final second", 14, anchor="end")
for i, (key, label) in enumerate(FABRICS.items()):
    x = 78 + 540 * (i % 2)
    y = 165 + 232 * (i // 2)
    w, h = 458, 164
    text(x, y - 12, label.capitalize(), 18, "#142943", 600)
    svg.append(
        f'<rect x="{x + w * 5 / 6:.1f}" y="{y}" width="{w / 6:.1f}" height="{h}" fill="#e7ecef"/>'
    )
    for sec in range(7):
        a = round(x + w * sec / 6, 2)
        line(a, y, a, y + h, "#dce3e5")
        text(a, y + h + 18, str(sec), 13, anchor="middle")
    for value in range(-200, 301, 100):
        b = round(y + (350 - value) * h / 560, 2)
        line(x, b, x + w, b, "#a5b1bf" if value == 0 else "#dce3e5")
        if value % 200 == 0:
            text(x - 10, b + 5, str(value), 13, anchor="end")
    with np.load(f"build/response/flinging-{key}-2-4.npz") as d:
        for name, _, color in series:
            z = d[name][:, -7:, 1].mean(axis=1) - d["edges"][:, :, 1].mean(axis=1)
            assert z.min() >= -210 and z.max() <= 350, (key, name, z.min(), z.max())
            points = " ".join(
                f"{x + j * w / 180:.1f},{y + (350 - a) * h / 560:.1f}"
                for j, a in enumerate(z)
            )
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" '
                'stroke-linejoin="round" stroke-width="2.3"/>'
            )
text(560, 850, "Time since the start of the recording (s)", 15, anchor="middle")
svg.append("</g></svg>")
Path(__file__).with_name("motion.svg").write_text("\n".join(svg) + "\n")
