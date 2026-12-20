"""Quarter-speed comparison with the blue sheet projected along its top edge."""

import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from render import FF, H264, OUT, SRC, export, font, frames
from sensitivity import CASES, HZ, load, measure

LABELS = (
    "Oxford baseline",
    "One-tenth bending stiffness",
    "One-tenth mass per area",
    "Half the mesh spacing",
)
W, H = 1760, 1080
INK = "#172f47"
MUTED = "#506679"
LINE = "#dae0e2"
BLUE = "#215eab"
BG = "#f7f7f4"
BIG = font(32, True)
TITLE = font(26, True)
SMALL = font(20)
VAL = font(22, True)


def profile(q, triangles):
    # Parallel projection along the initial top edge. Fill the union of
    # all projected triangles to show the true height and width of folds.
    s = 3
    a = Image.new("RGB", (344 * s, 320 * s), BG)
    d = ImageDraw.Draw(a)
    u = q[:, 1] * np.sqrt(0.75) - q[:, 0] * 0.5
    v = q[:, 2]
    xy = np.c_[172 + 440 * u, 228 - 440 * v]
    assert xy.min() > 0 and (xy < [344, 320]).all()
    for x in range(5, 340, 14):
        d.line((x * s, 228 * s, (x + 7) * s, 228 * s), fill="#a6adb6", width=s)
    mask = Image.new("L", a.size)
    coverage = ImageDraw.Draw(mask)
    for tri in np.rint(xy[triangles] * s).astype(int).reshape(-1, 6).tolist():
        coverage.polygon(tri, fill=255, outline=255)
    # Keep even an edge-on sheet visible at playback resolution.
    a.paste("#275a92", (0, 0, *a.size), mask.filter(ImageFilter.MaxFilter(7)))
    a.paste("#6b9bd3", (0, 0, *a.size), mask)
    return a, xy


class Panel:
    def __init__(self, case):
        self.case = case
        x, b, f, _pins = load(case)
        self.x = x[:, b:]
        self.triangles = f[f[:, 0] >= b] - b
        self.m = measure(case)[1]
        idx = np.flatnonzero(np.isclose(self.x[0, :, 2], self.x[0, :, 2].max()))
        self.top = idx[np.argsort(self.x[0, idx, 0])]

    def draw(self, frame, k, j):
        ox = 880 * (j % 2)
        oy = 111 + 480 * (j // 2)
        with Image.open(OUT / self.case / f"{k:03d}.png") as im:
            frame.paste(
                im.crop((0, 0, 960, 708)).resize((520, 384), Image.Resampling.LANCZOS),
                (ox, oy + 63),
            )
        side, p = profile(self.x[k], self.triangles)
        # Trace the original top boundary even when hidden by a fold.
        profile_draw = ImageDraw.Draw(side)
        loc = [tuple(row) for row in 3 * p[self.top]]
        profile_draw.line(loc, fill="#92510c", width=10, joint="curve")
        profile_draw.line(loc, fill="#ffbc42", width=6, joint="curve")
        if np.ptp(p[self.top], axis=0).max() < 4:
            x, y = loc[len(loc) // 2]
            profile_draw.ellipse(
                (x - 11, y - 11, x + 11, y + 11),
                fill="#ffbc42",
                outline="#92510c",
                width=3,
            )
        frame.paste(
            side.resize((344, 320), Image.Resampling.LANCZOS), (ox + 526, oy + 73)
        )
        d = ImageDraw.Draw(frame)
        d.line((ox + 16, oy + 1, ox + 864, oy + 1), LINE, width=2)
        d.line((ox + 520, oy + 83, ox + 520, oy + 432), LINE, width=2)
        d.text((ox + 26, oy + 34), LABELS[j], INK, TITLE, anchor="lm")
        d.text(
            (ox + 697, oy + 90), "Blue sheet from the side", MUTED, SMALL, anchor="mm"
        )
        fraction = self.m["near_vertical_pct"][k]
        height = self.m["sheet_height_mm"][k]
        d.text((ox + 852, oy + 34), f"{fraction:.0f}% upright", BLUE, VAL, anchor="rm")
        d.rounded_rectangle((ox + 590, oy + 57, ox + 852, oy + 64), 3, fill=LINE)
        if fraction > 1:
            d.rounded_rectangle(
                (ox + 590, oy + 57, ox + 590 + 2.62 * fraction, oy + 64), 3, fill=BLUE
            )
        d.text((ox + 697, oy + 412), f"{height:.0f} mm tall", INK, VAL, anchor="mm")


def picture(panels, k):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 106), fill=INK)
    d.text((25, 32), "Oxford hammock drop", "white", BIG, anchor="lm")
    d.text(
        (25, 76),
        "Upright area is within 15° of vertical.   Gold traces the original top edge.   The dashed line marks the anchors’ height.",
        "#dce7ef",
        SMALL,
        anchor="lm",
    )
    d.text(
        (W - 26, 32), f"¼ speed     /     {k / HZ:.3f} s", "white", TITLE, anchor="rm"
    )
    d.line((879, 113, 879, H - 15), LINE, width=2)
    for j, p in enumerate(panels):
        p.draw(im, k, j)
    return im


def mesh_impact():
    """Play the first 0.7 seconds at one sixth speed, with only the mesh change."""
    pair(
        [
            ("matched/sliding", "Original grid", "15 mm sheet   /   30 mm hammock"),
            ("matched/fine", "Half spacing", "7.5 mm sheet   /   15 mm hammock"),
        ],
        SRC / "mesh-impact.mp4",
        "Oxford cloth",
        84,
        6,
    )


def pair(views, path, caption, last, slowdown):
    """Compare two matched drops, using every saved state through last."""
    assert len(views) == 2 and HZ % slowdown == 0
    cmd = [
        *FF,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x828",
        "-r",
        str(HZ // slowdown),
        "-i",
        "-",
        *H264,
        path,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for k in range(last + 1):
            im = Image.new("RGB", (1920, 828), BG)
            d = ImageDraw.Draw(im)
            for j, (name, label, detail) in enumerate(views):
                start = j * 960
                with Image.open(OUT / name / f"{k:03d}.png") as view:
                    im.paste(view.crop((0, 0, 960, 708)), (start, 70))
                d.text((start + 30, 36), label, INK, BIG, anchor="lm")
                d.text((start + 930, 36), detail, MUTED, VAL, anchor="rm")
            d.line((960, 6, 960, 777), LINE, width=2)
            d.rectangle((0, 778, 1920, 828), fill=INK)
            d.text(
                (30, 803),
                f"Rapide    /    {caption}    /    {HZ} Hz",
                "white",
                VAL,
                anchor="lm",
            )
            d.text(
                (1890, 803),
                f"1/{slowdown} speed     /     {k / HZ:.3f} s",
                "white",
                VAL,
                anchor="rm",
            )
            enc.stdin.write(im.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Encoding failed")


def main():
    if sys.argv[1:2] == ["mesh"]:
        mesh_impact()
        return
    if sys.argv[1:2] == ["frames"]:
        for name in CASES:
            frames("matched/" + name, 0, 2 * HZ, HZ)
        return
    panels = [Panel("matched/" + c) for c in CASES]
    if len(sys.argv) > 1:
        k = int(sys.argv[1])
        picture(panels, k).save(OUT / f"review{k}.png")
        return
    export("matched/fine", "drop-fine", HZ)
    command = [
        *FF,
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
        *H264,
        SRC / "upright.mp4",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        for k in range(2 * HZ + 1):
            im = picture(panels, k)
            if k == 48:
                im.save(SRC / "upright.png")
            enc.stdin.write(im.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    main()
