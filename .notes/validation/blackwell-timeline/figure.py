"""Render one representative G1 trace at each size using Pillow."""

from functools import lru_cache
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from analyze import ENGINES, HERE, WINDOW, kernel_steps

S = 6
WIDTH, HEIGHT = 1080, 740
INK, SUB = "#10293b", "#455d70"
KEYS = {
    "predict_bodies": ("Predict", "#7bbcb7"),
    "assemble_joint_rows": ("Joint rows", "#16746b"),
    "assemble_packed": ("Matrix", "#d97706"),
    "solve_sparse_branches": ("Solve", "#2455ac"),
    "solve_sparseId": ("Retry check", "#753687"),
    "apply_joint_impulses": ("Apply", "#bd4975"),
    "steel": ("Steel kernels", "#46596e"),
}
img = Image.new("RGB", (WIDTH * S, HEIGHT * S), "white")
draw = ImageDraw.Draw(img)


@lru_cache(None)
def font(size, bold):
    for face in (("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if bold else
                 ("Arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(face, size * S)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans")


def label(x, y, text, size=16, bold=False, color=INK, align="l"):
    draw.text((S*x, S*y), text, font=font(size, bold), fill=color, anchor=align + "m")


def box(x, y, w, h, color):
    draw.rectangle((round(S*x), round(S*y), max(round(S*x), round(S*(x+w))-1), round(S*(y+h))-1), fill=color)


def representative(n, engine):
    steps = kernel_steps(HERE / "paired" / str(n) / "g1", engine)
    spans = {i: max(e[1] for e in steps[i]) - steps[i][0][0] for i in WINDOW}
    middle = median(spans.values())
    return steps[min(spans, key=lambda i: abs(spans[i] - middle))]


label(32, 36, "G1 kernel execution  /  RTX PRO 6000 Blackwell", 28, True)
label(32, 72, "Time per 4,096 worlds (µs)    ·    Each row shows one CUDA stream. Blank space means no kernel on that stream.", 17, color=SUB)
for x, (name, color) in zip((32, 162, 304, 431, 552, 716, 840), KEYS.values()):
    box(x, 99, 15, 15, color)
    label(x + 23, 107, name)

left, scale = 182, 2.01
for n, y, end in ((4096, 159, 301), (32768, 359, 681)):
    label(32, y, f"{n:,} worlds", 18, True)
    for t in range(0, 401, 50):
        x = left + scale*t
        label(x, y+2, str(t), 15, color=SUB, align="m")
        box(x, y+19, .7, end-y-19, "#ced9df")
    top = y + 40
    for engine in ENGINES:
        step = representative(n, engine)
        streams = sorted({e[2] for e in step})
        label(32, top, engine.capitalize(), 16, True)
        last = max(b for _, b, _, _ in step)
        for j, stream in enumerate(streams):
            row = top + 30*j
            label(158, row, str(j+1), 15, color=SUB, align="r")
            events = [e for e in step if e[2] == stream]
            for i, (a, b, _, kernel) in enumerate(events):
                if engine == "rapide":
                    key = next(k for k in KEYS if k in kernel)
                    color = KEYS[key][1]
                else:
                    color = KEYS["steel"][1] if i % 2 == 0 else "#71869a"
                unit = 4096 / (1000*n)
                box(left + (a-step[0][0])*scale*unit, row-10, (b-a)*scale*unit, 20, color)
                if b == last:
                    value = (last-step[0][0])*unit
                    label(left + scale*value + 10, row, f"{value:.1f} µs", 16, True)
        top += 30*len(streams) + 14
box(32, 693, 1010, .8, "#ced9df")
label(32, 717, "Representative traced steps aligned at the first kernel. The 32,768-world times are divided by eight. Between-step gaps excluded.", 16, color=SUB)
img.resize((WIDTH * 2, HEIGHT * 2), Image.Resampling.LANCZOS).save(HERE / "g1.png", optimize=True)
