"""Render cloth recordings from examples/cloth_record side by side to MP4.

Each recording becomes one panel with the same camera, so solvers can be
compared on the same scenario. Panels are flat-shaded with a painter's sort.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL = 640
HEADER = 96
# Front and back colors for each connected component of the mesh.
COLORS = [(np.array([214, 92, 70], dtype=float),
           np.array([238, 196, 120], dtype=float)),
          (np.array([60, 110, 190], dtype=float),
           np.array([150, 200, 225], dtype=float))]


def components(triangles, vertex_count):
    """Connected-component index of each triangle (union-find on vertices)."""
    parent = list(range(vertex_count))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    for a, b, c in triangles:
        parent[find(b)] = find(a)
        parent[find(c)] = find(a)
    roots = {}
    return np.array([roots.setdefault(find(t[0]), len(roots))
                     for t in triangles])


def load(path):
    scene = json.loads(path.read_text())
    if scene.get('version') != 1:
        raise ValueError(f'{path}: unsupported recording version')
    scene['triangles'] = np.asarray(scene['triangles'], dtype=int)
    count = len(scene['frames'][0]['x']) // 3
    scene['component'] = components(scene['triangles'], count)
    for frame in scene['frames']:
        frame['x'] = np.asarray(frame['x'], dtype=float).reshape(-1, 3)
        if not np.isfinite(frame['x']).all():
            raise ValueError(f'{path}: nonfinite positions')
    return scene


def camera(eye, target):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, np.stack([right, up, forward])


def project(points, eye, basis, focal):
    local = (points - eye) @ basis.T
    depth = local[:, 2]
    screen = np.empty((len(points), 2))
    screen[:, 0] = PANEL / 2 + focal * local[:, 0] / depth
    screen[:, 1] = HEADER + PANEL / 2 - focal * local[:, 1] / depth
    return screen, depth


def font(size):
    for name in ('/System/Library/Fonts/SFNSMono.ttf',
                 '/System/Library/Fonts/Menlo.ttc',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def label(scene):
    if scene['solver'] == 'newton':
        return 'Newton, no self-contact'
    if scene['solver'] == 'contact':
        return 'Newton + self-contact (IPC)'
    name = 'Chebyshev block descent' if scene.get('chebyshev') else 'Block descent'
    return f"{name}, {scene['sweeps']} sweeps/step"


def draw_panel(scene, index, eye, basis, focal, fonts):
    image = Image.new('RGB', (PANEL, PANEL + HEADER), (246, 246, 242))
    draw = ImageDraw.Draw(image)
    # Ground reference grid at z = -0.75.
    for value in np.linspace(-1, 1, 11):
        for a, b in (([value, -1, -.75], [value, 1, -.75]),
                     ([-1, value, -.75], [1, value, -.75])):
            ends, depth = project(np.array([a, b]), eye, basis, focal)
            if (depth > 0).all():
                draw.line([tuple(ends[0]), tuple(ends[1])],
                          fill=(222, 222, 216), width=1)
    frame = scene['frames'][index]
    x = frame['x']
    tris = scene['triangles']
    screen, depth = project(x, eye, basis, focal)
    a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-300
    centers = (a + b + c) / 3
    view = eye - centers
    facing = np.einsum('ij,ij->i', normals, view) > 0
    light = np.array([.3, -.6, .75])
    light /= np.linalg.norm(light)
    shade = np.abs(normals @ light)
    order = np.argsort(-depth[tris].mean(axis=1))
    for t in order:
        front, back = COLORS[scene['component'][t] % len(COLORS)]
        base = front if facing[t] else back
        color = tuple(int(v) for v in base * (.35 + .65 * shade[t]))
        draw.polygon([tuple(screen[v]) for v in tris[t]], fill=color,
                     outline=color)
    for pin in scene['pins']:
        px, py = screen[pin]
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(40, 40, 40))
    draw.rectangle([0, 0, PANEL, HEADER], fill=(255, 255, 255))
    draw.text((16, 12), label(scene), fill=(20, 20, 20), font=fonts[0])
    residual = frame['residual']
    contacts = (f"   contacts {frame['contacts']}"
                if scene['solver'] == 'contact' else '')
    stats = (f"t = {frame['time']:.2f} s   iterations {frame['iterations']:>4}"
             f"{contacts}"
             f"\nresidual force {residual:8.2e} N   "
             f"{frame['ms']:6.1f} ms (1 CPU core)")
    draw.multiline_text((16, 44), stats, fill=(80, 80, 80), font=fonts[1],
                        spacing=6)
    # Residual bar: log scale from 1e-6 N to 1 N.
    level = 0 if residual <= 0 else np.clip(
        (np.log10(residual) + 6) / 6, 0, 1)
    draw.rectangle([0, HEADER - 5, PANEL, HEADER], fill=(235, 235, 235))
    draw.rectangle([0, HEADER - 5, int(level * PANEL), HEADER],
                   fill=(200, 60, 50) if level > .5 else (90, 160, 90))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recordings', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--title', default='')
    args = parser.parse_args()
    scenes = [load(path) for path in args.recordings]
    count = len(scenes[0]['frames'])
    if any(len(s['frames']) != count or s['fps'] != scenes[0]['fps']
           for s in scenes):
        raise ValueError('Recordings must have matching frames and rates')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required')
    view = scenes[0].get('camera', {'eye': [1.25, -1.45, .45],
                                     'target': [0, .1, -.3]})
    eye, basis = camera(np.array(view['eye'], dtype=float),
                        np.array(view['target'], dtype=float))
    focal = 1000
    fonts = (font(22), font(16))
    title_height = 44 if args.title else 0
    width, height = PANEL * len(scenes), PANEL + HEADER + title_height
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
               '-framerate', str(scenes[0]['fps']), '-i', '-', '-an',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
               '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for index in range(count):
                canvas = Image.new('RGB', (width, height), (255, 255, 255))
                if args.title:
                    ImageDraw.Draw(canvas).text((16, 10), args.title,
                                                fill=(20, 20, 20),
                                                font=font(24))
                for k, scene in enumerate(scenes):
                    panel = draw_panel(scene, index, eye, basis, focal, fonts)
                    canvas.paste(panel, (k * PANEL, title_height))
                    if k:
                        ImageDraw.Draw(canvas).line(
                            [(k * PANEL, title_height), (k * PANEL, height)],
                            fill=(200, 200, 200), width=2)
                if index == count // 2:
                    canvas.save(args.output.with_suffix('.png'))
                process.stdin.write(canvas.tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('Video encoding failed')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
