"""Render a robot-bicycle Recording as a shaded studio video.

Usage:
  uv run --locked --group viewer python tools/viewer/render_bike_hop.py \
      scene.json --output hop.mp4 [--gif hop.gif] [--speed 0.5]

Draws the recorded body poses with perspective, round tubes, knobby tires
with rims, spokes and disc rotors, a coil-over for each recorded spring, a soft
ground shadow and any static boxes on body 0 (for example a step). Geometry
comes from the recording; nothing is animated that the simulation did not
move.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

WIDTH, HEIGHT, SUPER = 1120, 840, 2
LIGHT = np.array([-.35, -.55, .76])
LIGHT /= np.linalg.norm(LIGHT)
TRIM = 0x2A2C31  # Payload box colour that receives orange edge trim.
ORANGE, SILVER, TIRE, STEEL = 0xF07A1A, 0xC3C9D0, 0x1B1C1F, 0x8E959D


def rgb(color):
    return np.array([(color >> 16) & 255, (color >> 8) & 255, color & 255],
                    float)


def rotation(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Mesh:
    """Polygons with outward normals, colour, a specular weight and a depth
    bias that draws a face as if it were that much nearer the camera."""

    def __init__(self):
        self.faces = []

    def add(self, points, normal, color, shine=0., bias=0.):
        self.faces.append((np.asarray(points, float), np.asarray(normal, float),
                           color, shine, bias))

    def tube(self, a, b, radius, color, sides=12, shine=.35, caps=True,
             bias=0.):
        a, b = np.asarray(a, float), np.asarray(b, float)
        axis = b - a
        length = np.linalg.norm(axis)
        if length < 1e-9:
            return
        axis /= length
        helper = np.array([0, 0, 1.]) if abs(axis[2]) < .9 else np.array([1., 0, 0])
        u = np.cross(axis, helper)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring = [np.cos(t) * u + np.sin(t) * v
                for t in np.linspace(0, 2 * np.pi, sides, endpoint=False)]
        # Short segments keep the painter's sort right where a long tube
        # passes close to other parts.
        pieces = max(1, int(np.ceil(length / .03)))
        stations = [a + (b - a) * k / pieces for k in range(pieces + 1)]
        for p, q in zip(stations, stations[1:]):
            for i in range(sides):
                j = (i + 1) % sides
                normal = ring[i] + ring[j]
                self.add([p + radius * ring[i], q + radius * ring[i],
                          q + radius * ring[j], p + radius * ring[j]], normal,
                         color, shine, bias)
        if caps:
            self.add([a + radius * r for r in ring[::-1]], -axis, color, shine,
                     bias)
            self.add([b + radius * r for r in ring], axis, color, shine, bias)

    def box(self, center, axes, half, color, shine=.15, joined=(),
            tile=None):
        """Add a box with tiled faces.

        Tiles no longer than `tile` (TILE by default) keep the painter's
        sort right next to small parts; pass np.inf for terrain. `joined` lists the other boxes, as (center, axes, half), that form one
        solid with this one; tiles on their surface are internal and dropped.
        """
        center = np.asarray(center, float)
        tile = TILE if tile is None else tile
        for k in range(3):
            for sign in (-1, 1):
                n = sign * axes[k]
                i, j = (k + 1) % 3, (k + 2) % 3
                c = center + sign * half[k] * axes[k]
                for a0, a1 in tile_spans(center, axes[i], half[i], joined,
                                         tile):
                    for b0, b1 in tile_spans(center, axes[j], half[j], joined,
                                             tile):
                        middle = c + (a0 + a1) / 2 * axes[i] + \
                            (b0 + b1) / 2 * axes[j]
                        if inside_any(middle, joined):
                            continue
                        quad = [c + a * axes[i] + b * axes[j]
                                for a, b in ((a0, b0), (a1, b0), (a1, b1),
                                             (a0, b1))]
                        if sign < 0:
                            quad = quad[::-1]
                        self.add(quad, n, color, shine)


TILE = .04


def box_corners(center, axes, half):
    return [center + sx * half[0] * axes[0] + sy * half[1] * axes[1] +
            sz * half[2] * axes[2]
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]


def inside_any(point, boxes, eps=1e-6):
    """Whether a point lies in or on any of the (center, axes, half) boxes."""
    return any(np.all(np.abs(axes @ (point - center)) <= half + eps)
               for center, axes, half in boxes)


def tile_spans(center, axis, half, joined, tile):
    """Intervals along one box axis, split where joined boxes end and then
    into pieces no longer than tile."""
    cuts = {-half, half}
    for other in joined:
        for corner in box_corners(*other):
            t = (corner - center) @ axis
            if -half + 1e-6 < t < half - 1e-6:
                cuts.add(round(t, 9))
    cuts = sorted(cuts)
    spans = []
    for a, b in zip(cuts, cuts[1:]):
        pieces = max(1, int(np.ceil((b - a) / tile)))
        spans += [(a + (b - a) * n / pieces, a + (b - a) * (n + 1) / pieces)
                  for n in range(pieces)]
    return spans


def exposed_runs(a, b, joined, step=.01):
    """The parts of segment a-b that do not lie in or on a joined box."""
    pieces = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
    runs, start = [], None
    for n in range(pieces):
        p, q = a + (b - a) * n / pieces, a + (b - a) * (n + 1) / pieces
        if inside_any((p + q) / 2, joined):
            if start is not None:
                runs.append((start, p))
                start = None
        elif start is None:
            start = p
    if start is not None:
        runs.append((start, b))
    return runs


def is_bar(size):
    """A square-section bar is drawn as a cylinder along its length."""
    return abs(size[1] - size[2]) < 1e-9 and size[0] != size[1]


def body_transform(scene, poses, body):
    pose = poses[body]
    r = rotation(pose[3:])
    com = np.asarray(scene['bodies'][body]['com'])
    p = np.asarray(pose[:3])
    return lambda local: (np.asarray(local) - com) @ r.T + p, r


def build(scene, frame):
    poses = scene['frames'][frame]['poses']
    mesh = Mesh()
    placed = []
    for visual in scene['visuals']:
        if visual['body'] == 0:
            continue
        to_world, r = body_transform(scene, poses, visual['body'])
        size = np.asarray(visual['size'])
        local = rotation(visual['pose'][3:])
        center = to_world(visual['pose'][:3])
        axes = (r @ local).T
        placed.append((visual, center, axes, size))
    # Boxes of one colour on one body form one solid, such as a box with a
    # slot cut in it; the faces and edges where they meet are internal.
    solids = {}
    for visual, center, axes, size in placed:
        if not is_bar(size):
            solids.setdefault((visual['body'], visual['color']), []).append(
                (center, axes, size / 2))
    for visual, center, axes, size in placed:
        if is_bar(size):
            # A bar is a tube, or a drum such as a motor or pivot when it is
            # short.
            half = axes[0] * size[0] / 2
            short = size[0] < 2.5 * size[1]
            mesh.tube(center - half, center + half, size[1] / 2,
                      visual['color'], sides=24 if short else 12,
                      shine=.45 if short else .35)
            continue
        joined = [box for box in solids[(visual['body'], visual['color'])]
                  if box[0] is not center]
        mesh.box(center, axes, size / 2, visual['color'], joined=joined)
        if visual['color'] == TRIM:
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                for si in (-1, 1):
                    for sj in (-1, 1):
                        c = (center + si * size[i] / 2 * axes[i] +
                             sj * size[j] / 2 * axes[j])
                        edge = (c - size[k] / 2 * axes[k],
                                c + size[k] / 2 * axes[k])
                        # The bias draws the trim over the face tiles
                        # beside its edge.
                        for a, b in exposed_runs(*edge, joined):
                            mesh.tube(a, b, .012, ORANGE, sides=8, shine=.4,
                                      bias=TILE)
    for tire in scene['tires']:
        add_wheel(mesh, scene, poses, tire)
    for spring in scene['springs']:
        to_a, _ = body_transform(scene, poses, spring['a'])
        to_b, _ = body_transform(scene, poses, spring['b'])
        # Spring points are in body-origin coordinates, like visual poses.
        add_coilover(mesh, to_a(spring['point_a']), to_b(spring['point_b']))
    return mesh


def add_wheel(mesh, scene, poses, tire):
    to_world, r = body_transform(scene, poses, tire['body'])
    com = np.asarray(scene['bodies'][tire['body']]['com'])
    world = lambda p: to_world(np.asarray(p) + com)
    outer, rim = tire['radius'], tire['rim_radius']
    major, minor = (outer + rim) / 2, (outer - rim) / 2
    half = tire['width'] / 2
    n, m = 56, 10
    for i in range(n):
        for j in range(m):
            pts, mid = [], []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                a = 2 * np.pi * (i + di) / n
                c = 2 * np.pi * (j + dj) / m
                knob = .006 if (i % 2 == 0 and abs(np.cos(c)) > .5) else 0
                rad = major + (minor + knob) * np.cos(c)
                pts.append([rad * np.cos(a), half * np.sin(c), rad * np.sin(a)])
            a = 2 * np.pi * (i + .5) / n
            c = 2 * np.pi * (j + .5) / m
            normal = np.array([np.cos(c) * np.cos(a), np.sin(c) * half / minor,
                               np.cos(c) * np.sin(a)])
            mesh.add([world(p) for p in pts], r @ normal, TIRE, .12)
    # Rim band, spokes, hub and a disc rotor on each side.
    k = 40
    for i in range(k):
        a0, a1 = 2 * np.pi * i / k, 2 * np.pi * (i + 1) / k
        for y in (-.016, .016):
            ring = [[rim * np.cos(a0), y, rim * np.sin(a0)],
                    [rim * np.cos(a1), y, rim * np.sin(a1)],
                    [(rim - .018) * np.cos(a1), y, (rim - .018) * np.sin(a1)],
                    [(rim - .018) * np.cos(a0), y, (rim - .018) * np.sin(a0)]]
            mesh.add([world(p) for p in ring], r @ [0, np.sign(y), 0], SILVER,
                     .6)
    for i in range(16):
        a = 2 * np.pi * i / 16
        side = .022 if i % 2 else -.022
        hub = np.array([.028 * np.cos(a + .3), side, .028 * np.sin(a + .3)])
        tip = np.array([(rim - .01) * np.cos(a), side * .5,
                        (rim - .01) * np.sin(a)])
        mesh.tube(world(hub), world(tip), .0022, STEEL, sides=4, shine=.5,
                  caps=False)
    mesh.tube(world([0, -.035, 0]), world([0, .035, 0]), .028, 0x2B2F35,
              sides=14)
    k = 32
    for i in range(k):
        a0, a1 = 2 * np.pi * i / k, 2 * np.pi * (i + 1) / k
        quad = [[.085 * np.cos(a0), -.042, .085 * np.sin(a0)],
                [.085 * np.cos(a1), -.042, .085 * np.sin(a1)],
                [.05 * np.cos(a1), -.042, .05 * np.sin(a1)],
                [.05 * np.cos(a0), -.042, .05 * np.sin(a0)]]
        mesh.add([world(p) for p in quad], r @ [0, -1, 0],
                 0xA7AEB6 if i % 4 else 0x6F767E, .7)


def add_coilover(mesh, top, bottom):
    axis = bottom - top
    length = np.linalg.norm(axis)
    axis /= length
    mesh.tube(top, top + axis * length * .55, .016, 0x24272C, sides=12)
    mesh.tube(top + axis * length * .45, bottom, .007, 0xD8DDE2, sides=10,
              shine=.8)
    mesh.tube(bottom - axis * .015, bottom, .014, 0x24272C, sides=10)
    helper = np.array([0, 1., 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    turns, steps = 7, 7 * 14
    start, end = top + axis * length * .12, bottom - axis * length * .08
    prev = None
    for s in range(steps + 1):
        t = s / steps
        angle = 2 * np.pi * turns * t
        p = start + (end - start) * t + .024 * (np.cos(angle) * u +
                                                np.sin(angle) * v)
        if prev is not None:
            mesh.tube(prev, p, .0045, ORANGE, sides=5, shine=.5, caps=False)
        prev = p


VIEW, DISTANCE = [.22, -1, .1], 4.4
LEAD = .55  # Look slightly ahead of the bike, at what it is riding into.


def camera_track(scene, frames, frame_body, follow=.5):
    """Zero-lag (centred Gaussian) smoothing of the frame position, so the
    bike stays centred while the camera motion stays smooth. The camera
    rises with most of the bike's height change, looks ahead along the
    heading, and swings round by `follow` of any turn: 0 keeps one viewing
    direction, 1 keeps the same side of the bike in view. Returns (target,
    yaw)."""
    p = np.array([scene['frames'][i]['poses'][frame_body][:3] for i in frames])
    q = [scene['frames'][i]['poses'][frame_body][3:] for i in frames]
    forward = np.array([rotation(qi)[:, 0] for qi in q])
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    fps = scene['fps']

    def smooth(values, sigma):
        k = np.arange(-int(3 * sigma * fps), int(3 * sigma * fps) + 1)
        w = np.exp(-.5 * (k / (sigma * fps)) ** 2)
        padded = np.pad(values, len(k) // 2, mode='edge')
        return np.convolve(padded, w / w.sum(), mode='valid')

    x = smooth(p[:, 0], .12)
    y = smooth(p[:, 1], .12)
    z = smooth(p[:, 2] - p[0, 2], .25)
    yaw = smooth(heading, .3)
    return [(np.array([xi + LEAD * np.cos(h), yi + LEAD * np.sin(h),
                       .6 + .8 * zi]), follow * h)
            for xi, yi, zi, h in zip(x, y, z, yaw)]


class Camera:
    def __init__(self, target, direction, distance, fov=32):
        direction = np.asarray(direction, float)
        direction /= np.linalg.norm(direction)
        self.position = np.asarray(target) + distance * direction
        self.forward = -direction
        self.right = np.cross(self.forward, [0, 0, 1.])
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        self.focal = (HEIGHT * SUPER / 2) / np.tan(np.radians(fov) / 2)

    def clip(self, points, near=.1):
        """Clip a polygon to the part in front of the near plane."""
        depth = (np.asarray(points) - self.position) @ self.forward - near
        out = []
        for i in range(len(points)):
            a, b = points[i], points[(i + 1) % len(points)]
            da, db = depth[i], depth[(i + 1) % len(points)]
            if da >= 0:
                out.append(a)
            if (da >= 0) != (db >= 0):
                out.append(a + (b - a) * da / (da - db))
        return np.array(out)

    def project(self, points):
        d = np.atleast_2d(points) - self.position
        z = d @ self.forward
        x = d @ self.right
        y = d @ self.up
        return np.stack([WIDTH * SUPER / 2 + self.focal * x / z,
                         HEIGHT * SUPER / 2 - self.focal * y / z], 1), z


def shade(color, normal, view, shine):
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    diffuse = max(0., normal @ LIGHT)
    rim = max(0., 1 - abs(normal @ view)) ** 3 * .25
    half = LIGHT + view
    half /= np.linalg.norm(half)
    spec = shine * max(0., normal @ half) ** 24
    c = rgb(color) * (.32 + .78 * diffuse + rim) + 255 * spec
    return tuple(int(v) for v in np.clip(c, 0, 255))


def terrain(scene):
    steps = []
    for visual in scene['visuals']:
        if visual['body'] == 0 and visual['size'][2] > .05:
            center = np.asarray(visual['pose'][:3])
            size = np.asarray(visual['size'])
            steps.append((center, size, visual['color']))
    return steps


def segment(draw, camera, ends, color, width):
    """Draw a world-space line segment, clipped to the near plane."""
    a, b = np.asarray(ends, float)
    near = .1
    da, db = (a - camera.position) @ camera.forward, \
        (b - camera.position) @ camera.forward
    if da < near and db < near:
        return
    if da < near:
        a = a + (b - a) * (near - da) / (db - da)
    elif db < near:
        b = b + (a - b) * (near - db) / (da - db)
    pts, _ = camera.project(np.array([a, b]))
    draw.line([tuple(p) for p in pts], fill=color, width=width)


def grid(draw, camera, xs, ys, z, color, spacing=.5):
    """Half-metre grid lines over the rectangle xs x ys at height z."""
    for x in np.arange(np.ceil(xs[0] / spacing) * spacing, xs[1], spacing):
        segment(draw, camera, [[x, ys[0], z], [x, ys[1], z]], color, SUPER)
    for y in np.arange(np.ceil(ys[0] / spacing) * spacing, ys[1], spacing):
        segment(draw, camera, [[xs[0], y, z], [xs[1], y, z]], color, SUPER)


def background(camera, steps):
    image = Image.new('RGB', (WIDTH * SUPER, HEIGHT * SUPER))
    top, bottom = np.array([24, 27, 31]), np.array([54, 59, 65])
    rows = np.linspace(0, 1, HEIGHT * SUPER)[:, None]
    gradient = (top * (1 - rows) + bottom * rows).astype(np.uint8)
    image.paste(Image.fromarray(np.repeat(gradient[:, None, :], WIDTH * SUPER,
                                          1)))
    draw = ImageDraw.Draw(image)
    x0, y0 = np.floor(camera.position[:2])
    # Floor around the camera, with a faint half-metre grid.
    floor = camera.clip(np.array([[x0 - 16, y0 - 16, 0], [x0 + 16, y0 - 16, 0],
                                  [x0 + 16, y0 + 16, 0], [x0 - 16, y0 + 16, 0]]))
    if len(floor) >= 3:
        pts, _ = camera.project(floor)
        draw.polygon([tuple(p) for p in pts], fill=(60, 65, 71))
    grid(draw, camera, (x0 - 16, x0 + 16), (y0 - 16, y0 + 16), 0,
         (74, 80, 87))
    for center, size, color in steps:
        mesh = Mesh()
        mesh.box(center, np.eye(3), size / 2, color, tile=np.inf)
        draw_mesh(draw, camera, mesh)
        lo, hi = center - size / 2, center + size / 2
        grid(draw, camera, (lo[0], hi[0]), (lo[1], hi[1]), hi[2],
             (112, 120, 128))
        edge = np.array([[lo[0], lo[1], hi[2]], [lo[0], hi[1], hi[2]]])
        segment(draw, camera, edge, (190, 196, 202), 2 * SUPER)
    return image


def draw_mesh(draw, camera, mesh):
    items = []
    for points, normal, color, shine, bias in mesh.faces:
        centroid = points.mean(0)
        view = camera.position - centroid
        dist = np.linalg.norm(view)
        if normal @ view <= 0:
            continue
        items.append((dist - bias, points, normal, color, shine, view / dist))
    items.sort(key=lambda item: -item[0])
    for _, points, normal, color, shine, view in items:
        points = camera.clip(points)
        if len(points) < 3:
            continue
        pts, _ = camera.project(points)
        draw.polygon([tuple(p) for p in pts], fill=shade(color, normal, view,
                                                          shine))


def shadow(camera, mesh, steps):
    mask = Image.new('L', (WIDTH * SUPER, HEIGHT * SUPER), 0)
    draw = ImageDraw.Draw(mask)
    edge = min((c[0] - s[0] / 2 for c, s, _ in steps), default=np.inf)
    height = max((s[2] for _, s, _ in steps), default=0)
    for points, normal, *_ in mesh.faces:
        if normal @ LIGHT <= 0:
            continue
        # Project along the light onto the ground or the step top.
        flat = [p - (p[2] - (height if p[0] >= edge else 0.)) / LIGHT[2] * LIGHT
                for p in points]
        flat = camera.clip(np.array(flat))
        if len(flat) >= 3:
            pts, _ = camera.project(flat)
            draw.polygon([tuple(q) for q in pts], fill=150)
    return mask.filter(ImageFilter.GaussianBlur(7 * SUPER))


def render(scene, frame, camera):
    steps = terrain(scene)
    mesh = build(scene, frame)
    image = background(camera, steps)
    dark = Image.new('RGB', image.size, (10, 11, 13))
    image = Image.composite(dark, image, shadow(camera, mesh, steps))
    draw_mesh(ImageDraw.Draw(image), camera, mesh)
    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gif', type=Path)
    parser.add_argument('--speed', type=float, default=.5)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--still', type=float, help='Also save a PNG at this time')
    parser.add_argument('--follow', type=float, default=.5,
                        help='Fraction of a turn the camera swings round by')
    args = parser.parse_args()
    scene = json.loads(args.recording.read_text())
    frame_body = next(i for i, b in enumerate(scene['bodies'])
                      if b['name'] == 'rigid_frame')
    frames = [i for i, f in enumerate(scene['frames']) if f['time'] >= args.start]
    track = camera_track(scene, frames, frame_body, args.follow)
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required')
    fps = scene['fps'] * args.speed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', f'{WIDTH}x{HEIGHT}',
               '-framerate', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-crf', '18', '-movflags', '+faststart',
               str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for n, (index, (target, yaw)) in enumerate(zip(frames, track)):
            c, s = np.cos(yaw), np.sin(yaw)
            view = [c * VIEW[0] - s * VIEW[1], s * VIEW[0] + c * VIEW[1],
                    VIEW[2]]
            camera = Camera(target, view, DISTANCE)
            image = render(scene, index, camera)
            if args.still is not None and \
                    abs(scene['frames'][index]['time'] - args.still) < 1e-6:
                image.save(args.output.with_suffix('.png'))
            process.stdin.write(image.tobytes())
            if n % 25 == 0:
                print(f'Rendered {n}/{len(frames)} frames', flush=True)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('Video encoding failed')
    if args.gif:
        palette = args.gif.with_suffix('.palette.png')
        scale = 'fps=20,scale=560:-1:flags=lanczos'
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i',
                        str(args.output), '-vf', f'{scale},palettegen=stats_mode=diff',
                        str(palette)], check=True)
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i',
                        str(args.output), '-i', str(palette), '-lavfi',
                        f'{scale}[x];[x][1:v]paletteuse=dither=sierra2_4a',
                        '-loop', '0', str(args.gif)], check=True)
        palette.unlink()
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
