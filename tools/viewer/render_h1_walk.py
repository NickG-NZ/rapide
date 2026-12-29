"""Render a pose recording from gpu_h1_walk: collision shapes, joint links and ground shadows."""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROBOTS = Path(__file__).resolve().parents[2] / 'examples/models/robots'
SIZE = (1600, 900)


def rotations(q):
    """Rotation matrices for quaternions stored x, y, z, w along the last axis."""
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1),
        np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
        np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1),
    ], -2)


def shape_faces(kind, size):
    """Quads of one primitive in its own frame, as an (n, 4, 3) array."""
    if kind == 'box':
        c = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])*size
        return c[[(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]]
    sides = 14
    a = 2*np.pi*np.arange(sides+1)/sides
    ring = np.stack([np.cos(a), np.sin(a)], -1)
    quads = []
    if kind == 'cylinder':
        radius, half = size[0], size[1]
        for i in range(sides):
            p, q = ring[i]*radius, ring[i+1]*radius
            quads.append([[*p, -half], [*q, -half], [*q, half], [*p, half]])
            for z in (-half, half):
                quads.append([[0, 0, z], [*p, z], [*q, z], [0, 0, z]])
    else:
        bands = np.linspace(-np.pi/2, np.pi/2, 8)
        for lo, hi in zip(bands[:-1], bands[1:]):
            for i in range(sides):
                quads.append([[*ring[j]*np.cos(t), np.sin(t)] for j, t in
                              ((i, lo), (i+1, lo), (i+1, hi), (i, hi))])
        return np.array(quads)*size[0]
    return np.array(quads, dtype=float)


def load_robot(name):
    parents = [int(line.split()[1]) for line in (ROBOTS / f'{name}.txt').read_text().splitlines() if line.strip()]
    bodies, faces = [], []
    for line in (ROBOTS / f'{name}.shapes').read_text().splitlines():
        body, kind, *values = line.split()
        values = np.array(values, dtype=float)
        local = shape_faces(kind, values[7:]) @ rotations(values[3:7]).T + values[:3]
        faces.append(local)
        bodies += [int(body)-1]*len(local)
    links = [(p-1, child) for child, p in enumerate(parents) if p > 0]
    return np.array(bodies), np.concatenate(faces), links


def font(size):
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', size)
    except OSError:
        return ImageFont.load_default(size=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--worlds', default='', help='comma-separated worlds; default all')
    parser.add_argument('--columns', type=int, default=8)
    parser.add_argument('--spacing', type=float, nargs=2, default=(1.6, 2.6), metavar=('X', 'Y'))
    parser.add_argument('--scale', type=float, default=150, help='pixels per metre')
    parser.add_argument('--view', type=float, nargs=3, default=(1.6, -3., 1.5))
    parser.add_argument('--title', default='UNITREE H1')
    args = parser.parse_args()

    with args.recording.open() as source:
        name, count, bodies, fps, shove_time = source.readline().split()
        data = np.loadtxt(source)
    count, bodies, fps, shove_time = int(count), int(bodies), int(fps), float(shove_time)
    times = data[:, 0]
    poses = data[:, 1:].reshape(len(data), count, bodies, 7)
    worlds = [int(w) for w in args.worlds.split(',')] if args.worlds else list(range(count))
    poses = poses[:, worlds]
    # Every world starts at the origin; lay them out on a grid for display.
    for slot in range(len(worlds)):
        poses[:, slot, :, 0] += (slot % args.columns)*args.spacing[0]
        poses[:, slot, :, 1] += (slot//args.columns)*args.spacing[1]
    face_body, local, links = load_robot(name)
    forces = [100*(w % 8)*(-1 if (w//32) % 2 else 1) for w in worlds]
    commands = [.3+.1*((w//8) % 4) for w in worlds]

    view = np.array(args.view)/np.linalg.norm(args.view)
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    light = np.array([-.3, -.5, .8124])
    pelvis = poses[:, :, 0, :3]
    # The camera follows the group, smoothed so thrashing does not shake it.
    centre = pelvis[:, :, :2].mean(1)
    kernel = np.ones(25)/25
    centre = np.stack([np.convolve(np.pad(centre[:, i], 12, mode='edge'), kernel, 'valid') for i in range(2)], -1)

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', f'{SIZE[0]}x{SIZE[1]}', '-framerate', str(fps), '-i', '-',
               '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart',
               str(args.output)]
    fallen_at = [None]*len(worlds)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for f, time in enumerate(times):
            target = np.array([*centre[f], .75])

            def project(points):
                d = points-target
                return np.stack([SIZE[0]/2+args.scale*d@right, SIZE[1]*.56-args.scale*d@up], -1)

            image = Image.new('RGB', SIZE, '#eef2f5')
            draw = ImageDraw.Draw(image)
            # Ground: one-metre grid over the visible area.
            reach = max(SIZE)/args.scale
            lo, hi = np.floor(target[:2]-reach), np.ceil(target[:2]+reach)
            ground = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
            draw.polygon([tuple(p) for p in project(ground)], fill='#dfe6ea')
            for x in np.arange(lo[0], hi[0]+1):
                draw.line([tuple(p) for p in project(np.array([[x, lo[1], 0], [x, hi[1], 0]]))], fill='#c9d3d9', width=1)
            for y in np.arange(lo[1], hi[1]+1):
                draw.line([tuple(p) for p in project(np.array([[lo[0], y, 0], [hi[0], y, 0]]))], fill='#c9d3d9', width=1)

            rotation = rotations(poses[f, :, :, 3:])          # world, body, 3, 3
            position = poses[f, :, :, :3]
            # world, face, corner, 3
            points = np.einsum('wfij,fcj->wfci', rotation[:, face_body], local)+position[:, face_body, None]
            shadow = points.copy()
            shadow[..., 2] = 0
            for quad in project(shadow.reshape(-1, 4, 3)):
                draw.polygon([tuple(p) for p in quad], fill='#b4c0c8')

            items = []
            for slot in range(len(worlds)):
                base = pelvis[f, slot]
                tilt = rotation[slot, 0, 2, 2]
                if fallen_at[slot] is None and (tilt < .7 or base[2] < .6):
                    fallen_at[slot] = time
                colour = np.array([196, 92, 62]) if fallen_at[slot] is not None else np.array([58, 110, 165])
                quads = points[slot]
                normal = np.cross(quads[:, 1]-quads[:, 0], quads[:, 2]-quads[:, 0])
                length = np.linalg.norm(normal, axis=1)
                shade = .55+.45*np.abs(normal@light)/np.maximum(length, 1e-12)
                depth = quads.mean(1)@view
                flat = project(quads)
                for i in range(len(quads)):
                    items.append((depth[i], flat[i], tuple((colour*shade[i]).astype(int))))
                for a, b in links:
                    ends = position[slot, [a, b]]
                    items.append((ends.mean(0)@view+.02, project(ends), None))
            for _, flat, fill in sorted(items, key=lambda item: -item[0]):
                if fill is None:
                    draw.line([tuple(p) for p in flat], fill='#2b3a47', width=max(2, int(args.scale*.035)))
                else:
                    draw.polygon([tuple(p) for p in flat], fill=fill)

            if len(worlds) <= 16:
                for slot in range(len(worlds)):
                    head = project(pelvis[f, slot]+np.array([0, 0, .85]))
                    shoved = forces[slot] and time >= shove_time
                    label = f'{abs(forces[slot])} N shove' if shoved else f'{commands[slot]:.1f} m/s'
                    box = draw.textbbox((0, 0), label, font=font(18))
                    draw.text((head[0]-box[2]/2, head[1]-26), label, font=font(18),
                              fill='#a2401f' if shoved else '#40586b')
            draw.text((50, 30), args.title, font=font(34), fill='#20374a')
            walking = sum(t is None for t in fallen_at)
            status = f'{time:5.2f} s    {walking} walking    {len(worlds)-walking} down'
            draw.text((50, 78), status, font=font(24), fill='#40586b')
            if shove_time <= time < shove_time+.2:
                draw.text((50, 116), 'SIDEWAYS SHOVE ON THE TORSO', font=font(24), fill='#a2401f')
            process.stdin.write(image.tobytes())
            if f == len(times)*3//4:
                image.save(args.output.with_suffix('.png'))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('Video encoding failed')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
