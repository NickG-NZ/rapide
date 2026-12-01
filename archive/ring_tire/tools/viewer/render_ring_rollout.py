"""Render actual ring_tire_rollout CSV samples as a side-view MP4.

Requires Pillow and ffmpeg. Tire outlines are the simulated node positions;
there is no procedural animation or visual-only flattening.
"""
import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--scene", choices=("drop", "step", "stairs"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg must be on PATH")
    with args.recording.open() as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    frames = {}
    for row in rows:
        frames.setdefault(row["time"], []).append(row)
    if len(frames) < 2:
        raise SystemExit("Recording needs at least two frames")
    times = list(frames)
    interval = times[1] - times[0]
    if interval <= 0 or any(abs(b-a-interval) > 1e-7 for a,b in zip(times,times[1:])):
        raise SystemExit("Frames must have uniform increasing times")
    fps = 1 / interval
    width, height = 1280, 720
    scale = 2
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 26 * scale) if Path("/System/Library/Fonts/Supplemental/Arial.ttf").exists() else ImageFont.load_default()
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18 * scale) if Path("/System/Library/Fonts/Supplemental/Arial.ttf").exists() else ImageFont.load_default()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    try:
        for frame_index, (time, wheels) in enumerate(frames.items()):
            image = Image.new("RGB", (width*scale, height*scale), "#edf1f4")
            draw = ImageDraw.Draw(image)
            if args.scene == "drop":
                xmin, xmax, zmin, zmax = -1.0, 1.0, -.35, 1.05
            elif args.scene == "step":
                center = wheels[0]["x"]
                xmin, xmax, zmin, zmax = center-1.3, center+2.0, -.6, 1.0
            else:
                center = wheels[0]["frame_x"]
                xmin, xmax, zmin, zmax = center-2.0, center+3.0, -1.0, 1.2
            meters = min((width-100)/(xmax-xmin), (height-180)/(zmax-zmin))
            def pixel(x, z):
                return (round((60+(x-xmin)*meters)*scale), round((height-65-(z-zmin)*meters)*scale))
            def line(points, color, thickness=3):
                draw.line([pixel(*point) for point in points], fill=color, width=thickness*scale, joint="curve")
            def circle(x, z, radius, color, thickness=2):
                a,b = pixel(x-radius,z+radius), pixel(x+radius,z-radius)
                draw.ellipse((*a,*b), outline=color, width=thickness*scale)
            if args.scene == "drop":
                terrain = [(xmin-1,0),(xmax+1,0)]
            elif args.scene == "step":
                terrain = [(xmin-2,0),(1,0),(1,-.1),(xmax+2,-.1)]
            else:
                terrain = [(xmin-10,0),(1,0)]
                for stair in range(6):
                    x, z = 1+.45*stair, -.08*(stair+1)
                    terrain.extend([(x,z),(x+.45,z)])
                terrain.append((xmax+10,-.48))
            polygon = terrain + [(terrain[-1][0],zmin-10),(terrain[0][0],zmin-10)]
            draw.polygon([pixel(*point) for point in polygon], fill="#9aa8b2")
            line(terrain,"#61717e",3)
            for wheel in wheels:
                nodes = len([key for key in wheel if key.startswith("px")])
                points = [(wheel[f"px{i}"],wheel[f"pz{i}"]) for i in range(nodes)]
                line(points+[points[0]],"#182d3a",5)
                circle(wheel["x"],wheel["z"],.23,"#73828d",3)
                for index in range(0,nodes, max(1,nodes//8)):
                    dx,dz = points[index][0]-wheel["x"],points[index][1]-wheel["z"]
                    length = math.hypot(dx,dz)
                    line([(wheel["x"],wheel["z"]),(wheel["x"]+.23*dx/length,wheel["z"]+.23*dz/length)],"#aab5bd",1)
                circle(wheel["x"],wheel["z"],.025,"#182d3a",3)
            if args.scene == "stairs":
                row = wheels[0]
                def local(x,z,body="frame"):
                    a = row[f"{body}_angle"]
                    return (row[f"{body}_x"]+math.cos(a)*x-math.sin(a)*z,
                            row[f"{body}_z"]+math.sin(a)*x+math.cos(a)*z)
                pivot,seat,head,bottom = (-.2,-.17),(-.15,.12),(.4,.12),(-.1,-.28)
                front = (wheels[1]["x"],wheels[1]["z"])
                for a,b in [(pivot,seat),(pivot,bottom),(seat,bottom),(seat,head),(bottom,head)]:
                    line([local(*a),local(*b)],"#df7a32",5)
                line([local(*head),front],"#df7a32",5)
                line([(wheels[0]["x"],wheels[0]["z"]),local(0,0,"rocker"),local(.25,.3,"rocker")],"#3682aa",5)
                line([local(*bottom),local(.05,-.42)],"#df7a32",4)
                start,end = local(.05,-.42), local(.25,.3,"rocker")
                dx,dz = end[0]-start[0],end[1]-start[1]
                length = math.hypot(dx,dz)
                coil = [(start[0]+dx*t + .025*math.sin(14*math.pi*t)*dz/length,
                         start[1]+dz*t - .025*math.sin(14*math.pi*t)*dx/length) for t in [i/80 for i in range(81)]]
                line(coil,"#cf4e46",3)
                line([local(-.29,.16),local(-.01,.16)],"#23364a",7)
                line([local(*head),local(.4,.25),local(.53,.25)],"#23364a",4)
            title = {"drop":"Wheel drop", "step":"Wheel rolling off a step", "stairs":"Bike descending six steps"}[args.scene]
            draw.text((35*scale,25*scale),title,fill="#182d3a",font=font)
            draw.text((35*scale,65*scale),"Simulated radial ring · Coal contact geometry · damped QP",fill="#526977",font=small)
            compression = max(row["max_compression"] for row in wheels)*1000
            draw.text((35*scale,(height-35)*scale),f"t = {time:.2f} s     maximum compression = {compression:.1f} mm",fill="#344f60",font=small)
            image = image.resize((width,height),Image.Resampling.LANCZOS)
            if frame_index == len(frames)//2:
                image.save(args.output.with_suffix(".png"))
            process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise SystemExit(f"ffmpeg exited with {code}")
    print(args.output)


if __name__ == "__main__":
    main()
