"""Render LoopTire's recorded surface and a true cross-section; requires Pillow/ffmpeg.
The prescribed indentation demo is not a free-running wheel simulation.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from PIL import Image, ImageDraw, ImageFont


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def unit(a):
    length = math.sqrt(dot(a, a))
    return tuple(x/length for x in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.recording.read_text())
    if data.get("model") != "LoopTire" or not data.get("frames"):
        raise SystemExit("Expected a LoopTire recording")
    n, m = data["circumference_nodes"], data["section_nodes"]
    faces = data["triangles"]
    for index, frame in enumerate(data["frames"]):
        if len(frame["vertices"]) != n*m or len(frame["compression"]) != n*m:
            raise SystemExit("Incorrect surface size")
        if abs(frame["time"] - index/data["fps"]) > 1e-6:
            raise SystemExit("Nonuniform frame times")
        if not all(math.isfinite(v) for p in frame["vertices"] for v in p):
            raise SystemExit("Nonfinite surface coordinates")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg must be on PATH")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    width, height, supersample = 1280, 800, 2
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    def font(size):
        return ImageFont.truetype(str(font_path), size*supersample) if font_path.exists() else ImageFont.load_default()
    large, small = font(27), font(18)
    view = unit((1.1, -2, .9))
    right = unit(cross((0,0,1), view))
    up = cross(view, right)
    target = (0,0,.20)
    light = unit((.2,-.8,1))
    def project(p):
        delta = sub(p,target)
        return (round((430 + 740*dot(delta,right))*supersample), round((430 - 740*dot(delta,up))*supersample))
    peak_index = max(range(len(data["frames"])), key=lambda i: max(data["frames"][i]["compression"]))
    proc = subprocess.Popen([ffmpeg,"-y","-loglevel","error","-f","rawvideo","-pixel_format","rgb24",
                             "-video_size",f"{width}x{height}","-framerate",str(data["fps"]),"-i","-",
                             "-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-movflags","+faststart",str(args.output)], stdin=subprocess.PIPE)
    try:
        for frame_index, frame in enumerate(data["frames"]):
            image = Image.new("RGB",(width*supersample,height*supersample),"#edf1f4")
            draw = ImageDraw.Draw(image)
            def text(x,y,value,fill="#263d4c",big=False):
                draw.text((x*supersample,y*supersample),value,fill=fill,font=large if big else small)
            title = "Tire pressed onto a sharp edge" if data["scene"] == "edge" else "Tire pressed onto an off-center ridge"
            text(30,24,title,big=True)
            text(30,65,"Controlled indentation · simulated 3D surface and cross-section loops")
            size, center = data["obstacle"]["size"], data["obstacle"]["position"]
            box = [tuple(center[j]+sign[j]*size[j]/2 for j in range(3))
                   for sign in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
            box_faces = [(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7),(4,5,6,7)]
            for face in sorted(box_faces,key=lambda f: sum(dot(box[i],view) for i in f)/len(f)):
                draw.polygon([project(box[i]) for i in face],fill="#a7b3bb",outline="#6a7d89",width=supersample)
            vertices, values = frame["vertices"], frame["compression"]
            for face in sorted(faces,key=lambda f: sum(dot(vertices[i],view) for i in f)/3):
                normal = unit(cross(sub(vertices[face[1]],vertices[face[0]]),sub(vertices[face[2]],vertices[face[0]])))
                if dot(normal,view) <= 0:
                    continue
                amount = sum(values[i] for i in face)/3
                weight = min(1,abs(amount)/(.008 if amount >= 0 else .003))
                color = (224,113,53) if amount >= 0 else (30,145,194)
                base = (188,201,209)
                shade = .73 + .27*max(0,dot(normal,light))
                fill = tuple(round(shade*((1-weight)*base[i]+weight*color[i])) for i in range(3))
                draw.polygon([project(vertices[i]) for i in face],fill=fill)
                for a,b in zip(face,(face[1],face[2],face[0])):
                    if a//m == b//m and a//m % 4 == 0:
                        draw.line([project(vertices[a]),project(vertices[b])],fill="#36556a",width=supersample)
                    if a % m == m//2 and b % m == m//2:
                        draw.line([project(vertices[a]),project(vertices[b])],fill="#b89142",width=2*supersample)
            # Same material loop, viewed in its radial/lateral plane.
            loop = 3*n//4
            section = vertices[loop*m:(loop+1)*m]
            major = (data.get("radius",.35)+data.get("rim_radius",.23))/2
            minor = (data.get("radius",.35)-data.get("rim_radius",.23))/2
            half_width = data.get("width",.14)/2
            def section_pixel(y,r):
                return (round((1030+1900*y)*supersample),round((430-1900*r)*supersample))
            reference_y = [half_width*math.sin(2*math.pi*j/m) for j in range(m)]
            reference = [section_pixel(half_width*math.sin(2*math.pi*j/m),minor*math.cos(2*math.pi*j/m)) for j in range(m+1)]
            draw.line(reference,fill="#aebbc4",width=2*supersample)
            radial = (math.cos(2*math.pi*loop/n),0,math.sin(2*math.pi*loop/n))
            outline = [section_pixel(p[1]-frame["center"][1],dot(sub(p,frame["center"]),radial)-major) for p in section]
            draw.line(outline+[outline[0]],fill="#d67536",width=3*supersample,joint="curve")
            for p in outline:
                draw.ellipse((p[0]-3*supersample,p[1]-3*supersample,p[0]+3*supersample,p[1]+3*supersample),fill="#354f62")
            text(858,215,"Bottom cross-section",big=True)
            text(870,255,"Gray: reference   Orange: deformed")
            text(1005,290,"Tread")
            p = outline[m//2]
            draw.ellipse((p[0]-4*supersample,p[1]-4*supersample,p[0]+4*supersample,p[1]+4*supersample),fill="#b89142")
            text(985,555,"Fixed seam")
            width_change = 1000*(max(p[1] for p in section)-min(p[1] for p in section)-(max(reference_y)-min(reference_y)))
            text(875,585,f"Width change: {width_change:+.2f} mm")
            draw.rectangle((0,660*supersample,width*supersample,height*supersample),fill="#edf1f4")
            text(30,680,"Orange: inward deformation     Blue: outward bulging     Gold: fixed inner seam")
            force = math.sqrt(dot(frame["force"],frame["force"]))
            text(30,725,f"t = {frame['time']:.2f} s     indentation = {1000*max(values):.2f} mm     reaction = {force:.1f} N")
            image = image.resize((width,height),Image.Resampling.LANCZOS)
            if frame_index == peak_index:
                image.save(args.output.with_suffix(".png"))
            proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code:
        raise SystemExit(f"ffmpeg exited with {code}")
    peak = data["frames"][peak_index]
    with args.output.with_suffix(".obj").open("w") as stream:
        stream.write("# Actual LoopTire surface at maximum indentation, meters\n")
        for p in peak["vertices"]:
            stream.write("v " + " ".join(str(v) for v in p) + "\n")
        for face in faces:
            stream.write("f " + " ".join(str(i+1) for i in face) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
