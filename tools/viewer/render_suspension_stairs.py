"""Render the simulated 3D full-suspension bicycle and LoopTire meshes.
Requires Pillow and ffmpeg. All moving geometry follows recorded body poses.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from PIL import Image, ImageDraw, ImageFont


def add(a, b): return tuple(x+y for x,y in zip(a,b))
def sub(a, b): return tuple(x-y for x,y in zip(a,b))
def mul(a, s): return tuple(x*s for x in a)
def dot(a, b): return sum(x*y for x,y in zip(a,b))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def unit(a): return mul(a,1/math.sqrt(dot(a,a)))
def rotate(q, p):
    w,x,y,z=q
    v=(x,y,z)
    return add(p,add(mul(cross(v,p),2*w),mul(cross(v,cross(v,p)),2)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--speed',type=float,default=.5,help='Playback speed')
    args=parser.parse_args()
    data=json.loads(args.recording.read_text())
    frames=data['frames']
    if not frames or args.speed<=0: raise ValueError('Invalid recording or speed')
    for i,f in enumerate(frames):
        if abs(f['time']-i/data['fps'])>1e-7: raise ValueError('Nonuniform frame times')
        if not all(math.isfinite(x) for w in f['wheels'] for p in w['vertices'] for x in p):
            raise ValueError('Nonfinite tire vertices')
    names={name:i for i,name in enumerate(data['body_names'])}
    W,H,S=1440,900,2
    fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
    def font(n): return ImageFont.truetype(fontpath,n*S)
    title,medium,small=font(29),font(19),font(15)
    view=unit((1.0,-2.8,1.25)); right=unit(cross((0,0,1),view)); up=cross(view,right)
    light=unit((-.3,-.6,1))
    out=args.output;out.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('ffmpeg is required')
    process=subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24',
       '-video_size',f'{W}x{H}','-framerate',str(data['fps']*args.speed),'-i','-',
       '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    preview=min(range(len(frames)),key=lambda i:abs(frames[i]['bodies'][names['chassis']]['p'][0]-2.2))
    try:
      for index,frame in enumerate(frames):
        image=Image.new('RGB',(W*S,H*S),'#edf2f5');draw=ImageDraw.Draw(image)
        def text(x,y,t,f=small,color='#3f5566'):draw.text((x*S,y*S),t,font=f,fill=color)
        body=frame['bodies']
        def local(name,p):
            b=body[names[name]]
            return add(b['p'],rotate(b['q'],p))
        origin=body[names['chassis']]['p']
        target=(origin[0]+.45,0,origin[2]-.3)
        def project(p):
            d=sub(p,target)
            return ((660+300*dot(d,right))*S,(490-300*dot(d,up))*S)
        faces=[]
        def polygon(points,color,shade=True):
            if shade:
                n=cross(sub(points[1],points[0]),sub(points[2],points[0]))
                if dot(n,n)<1e-20:return
                n=unit(n)
                illumination=.62+.38*abs(dot(n,light))
                color=tuple(round(v*illumination) for v in color)
            faces.append((sum(dot(p,view) for p in points)/len(points),points,color))
        def tube(a,b,r,color,sides=8):
            d=sub(b,a)
            if dot(d,d)<1e-18:return
            direction=unit(d)
            axis=unit(cross(direction,(0,0,1) if abs(direction[2])<.9 else (0,1,0)))
            other=cross(direction,axis)
            offsets=[mul(add(mul(axis,math.cos(2*math.pi*i/sides)),mul(other,math.sin(2*math.pi*i/sides))),r) for i in range(sides)]
            for i in range(sides):
                j=(i+1)%sides
                polygon([add(a,offsets[i]),add(b,offsets[i]),add(b,offsets[j]),add(a,offsets[j])],color)
            polygon([add(a,p) for p in reversed(offsets)],color)
            polygon([add(b,p) for p in offsets],color)
        # Individual solid stairs, identical to collision geometry.
        for box in data['boxes']:
            c,s=box['center'],box['size']
            v=[tuple(c[k]+sign[k]*s[k]/2 for k in range(3)) for sign in
               [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
            for f in [(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7),(4,5,6,7)]:
                polygon([v[j] for j in f],(167,181,189))
            # Narrow tread-edge highlight without modifying the geometry.
            tube(v[5],v[6],.003,(221,228,231),4)
        # The bike is above the collision terrain. Draw terrain first: a
        # painter sort using a long landing polygon's centroid can otherwise
        # incorrectly occlude wheels that sit above its surface.
        terrain_faces=faces
        faces=[]
        # Tubes are attached to their actual simulated bodies.
        orange=(235,133,50);blue=(50,126,174);silver=(182,197,207);black=(36,48,59)
        def framepoint(p):return local('chassis',sub(p,(0,0,.75)))
        seat=(-.25,0,.98);bottom=(-.12,0,.52);head=(.48,0,.94)
        for a,b in [(seat,bottom),(seat,head),(bottom,head),(bottom,(-.25,0,.6)),
                    ((-.25,0,.6),(-.25,0,.8)),((-.25,0,.8),seat)]:
            tube(framepoint(a),framepoint(b),.021,orange)
        tube(framepoint((-.39,0,1.025)),framepoint((-.12,0,1.025)),.037,black)
        tube(framepoint(head),framepoint((.46,0,1.10)),.018,silver)
        tube(framepoint((.46,-.27,1.10)),framepoint((.46,.27,1.10)),.014,black)
        # Head tube and fork crown connect the upper stanchions to the frame.
        tube(framepoint(head),framepoint((.53,0,.85)),.024,orange)
        tube(framepoint((.53,-.10,.85)),framepoint((.53,.10,.85)),.022,blue)
        for y in [-.085,.085]:
            for link in ['lower_link','upper_link']:
                tube(local(link,(-.2,y,-.075)),local(link,(.2,y,.075)),.017,blue)
            tube(local('axle_carrier',(0,y,-.2)),local('axle_carrier',(0,y,.1)),.017,blue)
            for link,ends in [('lower_link',[(-.2,y,-.075),(.2,y,.075)]),('upper_link',[(-.2,y,-.075),(.2,y,.075)])]:
                for p in ends:tube(local(link,add(p,(0,-.013,0))),local(link,add(p,(0,.013,0))),.025,silver)
            top=framepoint((.53,y,.85));mid=local('fork',(0,y,0));axle=local('front_wheel',(0,y,0))
            tube(top,mid,.013,silver)
            tube(mid,axle,.025,blue)
        # Rear damper and coil, following its two attachment points.
        a=framepoint((-.10,0,.88));b=local('lower_link',(-.03,0,-.01125))
        tube(a,b,.014,(202,70,65))
        d=sub(b,a);axis=unit(cross(unit(d),(0,1,0)));other=cross(unit(d),axis)
        coil=[add(add(a,mul(d,.15+.7*i/70)),mul(add(mul(axis,math.cos(i*2*math.pi/10)),mul(other,math.sin(i*2*math.pi/10))),.026)) for i in range(71)]
        for aa,bb in zip(coil,coil[1:]):tube(aa,bb,.004,(239,197,74),5)
        # Two actual deformable torus meshes; the rigid rims and spokes rotate
        # with the simulated wheels, with no procedural rolling animation.
        for wheel,name in zip(frame['wheels'],['rear_wheel','front_wheel']):
            vertices=wheel['vertices'];values=wheel['compression']
            for face in data['triangles']:
                amount=max(0,sum(values[j] for j in face)/3)
                t=min(1,amount/.022)*.55
                color=tuple(round((1-t)*a+t*b) for a,b in zip((37,47,55),(224,112,42)))
                polygon([vertices[j] for j in face],color)
            for y in [-.038,.038]:
                ring=[local(name,(.23*math.cos(i*2*math.pi/48),y,.23*math.sin(i*2*math.pi/48))) for i in range(49)]
                for a,b in zip(ring,ring[1:]):tube(a,b,.007,silver,5)
                for i in range(12):
                    angle=i*2*math.pi/12
                    tube(local(name,(0,y,0)),local(name,(.23*math.cos(angle),y,.23*math.sin(angle))),.0018,silver,4)
            tube(local(name,(0,-.09,0)),local(name,(0,.09,0)),.025,black)
        for _,points,color in sorted(terrain_faces,key=lambda f:f[0])+sorted(faces,key=lambda f:f[0]):
            draw.polygon([project(p) for p in points],fill=color)
        # Controller force arrow, applied above the frame COM.
        anchor=local('chassis',(0,0,.4))
        force=frame['controller']
        if abs(force)>.3:
            end=add(anchor,(0,math.copysign(.12+min(abs(force)*.01,.5),force),0))
            aa,bb=project(anchor),project(end)
            draw.line([aa,bb],fill='#178dba',width=4*S)
            d=unit((bb[0]-aa[0],bb[1]-aa[1],0))
            side=(-d[1],d[0],0)
            draw.polygon([bb,(bb[0]-12*S*d[0]+5*S*side[0],bb[1]-12*S*d[1]+5*S*side[1]),
                            (bb[0]-12*S*d[0]-5*S*side[0],bb[1]-12*S*d[1]-5*S*side[1])],fill='#178dba')
        # Clean overlay, independent of camera movement.
        draw.rectangle((0,0,W*S,112*S),fill='#edf2f5')
        text(35,23,'Full suspension / stair descent',title,'#203b4d')
        text(36,66,'Four-bar rear linkage  •  Telescopic fork  •  Deformable 3D tires',medium)
        text(1110,28,f'{args.speed:g}× speed',medium)
        text(1110,62,f'{len(data["boxes"])-2} steps · 80 mm rise',small)
        draw.rounded_rectangle((32*S,756*S,1408*S,868*S),radius=14*S,fill='#ffffff')
        text(52,773,f'SIMULATION  {frame["time"]:4.2f} s',medium,'#203b4d')
        text(52,813,f'{data["hz"]} Hz physics · 3D rigid-body joints',small)
        text(435,773,f'FORK  {frame["fork"]*1000:+.1f} mm',medium,'#287ca5')
        text(435,813,f'Rear shock length  {frame["shock_length"]*1000:.1f} mm',small)
        text(865,773,f'LATERAL ASSIST  {force:+.1f} N',medium,'#178dba')
        text(865,813,f'Lean  {math.degrees(frame["lean"]):+.2f}° · bounded force above frame COM',small)
        image=image.resize((W,H),Image.Resampling.LANCZOS)
        if index==preview:image.save(out.with_suffix('.png'))
        process.stdin.write(image.tobytes())
    finally:
      process.stdin.close()
      if process.wait():raise RuntimeError('ffmpeg failed')
    print(out)

if __name__=='__main__':main()
