"""Render two views of a robot-bicycle Recording using its actual box/tire poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def rotation(pose):
    x, y, z, w = pose[3:]
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def render(recording, output, frame=0):
    scene = json.loads(recording.read_text())
    poses = scene['frames'][frame]['poses']
    frame_body = next(i for i,b in enumerate(scene['bodies']) if b['name']=='rigid_frame')
    offset_x = poses[frame_body][0]
    faces = []

    def transform(body, points):
        points = np.asarray(points) - np.asarray(scene['bodies'][body]['com'])
        return points @ rotation(poses[body]).T + np.asarray(poses[body][:3])

    def polygon(points, color):
        faces.append((np.asarray(points), tuple((color >> s) & 255 for s in (16, 8, 0))))

    for visual in scene['visuals']:
        if visual['body'] == 0:
            continue
        size = np.asarray(visual['size'])
        corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                            [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])*size/2
        local = corners @ rotation(visual['pose']).T + visual['pose'][:3]
        points = transform(visual['body'], local)
        for indices in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            polygon(points[list(indices)], visual['color'])

    for tire in scene['tires']:
        major = (tire['radius']+tire['rim_radius'])/2
        minor = (tire['radius']-tire['rim_radius'])/2
        points = []
        for i in range(64):
            angle = 2*np.pi*i/64
            for j in range(12):
                cross = 2*np.pi*j/12
                r = major+minor*np.cos(cross)
                points.append([r*np.cos(angle), tire['width']/2*np.sin(cross), r*np.sin(angle)])
        points = transform(tire['body'], points)
        for i in range(64):
            for j in range(12):
                polygon(points[[i*12+j, ((i+1)%64)*12+j,
                                ((i+1)%64)*12+(j+1)%12, i*12+(j+1)%12]], 0x263746)
        # Thin spoke strips, attached to the wheel's recorded body frame.
        for i in range(12):
            a = 2*np.pi*i/12
            radial = np.array([np.cos(a),0,np.sin(a)])
            side = np.array([-np.sin(a),0,np.cos(a)])*.003
            polygon(transform(tire['body'], [side, radial*tire['rim_radius']+side,
                                             radial*tire['rim_radius']-side, -side]), 0x9AA9B5)

    image = Image.new('RGB', (1600,1000), '#f1f5f8')
    draw = ImageDraw.Draw(image)
    def font(size):
        try:
            return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',size)
        except OSError:
            return ImageFont.load_default(size=size)
    draw.text((60,35),'ROBOT BICYCLE',font=font(36),fill='#20374a')
    draw.text((60,86),'20-inch wheels  /  rearward four-bar torso linkage  /  lateral base roll',font=font(22),fill='#587082')
    for center, view, label in [(400, np.array([0.,-1.,0.]), 'SIDE VIEW'),
                                (1170, np.array([1.4,-3.,1.0]), 'THREE-QUARTER VIEW')]:
        view /= np.linalg.norm(view)
        right = np.cross([0,0,1],view); right /= np.linalg.norm(right)
        up = np.cross(view,right)
        target = np.array([offset_x,0,.78])
        def project(points):
            d = points-target
            return list(zip(center+390*d@right, 530-390*d@up))
        for points,color in sorted(faces,key=lambda f:np.mean(f[0]@view)):
            normal=np.cross(points[1]-points[0],points[2]-points[0])
            length=np.linalg.norm(normal)
            if length<1e-12: continue
            shade=.60+.40*abs(np.dot(normal/length,np.array([-.3,-.5,.8124])))
            draw.polygon(project(points),fill=tuple(int(c*shade) for c in color))
        draw.text((center-100,825),label,font=font(20),fill='#587082')
    draw.line((800,165,800,855),fill='#d3dfe7',width=2)
    draw.text((60,915),'One planar DOF: torso rises and rotates from 20° folded to 75° upright.',font=font(22),fill='#20374a')
    draw.text((60,950),'45 kg torso payload  |  69.5 kg total mass  |  1.05 m wheelbase',font=font(20),fill='#587082')
    output.parent.mkdir(parents=True,exist_ok=True)
    image.save(output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--frame',type=int,default=0)
    args=parser.parse_args()
    render(args.recording,args.output,args.frame)
