"""Render a torque-driven bicycle jump from its recorded poses and telemetry."""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

from render_robot_bike import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--telemetry', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    scene = json.loads(args.recording.read_text())
    with args.telemetry.open() as source:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(source)]
    if len(rows) != len(scene['frames'])-1:
        raise ValueError('Recording and telemetry frame counts differ')
    for index, row in enumerate(rows, 1):
        if abs(row['time']-scene['frames'][index]['time'])>1e-7:
            raise ValueError('Recording and telemetry times differ')
    if not any(min(r['rear_clearance'],r['front_clearance'])>.001 for r in rows):
        raise ValueError('No two-wheel lift-off in the supplied simulation')
    initial={k: 0. for k in rows[0]}
    initial['opening_torque_limit']=rows[0].get('opening_torque_limit',400)
    for tire, key in zip(scene['tires'], ('rear_clearance','front_clearance')):
        initial[key]=scene['frames'][0]['poses'][tire['body']][2]-tire['radius']
    rows.insert(0, initial)
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    command=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24',
             '-video_size','1600x1000','-framerate',str(scene['fps']*.5),'-i','-',
             '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(args.output)]
    peak=max(range(len(rows)),key=lambda i:min(rows[i]['rear_clearance'],rows[i]['front_clearance']))
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        try:
            for i,row in enumerate(rows):
                image=render(scene,frame=i,telemetry=row)
                if i==peak:
                    image.save(args.output.with_suffix('.png'))
                process.stdin.write(image.tobytes())
                if i%50==0:
                    print(f'Rendered {i}/{len(rows)} frames',flush=True)
        finally:
            process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError('Video encoding failed')
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
