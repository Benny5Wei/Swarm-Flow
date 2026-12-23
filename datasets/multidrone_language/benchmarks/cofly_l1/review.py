"""Make a time-aligned contact sheet and four-up review reel without altering raw runs."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import math
from pathlib import Path

import av
import cosysairsim as air
from PIL import Image, ImageDraw, ImageFont

from fly import read, verify
from landmark_framing import projection, quaternion

VIEWS = ('overview', 'Drone1', 'Drone2', 'Drone3')
COLORS = ('#f6faff', '#4cf3db', '#ffbe52', '#ff91c4')
CLOCK = Fraction(1, 1_000_000)


def centers(row):
    if 'overview' in row:
        c = row['overview']
        eye, orientation, fov = c['position_world_ned_m'], c['quaternion_xyzw'], c['hfov_deg']
        positions = [row['agents'][n]['position_world_ned_m'] for n in VIEWS[1:]]
    else:
        # UnrealZoo reports UE cm, +Z up, pitch/yaw/roll. Convert both camera
        # and bodies to the same axes; projecting a ray is scale invariant.
        def ned(p):
            return [p[0], p[1], -p[2]]
        eye = ned(row['overview_camera_world_cm'])
        pitch, yaw, roll = map(math.radians, row['overview_pitch_yaw_degrees'])
        orientation = quaternion(air.euler_to_quaternion(roll, pitch, yaw))
        fov = row['overview_fov_deg']
        positions = [ned(row['agents'][n]['world_cm']) for n in VIEWS[1:]]
    for p in positions:
        point = projection(p, eye, orientation, fov)
        if not point['in_frame']:
            raise ValueError(f"Projected body outside overview at frame {row['frame']}")
        yield point['u'], point['v']


def caption(score):
    if 'arrival_spread_s' in score:
        return f"各飞抵 8 m 观测位   /   首次到位时差 {score['arrival_spread_s']:.2f} s"
    if 'distance_gain_m' in score:
        return f"横队后撤   /   距灯塔增加 {score['distance_gain_m']:.2f} m"
    if 'angle_deg' in score:
        return f"顺时针转角 {score['angle_deg']:.2f}°   /   最大半径误差 {score['max_radius_error_m']:.2f} m"
    return f"变队区间最低质心前速 {score['min_forward_mps']:.2f} m/s   /   最小间距 {score['min_sampled_spacing_m']:.2f} m"


def review(runs, output):
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
    heading, small = [ImageFont.truetype(font, n, index=2) for n in (27, 20)]
    scores = [verify(p) for p in runs]
    output.mkdir(parents=True, exist_ok=False)
    sheet = Image.new('RGB', (1600, 70 + 284 * len(runs)), '#111d29')
    labels = ImageDraw.Draw(sheet)
    labels.text((22, 12), 'CoFly-S   /   L1  仿真试采', font=heading, fill=COLORS[1])
    labels.text((1575, 18), '全景：起始  →  运动中  →  终态      |      右列：Drone1 机载      |      彩圈：机体中心投影',
                font=small, fill='white', anchor='ra')
    path = output / 'pilot.mp4'
    offset_us, pts = 0, []
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as movie:
        stream = movie.add_stream('libx264', rate=5)
        stream.width, stream.height, stream.pix_fmt = 1440, 920, 'yuv420p'
        stream.time_base = stream.codec_context.time_base = CLOCK
        stream.options = {'crf': '18', 'preset': 'fast', 'bf': '0', 'threads': '4'}
        for idx, (d, score) in enumerate(zip(runs, scores)):
            task = read(d / 'task.json')
            summary = caption(score) + f"   /   共同悬停 {score['hold_s']:.2f} s"
            y0 = 70 + idx * 284
            labels.text((22, y0), task['title'], font=heading, fill='white')
            labels.text((1575, y0 + 5), summary, font=small, fill=COLORS[1], anchor='ra')
            rows = [json.loads(line) for line in (d / 'trajectory.jsonl').read_text().splitlines()]
            mid = min(range(len(rows)), key=lambda i: abs(rows[i]['simulation_timestamp_ns'] -
                      rows[0]['simulation_timestamp_ns'] - task.get('motion_s', 4.) * 5e8 - 6e8))
            with ExitStack() as stack:
                feeds = [stack.enter_context(av.open(str(d / 'video' / n / 'video.mp4'))).decode(video=0)
                         for n in VIEWS]
                for i, row in enumerate(rows):
                    us = round((row['simulation_timestamp_ns'] - rows[0]['simulation_timestamp_ns']) / 1000)
                    images = [next(feed).to_image().resize((720, 405), Image.Resampling.LANCZOS) for feed in feeds]
                    ink = ImageDraw.Draw(images[0])
                    for j, (u, v) in enumerate(centers(row), 1):
                        x, y = 720*u, 405*v
                        r = 24 if 'overview' in row else 10
                        ink.ellipse((x-r, y-r, x+r, y+r), outline='#18212a', width=4)
                        ink.ellipse((x-r+1, y-r+1, x+r-1, y+r-1), outline=COLORS[j], width=2)
                    if i in (0, mid, len(rows)-1):
                        column = (0, mid, len(rows)-1).index(i)
                        sheet.paste(images[0].resize((400, 225)), (400*column, y0+43))
                        if i == mid:
                            sheet.paste(images[1].resize((400, 225)), (1200, y0+43))
                    canvas = Image.new('RGB', (1440, 920), '#111d29')
                    text = ImageDraw.Draw(canvas)
                    text.text((20, 10), task['title'], font=heading, fill='white')
                    text.text((1420, 15), f'{idx+1:02d} / {len(runs):02d}      t = {us/1e6:.2f} s',
                              font=small, fill=COLORS[1], anchor='ra')
                    for j, image in enumerate(images):
                        x, y = 720*(j%2), 60 + 405*(j//2)
                        canvas.paste(image, (x, y))
                        text.rectangle((x+8, y+8, x+115, y+42), fill='#111d29')
                        text.text((x+18, y+9), VIEWS[j], font=small, fill=COLORS[j])
                    text.text((20, 877), '整段实测   /   ' + summary, font=small, fill='white')
                    text.text((1420, 877), '彩圈为机体投影  ·  非检测框', font=small, fill=COLORS[1], anchor='ra')
                    frame = av.VideoFrame.from_image(canvas)
                    frame.pts, frame.time_base = offset_us + us, CLOCK
                    pts.append(frame.pts)
                    for packet in stream.encode(frame):
                        movie.mux(packet)
            offset_us = pts[-1] + 200_000
        for packet in stream.encode():
            movie.mux(packet)
    with av.open(str(path)) as movie:
        actual = [round(f.pts*f.time_base / CLOCK) for f in movie.decode(video=0)]
        if actual != pts:
            raise ValueError('Review reel timestamp mismatch')
    sheet.save(output / 'pilot.jpg', quality=94, subsampling=0)
    print(f'{len(pts)} joint observations / {pts[-1]/1e6:.3f} s to last frame: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    review(args.runs, args.output)
