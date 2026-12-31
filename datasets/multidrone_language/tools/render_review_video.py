#!/usr/bin/env python3
"""Render CoFly review videos from synchronized recordings.

Usage: python render_review_video.py jobs.json output_dir [--task L2-6-S1]
Each job supplies task (a dashboard row), source (MP4), main and views
(rectangles [x,y,width,height] in source pixels), and main_label. Supply
trajectory (one telemetry frame per source frame), or exterior (three named
camera rectangles), or chart (an embedded track). Paths are relative to jobs.json.
Optional events are measured milestone times in seconds. Set COFLY_CJK_FONT
to supply a Chinese font when Droid Sans Fallback is not installed.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
SIZE = (1280, 720)
DARK = "#081523"
INK = "#eef6ff"
MUTED = "#a5bbd1"
COLORS = ["#44d7fb", "#ffc264", "#69e4ae", "#c8a4ff", "#fb9189", "#8aaaff"]


@lru_cache
def font(size, latin):
    root = "/usr/share/fonts/truetype/"
    file = root + "dejavu/DejaVuSans-Bold.ttf" if latin else os.getenv(
        "COFLY_CJK_FONT", root + "droid/DroidSansFallbackFull.ttf"
    )
    return ImageFont.truetype(file, size)


def text(draw, x, y, value, size, color=INK, width=1280):
    pieces = re.findall(r"[\x00-\x7f]+|[^\x00-\x7f]+", value)
    while True:
        spans = [(s, font(size, s.isascii())) for s in pieces]
        length = sum(f.getlength(s) for s, f in spans)
        if length <= width:
            break
        size -= 1
    for s, f in spans:
        draw.text((x, y), s, font=f, fill=color, anchor="lm")
        x += f.getlength(s)


def layout(job):
    task = job["task"]
    canvas = Image.new("RGB", SIZE, DARK)
    draw = ImageDraw.Draw(canvas)
    text(draw, 16, 20, "CoFly-S   /   " + task["id"], 20, COLORS[0])
    text(draw, 262, 20, task["scene_name"] + "    /    " + task["title"], 20, INK, 710)
    text(draw, 16, 53, task["instruction"], 21, INK, 1244)
    draw.rectangle((12, 78, 811, 527), fill="#101e30")
    draw.rectangle((824, 388, 1267, 703), fill="#102438")
    text(draw, 841, 410, "核对要点", 18, COLORS[0])
    rows = task["milestones_zh"]
    for i, line in enumerate(rows):
        y = 432 + 266 * i // len(rows)
        draw.line((840, y, 1250, y), "#294257")
        text(draw, 841, y + 19, f"{i+1:02}", 15, COLORS[0])
        size = 17 if len(rows) < 6 else 15
        n = (len(line) + 1) // 2 if len(line) * size > 367 else len(line)
        for j, part in enumerate((line[:n], line[n:])):
            text(draw, 880, y + 19 + j * (size + 3), part, size, width=367)

    views = job["views"]
    main = job["main"]
    tiles = [(main, (12, 78, 800, 450))]
    # Enlarge existing cameras alongside narrow maps without stretching the map.
    if main[2] < main[3]:
        tiles = [(main, (12, 78, 255, 450))]
        for i in range(2):
            tiles.append((views[i + 1], (271, 80 + 225 * i, 401, 220)))
            text(draw, 681, 185 + 225 * i, f"CAM  0{i+2}", 16, COLORS[i+1])
    elif main[2] > 3 * main[3]:
        tiles = [(main, (12, 344, 800, 182))]
        for i in range(2):
            x = 12 + i * 404
            tiles.append((views[i], (x, 111, 396, 222)))
            text(draw, x + 140, 92, f"CAM  0{i+1}", 15, COLORS[i])
    count = len(views)
    columns = 3 if count > 4 else 2
    cell = 452 // columns
    for i, rect in enumerate(views):
        if count == 2:
            y = 78 + i * 154
            text(draw, 836, y + 70, f"CAM  {i+1:02}", 15, COLORS[i])
            tiles.append((rect, (931, y, 325, 146)))
            continue
        x, y = 824 + i % columns * cell, 78 + i // columns * 154
        tiles.append((rect, (x, y + 21, cell - 8, 124)))
        text(draw, x, y + 9, f"CAM  {i+1:02}", 14, COLORS[i])
    if count == 3:
        text(draw, 1054, 291, "机载视角", 17, MUTED)
        text(draw, 1054, 329, "03   /   CAMERAS", 18, COLORS[0])
    if "exterior" in job:
        for i, (label, rect) in enumerate(job["exterior"].items()):
            x = 12 + i * 269
            text(draw, x, 546, label, 14, MUTED)
            tiles.append((rect, (x, 557, 262, 147)))
    elif "chart" in job:
        text(draw, 20, 568, "俯瞰轨迹", 18, COLORS[0])
        tiles.append((job["chart"], (160, 540, 504, 164)))
    else:
        for i, label in enumerate(("俯视轨迹", "正视轨迹", "侧视轨迹")):
            x = 12 + 269 * i
            draw.rectangle((x, 540, x + 261, 703), fill="#102438")
            text(draw, x + 10, 554, label, 14, MUTED)
            for dx in range(32, 262, 33):
                draw.line((x + dx, 568, x + dx, 699), "#1b3449")
            for dy in range(580, 700, 30):
                draw.line((x + 6, dy, x + 255, dy), "#1b3449")

    badge = Image.new("RGB", (118, 25), "#102438")
    text(ImageDraw.Draw(badge), 8, 12, job["main_label"], 14, INK, 102)
    return np.array(canvas), np.array(badge), tiles


def projections(path, frame_count):
    data = json.loads(path.read_text())
    frames = data if isinstance(data, list) else data["frames"]
    if len(frames) != frame_count:
        raise ValueError(f"{path}: {len(frames)} positions for {frame_count} frames")
    agents = sorted({name for frame in frames for name in frame["agents"]})
    points = np.full((frame_count, len(agents), 3), np.nan)
    for i, frame in enumerate(frames):
        for name, info in frame["agents"].items():
            points[i, agents.index(name)] = info.get("position_world_ned_m", info.get("pos_ned_m"))
    result = []
    for i, axes in enumerate(((1, 0), (1, 2), (0, 2))):
        xy = points[:, :, axes].copy()
        if i == 0:
            xy[:, :, 1] *= -1
        low, high = np.nanmin(xy, axis=(0, 1)), np.nanmax(xy, axis=(0, 1))
        scale = min([232, 114] / np.maximum(high - low, 0.01))
        xy = (xy - (low + high) / 2) * scale + (143 + 269 * i, 634)
        result.append(np.nan_to_num(xy, nan=-1).round().astype(int))
    return np.stack(result, axis=1)


def fit(source, target, size):
    x, y, w, h = source
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
        raise ValueError(f"Crop {source} outside {size}")
    left, top, width, height = target
    scale = min(width / w, height / h)
    dw, dh = round(w * scale), round(h * scale)
    dx, dy = left + (width - dw) // 2, top + (height - dh) // 2
    return np.s_[y:y+h, x:x+w], np.s_[dy:dy+dh, dx:dx+dw], (dw, dh)


def render(job, base, output):
    canvas, badge, tiles = layout(job)
    palette = [tuple(bytes.fromhex(c[1:])) for c in COLORS]
    with av.open(str(base / job["source"])) as reader:
        stream = reader.streams.video[0]
        stream.thread_count = 1
        crops = [fit(rect, box, (stream.width, stream.height)) for rect, box in tiles]
        tracks = projections(base / job["trajectory"], stream.frames) if "trajectory" in job else None
        total = float(stream.duration * stream.time_base)
        count = round(total * FPS)
        with av.open(str(output), "w", options={"movflags": "+faststart"}) as writer:
            out = writer.add_stream("libx264", rate=FPS)
            out.width, out.height = SIZE
            out.pix_fmt = "yuv420p"
            out.options = {"preset": "veryfast", "crf": "23", "threads": "2", "g": str(2 * FPS)}
            convert = av.video.reformatter.VideoReformatter()
            written = 0
            for index, frame in enumerate(reader.decode(stream)):
                seconds = float((frame.pts - stream.start_time) * stream.time_base)
                # Hold each recorded view until the next measured presentation time.
                if index:
                    while written < round(seconds * FPS):
                        picture.pts = written
                        writer.mux(out.encode(picture))
                        written += 1
                image = frame.to_ndarray(format="rgb24")
                rgb = canvas.copy()
                for src, dst, size in crops:
                    cv2.resize(image[src], size, dst=rgb[dst])
                rgb[78:103, 12:130] = badge
                if tracks is not None:
                    for view, positions in enumerate(tracks[index]):
                        for agent, point in enumerate(positions):
                            if point[0] < 0:
                                continue
                            color = palette[agent]
                            if index and tracks[index-1, view, agent, 0] >= 0:
                                last = tracks[index-1, view, agent]
                                cv2.line(canvas, last, point, color, 1, cv2.LINE_AA)
                            cv2.circle(rgb, point, 4, color, -1, cv2.LINE_AA)
                for i, event in enumerate(job.get("events", [])):
                    if seconds >= event:
                        y = 432 + 266 * i // len(job["events"])
                        cv2.rectangle(rgb, (826, y+2), (830, y+36), palette[2], -1)
                clock = f"{seconds:06.2f} / {total:06.2f} s"
                cv2.putText(rgb, clock, (1038, 29), cv2.FONT_HERSHEY_DUPLEX, .63, palette[0], 1, cv2.LINE_AA)
                cv2.line(rgb, (12, 712), (1267, 712), (30, 56, 77), 3)
                cv2.line(rgb, (12, 712), (12 + round(1255 * seconds / total), 712), palette[0], 3)
                picture = convert.reformat(av.VideoFrame.from_ndarray(rgb, format="rgb24"), format="yuv420p")
                picture.time_base = Fraction(1, FPS)
            if index + 1 != stream.frames:
                raise ValueError(f"Incomplete decode of {job['source']}")
            while written < count:
                picture.pts = written
                writer.mux(out.encode(picture))
                written += 1
            writer.mux(out.encode())
    with av.open(str(output)) as check:
        video = check.streams.video[0]
        if video.frames != count or video.average_rate != FPS:
            raise ValueError(f"Output timing mismatch for {output.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", help="Render one task ID instead of the full batch")
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text())
    if args.task:
        jobs = [job for job in jobs if job["task"]["id"] == args.task]
        if not jobs:
            parser.error(f"Unknown task: {args.task}")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        name = job["task"]["id"] + ".mp4"
        with TemporaryDirectory(dir=args.output) as temp:
            video = Path(temp) / name
            render(job, args.jobs.parent, video)
            video.replace(args.output / name)
        print(name, flush=True)


if __name__ == "__main__":
    main()
