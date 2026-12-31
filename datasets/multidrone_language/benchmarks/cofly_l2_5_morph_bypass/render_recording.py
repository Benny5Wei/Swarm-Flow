"""Recompose a surveyed three- or four-aircraft corridor recording from FPV and telemetry."""
from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import re
import shutil

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_corridor import corridor_coordinates


SIZE = (1920, 1080)
FPV_WIDTH, FPV_HEIGHT = 640, 360
CAMERAS = ((32, 123), (688, 123), (32, 530), (688, 530))
SOURCE_PANES = ((1280, 1760), 270)
PLOT_LEFT, PLOT_RIGHT = 1352, 1887
BACKGROUND, PANEL, GRID = (13, 19, 29), (21, 31, 45), (48, 63, 80)
WHITE, MUTED = (239, 246, 251), (167, 185, 203)
COLORS = ((99, 224, 232), (168, 151, 255), (255, 193, 104), (255, 143, 135))
FONT = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
JSON_FILES = ("task_spec.json", "trajectory.json", "metrics.json")
STAMP_TOLERANCE = Fraction(1, 1_000_000)


class TrajectoryPlot:
    def __init__(self, canvas, top, bottom, positions, corridor_length, equal_scale):
        x1, x2 = PLOT_LEFT + 21, PLOT_RIGHT - 19
        y1, y2 = top + 54, bottom - 17
        self.pixel_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        low, high = positions.min(axis=(0, 1)), positions.max(axis=(0, 1))
        low[0], high[0] = min(0, low[0]), max(corridor_length, high[0])
        self.world_center = (low + high) / 2
        span = np.maximum((high - low) * 1.18, [12.0, 3.0])
        self.scale = np.array([x2 - x1, y2 - y1]) / span
        if equal_scale:
            self.scale[:] = self.scale.min()
        self.points = self.pixels(positions)
        cv2.rectangle(canvas, (PLOT_LEFT, top), (PLOT_RIGHT, bottom), PANEL, cv2.FILLED)
        cv2.rectangle(canvas, (PLOT_LEFT, top), (PLOT_RIGHT, bottom), GRID, 1)
        entry, exit_ = self.pixels([(0, 0), (corridor_length, 0)])[:, 0]
        cv2.rectangle(canvas, (entry, y1), (exit_, y2), (29, 50, 66), cv2.FILLED)
        self.grid_steps = []
        for start, stop, axis, vertical in ((x1, x2, 0, True), (y1, y2, 1, False)):
            pixels_per_m = self.scale[axis]
            grid_step = next(step for step in (1, 2, 5, 10, 20, 50, 100, 200) if step * pixels_per_m >= 26)
            self.grid_steps.append(grid_step)
            origin = self.pixels((0, 0))[axis]
            period = grid_step * pixels_per_m
            for value in map(round, np.arange(start + (origin - start) % period, stop, period)):
                p, q = ((value, y1), (value, y2)) if vertical else ((x1, value), (x2, value))
                cv2.line(canvas, p, q, GRID, 1)
        for crossing in (entry, exit_):
            cv2.line(canvas, (crossing, y1), (crossing, y2), (85, 117, 141), 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GRID, 1)

    def pixels(self, points):
        coordinates = (np.asarray(points) - self.world_center) * self.scale * [1, -1] + self.pixel_center
        return np.rint(coordinates).astype(np.int32)

    def extend(self, canvas, index):
        if index:
            for i, (a, b) in enumerate(zip(self.points[index - 1], self.points[index], strict=True)):
                if not np.array_equal(a, b):
                    cv2.line(canvas, a, b, COLORS[i], 2, cv2.LINE_AA)

    def mark(self, image, index):
        for i, point in enumerate(self.points[index]):
            cv2.circle(image, point, 7, BACKGROUND, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(image, point, 5, COLORS[i], cv2.FILLED, cv2.LINE_AA)


class RecordingLayout:
    def __init__(self, task, frames, font):
        self.task, self.frames = task, frames
        self.names = tuple(task["agents"])
        site = task["site"]
        self.length = site["length_m"]
        self.positions = np.array([[row["agents"][name]["position_world_ned_m"] for name in self.names] for row in frames])
        self.velocities = np.array([[math.hypot(*row["agents"][name]["velocity_world_ned_mps"])
                                     for name in self.names] for row in frames])
        self.local_positions = np.array([[corridor_coordinates(site, point) for point in row] for row in self.positions])
        stations = self.local_positions[:, :, 0]
        self.first_entry = next(i for i, row in enumerate(stations) if row.max() >= 0.0)
        detour = site.get("exit_detour")
        release_station = self.length / 2 + detour["along_m"][2] if detour else self.length
        self.tail_exit = next(i for i, row in enumerate(stations) if row.min() >= release_station)
        speed_limit = task["criteria"].get("max_hold_speed_mps", 0.35)
        self.hover = next(i for i in range(self.tail_exit, len(frames))
                          if np.max(self.velocities[i:]) <= speed_limit)
        self.altitudes = self.positions[0, :, 2].mean() - self.positions[:, :, 2]
        side = np.stack((self.local_positions[:, :, 0], self.altitudes), axis=-1)
        self.canvas = np.full((SIZE[1], SIZE[0], 3), BACKGROUND, np.uint8)
        self.plots = (TrajectoryPlot(self.canvas, 123, 484, self.local_positions, self.length, True),
                      TrajectoryPlot(self.canvas, 530, 891, side, self.length, False))
        self.fonts = {size: (ImageFont.truetype(str(font), size), ImageFont.truetype("DejaVuSans.ttf", size))
                      for size in (19, 21, 23, 26, 36)}

    def states(self, index):
        stations = self.local_positions[index, :, 0]
        region = np.digitize(stations, [0.0, self.length])
        phases = tuple(("入口前", "通道内", "出口后")[level] for level in region)
        nearest = min(math.dist(a, b) for a, b in combinations(self.positions[index], 2))
        inside, passed = np.count_nonzero(region == 1), np.count_nonzero(region == 2)
        return phases, nearest, inside, passed

    def render(self, source, index):
        for plot in self.plots:
            plot.extend(self.canvas, index)
        image = self.canvas.copy()
        (x1, x2), source_height = SOURCE_PANES
        airsim_capture = self.task["backend"] == "airsim"
        for i, (left, top) in enumerate(CAMERAS[:len(self.names)]):
            pane = source[i * source_height:(i + 1) * source_height, x1:x2]
            if airsim_capture and i == 0:
                # The viewport capture includes a narrow edge overlay on the lead camera.
                pane = pane[12:-12, 21:-21]
            image[top:top + FPV_HEIGHT, left:left + FPV_WIDTH] = cv2.resize(
                pane, (FPV_WIDTH, FPV_HEIGHT), interpolation=cv2.INTER_CUBIC)
        for plot in self.plots:
            plot.mark(image, index)
        if len(self.names) == 3:
            left, top = CAMERAS[3]
            overview = source[32:688, 56:1224] if airsim_capture else source[:720, :1280]
            image[top:top + FPV_HEIGHT, left:left + FPV_WIDTH] = cv2.resize(
                overview, (FPV_WIDTH, FPV_HEIGHT), interpolation=cv2.INTER_AREA)
        picture = Image.fromarray(image)
        draw = ImageDraw.Draw(picture)

        def text(x, y, value, size, color=WHITE, align_right=False):
            chinese, latin = self.fonts[size]
            tokens = [(run, latin if run[0].isascii() else chinese) for run in re.findall(r"[ -~]+|[^ -~]+", value)]
            if align_right:
                x -= sum(font.getlength(run) for run, font in tokens)
            for run, font in tokens:
                draw.text((x, y + size), run, fill=color, font=font, anchor="ls")
                x += font.getlength(run)

        phases, nearest, inside, passed = self.states(index)
        task_id = self.task.get("parent_task_id", self.task["task_id"])
        text(32, 19, f"{task_id}  {self.task['scene_slot']}", 36)
        text(32, 62, self.task["prompt_zh"], 23, MUTED)
        text(1888, 29, f"仿真时间  {self.frames[index]['t_s']:06.2f} s", 26, WHITE, True)
        for i, (name, (left, top)) in enumerate(zip(self.names, CAMERAS)):
            text(left, top - 29, f"{name}  FPV", 21, COLORS[i])
            text(left + FPV_WIDTH, top - 29, f"{phases[i]}  {self.velocities[index, i]:.2f} m/s", 21, WHITE, True)

        if len(self.names) == 3:
            left, top = CAMERAS[3]
            text(left, top - 29, "场景俯瞰", 21)

        for name, top, plot in zip(("俯视轨迹图", "侧视轨迹图"), (123, 530), self.plots, strict=True):
            text(PLOT_LEFT + 21, top + 14, name, 26)
            horizontal, vertical = plot.grid_steps
            text(PLOT_RIGHT - 19, top + 21, f"每格  横 {horizontal} m  纵 {vertical} m", 19, MUTED, True)
        text(PLOT_RIGHT - 19, 503, "高程相对首帧平均高度", 19, MUTED, True)
        for i, name in enumerate(self.names):
            x = 32 + i * 145
            draw.ellipse((x, 920, x + 10, 930), fill=COLORS[i])
            text(x + 21, 913, name, 21, COLORS[i])
        if self.task["site"].get("exit_detour"):
            stages = ("入口前收队", "纵队过箱道及转出", "尾机已绕过箱尾，展开", "横队悬停")
        else:
            stages = ("入口前收队", "纵队穿过窄口", "尾机已出界，展开", "横队悬停")
        phase = np.searchsorted([self.first_entry, self.tail_exit, self.hover], index, side="right")
        for i, label in enumerate(stages):
            x = 32 + 305 * i
            draw.line((x, 965, x + 275, 965), fill=COLORS[0] if i <= phase else GRID, width=3)
            text(x, 981, label, 23, WHITE if i <= phase else MUTED)
        text(PLOT_LEFT, 917, f"通道内  {inside}/{len(self.names)}     已过出口  {passed}/{len(self.names)}", 23)
        text(PLOT_LEFT, 961, f"当前最小机间距  {nearest:.2f} m", 23)
        return picture


def validate_telemetry(task, frames, metrics):
    names = set(task["agents"])
    if len(names) not in (3, 4) or not frames or len(frames) != metrics["frames"]:
        raise ValueError("Expected a complete three- or four-aircraft corridor trajectory")
    origin = frames[0]["simulation_timestamp_ns"]
    previous = -1
    for index, row in enumerate(frames):
        stamp = row["simulation_timestamp_ns"]
        if row["frame"] != index or stamp <= previous or set(row["agents"]) != names:
            raise ValueError(f"Invalid cohort or simulation time at trajectory frame {index}")
        if any(agent["camera"]["simulation_timestamp_ns"] != stamp for agent in row["agents"].values()):
            raise ValueError(f"FPV and state are not synchronized at trajectory frame {index}")
        if abs(row["t_s"] - (stamp - origin) / 1e9) > 1e-6:
            raise ValueError(f"Elapsed time disagrees with the simulation stamp at trajectory frame {index}")
        previous = stamp


def render_recording(source, output, font):
    task, trajectory, metrics = (json.loads((source / name).read_text()) for name in JSON_FILES)
    frames = trajectory["frames"]
    if task["backend"] == "unrealzoo":
        site = task["site"]
        opening = site["landmark"]
        half = opening["half_along_m"]
        heading = math.radians(site["heading_deg"])
        x, y, z = opening["center_ned_m"]
        site.update(origin_ned_m=[x - half * math.cos(heading), y - half * math.sin(heading), z],
                    length_m=2 * half)
        frames = [
            {"t_s": row["time_s"], "simulation_timestamp_ns": round(row["time_s"] * 1e9),
             "agents": {name: {"position_world_ned_m": state["pos_ned_m"],
                               "velocity_world_ned_mps": state["vel_ned_mps"]}
                        for name, state in row["agents"].items()}}
            for row in frames
        ]
        if len(frames) != metrics["summary"]["sample_count"]:
            raise ValueError("UnrealZoo video telemetry does not match the evaluated sample count")
    else:
        validate_telemetry(task, frames, metrics)
    layout = RecordingLayout(task, frames, font)
    zero = frames[0]["simulation_timestamp_ns"]
    with av.open(str(source / "demo_video.mp4")) as recording:
        original = recording.streams.video[0]
        if (original.width, original.height) != SIZE:
            raise ValueError("Expected the original 1920×1080 corridor recording")
        original.thread_count = 1
        output.mkdir(parents=True, exist_ok=False)
        with av.open(str(output / "demo_video.mp4"), mode="w", options={"movflags": "faststart"}) as video:
            stream = video.add_stream("libx264", rate=original.average_rate)
            stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
            stream.time_base = stream.codec_context.time_base = original.time_base
            stream.options = {"crf": "17", "preset": "veryfast", "threads": "2", "bf": "0"}
            for index, (decoded, sample) in enumerate(zip(recording.decode(original), frames, strict=True)):
                expected = Fraction(sample["simulation_timestamp_ns"] - zero, 1_000_000_000)
                if decoded.pts is None or abs(decoded.pts * decoded.time_base - expected) > STAMP_TOLERANCE:
                    raise ValueError(f"Video PTS disagrees with the measured simulation time at frame {index}")
                picture = layout.render(decoded.to_ndarray(format="rgb24"), index)
                if not index:
                    picture.save(output / "first_overview.png")
                encoded = av.VideoFrame.from_ndarray(np.asarray(picture), format="rgb24")
                encoded.pts, encoded.time_base = decoded.pts, decoded.time_base
                for packet in stream.encode(encoded):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
    for name in JSON_FILES:
        shutil.copy2(source / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original corridor result directory")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--font", type=Path, default=FONT, help="Font that covers Simplified Chinese")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render_recording(args.source, args.output, args.font)


if __name__ == "__main__":
    main()
