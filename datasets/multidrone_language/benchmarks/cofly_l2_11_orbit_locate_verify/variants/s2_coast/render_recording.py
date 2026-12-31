"""Recompose L2-11 S2 recorded FPV and measured orbit telemetry."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import shutil

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SIZE = (1920, 1080)
FPV_WIDTH, FPV_HEIGHT, FPV_Y = 912, 513, 130
LEFT, RIGHT = 32, 976
PANE_X, PANE_H = 1280, 360
BACKGROUND, PANEL, GRID = (13, 19, 29), (21, 31, 45), (48, 63, 80)
WHITE, MUTED, BUILDING = (239, 246, 251), (165, 184, 202), (83, 103, 127)
COLORS = ((99, 224, 232), (168, 151, 255))
MARK = (255, 193, 104)
FONT = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
JSON_FILES = ("task_spec.json", "trajectory.json", "metrics.json")


class TrajectoryPlot:
    def __init__(self, canvas, left, flown, building, sign, equal_scale):
        x1, y1, x2, y2 = left + 22, 732, left + FPV_WIDTH - 22, 977
        self.pixel_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        space = np.vstack((flown.reshape(-1, 2), building))
        low, high = space.min(axis=0), space.max(axis=0)
        span = np.maximum((high - low) * 1.14, 10.0)
        self.world_center = (high + low) / 2
        self.scale = np.array([x2 - x1, y2 - y1]) / span
        if equal_scale:
            self.scale[:] = self.scale.min()
        self.positions = self.pixels(flown)
        self.sign = tuple(self.pixels(sign))
        cv2.rectangle(canvas, (left, 667), (left + FPV_WIDTH, 1048), PANEL, cv2.FILLED)
        cv2.rectangle(canvas, (left, 667), (left + FPV_WIDTH, 1048), GRID, 1)
        self.grid_step = []
        for lower, upper, center, origin, scale, vertical in (
            (x1, x2, self.pixel_center[0], self.world_center[0], self.scale[0], True),
            (y1, y2, self.pixel_center[1], self.world_center[1], -self.scale[1], False),
        ):
            step = next(n for n in (1, 2, 5, 10, 20, 50, 100, 200, 500) if n * abs(scale) >= 32)
            self.grid_step.append(step)
            start = lower + (center - origin * scale - lower) % (step * abs(scale))
            for value in map(round, np.arange(start, upper, step * abs(scale))):
                a, b = ((value, y1), (value, y2)) if vertical else ((x1, value), (x2, value))
                cv2.line(canvas, a, b, GRID, 1)
        outline = cv2.convexHull(self.pixels(building))
        cv2.fillConvexPoly(canvas, outline, (42, 58, 78), cv2.LINE_AA)
        cv2.polylines(canvas, [outline], True, BUILDING, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GRID, 1)

    def pixels(self, world):
        scaled = (np.asarray(world) - self.world_center) * self.scale * [1, -1] + self.pixel_center
        return np.rint(scaled).astype(np.int32)

    def extend(self, canvas, index):
        if index:
            for drone, color in enumerate(COLORS):
                start, end = self.positions[index - 1:index + 1, drone]
                if not np.array_equal(start, end):
                    cv2.line(canvas, start, end, color, 2, cv2.LINE_AA)

    def current(self, canvas, index, show_sign):
        if show_sign:
            cv2.drawMarker(canvas, self.sign, MARK, cv2.MARKER_DIAMOND, 12, 2, cv2.LINE_AA)
        for point, color in zip(self.positions[index], COLORS, strict=True):
            cv2.circle(canvas, point, 8, BACKGROUND, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(canvas, point, 5, color, cv2.FILLED, cv2.LINE_AA)


class RecordingLayout:
    def __init__(self, task, trajectory, metrics, font):
        self.task, self.frames = task, trajectory["frames"]
        self.names = task["names"]
        self.report = metrics["report_frame"]
        self.departure = metrics["verifier_departure_frame"]
        self.complete = None
        if metrics["checks"]["same_sign_verified_with_joint_hold"]:
            complete_s = self.frames[-1]["t_s"] - metrics["joint_hold_s"] + task["criteria"]["joint_hold_s"]
            self.complete = next(i for i, row in enumerate(self.frames) if row["t_s"] + 1e-8 >= complete_s)

        site = trajectory["surveyed_scene"]
        self.site = site
        mark = site["sign"]
        self.sign_id = f"{mark['asset']}#{mark['owner']}/{mark['component']}"
        if self.report is not None and self.frames[self.report]["report"] != {"agent": self.names[0], "sign_id": self.sign_id}:
            raise ValueError("Recorded sign report does not match the scored scout and surveyed target")
        self.positions = np.asarray([[row["agents"][name]["position_world_ned_m"] for name in self.names]
                                     for row in self.frames])
        building = site["building"]
        center = np.asarray(building["survey_center"])
        extent = np.asarray(building["extent"])
        building_box = np.array([center + extent * [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        normal_x, normal_y = site["outward_xy"]
        axes = np.array([[normal_x, -normal_y], [normal_y, normal_x]])
        z_origin = self.positions[0, 0, 2]

        def projection(points):
            xy = (points[..., :2] - center[:2]) @ axes
            return xy, np.stack((xy[..., 0], z_origin - points[..., 2]), axis=-1)

        flown = projection(self.positions)
        native = projection(building_box)
        window = projection(np.asarray(mark["center"]))
        self.canvas = np.full((SIZE[1], SIZE[0], 3), BACKGROUND, np.uint8)
        self.plots = [TrajectoryPlot(self.canvas, left, points, footprint, target, same_scale)
                      for left, points, footprint, target, same_scale in zip(
                          (LEFT, RIGHT), flown, native, window, (True, False), strict=True)]
        self.fonts = {size: (ImageFont.truetype(str(font), size), ImageFont.truetype("DejaVuSans.ttf", size))
                      for size in (19, 21, 23, 26, 36)}

    def roles(self, index):
        criteria = self.task["criteria"]
        scout, verifier = self.positions[index]
        orbit = (abs(math.dist(scout[:2], self.site["building"]["center"][:2]) - self.site["orbit_radius_m"])
                 <= criteria["orbit_radius_error_m"]
                 and abs(scout[2] - self.site["orbit_z_ned_m"]) <= criteria["orbit_altitude_error_m"])
        reported = self.report is not None and index >= self.report
        departed = self.departure is not None and index >= self.departure
        if reported:
            scout_speed = math.hypot(*self.frames[index]["agents"][self.names[0]]["velocity_world_ned_mps"])
            if scout_speed <= criteria["max_hold_speed_mps"]:
                first = "已报告，悬停"
            else:
                first = "报告后继续绕飞" if orbit else "已报告拱窗"
        else:
            first = "绕楼搜索" if orbit else "前往搜索区"
        second = "待命"
        if departed and not reported:
            second = "提前离开待命位置"
        elif departed:
            second = "抵近复核"
            seen = self.frames[index]["agents"][self.names[1]]["visible_sign_id"] == self.sign_id
            stable = all(math.hypot(*row["velocity_world_ned_mps"]) <= criteria["max_hold_speed_mps"]
                         for row in self.frames[index]["agents"].values())
            if seen and stable and math.dist(verifier, self.site["verify_goal_ned_m"]) <= criteria["verify_position_error_m"]:
                second = "悬停复核"
            if self.complete is not None and index >= self.complete:
                second = "复核完成"
        return first, second, reported

    def render(self, source, index):
        for plot in self.plots:
            plot.extend(self.canvas, index)
        canvas = self.canvas.copy()
        scout, verifier, reported = self.roles(index)
        for slot, left in enumerate((LEFT, RIGHT)):
            pane = source[slot * PANE_H:(slot + 1) * PANE_H, PANE_X:]
            canvas[FPV_Y:FPV_Y + FPV_HEIGHT, left:left + FPV_WIDTH] = cv2.resize(
                pane, (FPV_WIDTH, FPV_HEIGHT), interpolation=cv2.INTER_CUBIC)
        for plot in self.plots:
            plot.current(canvas, index, reported)
        picture = Image.fromarray(canvas)
        draw = ImageDraw.Draw(picture)

        def text(x, y, value, size, color=WHITE, align_right=False):
            chinese, latin = self.fonts[size]
            runs = [(run, latin if run[0].isascii() else chinese) for run in re.findall(r"[ -~]+|[^ -~]+", value)]
            if align_right:
                x -= sum(font.getlength(run) for run, font in runs)
            for run, font in runs:
                draw.text((x, y + size), run, fill=color, font=font, anchor="ls")
                x += font.getlength(run)

        text(LEFT, 22, "L2-11  绕楼搜索与复核", 36)
        text(LEFT, 67, self.task["prompt_zh"], 23, MUTED)
        text(1888, 28, f"仿真时间  {self.frames[index]['t_s']:06.2f} s", 26, WHITE, True)
        for i, (left, role) in enumerate(zip((LEFT, RIGHT), (scout, verifier), strict=True)):
            text(left, 102, f"{self.names[i]}  FPV", 21, COLORS[i])
            text(left + FPV_WIDTH, 102, role, 21, WHITE, True)

        text(LEFT + 22, 687, "俯视轨迹图", 26)
        text(RIGHT + 22, 687, "侧视轨迹图", 26)
        text(RIGHT + FPV_WIDTH - 22, 693, "高程相对首帧", 19, MUTED, True)
        text(LEFT + FPV_WIDTH - 22, 693,
             f"拱窗报告  {self.frames[self.report]['t_s']:.2f} s" if reported else "尚未报告拱窗", 19,
             MARK if reported else MUTED, True)
        for left, plot in zip((LEFT, RIGHT), self.plots, strict=True):
            text(left + 22, 998, self.names[0], 19, COLORS[0])
            text(left + 129, 998, self.names[1], 19, COLORS[1])
            text(left + 235, 998, "勘测楼体范围", 19, MUTED)
            if reported:
                text(left + 390, 998, "已报告拱窗", 19, MARK)
            horizontal, vertical = plot.grid_step
            text(left + FPV_WIDTH - 22, 998, f"每格  横 {horizontal} m  纵 {vertical} m", 19, MUTED, True)
        return picture


def render_recording(source, output, font):
    task, trajectory, metrics = (json.loads((source / name).read_text()) for name in JSON_FILES)
    layout = RecordingLayout(task, trajectory, metrics, font)
    rate = task["parameters"]["record_hz"]
    with av.open(str(source / "demo_video.mp4")) as recording:
        original = recording.streams.video[0]
        if (original.width, original.height) != SIZE or original.average_rate != rate or len(task["names"]) != 2:
            raise ValueError("Expected the original 1920×1080 dual-FPV L2-11 S2 recording")
        original.thread_count = 1
        output.mkdir(parents=True, exist_ok=False)
        with av.open(str(output / "demo_video.mp4"), mode="w", options={"movflags": "faststart"}) as video:
            stream = video.add_stream("libx264", rate=rate)
            stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
            stream.time_base = original.time_base
            stream.options = {"crf": "17", "preset": "veryfast", "threads": "2", "bf": "0"}
            for index, (frame, sample) in enumerate(zip(recording.decode(original), layout.frames, strict=True)):
                if frame.pts * frame.time_base != Fraction(index, rate) or sample["frame"] != index:
                    raise ValueError(f"Recording and telemetry are out of order at frame {index}")
                if any(row["camera"]["simulation_timestamp_ns"] != sample["simulation_timestamp_ns"]
                       for row in sample["agents"].values()):
                    raise ValueError(f"FPV telemetry is not synchronized at frame {index}")
                image = layout.render(frame.to_ndarray(format="rgb24"), index)
                if not index:
                    image.save(output / "first_overview.png")
                composed = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
                composed.pts, composed.time_base = frame.pts, frame.time_base
                for packet in stream.encode(composed):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
    for name in JSON_FILES:
        shutil.copy2(source / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original L2-11 S2 result directory")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--font", type=Path, default=FONT, help="Font that covers Simplified Chinese")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render_recording(args.source, args.output, args.font)


if __name__ == "__main__":
    main()
