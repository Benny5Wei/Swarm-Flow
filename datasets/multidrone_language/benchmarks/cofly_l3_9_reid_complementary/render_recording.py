"""Recompose the native L3-9 recording from its two captured FPV streams and telemetry."""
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
SOURCE_X, SOURCE_Y_STEP = 1280, 270
FPV_Y, FPV_WIDTH, FPV_HEIGHT = 131, 912, 513
PLOT = (57, 722, 1335, 983)
BACKGROUND, PANEL, BORDER = (13, 19, 29), (21, 31, 45), (48, 63, 80)
WHITE, MUTED, COVER = (239, 246, 251), (167, 185, 203), (138, 146, 161)
COLORS = [(99, 224, 232), (168, 151, 255), (255, 193, 104), (170, 188, 195)]
FONT = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
TELEMETRY_FILES = ("metrics.json", "trajectory.json", "task_spec.json")


class RecordingLayout:
    def __init__(self, task, telemetry, metrics, scene, font):
        self.prompt = task["prompt_zh"]
        self.frames = telemetry["frames"]
        self.drones = task["names"]
        vehicles = telemetry["registered_vehicles"]
        by_length = sorted(vehicles, key=lambda name: vehicles[name]["length_m"])
        self.cars = by_length if task["native_reid"]["selection"] == "shorter" else by_length[::-1]
        self.names = [*self.drones, *self.cars]
        self.labels = [*self.drones, "目标车辆", "另一辆车"]
        self.milestones = {row["milestone"]: row["frame"] for row in metrics["milestones"]}
        sizes = (19, 21, 23, 26, 30, 36)
        self.fonts = {size: ImageFont.truetype(str(font), size) for size in sizes}
        self.latin = {size: ImageFont.truetype("DejaVuSans.ttf", size) for size in sizes}
        self.structure_center = task["native_reid"]["structure_center_ned_m"]
        self.roof_z = scene["native_roof_ned_m"][2]
        self.bridge = scene.get("bridge_profile")

        heading = math.radians(task["native_reid"]["heading_deg"])
        c, s = math.cos(heading), math.sin(heading)
        self.axes = np.array([[c, -s], [s, c]])
        self.origin = np.asarray(self.frames[0]["vehicles"][self.cars[0]]["center_ned_m"][:2])
        self.positions = np.array([
            [frame["agents"][name]["position_world_ned_m"] for name in self.drones]
            + [frame["vehicles"][name]["center_ned_m"] for name in self.cars]
            for frame in self.frames
        ])
        world = self.local(self.positions)
        low, high = world.min(axis=(0, 1)) - 5, world.max(axis=(0, 1)) + 5
        x1, y1, x2, y2 = PLOT
        self.scale = min((x2 - x1) / (high[0] - low[0]), (y2 - y1) / (high[1] - low[1]))
        self.center_world = (low + high) / 2
        self.center_pixel = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        self.paths = np.ascontiguousarray(self.pixels(self.positions).transpose(1, 0, 2))
        self.cover_points = set()
        self.base = np.full((SIZE[1], SIZE[0], 3), BACKGROUND, np.uint8)
        for left, right in ((32, 1363), (1384, 1887)):
            cv2.rectangle(self.base, (left, 668), (right, 1047), PANEL, cv2.FILLED)
            cv2.rectangle(self.base, (left, 668), (right, 1047), BORDER, 1)
        self.draw_grid()

    def local(self, points):
        return (np.asarray(points)[..., :2] - self.origin) @ self.axes

    def pixels(self, points):
        coords = (self.local(points) - self.center_world) * np.array([self.scale, -self.scale]) + self.center_pixel
        return np.rint(coords).astype(np.int32)

    def draw_grid(self):
        x1, y1, x2, y2 = PLOT
        grid_step = 10 * self.scale
        anchor = self.pixels(self.origin)
        for lower, upper, offset, vertical in ((x1, x2, anchor[0], True), (y1, y2, anchor[1], False)):
            first = lower + (offset - lower) % grid_step
            for value in map(round, np.arange(first, upper, grid_step)):
                start, end = ((value, y1), (value, y2)) if vertical else ((x1, value), (x2, value))
                cv2.line(self.base, start, end, (34, 49, 66), 1)
        cv2.rectangle(self.base, (x1, y1), (x2, y2), BORDER, 1)
        end = x2 - 15
        start = end - round(grid_step)
        cv2.line(self.base, (start, 968), (end, 968), MUTED, 2)
        for x in (start, end):
            cv2.line(self.base, (x, 963), (x, 973), MUTED, 1)

    def capture_cover(self, frame):
        for car, vehicle in frame["vehicles"].items():
            hits = list(vehicle.get("overhead_structure_hits", []))
            for name in self.drones:
                if car in frame["agents"][name]["camera"]["native_occlusion_vehicles"]:
                    hits.extend(hit for hit in vehicle["sight_rays"][name]
                                if hit and hit["actor"] not in self.cars
                                and abs(hit["point_ned_m"][2] - self.roof_z) <= 1.8
                                and math.dist(hit["point_ned_m"][:2], self.structure_center[:2]) <= 14.0)
            if hits:
                self.cover_points.update(tuple(point) for point in self.pixels([hit["point_ned_m"] for hit in hits])
                                         if PLOT[0] <= point[0] <= PLOT[2] and PLOT[1] <= point[1] <= PLOT[3])

    def draw_tracks(self, canvas, index, frame):
        self.capture_cover(frame)
        for point in self.cover_points:
            cv2.circle(canvas, point, 2, COVER, cv2.FILLED, cv2.LINE_AA)
        for i, (name, color) in enumerate(zip(self.names, COLORS, strict=True)):
            cv2.polylines(canvas, [self.paths[i, :index + 1]], False, color, 2, cv2.LINE_AA)
            center = self.positions[index, i, :2]
            if name in frame["vehicles"]:
                body = frame["vehicles"][name]
                outline = cv2.convexHull(self.pixels(body["body_corners_ned_m"]))
                cv2.fillConvexPoly(canvas, outline, color, cv2.LINE_AA)
                angle = math.radians(body["yaw_deg"])
                front = center + 0.42 * body["length_m"] * np.array([math.cos(angle), math.sin(angle)])
                cv2.line(canvas, self.pixels(center), self.pixels(front), BACKGROUND, 2, cv2.LINE_AA)
            else:
                x, y, z, w = frame["agents"][name]["quaternion_xyzw"]
                angle = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                along = np.array([math.cos(angle), math.sin(angle)])
                side = np.array([-along[1], along[0]])
                weight = 11 / self.scale
                triangle = [center + weight * along,
                            center + weight * (-0.65 * along + 0.67 * side),
                            center + weight * (-0.65 * along - 0.67 * side)]
                cv2.fillConvexPoly(canvas, self.pixels(triangle), color, cv2.LINE_AA)

    def camera_status(self, camera):
        visible = [name for name, view in camera["visible_vehicles"].items() if view["complete"]]
        if len(visible) == len(self.cars):
            return "两车可见"
        if visible:
            return "目标可见" if self.cars[0] in visible else "另一辆车可见"
        if set(camera["native_occlusion_vehicles"]) == set(self.cars):
            return "两车被原生结构遮挡"
        return "无完整车辆视图"

    def stage(self, index, frame):
        if all(not row["camera"]["visible_vehicles"] and set(row["camera"]["native_occlusion_vehicles"]) == set(self.cars)
               for row in frame["agents"].values()):
            return "原生结构遮挡"
        for milestone, label in (
            ("same_vehicle_simultaneous_front_and_rear_hold", "前后同步复拍完成"),
            ("same_vehicle_continuous_front_and_rear_tracking", "持续前后跟拍同一辆车"),
            ("same_vehicle_reidentified", "已重新认出目标车辆"),
            ("both_drones_crossed_above_native_bridge", "两机已从桥面上方通过"),
            ("both_vehicles_lost_under_native_structure", "等待重新识别"),
            ("initial_complementary_views", "双机跟拍"),
        ):
            if index >= self.milestones.get(milestone, math.inf):
                return label
        return "初始双视角观察"

    def render(self, source, index):
        frame = self.frames[index]
        canvas = self.base.copy()
        for i, left in enumerate((32, 976)):
            top = SOURCE_Y_STEP * i
            fpv = source[top:top + SOURCE_Y_STEP, SOURCE_X:]
            canvas[FPV_Y:FPV_Y + FPV_HEIGHT, left:left + FPV_WIDTH] = cv2.resize(
                fpv, (FPV_WIDTH, FPV_HEIGHT), interpolation=cv2.INTER_CUBIC)
        self.draw_tracks(canvas, index, frame)

        picture = Image.fromarray(canvas)
        draw = ImageDraw.Draw(picture)

        def label(x, y, value, size, color=WHITE, anchor="lt"):
            segments = [(run, self.latin[size] if run[0].isascii() or run[0] == "—" else self.fonts[size])
                        for run in re.findall(r"[ -~—]+|[^ -~—]+", value)]
            if anchor == "rt":
                x -= sum(font.getlength(run) for run, font in segments)
            for run, font in segments:
                draw.text((x, y + size), run, fill=color, font=font, anchor="ls")
                x += font.getlength(run)

        label(32, 24, "L3-9  双机前后跟拍", 36)
        label(32, 72, self.prompt, 23, MUTED)
        label(1888, 29, f"仿真时间  {frame['t_s']:05.2f} s", 26, WHITE, "rt")
        for i, (name, left) in enumerate(zip(self.drones, (32, 976), strict=True)):
            label(left, 104, f"{name}  FPV", 21, COLORS[i])
            label(left + FPV_WIDTH, 104, self.camera_status(frame["agents"][name]["camera"]), 21, WHITE, "rt")

        label(57, 687, "俯瞰轨迹图", 26)
        label(1335, 691, "位置与车身来自逐帧实测", 19, MUTED, "rt")
        label(1320, 932, "10 m", 19, MUTED, "rt")
        for i, (name, color) in enumerate(zip([*self.labels, "原生结构射线命中"], [*COLORS, COVER], strict=True)):
            x = 59 + i * 200
            draw.ellipse((x, 1017, x + 10, 1027), fill=color)
            label(x + 22, 1012, name, 19, color)

        label(1410, 687, self.stage(index, frame), 30)
        label(1410, 741, "实测速度", 21, MUTED)
        if self.bridge:
            label(1760, 741, "离桥面", 19, MUTED, "rt")
        label(1861, 741, "m/s", 21, MUTED, "rt")
        drone_speeds = [math.hypot(*frame["agents"][name]["velocity_world_ned_mps"]) for name in self.drones]
        car_speeds = [None, None]
        if index:
            dt = (frame["simulation_timestamp_ns"] - self.frames[index - 1]["simulation_timestamp_ns"]) / 1e9
            car_speeds = np.linalg.norm(self.positions[index, 2:] - self.positions[index - 1, 2:], axis=1) / dt
        for i, (name, color, speed) in enumerate(zip(self.labels, COLORS, [*drone_speeds, *car_speeds], strict=True)):
            top = 784 + 55 * i
            draw.line((1410, top - 12, 1861, top - 12), fill=BORDER, width=1)
            label(1410, top, name, 23, color)
            if self.bridge and name in frame["agents"]:
                drone = frame["agents"][name]
                floor = drone.get("native_surface_below")
                if floor and floor["actor"] in self.bridge["actors"]:
                    clearance = floor["point_ned_m"][2] - drone["position_world_ned_m"][2]
                    label(1760, top, f"{clearance:.1f} m", 19, WHITE, "rt")
            label(1861, top, "—" if speed is None else f"{speed:.2f}", 23, WHITE, "rt")
        return picture


def render_recording(source, output, font):
    task, telemetry, metrics, scene = (json.loads((source / name).read_text())
                                       for name in ("task_spec.json", "trajectory.json", "metrics.json", "scene.json"))
    renderer = RecordingLayout(task, telemetry, metrics, scene, font)
    with av.open(str(source / "demo_video.mp4")) as recording:
        original = recording.streams.video[0]
        if (original.width, original.height) != SIZE or original.average_rate != 10 or len(task["names"]) != 2:
            raise ValueError("Expected a 1920×1080, 10 fps L3-9 recording with two vertical FPV panes on the right")
        original.thread_count = 1
        output.mkdir(parents=True, exist_ok=False)
        with av.open(str(output / "demo_video.mp4"), mode="w", options={"movflags": "faststart"}) as video:
            stream = video.add_stream("libx264rgb", rate=original.average_rate)
            stream.width, stream.height, stream.pix_fmt = *SIZE, "rgb24"
            stream.time_base = original.time_base
            stream.options = {"crf": "0", "preset": "fast", "threads": "2", "bf": "0"}
            for index, (decoded, sample) in enumerate(zip(recording.decode(original), renderer.frames, strict=True)):
                if decoded.pts * decoded.time_base != Fraction(index, 10) or sample["frame"] != index:
                    raise ValueError(f"Recording and trajectory out of order at frame {index}")
                if any(row["camera"]["simulation_timestamp_ns"] != sample["simulation_timestamp_ns"]
                       for row in sample["agents"].values()):
                    raise ValueError(f"FPV telemetry is not synchronized at frame {index}")
                image = renderer.render(decoded.to_ndarray(format="rgb24"), index)
                if not index:
                    image.save(output / "first_overview.png")
                encoded = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
                encoded.pts, encoded.time_base = decoded.pts, decoded.time_base
                for packet in stream.encode(encoded):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
    for name in TELEMETRY_FILES:
        shutil.copy2(source / name, output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing L3-9 result directory")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    parser.add_argument("--font", type=Path, default=FONT, help="Font that covers Simplified Chinese")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render_recording(args.source, args.output, args.font)


if __name__ == "__main__":
    main()
