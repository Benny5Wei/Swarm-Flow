"""Decode recorded L1-8a videos, match every PTS to telemetry, rescore, and write previews."""
import argparse
import csv
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw

from task import NAMES, STATION_IDS, projection, score_run

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}


def trajectory_overlay(first_image, frames, camera, stations, output):
    image = first_image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    colors = ("#57deff", "#c4b5fd")
    for name, color in zip(NAMES, colors):
        pixels = []
        for frame in frames:
            point = frame["agents"][name]["position_world_ned_m"]
            p = projection(
                point,
                camera["position_world_ned_m"],
                camera["quaternion_xyzw"],
                camera["hfov_deg"],
                width / height,
            )
            if p["in_front"]:
                pixels.append((round(width * p["u"]), round(height * p["v"])))
        if len(pixels) >= 2:
            draw.line(pixels, fill="#172027", width=7)
            draw.line(pixels, fill=color, width=3)
            for (x, y), phase in ((pixels[0], "start"), (pixels[-1], "end")):
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color, outline="#172027", width=2)
                draw.text((x + 8, y - 10), f"{name} {phase}", fill=color, stroke_fill="#172027",
                          stroke_width=2, font_size=18)

    for tid in STATION_IDS:
        st = stations[tid]
        tp = projection(
            st["hub_world_ned_m"],
            camera["position_world_ned_m"],
            camera["quaternion_xyzw"],
            camera["hfov_deg"],
            width / height,
        )
        if tp["in_frame"]:
            tx, ty = round(width * tp["u"]), round(height * tp["v"])
            draw.ellipse((tx - 9, ty - 9, tx + 9, ty + 9), fill="#f59e0b", outline="#ffffff", width=2)
            draw.text((tx + 12, ty - 10), tid, fill="#fde68a", stroke_fill="#172027",
                      stroke_width=2, font_size=18)

    image.save(output, quality=93)


def verify_recording(directory, preview=None, *, require_demo=False):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    frames = [
        json.loads(line)
        for line in (directory / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stamps = [f["simulation_timestamp_ns"] for f in frames]
    score = score_run(directory)
    if score != json.loads((directory / "success.json").read_text(encoding="utf-8")) or not score["success"]:
        raise ValueError("Recorded success disagrees with offline scoring or did not pass")
    streams = [*NAMES, "overview"]
    if require_demo or (directory / "video" / "demo").is_dir():
        streams.append("demo")
    views = {}
    mid_idx = len(stamps) // 2
    for name in streams:
        stream_dir = directory / "video" / name
        with (stream_dir / "timestamps.csv").open(encoding="utf-8") as f:
            sensor_times = [int(row["simulation_timestamp_ns"]) for row in csv.DictReader(f)]
        if sensor_times != stamps:
            raise ValueError(f"{name} timestamps disagree with the trajectory")
        count = 0
        expected_size = STREAM_SIZES[name]
        with av.open(str(stream_dir / "video.mp4")) as video:
            for i, frame in enumerate(video.decode(video=0)):
                if i >= len(stamps) or abs(float(frame.pts * frame.time_base) - (stamps[i] - stamps[0]) / 1e9) > 1e-6:
                    raise ValueError(f"{name} frame {i} has an unexpected display time")
                if (frame.width, frame.height) != expected_size:
                    raise ValueError(f"{name} has an unexpected resolution")
                if name in NAMES and i in (0, mid_idx, len(stamps) - 1):
                    views[name, i] = frame.to_image().resize((480, 270), Image.Resampling.LANCZOS)
                if preview and name == "overview" and i == 0:
                    camera = json.loads((directory / "overview-camera.json").read_text(encoding="utf-8"))
                    trajectory_overlay(frame.to_image(), frames, camera, task["stations"], directory / "trajectory.jpg")
                count += 1
        if count != len(frames):
            raise ValueError(f"{name}: {count} decoded frames, {len(frames)} observations")
    if preview:
        sheet = Image.new("RGB", (len(NAMES) * 480, 3 * 302), "#172027")
        draw = ImageDraw.Draw(sheet)
        for row, (index, label) in enumerate(((0, "START"), (mid_idx, "BATCH1/2"), (len(frames) - 1, "FINAL"))):
            time_s = (stamps[index] - stamps[0]) / 1e9
            for col, name in enumerate(NAMES):
                x, y = col * 480, row * 302
                sheet.paste(views[name, index], (x, y + 32))
                draw.text((x + 12, y + 6), f"{name}   {label}   {time_s:.2f} s", fill="#ffffff", font_size=16)
        sheet.save(preview, quality=92)
    return {"success": True, "decoded_streams": len(streams), "streams": streams, "frames_per_stream": len(frames)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previews", action="store_true", help="Write trajectory and endpoint images")
    parser.add_argument("--require-demo", action="store_true", help="Fail if video/demo is absent")
    args = parser.parse_args()
    print(
        json.dumps(
            verify_recording(
                args.directory,
                args.directory / "start_finish.jpg" if args.previews else None,
                require_demo=args.require_demo,
            )
        )
    )
