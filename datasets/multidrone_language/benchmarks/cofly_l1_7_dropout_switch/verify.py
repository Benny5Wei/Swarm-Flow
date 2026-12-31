"""Decode recorded L1-7 videos, match every PTS to telemetry, rescore, and write previews."""
import argparse
import csv
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw

from task import DROPOUT_AGENT, NAMES, projection, score_run

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}


def trajectory_overlay(first_image, frames, camera, output):
    image = first_image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    colors = ("#57deff", "#f87171", "#34d399", "#ffd166")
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
            if not p["in_frame"]:
                raise ValueError(f"{name} trajectory leaves the overview frame: {p}")
            pixels.append((round(width * p["u"]), round(height * p["v"])))
        draw.line(pixels, fill="#172027", width=6)
        draw.line(pixels, fill=color, width=3)
        end_tag = "fault exit" if name == DROPOUT_AGENT else "triangle"
        for (x, y), label in ((pixels[0], f"{name} diamond"), (pixels[-1], f"{name} {end_tag}")):
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline="#172027", width=2)
            draw.text((x + 8, y - 10), label, fill=color, stroke_fill="#172027", stroke_width=2, font_size=15)
    image.save(output, quality=93)


def verify_recording(directory, preview=None, *, require_demo=False):
    directory = Path(directory)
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
                if name in NAMES and i in (0, len(stamps) - 1):
                    views[name, i] = frame.to_image().resize((320, 180), Image.Resampling.LANCZOS)
                if preview and name == "overview" and i == 0:
                    camera = json.loads((directory / "overview-camera.json").read_text(encoding="utf-8"))
                    trajectory_overlay(frame.to_image(), frames, camera, directory / "trajectory.jpg")
                count += 1
        if count != len(frames):
            raise ValueError(f"{name}: {count} decoded frames, {len(frames)} observations")
    if preview:
        sheet = Image.new("RGB", (4 * 320, 2 * 212), "#172027")
        draw = ImageDraw.Draw(sheet)
        for row, index in enumerate((0, len(frames) - 1)):
            time_s = (stamps[index] - stamps[0]) / 1e9
            for col, name in enumerate(NAMES):
                x, y = col * 320, row * 212
                sheet.paste(views[name, index], (x, y + 32))
                tag = "DIAMOND" if row == 0 else ("EXITED" if name == DROPOUT_AGENT else "TRIANGLE")
                draw.text((x + 8, y + 6), f"{name}  {tag}  {time_s:.2f}s", fill="#ffffff", font_size=14)
        sheet.save(preview, quality=92)
    return {
        "success": True,
        "decoded_streams": len(streams),
        "streams": streams,
        "frames_per_stream": len(frames),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previews", action="store_true", help="Write trajectory and endpoint images")
    parser.add_argument("--require-demo", action="store_true", help="Fail if video/demo is absent")
    args = parser.parse_args()
    print(json.dumps(verify_recording(
        args.directory,
        args.directory / "start_finish.jpg" if args.previews else None,
        require_demo=args.require_demo,
    )))


if __name__ == "__main__":
    main()
