"""Check VideoSink recordings against a benchmark's joint observation timeline."""

import argparse
import csv
from fractions import Fraction
from itertools import zip_longest
import json
from pathlib import Path

import av


def read_timeline(directory, names):
    stamps = []
    sizes = {}
    with (directory / "trajectory.jsonl").open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            frame = json.loads(line)
            stamp = frame["simulation_timestamp_ns"]
            if type(frame["frame"]) is not int or frame["frame"] != index or type(stamp) is not int or stamp < 0:
                raise ValueError(f"trajectory frame {index}: invalid index or simulation time")
            if stamps and stamp <= stamps[-1]:
                raise ValueError(f"trajectory frame {index}: time does not advance")
            if set(frame["agents"]) != names:
                raise ValueError(f"trajectory frame {index}: expected agents {sorted(names)}")
            for name, state in frame["agents"].items():
                camera = state["camera"]
                camera_stamp = camera["simulation_timestamp_ns"]
                if type(camera_stamp) is not int or camera_stamp != stamp:
                    raise ValueError(f"{name} frame {index}: camera and state timestamps differ")
                size = tuple(camera["size_px"])
                if len(size) != 2 or any(type(v) is not int or v <= 0 for v in size):
                    raise ValueError(f"{name} frame {index}: invalid camera size {size}")
                if sizes.setdefault(name, size) != size:
                    raise ValueError(f"{name} frame {index}: native size changed to {size}")
            stamps.append(stamp)
    if not stamps:
        raise ValueError("trajectory.jsonl has no observations")
    return stamps, sizes


def verify_view(directory, stamps, expected_size):
    name = directory.name
    csv_path = directory / "timestamps.csv"
    with csv_path.open(encoding="utf-8", newline="") as times, av.open(str(directory / "video.mp4")) as video:
        if len(video.streams.video) != 1:
            raise ValueError(f"{name}: expected one video stream")
        rows = csv.DictReader(times)
        samples = zip_longest(stamps, rows, video.decode(video=0))
        for index, (stamp, row, frame) in enumerate(samples):
            if stamp is None or row is None or frame is None:
                raise ValueError(f"{name} frame {index}: trajectory, CSV and decoded frame counts differ")
            if int(row["frame"]) != index or int(row["simulation_timestamp_ns"]) != stamp:
                raise ValueError(f"{name} frame {index}: timestamps.csv disagrees with trajectory")
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"{name} frame {index}: missing display timestamp")
            expected_s = Fraction(stamp - stamps[0], 1_000_000_000)
            decoded_s = frame.pts * frame.time_base
            # The local VideoSink rounds simulation PTS to microseconds.
            if abs(decoded_s - expected_s) > Fraction(1, 1_000_000):
                raise ValueError(f"{name} frame {index}: PTS {float(decoded_s):.9f}s, "
                                 f"expected {float(expected_s):.9f}s")
            size = (frame.width, frame.height)
            if expected_size is None:
                expected_size = size
            if size != expected_size:
                raise ValueError(f"{name} frame {index}: decoded size {size}, expected {expected_size}")
    return {"frames": len(stamps), "size_px": list(expected_size)}


def verify_media(directory, required_views):
    task = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    if not isinstance(task["agents"], dict) or not task["agents"]:
        raise ValueError("task.json requires a nonempty agents mapping")
    names = set(task["agents"])
    stamps, sizes = read_timeline(directory, names)
    views_root = directory / "video"
    views = {path.name for path in views_root.iterdir() if path.is_dir()}
    missing = (names | set(required_views)) - views
    if missing:
        raise ValueError(f"missing video views: {sorted(missing)}")
    streams = {}
    for name in sorted(views):
        streams[name] = verify_view(views_root / name, stamps, sizes.get(name))
    return {"media_verified": True, "observations": len(stamps), "streams": streams}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="directory containing task.json, trajectory.jsonl and video/")
    parser.add_argument("--require-view", nargs="+", default=[], metavar="VIEW",
                        help="additional promised views, e.g. overview dual_fpv")
    args = parser.parse_args()
    try:
        result = verify_media(args.run, args.require_view)
    except (OSError, ValueError, KeyError, TypeError, av.FFmpegError) as error:
        parser.exit(1, f"Media verification failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
