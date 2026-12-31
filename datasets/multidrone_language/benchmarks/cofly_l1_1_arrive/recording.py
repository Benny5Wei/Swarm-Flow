"""Capture five view streams and a single-landmark overview montage."""
from contextlib import ExitStack
import csv
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from .evaluator import evaluate, load_frames, load_task_spec, write_json


class ViewWriter:
    def __init__(self, path: Path, timestamps: Path, size: tuple[int, int], hz: int):
        self.path = path
        self.timestamps = timestamps
        self.size = size
        self.hz = hz
        self.count = 0

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), "w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=self.hz)
        self.stream.width, self.stream.height = self.size
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {"crf": "18", "preset": "fast", "threads": "1", "bf": "0"}
        self.table = self.timestamps.open("w", newline="", encoding="utf-8")
        self.rows = csv.writer(self.table)
        self.rows.writerow(["frame", "simulation_timestamp_ns", "simulation_elapsed_s"])
        return self

    def add(self, image: np.ndarray, stamp: int, zero: int) -> None:
        if image.shape != (self.size[1], self.size[0], 3):
            raise ValueError(f"{self.path}: unexpected image dimensions {image.shape}")
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts = round((stamp - zero) / 1000)
        frame.time_base = Fraction(1, 1_000_000)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.rows.writerow([self.count, stamp, (stamp - zero) / 1e9])
        self.count += 1

    def __exit__(self, *_):
        try:
            for packet in self.stream.encode():
                self.container.mux(packet)
        finally:
            self.container.close()
            self.table.close()


class EpisodeRecording:
    def __init__(self, output: Path, spec: dict):
        self.output = output
        self.spec = spec
        self.sizes = dict.fromkeys(spec["names"], tuple(spec["camera_mount"]["size_px"]))
        self.sizes.update(overview=tuple(spec["overview_camera"]["size_px"]), demo=(1920, 1080))
        self.paths = {n: output / "video" / n / "video.mp4" for n in self.sizes}
        self.paths["demo"] = output / "demo_video.mp4"
        self.tables = {n: p.with_name("timestamps.csv") for n, p in self.paths.items()}
        self.frames = []

    def __enter__(self):
        self.stack = ExitStack()
        with self.stack:
            self.writers = {
                n: self.stack.enter_context(ViewWriter(self.paths[n], self.tables[n], size, self.spec["parameters"]["record_hz"]))
                for n, size in self.sizes.items()
            }
            self.stack = self.stack.pop_all()
        return self

    def add(self, images: dict, frame: dict, scorer) -> None:
        stamp = frame["simulation_timestamp_ns"]
        if not self.frames:
            self.zero = stamp
            for name, img in images.items():
                path = self.output / f"first_{name}.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
                    raise OSError(f"Failed to write first-frame evidence: {path}")
        images["demo"] = self._montage(images, scorer, frame["t_s"])
        for name, sink in self.writers.items():
            sink.add(images[name], stamp, self.zero)
        self.frames.append(frame)

    def _montage(self, images: dict, scorer, elapsed: float) -> np.ndarray:
        canvas = np.full((1080, 1920, 3), (19, 24, 31), dtype=np.uint8)
        canvas[:720, :1280] = images["overview"]
        for name, (x, y) in zip(self.spec["names"], ((1280, 0), (1280, 360), (0, 720), (640, 720))):
            canvas[y:y + 360, x:x + 640] = cv2.resize(images[name], (640, 360), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (x + 12, y + 12), (x + 132, y + 45), (19, 24, 31), -1)
            cv2.putText(canvas, name, (x + 20, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (245, 247, 250), 1, cv2.LINE_AA)
        for i, line in enumerate((
            self.spec["task_id"], self.spec["target"]["label"],
            f"Time {elapsed:.2f} s   |   Fleet hover {scorer.hold_s:.2f} s",
            f"Closest spacing {scorer.min_sep:.2f} m",
        )):
            cv2.putText(canvas, line, (1310, 788 + 54 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 247, 250), 2, cv2.LINE_AA)
        return canvas

    def __exit__(self, *exc):
        self.stack.__exit__(*exc)
        write_json(self.output / "task_spec.json", self.spec)
        write_json(self.output / "trajectory.json", {
            "task_id": self.spec["task_id"], "task_version": self.spec["task_version"], "frames": self.frames,
        })
        result = evaluate(load_task_spec(self.output / "task_spec.json"), load_frames(self.output))
        if exc[1] is not None:
            result["success"] = False
            result["recording_error"] = str(exc[1])
        write_json(self.output / "metrics.json", result)
        if exc[0] is None:
            if not result["success"]:
                raise RuntimeError(f"Episode failed. See {self.output / 'metrics.json'}")
            self.verify_media()

    def verify_media(self) -> None:
        expected = [(row["simulation_timestamp_ns"] - self.zero) / 1e9 for row in self.frames]
        for name, path in self.paths.items():
            with av.open(str(path)) as video:
                times = []
                for frame in video.decode(video=0):
                    if (frame.width, frame.height) != self.sizes[name]:
                        raise RuntimeError(f"Unexpected decoded resolution in {path}")
                    times.append(frame.time)
            with self.tables[name].open(encoding="utf-8", newline="") as f:
                stamps = [int(row["simulation_timestamp_ns"]) for row in csv.DictReader(f)]
            if stamps != [row["simulation_timestamp_ns"] for row in self.frames]:
                raise RuntimeError(f"Timestamp table does not match trajectory: {path}")
            if len(times) != len(expected) or any(abs(t - e) > 1e-5 for t, e in zip(times, expected)):
                raise RuntimeError(f"Video timestamps do not match trajectory: {path}")
