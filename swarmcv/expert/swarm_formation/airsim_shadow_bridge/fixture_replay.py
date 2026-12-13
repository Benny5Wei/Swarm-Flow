#!/usr/bin/env python3
"""Replay validated observation fixtures through the local Unix socket."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time
from typing import Iterator

try:
    from .protocol import ShadowFrame, SOURCE_FIXTURE
    from .socket_server import serve_frames
except ImportError:  # direct script execution
    from protocol import ShadowFrame, SOURCE_FIXTURE
    from socket_server import serve_frames


def load_frames(path: Path, interval_s: float, repeat: int) -> Iterator[ShadowFrame]:
    templates = []
    previous_sequence = -1
    for line_number, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        frame = ShadowFrame.from_json_line(line)
        if frame.source != SOURCE_FIXTURE:
            raise ValueError("fixture line %d has source %r" % (line_number, frame.source))
        if frame.sequence <= previous_sequence:
            raise ValueError("fixture sequences must be strictly increasing")
        previous_sequence = frame.sequence
        templates.append(frame)
    if not templates:
        raise ValueError("fixture contains no frames")
    output_sequence = 0
    for _ in range(repeat):
        for frame in templates:
            yield replace(frame, sequence=output_sequence)
            output_sequence += 1
            if interval_s > 0.0:
                time.sleep(interval_s)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.interval < 0.0:
        parser.error("--interval must be non-negative")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    count = serve_frames(args.socket, load_frames(args.fixture, args.interval, args.repeat))
    print("replayed_frames=%d forwarded_to_airsim=false" % count)


if __name__ == "__main__":
    main()
