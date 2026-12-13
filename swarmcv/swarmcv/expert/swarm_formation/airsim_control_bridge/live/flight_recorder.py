"""Append-only JSONL recorder for live control evidence."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping


class FlightRecorder:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._path = self.output_dir / "flight_events.jsonl"
        self._handle = self._path.open("x", encoding="utf-8")
        self._lock = threading.Lock()
        self._sequence = 0

    @property
    def path(self) -> Path:
        return self._path

    def record(self, event: str, payload: Mapping[str, Any]) -> None:
        row = {
            "sequence": self._sequence,
            "host_monotonic_ns": time.monotonic_ns(),
            "host_unix_ns": time.time_ns(),
            "event": str(event),
            **dict(payload),
        }
        encoded = json.dumps(row, sort_keys=True, allow_nan=False)
        with self._lock:
            self._handle.write(encoded + "\n")
            self._handle.flush()
            self._sequence += 1

    def write_json(self, name: str, payload: Mapping[str, Any]) -> None:
        path = self.output_dir / name
        path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> "FlightRecorder":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
