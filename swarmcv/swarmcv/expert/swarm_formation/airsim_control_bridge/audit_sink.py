"""Append-only Gate-D0 JSONL sink; it has no delivery mechanism."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, TextIO


class AuditOnlySink:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: TextIO | None = None

    def __enter__(self) -> "AuditOnlySink":
        self._handle = self.path.open("w", encoding="utf-8")
        return self

    def write(self, record: Mapping[str, Any]) -> None:
        if record.get("forwarded_to_airsim") is not False:
            raise ValueError("audit sink requires forwarded_to_airsim=false")
        if self._handle is None:
            raise RuntimeError("audit sink is not open")
        self._handle.write(json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n")

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
