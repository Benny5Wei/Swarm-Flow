"""Append-only JSONL recorder for shadow-mode planner evidence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .protocol import AirSimState, PlannerInput, PlannerReference, record_to_dict
from .safety import SafetyDecision


class ShadowRecorder:
    """Writes self-describing append-only records; it has no control side effects."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: AirSimState | PlannerInput | PlannerReference | SafetyDecision) -> None:
        if isinstance(record, SafetyDecision):
            payload: Mapping[str, Any] = {
                "record_type": "safety_decision",
                "accepted_for_shadow_analysis": record.accepted_for_shadow_analysis,
                "reasons": list(record.reasons),
            }
        else:
            payload = {"record_type": type(record).__name__, **record_to_dict(record)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
