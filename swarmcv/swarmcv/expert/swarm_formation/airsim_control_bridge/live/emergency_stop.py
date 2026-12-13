"""Best-effort group hover used after any fail-closed trigger."""
from __future__ import annotations

from typing import Iterable, Optional


def emergency_hover(client, vehicle_names: Iterable[str], recorder=None, reason: str = "unspecified") -> None:
    outcomes = {}
    for vehicle in vehicle_names:
        try:
            client.moveByVelocityAsync(0.0, 0.0, 0.0, 0.4, vehicle_name=vehicle)
            outcomes[vehicle] = "hover_command_sent"
        except Exception as exc:  # cleanup must continue for every vehicle
            outcomes[vehicle] = "error:%s" % type(exc).__name__
    if recorder is not None:
        recorder.record("emergency_hover", {"reason": reason, "outcomes": outcomes})
