"""Monotonic dead-man watchdog used by the live actuator."""
from __future__ import annotations

import math
import time


class CommandWatchdog:
    def __init__(self, timeout_s: float) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        self.timeout_s = float(timeout_s)
        self._last_heartbeat = time.monotonic()

    def heartbeat(self) -> None:
        self._last_heartbeat = time.monotonic()

    def age_s(self) -> float:
        return time.monotonic() - self._last_heartbeat

    def expired(self) -> bool:
        return self.age_s() > self.timeout_s

    def require_alive(self) -> None:
        if self.expired():
            raise RuntimeError("command watchdog expired after %.3fs" % self.age_s())
