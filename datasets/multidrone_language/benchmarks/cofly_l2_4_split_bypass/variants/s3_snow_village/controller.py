"""Smooth trajectory planner for L2-4 S3 (snow_village / PostSoviet_Village)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluator import NAMES, default_task_spec, heading_axes  # noqa: E402


# Phase timings (total = 24.0 s)
T_INIT_HOLD = 2.0
T_SPLIT = 6.0
T_BYPASS = 6.0
T_REJOIN = 6.5
T_FINAL_HOLD = 3.5

SPLIT_END_S = T_INIT_HOLD + T_SPLIT
BYPASS_END_S = SPLIT_END_S + T_BYPASS
REJOIN_END_S = BYPASS_END_S + T_REJOIN
TOTAL_DURATION_S = REJOIN_END_S + T_FINAL_HOLD


def _min_jerk(s: float) -> float:
    u = min(1.0, max(0.0, float(s)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _min_jerk_dot(s: float, duration: float) -> float:
    if s <= 0.0 or s >= 1.0 or duration <= 1e-6:
        return 0.0
    u = float(s)
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


def _ned_point(
    center_xy: list[float],
    heading_deg: float,
    along_m: float,
    lateral_m: float,
    z_m: float,
) -> np.ndarray:
    fwd, right = heading_axes(heading_deg)
    xy = np.asarray(center_xy[:2], dtype=float) + along_m * fwd + lateral_m * right
    return np.array([float(xy[0]), float(xy[1]), float(z_m)], dtype=float)


class SplitBypassPlanner:
    """Reference C2 minimum-jerk planner splitting around the snowy village barn."""

    def __init__(self, task_spec: dict[str, Any] | None = None) -> None:
        self.spec = task_spec or default_task_spec()
        site = self.spec["site"]
        lm = site["landmark"]
        params = self.spec["parameters"]
        self.center_xy = list(lm["center_ned_m"][:2])
        self.heading_deg = float(site["heading_deg"])
        self.z_ned = float(site["flight_z_ned_m"])

        fwd, _ = heading_axes(self.heading_deg)
        start_d = np.asarray(site["start_center_ned_m"][:2], dtype=float) - np.asarray(self.center_xy)
        goal_d = np.asarray(site["goal_center_ned_m"][:2], dtype=float) - np.asarray(self.center_xy)
        self.along_start = float(np.dot(start_d, fwd))
        self.along_goal = float(np.dot(goal_d, fwd))
        self.along_entry = -(float(lm["half_along_m"]) + 3.0)
        self.along_exit = float(lm["half_along_m"]) + 3.0

        init_lats = list(self.spec["initial_state"]["lateral_offsets_m"])
        rejoin_lats = list(params["rejoin_laterals_m"])
        left_lats = list(params["team_left_laterals_m"])
        right_lats = list(params["team_right_laterals_m"])

        self.start_pos = {
            n: _ned_point(self.center_xy, self.heading_deg, self.along_start, init_lats[i], self.z_ned)
            for i, n in enumerate(NAMES)
        }
        pass_lats = [left_lats[0], left_lats[1], right_lats[0], right_lats[1]]
        self.entry_pos = {
            n: _ned_point(self.center_xy, self.heading_deg, self.along_entry, pass_lats[i], self.z_ned)
            for i, n in enumerate(NAMES)
        }
        self.exit_pos = {
            n: _ned_point(self.center_xy, self.heading_deg, self.along_exit, pass_lats[i], self.z_ned)
            for i, n in enumerate(NAMES)
        }
        self.goal_pos = {
            n: _ned_point(self.center_xy, self.heading_deg, self.along_goal, rejoin_lats[i], self.z_ned)
            for i, n in enumerate(NAMES)
        }

    def sample(self, t_s: float) -> dict[str, dict[str, Any]]:
        """Sample desired NED position, velocity, and heading at time t_s."""
        t = float(t_s)
        out: dict[str, dict[str, Any]] = {}
        for n in NAMES:
            if t <= T_INIT_HOLD:
                p = self.start_pos[n].copy()
                v = np.zeros(3, dtype=float)
            elif t <= SPLIT_END_S:
                s = (t - T_INIT_HOLD) / T_SPLIT
                alpha, dalpha = _min_jerk(s), _min_jerk_dot(s, T_SPLIT)
                delta = self.entry_pos[n] - self.start_pos[n]
                p = self.start_pos[n] + alpha * delta
                v = dalpha * delta
            elif t <= BYPASS_END_S:
                s = (t - SPLIT_END_S) / T_BYPASS
                alpha, dalpha = _min_jerk(s), _min_jerk_dot(s, T_BYPASS)
                delta = self.exit_pos[n] - self.entry_pos[n]
                p = self.entry_pos[n] + alpha * delta
                v = dalpha * delta
            elif t <= REJOIN_END_S:
                s = (t - BYPASS_END_S) / T_REJOIN
                alpha, dalpha = _min_jerk(s), _min_jerk_dot(s, T_REJOIN)
                delta = self.goal_pos[n] - self.exit_pos[n]
                p = self.exit_pos[n] + alpha * delta
                v = dalpha * delta
            else:
                p = self.goal_pos[n].copy()
                v = np.zeros(3, dtype=float)
            out[n] = {
                "pos_ned_m": p,
                "vel_ned_mps": v,
                "yaw_deg": self.heading_deg,
            }
        return out

    def build_synthetic_trajectory(self, hz: float = 20.0) -> dict[str, Any]:
        """Generate a clean reference trajectory at hz for unit/contract tests."""
        dt = 1.0 / hz
        n_steps = int(round(TOTAL_DURATION_S * hz)) + 1
        frames = []
        for idx in range(n_steps):
            t = idx * dt
            ref = self.sample(t)
            frames.append({
                "frame": idx,
                "time_s": round(t, 4),
                "agents": {
                    n: {
                        "pos_ned_m": ref[n]["pos_ned_m"].tolist(),
                        "vel_ned_mps": ref[n]["vel_ned_mps"].tolist(),
                        "yaw_deg": float(ref[n]["yaw_deg"]),
                        "hit": False,
                    }
                    for n in NAMES
                },
            })
        return {"variant_id": self.spec["variant_id"], "frames": frames}
