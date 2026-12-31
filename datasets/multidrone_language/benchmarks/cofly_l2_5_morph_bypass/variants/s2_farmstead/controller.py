"""Smooth morph-in-motion planner for the native S2 passage."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluator import NAMES, default_task_spec, heading_axes  # noqa: E402


# Phase timings (total = 26.0 s):
# Continuous forward cruise from 2.0s to 22.5s so morph & restore happen smoothly in motion.
T_INIT_HOLD = 2.0
T_ACCEL = 2.0
T_MORPH = 5.5
T_PASS = 4.5
T_RESTORE = 5.5
T_DECEL = 3.0
T_FINAL_HOLD = 3.5

CRUISE_START_S = T_INIT_HOLD
MORPH_START_S = CRUISE_START_S + T_ACCEL
MORPH_END_S = MORPH_START_S + T_MORPH
PASS_END_S = MORPH_END_S + T_PASS
RESTORE_END_S = PASS_END_S + T_RESTORE
STOP_S = RESTORE_END_S + T_DECEL
TOTAL_DURATION_S = STOP_S + T_FINAL_HOLD


def _min_jerk(s: float) -> float:
    u = min(1.0, max(0.0, float(s)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _min_jerk_dot(s: float, duration: float) -> float:
    if s <= 0.0 or s >= 1.0 or duration <= 1e-6:
        return 0.0
    u = float(s)
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


class MorphBypassPlanner:
    """C2 planner: abreast -> column in motion -> pass left -> abreast in motion -> hover."""

    def __init__(self, task_spec: dict[str, Any] | None = None) -> None:
        self.spec = task_spec or default_task_spec()
        site = self.spec["site"]
        lm = site["landmark"]
        params = self.spec["parameters"]
        self.center_xy = np.asarray(lm["center_ned_m"][:2], dtype=float)
        self.heading_deg = float(site["heading_deg"])
        self.z_ned = float(site["flight_z_ned_m"])
        self.fwd, self.right = heading_axes(self.heading_deg)

        self.along_start = float(np.dot(np.asarray(site["start_center_ned_m"][:2]) - self.center_xy, self.fwd))
        self.along_goal = float(np.dot(np.asarray(site["goal_center_ned_m"][:2]) - self.center_xy, self.fwd))
        # Cruise distance covered during [CRUISE_START_S, STOP_S] with accel/decel ramps.
        t_flat = STOP_S - CRUISE_START_S - T_ACCEL - T_DECEL
        self.v_cruise = (self.along_goal - self.along_start) / (0.5 * T_ACCEL + t_flat + 0.5 * T_DECEL)

        self.abr_lats = list(params["abreast_lateral_offsets_m"])
        self.col_alongs = list(params["column_along_offsets_m"])
        self.left_lat = float(params["left_pass_lateral_m"])
        self.native_span = float(lm["half_along_m"]) if "corridor_walls_m" in site else None
        self.exit_detour = site.get("exit_detour")

    def _center_along_and_v(self, t: float) -> tuple[float, float]:
        if t <= CRUISE_START_S:
            return self.along_start, 0.0
        if t <= CRUISE_START_S + T_ACCEL:
            s = (t - CRUISE_START_S) / T_ACCEL
            # Velocity rises smoothly from 0 to v_cruise via min-jerk integral.
            u = min(1.0, max(0.0, s))
            v = self.v_cruise * _min_jerk(u)
            dist = self.v_cruise * T_ACCEL * (u ** 4 * (2.5 - 3.0 * u + u * u))
            return self.along_start + dist, v
        d_acc = self.v_cruise * T_ACCEL * 0.5
        if t <= RESTORE_END_S:
            return self.along_start + d_acc + self.v_cruise * (t - (CRUISE_START_S + T_ACCEL)), self.v_cruise
        d_mid = d_acc + self.v_cruise * (RESTORE_END_S - (CRUISE_START_S + T_ACCEL))
        if t <= STOP_S:
            s = (t - RESTORE_END_S) / T_DECEL
            u = min(1.0, max(0.0, s))
            v = self.v_cruise * (1.0 - _min_jerk(u))
            rem = self.v_cruise * T_DECEL * (u - u ** 4 * (2.5 - 3.0 * u + u * u))
            return self.along_start + d_mid + rem, v
        return self.along_goal, 0.0

    def sample(self, t_s: float) -> dict[str, dict[str, Any]]:
        t = float(t_s)
        c_along, c_v = self._center_along_and_v(t)
        if self.native_span is not None:
            merge = (c_along + self.native_span + 17.0) / 12.5
            restore_start = self.native_span + 5.3
            restore_length = 12.5
            if self.exit_detour:
                restore_start = self.exit_detour["along_m"][2] - min(self.col_alongs)
                restore_length = self.exit_detour["restore_distance_m"]
            spread = (c_along - restore_start) / restore_length
            morph_u = _min_jerk(merge) - _min_jerk(spread)
            morph_du = c_v * (_min_jerk_dot(merge, 12.5) - _min_jerk_dot(spread, restore_length))
        elif t <= MORPH_START_S:
            morph_u, morph_du = 0.0, 0.0
        elif t <= MORPH_END_S:
            s = (t - MORPH_START_S) / T_MORPH
            morph_u, morph_du = _min_jerk(s), _min_jerk_dot(s, T_MORPH)
        elif t <= PASS_END_S:
            morph_u, morph_du = 1.0, 0.0
        elif t <= RESTORE_END_S:
            s = (t - PASS_END_S) / T_RESTORE
            morph_u, morph_du = 1.0 - _min_jerk(s), -_min_jerk_dot(s, T_RESTORE)
        else:
            morph_u, morph_du = 0.0, 0.0

        out: dict[str, dict[str, Any]] = {}
        for i, n in enumerate(NAMES):
            da = morph_u * self.col_alongs[i]
            da_dot = morph_du * self.col_alongs[i]
            lat = (1.0 - morph_u) * self.abr_lats[i] + morph_u * self.left_lat
            lat_dot = morph_du * (self.left_lat - self.abr_lats[i])

            along = c_along + da
            v_along = c_v + da_dot
            if self.exit_detour:
                start, shifted, return_start, end = self.exit_detour["along_m"]
                swivel = (along - start) / (shifted - start)
                restore = (along - return_start) / (end - return_start)
                offset = self.exit_detour["lateral_m"]
                lat += offset * (_min_jerk(swivel) - _min_jerk(restore))
                lat_dot += offset * v_along * (_min_jerk_dot(swivel, shifted - start)
                                               - _min_jerk_dot(restore, end - return_start))
            xy = self.center_xy + along * self.fwd + lat * self.right
            v_xy = v_along * self.fwd + lat_dot * self.right
            out[n] = {
                "pos_ned_m": np.array([float(xy[0]), float(xy[1]), self.z_ned], dtype=float),
                "vel_ned_mps": np.array([float(v_xy[0]), float(v_xy[1]), 0.0], dtype=float),
                "yaw_deg": self.heading_deg,
            }
        return out

    def build_synthetic_trajectory(self, hz: float = 20.0) -> dict[str, Any]:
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
