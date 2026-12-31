"""Smooth hold-and-orbit trajectory planner for L2-6 S2 (ridge_ruins / AncientRuins)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from evaluator import NAMES, default_task_spec, wrap_deg  # noqa: E402


# Phase timings (total = 48.5 s; ow climbs t=2..7s, mob deploys t=4.5..12.0s smoothly without radial overshoot)
T_INIT_HOLD = 2.0
T_DEPLOY = 10.0
T_ORBIT = 20.0
T_RETURN = 12.0
T_FINAL_HOLD = 4.5

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
ORBIT_END_S = DEPLOY_END_S + T_ORBIT
RETURN_END_S = ORBIT_END_S + T_RETURN
TOTAL_DURATION_S = RETURN_END_S + T_FINAL_HOLD


def _min_jerk(s: float) -> float:
    u = min(1.0, max(0.0, float(s)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _min_jerk_dot(s: float, duration: float) -> float:
    if s <= 0.0 or s >= 1.0 or duration <= 1e-6:
        return 0.0
    u = float(s)
    return (30.0 * u * u * (1.0 - u) * (1.0 - u)) / duration


def _quad_bezier(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    u = min(1.0, max(0.0, float(s)))
    om = 1.0 - u
    p = (om * om) * p0 + (2.0 * om * u) * p1 + (u * u) * p2
    dp_du = 2.0 * om * (p1 - p0) + 2.0 * u * (p2 - p1)
    return p, dp_du


def _ring_point(center_xy: np.ndarray, radius_m: float, az_deg: float, z_ned_m: float) -> np.ndarray:
    r = math.radians(az_deg)
    return np.array([float(center_xy[0] + radius_m * math.cos(r)), float(center_xy[1] + radius_m * math.sin(r)), float(z_ned_m)], dtype=float)


def _inward_yaw_deg(center_xy: np.ndarray, pos_xy: np.ndarray) -> float:
    return wrap_deg(math.degrees(math.atan2(center_xy[1] - pos_xy[1], center_xy[0] - pos_xy[0])))


class HoldAndOrbitPlanner:
    """C2 planner: outer pair climbs to overwatch while inner pair orbits pillar CCW."""

    def __init__(self, task_spec: dict[str, Any] | None = None) -> None:
        self.spec = task_spec or default_task_spec()
        site = self.spec["site"]
        lm = site["landmark"]
        orb = self.spec["orbit"]

        self.center_xy = np.asarray(lm["center_ned_m"][:2], dtype=float)
        self.heading_deg = float(site["heading_deg"])
        self.r_orb = float(orb["radius_m"])
        self.z_orb = float(orb["orbit_z_ned_m"])
        self.z_ow = float(orb["overwatch_z_ned_m"])
        self.arc_deg = float(orb["target_arc_deg"])
        self.orbit_sign = 1.0 if orb["direction"] == "clockwise" else -1.0
        self.ow_pitch_deg = float(orb["overwatch_cam_pitch_deg"])

        spawns = self.spec["initial_state"]["spawn_positions_ned_m"]
        self.start_pos = {n: np.asarray(spawns[n], dtype=float) for n in NAMES}

        # Outer pair = overwatch; inner pair = mobile orbiters.
        self.ow_names = ("Drone1", "Drone4")
        self.mob_names = ("Drone2", "Drone3")

        ow_lats = list(orb["overwatch_lateral_offsets_m"])
        ow_x = float(self.center_xy[0] + orb["overwatch_x_offset_m"])
        self.ow_pos = {
            self.ow_names[0]: np.array([ow_x, float(self.center_xy[1] + ow_lats[0]), self.z_ow], dtype=float),
            self.ow_names[1]: np.array([ow_x, float(self.center_xy[1] + ow_lats[1]), self.z_ow], dtype=float),
        }

        az0s = list(orb["mobile_start_azimuths_deg"])
        self.mob_az0 = {self.mob_names[0]: float(az0s[0]), self.mob_names[1]: float(az0s[1])}
        self.mob_in = {
            m: _ring_point(self.center_xy, self.r_orb, self.mob_az0[m], self.z_orb)
            for m in self.mob_names
        }
        self.mob_az1 = {
            m: self.mob_az0[m] + self.orbit_sign * self.arc_deg
            for m in self.mob_names
        }
        self.mob_out = {
            m: _ring_point(self.center_xy, self.r_orb, self.mob_az1[m], self.z_orb)
            for m in self.mob_names
        }
        # Non-crossing outer return: swap end slots on West plateau so inner/outer arcs stay disjoint
        # and pass Y=0.5 east of Drone1's x=-109 station.
        self.mob_return_pos = {
            self.mob_names[0]: self.start_pos[self.mob_names[1]].copy(),
            self.mob_names[1]: self.start_pos[self.mob_names[0]].copy(),
        }
        self.ret_ctrl = {
            self.mob_names[0]: np.array([float(self.center_xy[0] - 2.0), float(self.center_xy[1] - 30.0), self.z_orb], dtype=float),
            self.mob_names[1]: np.array([float(self.center_xy[0] + 4.0), float(self.center_xy[1] - 38.0), self.z_orb], dtype=float),
        }

    def sample(self, t_s: float) -> dict[str, dict[str, Any]]:
        t = float(t_s)
        out: dict[str, dict[str, Any]] = {}

        # Overwatch settles at t=7.0s (vz <= 4.2 m/s), 3.0s before mobile enters ring_idxs (~t=10.0s).
        ow_deploy_s = 5.0
        mob_delay_s = 2.5
        mob_deploy_s = T_DEPLOY - mob_delay_s
        ow_ret_start = ORBIT_END_S + 5.0
        ow_ret_s = RETURN_END_S - ow_ret_start

        for n in self.ow_names:
            yaw_aim = _inward_yaw_deg(self.center_xy, self.ow_pos[n][:2])
            if t <= T_INIT_HOLD:
                p = self.start_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = self.heading_deg, -8.0
            elif t <= T_INIT_HOLD + ow_deploy_s:
                s = (t - T_INIT_HOLD) / ow_deploy_s
                a, da = _min_jerk(s), _min_jerk_dot(s, ow_deploy_s)
                delta = self.ow_pos[n] - self.start_pos[n]
                p = self.start_pos[n] + a * delta
                v = da * delta
                yaw = wrap_deg(self.heading_deg + a * wrap_deg(yaw_aim - self.heading_deg))
                pitch = -8.0 + a * (self.ow_pitch_deg - (-8.0))
            elif t <= ow_ret_start:
                p = self.ow_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = yaw_aim, self.ow_pitch_deg
            elif t <= RETURN_END_S:
                s = (t - ow_ret_start) / ow_ret_s
                a, da = _min_jerk(s), _min_jerk_dot(s, ow_ret_s)
                delta = self.start_pos[n] - self.ow_pos[n]
                p = self.ow_pos[n] + a * delta
                v = da * delta
                yaw = wrap_deg(yaw_aim + a * wrap_deg(self.heading_deg - yaw_aim))
                pitch = self.ow_pitch_deg + a * (-8.0 - self.ow_pitch_deg)
            else:
                p = self.start_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = self.heading_deg, -8.0

            out[n] = {
                "pos_ned_m": p,
                "vel_ned_mps": v,
                "yaw_deg": float(yaw),
                "cam_pitch_deg": float(pitch),
                "cam_yaw_deg": float(yaw),
            }

        for m in self.mob_names:
            yaw_in = _inward_yaw_deg(self.center_xy, self.mob_in[m][:2])
            yaw_out = _inward_yaw_deg(self.center_xy, self.mob_out[m][:2])
            if t <= T_INIT_HOLD + mob_delay_s:
                p = self.start_pos[m].copy()
                v = np.zeros(3, dtype=float)
                yaw = self.heading_deg
            elif t <= DEPLOY_END_S:
                s = (t - (T_INIT_HOLD + mob_delay_s)) / mob_deploy_s
                a, da = _min_jerk(s), _min_jerk_dot(s, mob_deploy_s)
                delta = self.mob_in[m] - self.start_pos[m]
                p = self.start_pos[m] + a * delta
                v = da * delta
                yaw = wrap_deg(self.heading_deg + a * wrap_deg(yaw_in - self.heading_deg))
            elif t <= ORBIT_END_S:
                s = (t - DEPLOY_END_S) / T_ORBIT
                a, da = _min_jerk(s), _min_jerk_dot(s, T_ORBIT)
                az_deg = self.mob_az0[m] + self.orbit_sign * self.arc_deg * a
                az_rad = math.radians(az_deg)
                d_az_dt = math.radians(self.orbit_sign * self.arc_deg * da)
                p = _ring_point(self.center_xy, self.r_orb, az_deg, self.z_orb)
                v = np.array([
                    -self.r_orb * math.sin(az_rad) * d_az_dt,
                    self.r_orb * math.cos(az_rad) * d_az_dt,
                    0.0,
                ], dtype=float)
                yaw = _inward_yaw_deg(self.center_xy, p[:2])
            elif t <= RETURN_END_S:
                s = (t - ORBIT_END_S) / T_RETURN
                a, da = _min_jerk(s), _min_jerk_dot(s, T_RETURN)
                p, dp_da = _quad_bezier(self.mob_out[m], self.ret_ctrl[m], self.mob_return_pos[m], a)
                v = dp_da * da
                yaw = wrap_deg(yaw_out + a * wrap_deg(self.heading_deg - yaw_out))
            else:
                p = self.mob_return_pos[m].copy()
                v = np.zeros(3, dtype=float)
                yaw = self.heading_deg

            out[m] = {
                "pos_ned_m": p,
                "vel_ned_mps": v,
                "yaw_deg": float(yaw),
                "cam_pitch_deg": -10.0,
                "cam_yaw_deg": float(yaw),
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
                        "cam_pos_ned_m": ref[n]["pos_ned_m"].tolist(),
                        "cam_rot_deg": [float(ref[n]["cam_pitch_deg"]), float(ref[n]["cam_yaw_deg"]), 0.0],
                    }
                    for n in NAMES
                },
            })
        return {"variant_id": self.spec["variant_id"], "frames": frames}
