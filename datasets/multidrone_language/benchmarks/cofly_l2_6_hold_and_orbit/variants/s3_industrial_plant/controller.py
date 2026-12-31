"""Smooth hold-and-orbit trajectory planner for L2-6 S3 (industrial_plant / Map_ChemicalPlant_1)."""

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


# Phase timings (total = 57.5 s; T_ORBIT=20s avoids ring drift; ow descends after mobile lands)
T_INIT_HOLD = 2.0
T_DEPLOY = 9.0
T_ORBIT = 20.0
T_RETURN = 21.0
T_FINAL_HOLD = 5.5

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


def _smooth_ramp(s: float, duration: float, f: float = 0.25) -> tuple[float, float]:
    """C2 quintic-blended trapezoidal progress a(s) in [0, 1] and da/dt for gentler peak cruise speed."""
    u_s = min(1.0, max(0.0, float(s)))
    c = 1.0 / (1.0 - f)
    if u_s <= 0.0 or duration <= 1e-6:
        return 0.0, 0.0
    if u_s >= 1.0:
        return 1.0, 0.0
    if u_s < f:
        u = u_s / f
        a = c * f * (2.5 * u ** 4 - 3.0 * u ** 5 + u ** 6)
        da_ds = c * (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)
    elif u_s <= 1.0 - f:
        a = 0.5 * c * f + c * (u_s - f)
        da_ds = c
    else:
        u = (1.0 - u_s) / f
        a = 1.0 - c * f * (2.5 * u ** 4 - 3.0 * u ** 5 + u ** 6)
        da_ds = c * (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)
    return a, da_ds / duration


def _ring_point(center_xy: np.ndarray, radius_m: float, az_deg: float, z_ned_m: float) -> np.ndarray:
    r = math.radians(az_deg)
    return np.array([float(center_xy[0] + radius_m * math.cos(r)), float(center_xy[1] + radius_m * math.sin(r)), float(z_ned_m)], dtype=float)


def _inward_yaw_deg(center_xy: np.ndarray, pos_xy: np.ndarray) -> float:
    return wrap_deg(math.degrees(math.atan2(center_xy[1] - pos_xy[1], center_xy[0] - pos_xy[0])))


class HoldAndOrbitPlanner:
    """C2 planner: outer pair ascends south overwatch while inner pair orbits plant tower CCW."""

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
        self.city_route = self.spec["backend"] == "airsim"
        self.ow_pitch_deg = float(orb["overwatch_cam_pitch_deg"])
        self.initial_pitch_deg = float(self.spec["parameters"].get("initial_cam_pitch_deg", -10.0))
        self.deploy_duration = float(orb.get("deploy_duration_s", T_DEPLOY))
        self.orbit_duration = float(orb.get("orbit_duration_s", T_ORBIT))
        self.inspection_hold = float(orb.get("inspection_hold_s", 0.0))
        self.return_duration = float(orb.get("return_duration_s", T_RETURN))
        self.deploy_end = T_INIT_HOLD + self.deploy_duration
        self.inspection_start = self.deploy_end + self.orbit_duration / 2
        self.inspection_end = self.inspection_start + self.inspection_hold
        self.orbit_end = self.deploy_end + self.orbit_duration + self.inspection_hold
        self.return_end = self.orbit_end + self.return_duration
        self.total_duration = self.return_end + T_FINAL_HOLD

        spawns = self.spec["initial_state"]["spawn_positions_ned_m"]
        self.start_pos = {n: np.asarray(spawns[n], dtype=float) for n in NAMES}

        self.ow_names = ("Drone1", "Drone4")
        self.mob_names = ("Drone2", "Drone3")

        ow_lats = list(orb["overwatch_lateral_offsets_m"])
        heading_rad = math.radians(self.heading_deg)
        forward = np.array([math.cos(heading_rad), math.sin(heading_rad)])
        right = np.array([-forward[1], forward[0]])
        ow_center = self.center_xy + orb["overwatch_x_offset_m"] * forward
        self.ow_pos = {
            name: np.array([*(ow_center + gap * right), self.z_ow])
            for name, gap in zip(self.ow_names, ow_lats)
        }

        az0s = list(orb["mobile_start_azimuths_deg"])
        self.mob_az0 = {self.mob_names[0]: float(az0s[0]), self.mob_names[1]: float(az0s[1])}
        self.mob_in = {
            m: _ring_point(self.center_xy, self.r_orb, self.mob_az0[m], self.z_orb)
            for m in self.mob_names
        }
        self.mob_az1 = {m: self.mob_az0[m] + self.orbit_sign * self.arc_deg for m in self.mob_names}
        self.mob_out = {
            m: _ring_point(self.center_xy, self.r_orb, self.mob_az1[m], self.z_orb)
            for m in self.mob_names
        }
        self.mob_return_pos = {
            self.mob_names[0]: self.start_pos[self.mob_names[0]].copy(),
            self.mob_names[1]: self.start_pos[self.mob_names[1]].copy(),
        }
        self.ret_bump = {self.mob_names[0]: 3.0, self.mob_names[1]: 0.5}
        self.ret_r1 = {
            m: float(np.linalg.norm(self.mob_return_pos[m][:2] - self.center_xy))
            for m in self.mob_names
        }
        self.ret_az1 = {
            m: float(self.mob_az1[m] + wrap_deg(math.degrees(math.atan2(
                self.mob_return_pos[m][1] - self.center_xy[1],
                self.mob_return_pos[m][0] - self.center_xy[0],
            )) - self.mob_az1[m]))
            for m in self.mob_names
        }

    def sample(self, t_s: float) -> dict[str, dict[str, Any]]:
        t = float(t_s)
        out: dict[str, dict[str, Any]] = {}

        ow_ret_s = float(self.spec["orbit"].get("overwatch_return_duration_s", 5.0))
        ow_ret_start = self.return_end - (ow_ret_s - 2.0)
        ow_deploy_s = float(self.spec["orbit"].get("overwatch_deploy_duration_s", self.deploy_duration - 4.0))
        mob_delay_s = float(self.spec["orbit"].get("mobile_deploy_delay_s", 3.5))
        mob_deploy_s = self.deploy_duration - mob_delay_s

        for n in self.ow_names:
            yaw_aim = _inward_yaw_deg(self.center_xy, self.ow_pos[n][:2])
            if t <= T_INIT_HOLD:
                p = self.start_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = self.heading_deg, self.initial_pitch_deg
            elif t <= T_INIT_HOLD + ow_deploy_s:
                s = (t - T_INIT_HOLD) / ow_deploy_s
                a, da = _min_jerk(s), _min_jerk_dot(s, ow_deploy_s)
                delta = self.ow_pos[n] - self.start_pos[n]
                p = self.start_pos[n] + a * delta
                v = da * delta
                yaw = wrap_deg(self.heading_deg + a * wrap_deg(yaw_aim - self.heading_deg))
                pitch = self.initial_pitch_deg + a * (self.ow_pitch_deg - self.initial_pitch_deg)
            elif t <= ow_ret_start:
                p = self.ow_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = yaw_aim, self.ow_pitch_deg
            elif t <= ow_ret_start + ow_ret_s:
                s = (t - ow_ret_start) / ow_ret_s
                a, da = _min_jerk(s), _min_jerk_dot(s, ow_ret_s)
                delta = self.start_pos[n] - self.ow_pos[n]
                p = self.ow_pos[n] + a * delta
                v = da * delta
                yaw = wrap_deg(yaw_aim + a * wrap_deg(self.heading_deg - yaw_aim))
                pitch = self.ow_pitch_deg + a * (self.initial_pitch_deg - self.ow_pitch_deg)
            else:
                p = self.start_pos[n].copy()
                v = np.zeros(3, dtype=float)
                yaw, pitch = self.heading_deg, self.initial_pitch_deg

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
            elif t <= self.deploy_end:
                s = (t - (T_INIT_HOLD + mob_delay_s)) / mob_deploy_s
                a, da = _min_jerk(s), _min_jerk_dot(s, mob_deploy_s)
                delta = self.mob_in[m] - self.start_pos[m]
                if self.city_route:
                    start_r = self.ret_r1[m]
                    start_az = self.ret_az1[m]
                    delta_az = wrap_deg(self.mob_az0[m] - start_az)
                    az = math.radians(start_az + delta_az * _min_jerk(s / 0.68))
                    daz = math.radians(delta_az) * _min_jerk_dot(s / 0.68, 0.68 * mob_deploy_s)
                    radial_progress = (s - 0.62) / 0.38
                    r = start_r + (self.r_orb - start_r) * _min_jerk(radial_progress)
                    dr = (self.r_orb - start_r) * _min_jerk_dot(radial_progress, 0.38 * mob_deploy_s)
                    p = np.array([self.center_xy[0] + r * math.cos(az), self.center_xy[1] + r * math.sin(az), self.z_orb])
                    v = np.array([dr * math.cos(az) - r * math.sin(az) * daz, dr * math.sin(az) + r * math.cos(az) * daz, 0.0])
                else:
                    p = self.start_pos[m] + a * delta
                    v = da * delta
                yaw = wrap_deg(self.heading_deg + a * wrap_deg(yaw_in - self.heading_deg))
            elif t <= self.orbit_end:
                if self.inspection_hold:
                    segment = self.orbit_duration / 2
                    start = self.inspection_end if t > self.inspection_end else self.deploy_end
                    base = 0.5 if t > self.inspection_end else 0.0
                    s = (t - start) / segment
                    a = base + 0.5 * _min_jerk(s)
                    da = 0.5 * _min_jerk_dot(s, segment)
                else:
                    s = (t - self.deploy_end) / self.orbit_duration
                    a, da = _min_jerk(s), _min_jerk_dot(s, self.orbit_duration)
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
            elif t <= self.return_end:
                s = (t - self.orbit_end) / self.return_duration
                # First 10% of T_RETURN steps radially/vertically out of ring_idxs before CW az reversal begins.
                s_az = max(0.0, (s - 0.10) / 0.90)
                a_az, da_az = _smooth_ramp(s_az, self.return_duration * 0.90)
                a_r, da_r = _smooth_ramp(s, self.return_duration)
                r0, r1 = self.r_orb, self.ret_r1[m]
                bump = self.ret_bump[m]
                # Step outward +3m quickly in early return so ring_idxs terminates before CW sweep.
                r = (1.0 - a_r) * r0 + a_r * r1 + bump * math.sin(math.pi * a_r) + 3.0 * math.sin(math.pi * min(1.0, s / 0.5))
                dr_r_da = (r1 - r0) + bump * math.pi * math.cos(math.pi * a_r)
                dr_extra_dt = (3.0 * math.pi * math.cos(math.pi * min(1.0, s / 0.5)) / (0.5 * self.return_duration)) if s < 0.5 else 0.0
                dr_dt = dr_r_da * da_r + dr_extra_dt
                az0_r, az1_r = self.mob_az1[m], self.ret_az1[m]
                az = math.radians(az0_r + a_az * (az1_r - az0_r))
                daz_dt = math.radians(az1_r - az0_r) * da_az
                z = self.z_orb - 2.5 * math.sin(math.pi * a_r)
                dz_dt = -2.5 * math.pi * math.cos(math.pi * a_r) * da_r
                if self.city_route:
                    radial_u = s / 0.09
                    early_rise = 3.0
                    r = r0 + early_rise * _min_jerk(radial_u) + (r1 - r0 - early_rise) * a_r
                    dr_dt = early_rise * _min_jerk_dot(radial_u, 0.09 * self.return_duration) + (r1 - r0 - early_rise) * da_r
                    z, dz_dt = self.z_orb, 0.0
                p = np.array([self.center_xy[0] + r * math.cos(az), self.center_xy[1] + r * math.sin(az), z], dtype=float)
                v = np.array([
                    dr_dt * math.cos(az) - r * math.sin(az) * daz_dt,
                    dr_dt * math.sin(az) + r * math.cos(az) * daz_dt,
                    dz_dt,
                ], dtype=float)
                yaw = wrap_deg(yaw_out + a_az * wrap_deg(self.heading_deg - yaw_out))
            else:
                p = self.mob_return_pos[m].copy()
                v = np.zeros(3, dtype=float)
                yaw = self.heading_deg

            out[m] = {
                "pos_ned_m": p,
                "vel_ned_mps": v,
                "yaw_deg": float(yaw),
                "cam_pitch_deg": self.initial_pitch_deg if t <= T_INIT_HOLD + mob_delay_s else -8.0,
                "cam_yaw_deg": float(yaw),
            }

        return out

    def build_synthetic_trajectory(self, hz: float = 20.0) -> dict[str, Any]:
        dt = 1.0 / hz
        n_steps = int(round(self.total_duration * hz)) + 1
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
                        "hit": False,
                    }
                    for n in NAMES
                },
            })
        return {"variant_id": self.spec["variant_id"], "frames": frames}
