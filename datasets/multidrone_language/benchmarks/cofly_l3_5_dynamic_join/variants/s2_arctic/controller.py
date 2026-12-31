"""UnrealZoo dynamic join & workload-rebalance planner, BP_Drone tracker, 3D prop spawner, and 1080p HUD for CoFly-S L3-5 S2 (Arctic)."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    orbit_point_ned,
    wrap_deg,
    yaw_quat,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"

T_INIT_HOLD = 0.50
T_SETTLE = 1.40
T_ORBIT_RAMP = 2.00
T_RALLY_HOLD = 2.20

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Group A)
    "Drone2": (153, 211, 52),   # Emerald (Group B)
    "Drone3": (102, 209, 255),  # Amber (Reinforce)
}


class DemoVideoWriter:
    """Encode 1920x1080 H.264 MP4 with +faststart and monotonic simulation PTS."""

    def __init__(self, path, *, width=DEMO_W, height=DEMO_H, nominal_hz=HZ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(self.path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=nominal_hz)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.time_base = Fraction(1, 1_000_000)
        self.stream.codec_context.time_base = Fraction(1, 1_000_000)
        self.stream.options = {
            "crf": "24", "preset": "fast", "threads": "2", "bf": "0",
            "maxrate": "1600k", "bufsize": "3200k",
        }
        self.width = width
        self.height = height
        self.last_pts = None
        self.count = 0
        self.closed = False

    def add_bgr(self, bgr_img, stamp_ns, zero_ns):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pts = round((stamp_ns - zero_ns) / 1000)
        if self.last_pts is not None and pts <= self.last_pts:
            raise RuntimeError("Simulation timestamp repeated or went backward")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = pts
        frame.time_base = Fraction(1, 1_000_000)
        for pkt in self.stream.encode(frame):
            self.container.mux(pkt)
        self.last_pts = pts
        self.count += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for pkt in self.stream.encode():
                self.container.mux(pkt)
        finally:
            self.container.close()


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_deriv(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return 30.0 * u * u * (1.0 - 2.0 * u + u * u)


def _min_jerk_integral(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def orbit_arc_progress(s: float, dur: float, target_arc_deg: float, ramp: float = T_ORBIT_RAMP) -> float:
    """C2 smooth angular progress from 0 to `target_arc_deg` over [0, dur]."""
    if s <= 0.0:
        return 0.0
    if s >= dur:
        return target_arc_deg
    r = min(ramp, 0.45 * dur)
    t_const = dur - 2.0 * r
    omega = target_arc_deg / (t_const + r)
    if s < r:
        return omega * r * _min_jerk_integral(s / r)
    if s <= r + t_const:
        return omega * (0.5 * r + (s - r))
    rem = dur - s
    return target_arc_deg - omega * r * _min_jerk_integral(rem / r)


def orbit_arc_rate(s: float, dur: float, target_arc_deg: float, ramp: float = T_ORBIT_RAMP) -> float:
    """Angular speed deg/s matching `orbit_arc_progress`."""
    if s <= 0.0 or s >= dur:
        return 0.0
    r = min(ramp, 0.45 * dur)
    t_const = dur - 2.0 * r
    omega = target_arc_deg / (t_const + r)
    if s < r:
        return omega * _min_jerk(s / r)
    if s <= r + t_const:
        return omega
    return omega * _min_jerk((dur - s) / r)


def _polyline_length(pts: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def _sample_polyline(pts: list[list[float]], s_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Sample position and unit tangent direction along polyline at arc-length fraction `s_frac`."""
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return np.array(pts[0], dtype=float), np.zeros(3, dtype=float)
    lens = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return np.array(pts[-1], dtype=float), np.zeros(3, dtype=float)
    target_d = s_frac * total
    acc = 0.0
    for idx, seg_len in enumerate(lens):
        if acc + seg_len >= target_d or idx == len(lens) - 1:
            local_u = (target_d - acc) / max(1e-9, seg_len)
            p0 = np.array(pts[idx], dtype=float)
            p1 = np.array(pts[idx + 1], dtype=float)
            tangent = (p1 - p0) / max(1e-9, seg_len)
            return p0 + min(1.0, max(0.0, local_u)) * (p1 - p0), tangent * total
        acc += seg_len
    return np.array(pts[-1], dtype=float), np.zeros(3, dtype=float)


def _transit_duration(dist_m: float, speed_mps: float = 4.6) -> float:
    return max(2.8, round(dist_m / speed_mps + 1.0, 2))


def _transit_waypoints(p_start: list[float], p_end: list[float], via: list[list[float]] | None = None) -> list[list[float]]:
    pts = [list(p_start)]
    if via:
        pts.extend([list(v) for v in via])
    pts.append(list(p_end))
    return pts


def _append_transit_and_orbit(
    segs: list[dict],
    t_cur: float,
    p_cur: list[float],
    yaw_cur: float,
    tspec: dict,
    *,
    via: list[list[float]] | None = None,
    orbit_dur: float = 11.0,
    transit_speed_mps: float = 5.0,
) -> tuple[float, list[float], float]:
    tid = tspec["target_id"]
    t2d = tspec["center_2d_ned_m"]
    r_orb = float(tspec["orbit_radius_m"])
    start_az = float(tspec["start_az_ned_deg"])
    pre_entry = orbit_point_ned(t2d, r_orb + 4.5, start_az, float(tspec["orbit_z_ned_m"]))
    via_all = list(via) if via else []
    via_all.append(pre_entry)
    p_start = list(tspec["start_point_ned_m"])
    y_start = wrap_deg(inward_yaw_deg(t2d, p_start[:2]))
    pts = _transit_waypoints(p_cur, p_start, via=via_all)
    t_transit = _transit_duration(_polyline_length(pts), speed_mps=transit_speed_mps)

    segs.append({
        "kind": "transit",
        "t0": t_cur,
        "t1": t_cur + t_transit,
        "waypoints": pts,
        "yaw0": yaw_cur,
        "yaw1": y_start,
        "target_id": tid,
        "label": f"TRANSIT -> {tid}",
    })
    t_cur += t_transit

    segs.append({
        "kind": "settle",
        "t0": t_cur,
        "t1": t_cur + T_SETTLE,
        "p0": list(p_start),
        "p1": list(p_start),
        "yaw0": y_start,
        "yaw1": y_start,
        "target_id": tid,
        "label": f"ARRIVED {tid} START",
    })
    t_cur += T_SETTLE

    dir_sign = 1.0 if tspec.get("direction", "clockwise") == "clockwise" else -1.0
    start_az = float(tspec["start_az_ned_deg"])
    target_arc = float(tspec["target_arc_deg"])
    end_az = start_az + dir_sign * target_arc
    p_end = orbit_point_ned(t2d, float(tspec["orbit_radius_m"]), end_az, float(tspec["orbit_z_ned_m"]))
    y_end = wrap_deg(inward_yaw_deg(t2d, p_end[:2]))

    segs.append({
        "kind": "orbit",
        "t0": t_cur,
        "t1": t_cur + orbit_dur,
        "target_2d": list(t2d),
        "radius_m": float(tspec["orbit_radius_m"]),
        "z_ned_m": float(tspec["orbit_z_ned_m"]),
        "start_az_deg": start_az,
        "target_arc_deg": target_arc,
        "dir_sign": dir_sign,
        "target_id": tid,
        "label": f"ORBIT {tid}",
    })
    t_cur += orbit_dur
    return t_cur, p_end, y_end


def _compute_progress_snapshot(
    spec: dict,
    done_times: dict[str, float],
    active_intervals: dict[str, tuple[float, float]],
    t_query: float,
    *,
    excluded: set[str] | None = None,
) -> dict[str, dict]:
    excluded = excluded or set()
    snap = {}
    for gname, tids in spec["initial_assignments"].items():
        completed, in_prog, unstarted, taken = [], [], [], []
        for tid in tids:
            if tid in excluded:
                taken.append(tid)
                continue
            dt = done_times.get(tid)
            a0, a1 = active_intervals.get(tid, (1e9, -1.0))
            if dt is not None and dt <= t_query + 1e-6:
                completed.append(tid)
            elif a0 <= t_query + 1e-6 < a1:
                in_prog.append(tid)
            else:
                unstarted.append(tid)
        snap[gname] = {
            "assigned": list(tids),
            "completed": completed,
            "in_progress": in_prog,
            "unstarted": unstarted,
            "taken_earlier": taken,
            "remaining_count": len(in_prog) + len(unstarted),
        }
    return snap


def build_dynamic_join_schedule(spec: dict) -> dict:
    """Build synchronized dynamic-join flight schedule and structured join/handoff events."""
    targets = spec["targets"]
    agents = spec["agents"]
    inb = spec["inbound_corridor"]
    rally_slots = spec["rally_zone"]["slots"]
    hints = spec["schedule_hints"]

    # 1. Drone1 (Group A): T1 -> pre-rally hold
    d1_p0 = list(agents["Drone1"]["start"]["world_ned_m"])
    d1_y0 = float(agents["Drone1"]["start"]["yaw_deg"])
    d1_segs = [{
        "kind": "hold", "t0": 0.0, "t1": T_INIT_HOLD,
        "p0": d1_p0, "p1": d1_p0, "yaw0": d1_y0, "yaw1": d1_y0,
        "target_id": None, "label": "STAGING HOLD",
    }]
    t1_done, p1_end, y1_end = _append_transit_and_orbit(
        d1_segs, T_INIT_HOLD, d1_p0, d1_y0, targets["T1"],
        orbit_dur=float(hints["t_orbit_t1_s"]), transit_speed_mps=4.8,
    )
    t1_start_orbit = d1_segs[-1]["t0"]

    pre_rally_d1 = list(hints["d1_pre_rally"])
    d1_pre_pts = _transit_waypoints(p1_end, pre_rally_d1, via=hints.get("d1_via") or None)
    t_d1_pre = _transit_duration(_polyline_length(d1_pre_pts), speed_mps=5.2)
    r1 = list(rally_slots["Drone1"]["world_ned_m"])
    ry1 = float(rally_slots["Drone1"]["yaw_deg"])
    d1_segs.append({
        "kind": "transit", "t0": t1_done, "t1": t1_done + t_d1_pre,
        "waypoints": d1_pre_pts, "yaw0": y1_end, "yaw1": ry1,
        "target_id": None, "label": "TRANSIT -> PRE-RALLY",
    })
    d1_ready_t = t1_done + t_d1_pre

    # 2. Drone2 (Group B): T2 -> T3 -> pre-rally hold
    d2_p0 = list(agents["Drone2"]["start"]["world_ned_m"])
    d2_y0 = float(agents["Drone2"]["start"]["yaw_deg"])
    d2_segs = [{
        "kind": "hold", "t0": 0.0, "t1": T_INIT_HOLD,
        "p0": d2_p0, "p1": d2_p0, "yaw0": d2_y0, "yaw1": d2_y0,
        "target_id": None, "label": "STAGING HOLD",
    }]
    t2_done, p2_end, y2_end = _append_transit_and_orbit(
        d2_segs, T_INIT_HOLD, d2_p0, d2_y0, targets["T2"],
        orbit_dur=float(hints["t_orbit_t2_s"]), transit_speed_mps=4.8,
    )
    t2_start_orbit = d2_segs[-1]["t0"]

    t3_done, p3_end, y3_end = _append_transit_and_orbit(
        d2_segs, t2_done, p2_end, y2_end, targets["T3"],
        via=hints.get("d2_via_t3") or None,
        orbit_dur=float(hints["t_orbit_t3_s"]), transit_speed_mps=4.6,
    )
    t3_start_orbit = d2_segs[-1]["t0"]

    pre_rally_d2 = list(hints["d2_pre_rally"])
    d2_pre_pts = _transit_waypoints(p3_end, pre_rally_d2, via=hints.get("d2_via_pre") or None)
    t_d2_pre = _transit_duration(_polyline_length(d2_pre_pts), speed_mps=5.0)
    r2 = list(rally_slots["Drone2"]["world_ned_m"])
    ry2 = float(rally_slots["Drone2"]["yaw_deg"])
    d2_segs.append({
        "kind": "transit", "t0": t3_done, "t1": t3_done + t_d2_pre,
        "waypoints": d2_pre_pts, "yaw0": y3_end, "yaw1": ry2,
        "target_id": None, "label": "TRANSIT -> PRE-RALLY",
    })
    d2_ready_t = t3_done + t_d2_pre

    # 3. Drone3 (Reinforce): outside corridor -> join -> handoff_1 -> handoff_2
    d3_p0 = list(agents["Drone3"]["start"]["world_ned_m"])
    d3_y0 = float(agents["Drone3"]["start"]["yaw_deg"])
    join_pt = list(inb["join_checkpoint_ned_m"])
    t_chold = float(hints["t_corridor_hold_s"])
    t_inb = float(hints["t_inbound_approach_s"])
    d3_segs = [
        {
            "kind": "hold", "t0": 0.0, "t1": t_chold,
            "p0": d3_p0, "p1": d3_p0, "yaw0": d3_y0, "yaw1": d3_y0,
            "target_id": None, "label": "CORRIDOR STANDBY",
        },
        {
            "kind": "transit", "t0": t_chold, "t1": t_chold + t_inb,
            "waypoints": [d3_p0, join_pt], "yaw0": d3_y0, "yaw1": 0.0,
            "target_id": None, "label": "INBOUND APPROACH",
        },
    ]
    t_join = round(t_chold + t_inb, 2)

    done_times_base = {"T1": t1_done, "T2": t2_done, "T3": t3_done}
    active_intervals_base = {
        "T1": (t1_start_orbit, t1_done),
        "T2": (t2_start_orbit, t2_done),
        "T3": (t3_start_orbit, t3_done),
    }
    snap1 = _compute_progress_snapshot(spec, done_times_base, active_intervals_base, t_join)
    h1_target = hints["handoff_1_target"]
    join_event = {
        "event": "join_event",
        "drone": "Drone3",
        "frame": round(t_join * HZ),
        "t_s": t_join,
        "position_world_ned_m": join_pt,
        "approach_corridor_cleared": True,
        "active_orbits_at_join": {"GroupA": "T1", "GroupB": "T2"},
    }
    handoff_1 = {
        "event": "handoff_1",
        "handoff_index": 1,
        "drone": "Drone3",
        "frame": round(t_join * HZ),
        "t_s": t_join,
        "assigned_target": h1_target,
        "progress_check": snap1,
    }

    h1_done, ph1_end, yh1_end = _append_transit_and_orbit(
        d3_segs, t_join, join_pt, 0.0, targets[h1_target],
        via=hints.get("d3_via_h1") or None,
        orbit_dur=float(hints["t_orbit_reinf_s"]), transit_speed_mps=5.5,
    )
    h1_start_orbit = d3_segs[-1]["t0"]

    def _orbit_120_done_t(seg_orbit: dict) -> float:
        t0_o, t1_o = seg_orbit["t0"], seg_orbit["t1"]
        dur_o = t1_o - t0_o
        min_a = float(targets[seg_orbit["target_id"]].get("min_orbit_angle_deg", 120.0))
        for k in range(1, 500):
            s = dur_o * k / 500.0
            if orbit_arc_progress(s, dur_o, seg_orbit["target_arc_deg"]) >= min_a:
                return t0_o + s
        return t1_o

    t_h2 = round(h1_done, 2)
    done_times_h2 = {
        "T1": _orbit_120_done_t(d1_segs[3]),
        "T2": _orbit_120_done_t(d2_segs[3]),
        "T3": _orbit_120_done_t(d2_segs[6]),
        h1_target: _orbit_120_done_t(d3_segs[-1]),
    }
    active_intervals_h2 = {
        "T1": (t1_start_orbit, done_times_h2["T1"]),
        "T2": (t2_start_orbit, done_times_h2["T2"]),
        "T3": (t3_start_orbit, done_times_h2["T3"]),
        h1_target: (h1_start_orbit, done_times_h2[h1_target]),
    }
    snap2 = _compute_progress_snapshot(spec, done_times_h2, active_intervals_h2, t_h2, excluded={h1_target})
    selected_group = max(snap2.keys(), key=lambda g: snap2[g]["remaining_count"])
    h2_target = hints.get("handoff_2_target") or snap2[selected_group]["unstarted"][0]
    handoff_2 = {
        "event": "handoff_2",
        "handoff_index": 2,
        "drone": "Drone3",
        "frame": round(t_h2 * HZ),
        "t_s": t_h2,
        "selected_group": selected_group,
        "assigned_target": h2_target,
        "progress_check": snap2,
    }

    h2_done, ph2_end, yh2_end = _append_transit_and_orbit(
        d3_segs, h1_done, ph1_end, yh1_end, targets[h2_target],
        via=hints.get("d3_via_h2") or None,
        orbit_dur=float(hints["t_orbit_reinf_s"]), transit_speed_mps=3.0,
    )

    # 4. Converge to 3-drone rally abreast formation
    all_towers_done_t = max(t1_done, t3_done, h1_done, h2_done)
    if d1_ready_t < all_towers_done_t:
        d1_segs.append({
            "kind": "hold", "t0": d1_ready_t, "t1": all_towers_done_t,
            "p0": pre_rally_d1, "p1": pre_rally_d1, "yaw0": ry1, "yaw1": ry1,
            "target_id": None, "label": "WAIT FOR ALL TOWERS",
        })
        d1_ready_t = all_towers_done_t
    if d2_ready_t < all_towers_done_t:
        d2_segs.append({
            "kind": "hold", "t0": d2_ready_t, "t1": all_towers_done_t,
            "p0": pre_rally_d2, "p1": pre_rally_d2, "yaw0": ry2, "yaw1": ry2,
            "target_id": None, "label": "WAIT FOR ALL TOWERS",
        })
        d2_ready_t = all_towers_done_t

    r3 = list(rally_slots["Drone3"]["world_ned_m"])
    ry3 = float(rally_slots["Drone3"]["yaw_deg"])
    d3_rally_path = _transit_waypoints(ph2_end, r3, via=hints.get("d3_via_rally"))
    t_r3 = _transit_duration(_polyline_length(d3_rally_path), speed_mps=4.8)
    rally_arrive_t = round(max(d1_ready_t + 3.8, d2_ready_t + 3.8, h2_done + t_r3), 2)

    d1_segs.append({
        "kind": "transit", "t0": d1_ready_t, "t1": rally_arrive_t,
        "waypoints": [pre_rally_d1, r1], "yaw0": ry1, "yaw1": ry1,
        "target_id": None, "label": "CONVERGE -> RALLY",
    })
    d2_segs.append({
        "kind": "transit", "t0": d2_ready_t, "t1": rally_arrive_t,
        "waypoints": [pre_rally_d2, r2], "yaw0": ry2, "yaw1": ry2,
        "target_id": None, "label": "CONVERGE -> RALLY",
    })
    d3_segs.append({
        "kind": "transit", "t0": h2_done, "t1": rally_arrive_t,
        "waypoints": d3_rally_path, "yaw0": yh2_end, "yaw1": ry3,
        "target_id": None, "label": "CONVERGE -> RALLY",
    })

    total_duration = round(rally_arrive_t + T_RALLY_HOLD, 2)
    for segs, rp, ry in ((d1_segs, r1, ry1), (d2_segs, r2, ry2), (d3_segs, r3, ry3)):
        segs.append({
            "kind": "hold", "t0": rally_arrive_t, "t1": total_duration,
            "p0": rp, "p1": rp, "yaw0": ry, "yaw1": ry,
            "target_id": None, "label": "3-DRONE RALLY HOLD",
        })

    return {
        "total_duration_s": total_duration,
        "all_towers_done_t_s": all_towers_done_t,
        "rally_arrive_t_s": rally_arrive_t,
        "join_event": join_event,
        "handoff_events": [handoff_1, handoff_2],
        "assignments": {
            "Drone1": ["T1"],
            "Drone2": ["T2", "T3"],
            "Drone3": [h1_target, h2_target],
        },
        "schedules": {
            "Drone1": d1_segs,
            "Drone2": d2_segs,
            "Drone3": d3_segs,
        },
    }


def reference_pose(plan: dict, name: str, t: float) -> tuple[np.ndarray, float, dict]:
    """Return 3D position, yaw (deg), and segment metadata for drone `name` at time `t`."""
    segs = plan["schedules"][name]
    seg = segs[-1]
    for s in segs:
        if t <= s["t1"] + 1e-9:
            seg = s
            break
    dur = max(1e-6, seg["t1"] - seg["t0"])
    u = min(1.0, max(0.0, (t - seg["t0"]) / dur))

    if seg["kind"] in ("hold", "settle"):
        return np.array(seg["p0"], dtype=float), float(seg["yaw0"]), seg
    if seg["kind"] == "transit":
        b = _min_jerk(u)
        pos, _ = _sample_polyline(seg["waypoints"], b)
        b_yaw = _min_jerk(min(1.0, u / 0.65))
        dyaw = wrap_deg(seg["yaw1"] - seg["yaw0"])
        return pos, wrap_deg(seg["yaw0"] + b_yaw * dyaw), seg

    prog = orbit_arc_progress(t - seg["t0"], dur, seg["target_arc_deg"])
    az = seg["start_az_deg"] + seg["dir_sign"] * prog
    pos = orbit_point_ned(seg["target_2d"], seg["radius_m"], az, seg["z_ned_m"])
    yaw = wrap_deg(inward_yaw_deg(seg["target_2d"], pos[:2]))
    return np.array(pos, dtype=float), yaw, seg


def reference_velocity(plan: dict, name: str, t: float, dt: float = 0.05) -> np.ndarray:
    """Finite-difference velocity along smooth C2 trajectory."""
    if t <= 0.0 or t >= plan["rally_arrive_t_s"] + 0.05:
        return np.zeros(3, dtype=float)
    p0, _, _ = reference_pose(plan, name, max(0.0, t - dt))
    p1, _, _ = reference_pose(plan, name, t + dt)
    return (p1 - p0) / (t + dt - max(0.0, t - dt))


def overview_camera_spec(spec: dict) -> dict:
    """Compute world pose and intrinsics for the static overview camera."""
    ov = spec["overview_camera"]
    eye, look = list(ov["eye_ned_m"]), list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
        "pitch_deg": math.degrees(pitch),
        "yaw_deg": math.degrees(yaw),
    }


def simulate_reference_trajectory(spec: dict, plan: dict | None = None, *, dt_s: float = STEP) -> tuple[list[dict], dict, list[dict]]:
    """Synthesize clean synchronized reference trajectory from `plan` for offline verification."""
    plan = plan or build_dynamic_join_schedule(spec)
    names = list(spec["names"])
    cam_cfg = spec["camera_mount"]
    zero_ns = 1_000_000_000
    step_ns = round(dt_s * 1e9)
    n_steps = int(round(plan["total_duration_s"] / dt_s)) + 1

    frames = []
    for i in range(n_steps):
        t = i * dt_s
        stamp = zero_ns + i * step_ns
        agents = {}
        for n in names:
            pos, yaw, _ = reference_pose(plan, n, t)
            vel = reference_velocity(plan, n, t).tolist()
            p_list = pos.tolist()
            agents[n] = {
                "position_world_ned_m": p_list,
                "velocity_world_ned_mps": vel,
                "quaternion_xyzw": yaw_quat(yaw, 0.0),
                "landed_state": 1,
                "collision": False,
                "camera": {
                    "position_world_ned_m": p_list,
                    "quaternion_xyzw": yaw_quat(yaw, float(cam_cfg["pitch_deg"])),
                    "hfov_deg": float(cam_cfg["hfov_deg"]),
                    "size_px": list(cam_cfg["size_px"]),
                    "simulation_timestamp_ns": stamp,
                    "visible_native_targets": list(spec["targets"]),
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
    return frames, plan["join_event"], plan["handoff_events"]


def _spawn_cube(client, name: str, ue_cm: list[float], size_m: list[float], rgb: tuple[int, int, int]) -> None:
    x_cm, y_cm, z_cm = [float(v) for v in ue_cm]
    sx_m, sy_m, sz_m = [float(v) for v in size_m]
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed spawning {name}: {res}")
    client.request(f"vset /object/{name}/scale {sx_m:.3f} {sy_m:.3f} {sz_m:.3f}")
    client.request(f"vset /object/{name}/rotation 0.0 0.0 0.0")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.4 0.5 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_arctic_landmarks(client, spec: dict) -> None:
    """Spawn 3D coastal reef beacon on S_Rock_14 and 4 stepped 3D ice mounds in the Arctic bay."""
    t1 = spec["targets"]["T1"]
    c1 = t1["center_2d_ned_m"]
    gz1 = float(t1["ground_z_ned_m"])
    # Red-white coastal beacon mast atop S_Rock_14 (ground ~ -18.0 m -> UE +1800 cm)
    _spawn_cube(client, "ArcticReef_Base", ned_m_to_ue_cm([c1[0], c1[1], gz1 - 2.2]), [2.4, 2.4, 3.6], (225, 60, 48))
    _spawn_cube(client, "ArcticReef_Band", ned_m_to_ue_cm([c1[0], c1[1], gz1 - 4.4]), [1.8, 1.8, 1.4], (245, 248, 252))
    _spawn_cube(client, "ArcticReef_Top", ned_m_to_ue_cm([c1[0], c1[1], gz1 - 5.6]), [1.6, 1.6, 1.2], (245, 110, 30))

    for tid in ("T2", "T3", "T4", "T5"):
        ts = spec["targets"][tid]
        cx, cy = ts["center_2d_ned_m"]
        gz = float(ts["ground_z_ned_m"])
        _spawn_cube(client, f"{tid}_IceBase", ned_m_to_ue_cm([cx, cy, gz - 0.8]), [5.2, 5.2, 2.0], (165, 215, 242))
        _spawn_cube(client, f"{tid}_IceMid", ned_m_to_ue_cm([cx, cy, gz - 2.3]), [3.6, 3.6, 1.8], (218, 240, 252))
        _spawn_cube(client, f"{tid}_IcePeak", ned_m_to_ue_cm([cx, cy, gz - 3.6]), [1.9, 1.9, 1.4], (45, 185, 225))


def step_wait(client, ticks: int = STEP_TICKS, timeout_s: float = 15.0) -> None:
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.request("vget /action/game/is_paused")
        if str(res).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


def command_drones(client, spec: dict, plan: dict, agents: dict, t_s: float) -> None:
    """Closed-loop feedforward + PD body-frame velocity & yaw tracker driving UnrealZoo BP_Drone_customized."""
    names = list(spec["names"])
    for name in names:
        tgt_now, tgt_yaw, _ = reference_pose(plan, name, t_s)
        tgt_nxt, _, _ = reference_pose(plan, name, t_s + STEP)
        pos_ue = np.array(
            [
                agents[name]["position_world_ned_m"][0] * 100.0,
                agents[name]["position_world_ned_m"][1] * 100.0,
                -agents[name]["position_world_ned_m"][2] * 100.0,
            ],
            dtype=float,
        )
        tgt_now_ue = np.array([tgt_now[0] * 100.0, tgt_now[1] * 100.0, -tgt_now[2] * 100.0], dtype=float)
        tgt_nxt_ue = np.array([tgt_nxt[0] * 100.0, tgt_nxt[1] * 100.0, -tgt_nxt[2] * 100.0], dtype=float)
        vel_ned = agents[name].get("velocity_world_ned_mps", [0.0, 0.0, 0.0])
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        v_cmd_ue = (tgt_nxt_ue - tgt_now_ue) / STEP + 2.2 * (tgt_now_ue - pos_ue) - 0.16 * vel_ue
        cur_yaw = float(agents[name]["yaw_deg"])
        yaw_rad = math.radians(cur_yaw)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap_deg(tgt_yaw - cur_yaw)
        yaw_cmd = max(-1.0, min(1.0, yaw_err / 24.0))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {yaw_cmd:.4f}")


def render_demo_frame(
    images_bgr: dict,
    spec: dict,
    plan: dict,
    agents: dict,
    t_s: float,
    reached_phases: dict,
    sessions: dict,
    *,
    max_concurrency_seen: int,
    hold_s: float,
) -> np.ndarray:
    """Render 1920x1080 composite (Overview + 3 FPV insets + mission HUD)."""
    canvas = cv2.resize(images_bgr["overview"], (DEMO_W, DEMO_H), interpolation=cv2.INTER_AREA)

    tw, th, gap = 360, 202, 16
    y0 = DEMO_H - th - 20
    names = list(spec["names"])
    x_start = DEMO_W - len(names) * (tw + gap) - 8
    for idx, name in enumerate(names):
        thumb = cv2.resize(images_bgr[name], (tw, th), interpolation=cv2.INTER_AREA)
        x0 = x_start + idx * (tw + gap)
        canvas[y0:y0 + th, x0:x0 + tw] = thumb
        col = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (x0, y0), (x0 + tw, y0 + th), col, 3)
        cv2.rectangle(canvas, (x0, y0), (x0 + 165, y0 + 28), (18, 22, 30), -1)
        role_tag = "GroupA" if name == "Drone1" else ("GroupB" if name == "Drone2" else "Reinforce")
        cv2.putText(canvas, f"{name} ({role_tag})", (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)

    panel = canvas[16:172, 16:700].copy()
    cv2.rectangle(canvas, (16, 16), (700, 172), (16, 20, 28), -1)
    cv2.addWeighted(panel, 0.28, canvas[16:172, 16:700], 0.72, 0.0, canvas[16:172, 16:700])
    cv2.rectangle(canvas, (16, 16), (700, 172), (110, 185, 235), 2)

    done_cnt = sum(1 for s in sessions.values() if s["completed"])
    fm = frame_metrics(spec, agents)
    cv2.putText(canvas, f"L3-5 S2 Arctic | Dynamic Join & Rebalance", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 248, 255), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"t={t_s:5.1f}s/{plan['total_duration_s']:4.1f}s  Towers={done_cnt}/5  MaxConc={max_concurrency_seen}  Sep={fm['min_pair_m']:.2f}m  Col=0",
        (30, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (170, 230, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Milestones={len(reached_phases)}/{len(spec['milestone_order'])}  Hold={hold_s:.1f}s/{spec['criteria']['min_rally_hold_s']:.1f}s",
        (30, 118),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (120, 240, 170),
        2,
        cv2.LINE_AA,
    )
    pct = min(1.0, max(0.0, t_s / max(1e-3, plan["total_duration_s"])))
    cv2.rectangle(canvas, (30, 140), (680, 152), (45, 55, 70), -1)
    cv2.rectangle(canvas, (30, 140), (30 + int(650 * pct), 152), (80, 215, 245), -1)
    return canvas
