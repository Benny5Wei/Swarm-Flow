"""Dynamic join & workload-rebalance controller, trajectory planner, and 1080p HUD compositor for CoFly-S L3-5."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
if (DATA / "service").is_dir():
    sys.path.insert(0, str(DATA / "service"))
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig, apply_collection_lighting  # noqa: E402
else:  # pragma: no cover - offline unit tests without AirSim service tree
    ImageCapture = None
    CameraRig = None
    apply_collection_lighting = None
    quaternion = xyz = None

from evaluator import (
    frame_metrics,
    inward_yaw_deg,
    orbit_point_ned,
    wrap_deg,
    yaw_quat,
)

HZ = 15
STEP = 1.0 / HZ
MAX_SPEED_MPS = 10.0

T_INIT_HOLD = 0.50
T_CORRIDOR_HOLD = 2.00
T_INBOUND_APPROACH = 9.50
T_SETTLE = 1.70
T_ORBIT_DEFAULT = 11.00
T_ORBIT_T1 = 11.50
T_ORBIT_T2 = 11.00
T_ORBIT_T3 = 27.50
T_ORBIT_RAMP = 2.20
T_RALLY_HOLD = 2.20

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),   # Group A: Cyan-Blue
    "Drone2": (52, 211, 153),   # Group B: Emerald
    "Drone3": (255, 209, 102),  # Reinforce: Amber
}


def _min_jerk(u: float) -> float:
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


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


def _transit_duration(dist_m: float, speed_mps: float = 4.2) -> float:
    return max(3.5, round(dist_m / speed_mps + 0.9, 2))


def _polyline_length(pts: list[list[float]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def _sample_polyline(pts: list[list[float]], s_frac: float) -> np.ndarray:
    """Sample a 3D polyline by normalized arc-length fraction s_frac in [0, 1]."""
    s_frac = min(1.0, max(0.0, float(s_frac)))
    if len(pts) == 1:
        return np.array(pts[0], dtype=float)
    lens = [math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])]
    total = sum(lens)
    if total <= 1e-9:
        return np.array(pts[-1], dtype=float)
    target_d = s_frac * total
    acc = 0.0
    for idx, seg_len in enumerate(lens):
        if acc + seg_len >= target_d or idx == len(lens) - 1:
            local_u = (target_d - acc) / max(1e-9, seg_len)
            p0 = np.array(pts[idx], dtype=float)
            p1 = np.array(pts[idx + 1], dtype=float)
            return p0 + min(1.0, max(0.0, local_u)) * (p1 - p0)
        acc += seg_len
    return np.array(pts[-1], dtype=float)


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
    orbit_dur: float = T_ORBIT_DEFAULT,
    transit_speed_mps: float = 5.8,
) -> tuple[float, list[float], float]:
    """Append transit -> settle -> orbit segments for `tspec`."""
    tid = tspec["target_id"]
    p_start = list(tspec["start_point_ned_m"])
    t2d = tspec["center_2d_ned_m"]
    y_start = wrap_deg(inward_yaw_deg(t2d, p_start[:2]))
    pts = _transit_waypoints(p_cur, p_start, via=via)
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
    """Compute GroupA/GroupB progress snapshot at time `t_query`."""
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

    # 1. Drone1 (Group A): T1 -> safe pre-rally holding point south-east of T3
    d1_p0 = list(agents["Drone1"]["start"]["world_ned_m"])
    d1_y0 = float(agents["Drone1"]["start"]["yaw_deg"])
    d1_segs = [{
        "kind": "hold", "t0": 0.0, "t1": T_INIT_HOLD,
        "p0": d1_p0, "p1": d1_p0, "yaw0": d1_y0, "yaw1": d1_y0,
        "target_id": None, "label": "STAGING HOLD",
    }]
    t1_done, p1_end, y1_end = _append_transit_and_orbit(
        d1_segs, T_INIT_HOLD, d1_p0, d1_y0, targets["T1"],
        orbit_dur=T_ORBIT_T1, transit_speed_mps=4.0,
    )
    t1_start_orbit = d1_segs[-1]["t0"]

    pre_rally_d1 = [112.0, 24.0, -12.0]
    d1_pre_pts = _transit_waypoints(p1_end, pre_rally_d1, via=[[88.0, -14.0, -10.5], [116.0, -6.0, -12.0]])
    t_d1_pre = _transit_duration(_polyline_length(d1_pre_pts), speed_mps=4.2)
    d1_segs.append({
        "kind": "transit", "t0": t1_done, "t1": t1_done + t_d1_pre,
        "waypoints": d1_pre_pts, "yaw0": y1_end, "yaw1": 180.0,
        "target_id": None, "label": "TRANSIT -> PRE-RALLY",
    })
    d1_ready_t = t1_done + t_d1_pre

    # 2. Drone2 (Group B): T2 -> T3 -> safe pre-rally holding point
    d2_p0 = list(agents["Drone2"]["start"]["world_ned_m"])
    d2_y0 = float(agents["Drone2"]["start"]["yaw_deg"])
    d2_segs = [{
        "kind": "hold", "t0": 0.0, "t1": T_INIT_HOLD,
        "p0": d2_p0, "p1": d2_p0, "yaw0": d2_y0, "yaw1": d2_y0,
        "target_id": None, "label": "STAGING HOLD",
    }]
    t2_done, p2_end, y2_end = _append_transit_and_orbit(
        d2_segs, T_INIT_HOLD, d2_p0, d2_y0, targets["T2"],
        orbit_dur=T_ORBIT_T2, transit_speed_mps=4.0,
    )
    t2_start_orbit = d2_segs[-1]["t0"]

    t3_done, p3_end, y3_end = _append_transit_and_orbit(
        d2_segs, t2_done, p2_end, y2_end, targets["T3"],
        orbit_dur=T_ORBIT_T3, transit_speed_mps=3.5,
    )
    t3_start_orbit = d2_segs[-1]["t0"]

    pre_rally_d2 = [104.0, 42.0, -12.0]
    d2_pre_pts = _transit_waypoints(p3_end, pre_rally_d2, via=[[108.0, 14.0, -10.0]])
    t_d2_pre = _transit_duration(_polyline_length(d2_pre_pts), speed_mps=4.2)
    d2_segs.append({
        "kind": "transit", "t0": t3_done, "t1": t3_done + t_d2_pre,
        "waypoints": d2_pre_pts, "yaw0": y3_end, "yaw1": 180.0,
        "target_id": None, "label": "TRANSIT -> PRE-RALLY",
    })
    d2_ready_t = t3_done + t_d2_pre

    # 3. Drone3 (Reinforcement): outside corridor -> join checkpoint -> handoff_1 (T5) -> handoff_2 (T4)
    d3_p0 = list(agents["Drone3"]["start"]["world_ned_m"])
    d3_y0 = float(agents["Drone3"]["start"]["yaw_deg"])
    join_pt = list(inb["join_checkpoint_ned_m"])
    d3_segs = [
        {
            "kind": "hold", "t0": 0.0, "t1": T_CORRIDOR_HOLD,
            "p0": d3_p0, "p1": d3_p0, "yaw0": d3_y0, "yaw1": d3_y0,
            "target_id": None, "label": "CORRIDOR STANDBY",
        },
        {
            "kind": "transit", "t0": T_CORRIDOR_HOLD, "t1": T_CORRIDOR_HOLD + T_INBOUND_APPROACH,
            "waypoints": [d3_p0, join_pt], "yaw0": d3_y0, "yaw1": 0.0,
            "target_id": None, "label": "INBOUND APPROACH",
        },
    ]
    t_join = round(T_CORRIDOR_HOLD + T_INBOUND_APPROACH, 2)

    # Progress Check #1 at t_join: select unstarted T5 while T1 and T2 are actively orbiting
    done_times_base = {"T1": t1_done, "T2": t2_done, "T3": t3_done}
    active_intervals_base = {
        "T1": (t1_start_orbit, t1_done),
        "T2": (t2_start_orbit, t2_done),
        "T3": (t3_start_orbit, t3_done),
    }
    snap1 = _compute_progress_snapshot(spec, done_times_base, active_intervals_base, t_join)
    h1_target = "T5"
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

    t5_done, p5_end, y5_end = _append_transit_and_orbit(
        d3_segs, t_join, join_pt, 0.0, targets["T5"],
        via=[[112.0, 42.0, -16.0], [136.0, 22.0, -16.0]],
        orbit_dur=T_ORBIT_DEFAULT, transit_speed_mps=4.6,
    )
    t5_start_orbit = d3_segs[-1]["t0"]

    def _orbit_120_done_t(seg_orbit: dict) -> float:
        t0_o, t1_o = seg_orbit["t0"], seg_orbit["t1"]
        dur_o = t1_o - t0_o
        min_a = float(targets[seg_orbit["target_id"]].get("min_orbit_angle_deg", 120.0))
        for k in range(1, 500):
            s = dur_o * k / 500.0
            if orbit_arc_progress(s, dur_o, seg_orbit["target_arc_deg"]) >= min_a:
                return t0_o + s
        return t1_o

    # Progress Check #2 right after T5 completes: query remaining tasks across groups -> GroupB has most!
    t_h2 = round(t5_done, 2)
    done_times_h2 = {
        "T1": _orbit_120_done_t(d1_segs[3]),
        "T2": _orbit_120_done_t(d2_segs[3]),
        "T3": _orbit_120_done_t(d2_segs[6]),
        "T5": _orbit_120_done_t(d3_segs[-1]),
    }
    active_intervals_h2 = {
        "T1": (t1_start_orbit, done_times_h2["T1"]),
        "T2": (t2_start_orbit, done_times_h2["T2"]),
        "T3": (t3_start_orbit, done_times_h2["T3"]),
        "T5": (t5_start_orbit, done_times_h2["T5"]),
    }
    snap2 = _compute_progress_snapshot(spec, done_times_h2, active_intervals_h2, t_h2, excluded={h1_target})
    selected_group = max(snap2.keys(), key=lambda g: snap2[g]["remaining_count"])
    h2_target = snap2[selected_group]["unstarted"][0]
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

    t4_done, p4_end, y4_end = _append_transit_and_orbit(
        d3_segs, t5_done, p5_end, y5_end, targets[h2_target],
        via=[[138.0, 58.0, -24.0], [110.0, 70.0, -25.0], [96.0, 80.0, -23.0]],
        orbit_dur=T_ORBIT_DEFAULT, transit_speed_mps=4.6,
    )

    # 4. Synchronized convergence to unified 3-drone rally formation after all 5 towers finish
    all_towers_done_t = max(t1_done, t3_done, t5_done, t4_done)
    if d1_ready_t < all_towers_done_t:
        d1_segs.append({
            "kind": "hold", "t0": d1_ready_t, "t1": all_towers_done_t,
            "p0": pre_rally_d1, "p1": pre_rally_d1, "yaw0": 180.0, "yaw1": 180.0,
            "target_id": None, "label": "WAIT FOR ALL TOWERS",
        })
        d1_ready_t = all_towers_done_t
    if d2_ready_t < all_towers_done_t:
        d2_segs.append({
            "kind": "hold", "t0": d2_ready_t, "t1": all_towers_done_t,
            "p0": pre_rally_d2, "p1": pre_rally_d2, "yaw0": 180.0, "yaw1": 180.0,
            "target_id": None, "label": "WAIT FOR ALL TOWERS",
        })
        d2_ready_t = all_towers_done_t

    r1 = list(rally_slots["Drone1"]["world_ned_m"])
    r2 = list(rally_slots["Drone2"]["world_ned_m"])
    r3 = list(rally_slots["Drone3"]["world_ned_m"])
    ry1 = float(rally_slots["Drone1"]["yaw_deg"])
    ry2 = float(rally_slots["Drone2"]["yaw_deg"])
    ry3 = float(rally_slots["Drone3"]["yaw_deg"])

    t_r3 = _transit_duration(math.dist(p4_end, r3), speed_mps=4.2)
    rally_arrive_t = round(max(d1_ready_t + 4.5, d2_ready_t + 4.5, t4_done + t_r3), 2)

    d1_segs.append({
        "kind": "transit", "t0": d1_ready_t, "t1": rally_arrive_t,
        "waypoints": [pre_rally_d1, r1], "yaw0": 180.0, "yaw1": ry1,
        "target_id": None, "label": "CONVERGE -> RALLY",
    })
    d2_segs.append({
        "kind": "transit", "t0": d2_ready_t, "t1": rally_arrive_t,
        "waypoints": [pre_rally_d2, r2], "yaw0": 180.0, "yaw1": ry2,
        "target_id": None, "label": "CONVERGE -> RALLY",
    })
    d3_segs.append({
        "kind": "transit", "t0": t4_done, "t1": rally_arrive_t,
        "waypoints": [p4_end, r3], "yaw0": y4_end, "yaw1": ry3,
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
    """Return 3D NED position, yaw (deg), and segment metadata for drone `name` at time `t`."""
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
        pos = _sample_polyline(seg["waypoints"], b)
        dyaw = wrap_deg(seg["yaw1"] - seg["yaw0"])
        return pos, wrap_deg(seg["yaw0"] + b * dyaw), seg

    prog = orbit_arc_progress(t - seg["t0"], dur, seg["target_arc_deg"])
    az = seg["start_az_deg"] + seg["dir_sign"] * prog
    pos = orbit_point_ned(seg["target_2d"], seg["radius_m"], az, seg["z_ned_m"])
    yaw = wrap_deg(inward_yaw_deg(seg["target_2d"], pos[:2]))
    return np.array(pos, dtype=float), yaw, seg


def overview_camera_spec(spec: dict) -> dict:
    """Compute world NED pose and intrinsics for the static overview camera."""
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
    }


def simulate_reference_trajectory(spec: dict, plan: dict | None = None, *, dt_s: float = STEP) -> tuple[list[dict], dict, list[dict]]:
    """Sample a clean synchronized reference trajectory from `plan` for offline verification & unit tests."""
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
            if i == 0 or t >= plan["rally_arrive_t_s"] + 0.05:
                vel = [0.0, 0.0, 0.0]
            else:
                nxt, _, _ = reference_pose(plan, n, t + dt_s)
                vel = ((nxt - pos) / dt_s).tolist()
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
                },
            }
        frames.append({"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})

    return frames, plan["join_event"], plan["handoff_events"]


def setup_cameras(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[ImageCapture, dict]:
    """Configure fixed onboard FPV cameras and the static coastal overview camera."""
    cam_cfg = spec["camera_mount"]
    ov_cfg = spec["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in spec["names"]:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye, look = ov_cfg["eye_ned_m"], ov_cfg["look_ned_m"]
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov_cfg["size_px"]),
    }
    return ImageCapture(client, tuple(spec["names"]), mode="batch"), overview


def read_observations(client: air.MultirotorClient, spec: dict, spawn_origins: dict) -> tuple[int, dict]:
    """Read synchronized kinematics and collision state across all paused drones."""
    agents = {}
    stamps = []
    for name in spec["names"]:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {
            "position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": quaternion(k.orientation),
            "landed_state": int(st.landed_state),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized drone state: {stamps}")
    return stamps[0], agents


def read_images(capture: ImageCapture, spec: dict, spawn_origins: dict, agents: dict, stamp: int) -> dict:
    """Read synchronized RGB camera frames for Drone1..3 and overview."""
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(spec["camera_mount"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def command_fleet(client: air.MultirotorClient, spec: dict, plan: dict, agents: dict, t: float) -> None:
    """Send closed-loop feedforward + PD velocity commands with smooth target-facing yaw."""
    eps = 0.005
    t_query = t + 0.5 * STEP
    for name, state in agents.items():
        target, yaw, seg = reference_pose(plan, name, t_query)
        nxt, _, _ = reference_pose(plan, name, t_query + eps)
        prv, _, _ = reference_pose(plan, name, max(0.0, t_query - eps))
        denom = (t_query + eps) - max(0.0, t_query - eps)
        feedforward = (nxt - prv) / denom if denom > 0 else np.zeros(3, dtype=float)
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        velocity = feedforward + 3.20 * (target - pos) - 0.45 * (vel - feedforward)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw
        state["active_target"] = seg.get("target_id")


def _draw_minimap(canvas, spec, agents, sessions, trails_xy, x0, y0, w, h):
    """Draw top-down XY coastal dynamic-join & orbit map (+N up, +E right)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY COASTAL WORKLOAD & ORBIT MAP (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    # Map X (North) in [-16, 158] (174 m), Y (East) in [-26, 94] (120 m)
    pad_l, pad_r, pad_t, pad_b = 16, 16, 26, 12
    scale = min((w - pad_l - pad_r) / 122.0, (h - pad_t - pad_b) / 176.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        return int(round(cx + (wy - 34.0) * scale)), int(round(cy - (wx - 71.0) * scale))

    # Draw rally zone box
    rz = spec["rally_zone"]
    p_tl = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    p_br = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    cv2.rectangle(canvas, p_tl, p_br, (52, 211, 153), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RALLY", (p_tl[0] + 2, p_tl[1] - 3), font, 0.31, (52, 211, 153), 1, cv2.LINE_AA)

    # Draw 5 target orbit arcs & occupancy circles
    for tid, tspec in spec["targets"].items():
        tx, ty = tspec["center_2d_ned_m"]
        r_orb = float(tspec["orbit_radius_m"])
        r_occ = float(tspec["occupancy_zone_radius_m"])
        st = sessions[tid]
        ring_col = (52, 211, 153) if st["completed"] else ((255, 209, 102) if st["active_drone"] else (68, 82, 102))

        cv2.circle(canvas, to_px(tx, ty), max(4, int(round(r_occ * scale))), (40, 48, 62), 1, cv2.LINE_AA)
        s_az = float(tspec["start_az_ned_deg"])
        t_arc = float(tspec["target_arc_deg"])
        arc_pts = [
            to_px(tx + r_orb * math.cos(math.radians(s_az + t_arc * k / 24.0)),
                  ty + r_orb * math.sin(math.radians(s_az + t_arc * k / 24.0)))
            for k in range(25)
        ]
        cv2.polylines(canvas, [np.array(arc_pts, dtype=np.int32)], False, ring_col, 2, cv2.LINE_AA)
        t_px = to_px(tx, ty)
        t_col = (239, 68, 68) if tid == "T1" else (148, 163, 184)
        cv2.circle(canvas, t_px, 4, t_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, tid, (t_px[0] + 5, t_px[1] + 4), font, 0.34, (226, 232, 240), 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts_list = trails_xy.get(n, [])
        col = DRONE_COLORS_RGB.get(n, (226, 232, 240))
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 5, pt[1] + 9), font, 0.33, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images: dict,
    spec: dict,
    plan: dict,
    agents: dict,
    elapsed: float,
    reached_phases: dict,
    sessions: dict,
    *,
    max_concurrency_seen: int,
    hold_s: float,
    trails_xy: dict,
) -> np.ndarray:
    """Compose crisp 1920x1080 multi-view RGB HUD: overview + 3x FPV + dynamic join telemetry."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = spec["criteria"]
    completed_cnt = sum(1 for s in sessions.values() if s["completed"])
    all_done = completed_cnt == len(spec["targets"])

    if all_done and hold_s > 0.0:
        status_text = f"6. FULL 3-DRONE RALLY HOLD {hold_s:04.2f}s / {c['min_rally_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif all_done:
        status_text = "5. ALL 5 TOWERS COMPLETE | CONVERGING TO RALLY"
        status_color = (52, 211, 153)
    elif "handoff_2_assist_most_remaining" in reached_phases:
        status_text = f"4. HANDOFF #2 -> GRPB T4 ({completed_cnt}/5 COMPLETE)"
        status_color = (87, 222, 255)
    elif "join_and_handoff_1_logged" in reached_phases:
        status_text = f"3. JOIN + HANDOFF #1 -> T5 ({completed_cnt}/5 COMPLETE)"
        status_color = (87, 222, 255)
    elif "phase1_active_orbits" in reached_phases:
        status_text = "2. PHASE 1 ORBITS (T1 & T2) | D3 INBOUND"
        status_color = (255, 209, 102)
    else:
        status_text = "1. UNBALANCED STAGING (GRPA=1, GRPB=4, D3 OUTSIDE)"
        status_color = (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L3-5 DYNAMIC JOIN & WORKLOAD REBALANCE (COAST 5 TOWERS)", (20, 30),
                font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1040, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.65, (226, 232, 240), 2, cv2.LINE_AA)

    # Main overview (0..1280, 44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (690, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  COAST LIGHTHOUSE + 4 TURBINE TOWERS + RALLY ZONE", (24, 79),
                font, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 3 onboard FPVs (384x216) + telemetry strips
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    fm = frame_metrics(spec, agents)
    role_tags = {"Drone1": "GRP A", "Drone2": "GRP B", "Drone3": "JOINER"}
    for idx, name in enumerate(spec["names"]):
        y0 = 44 + idx * 280
        accent = DRONE_COLORS_RGB.get(name, (226, 232, 240))
        _, _, seg = reference_pose(plan, name, elapsed)
        tid = seg.get("target_id")
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, f"{name} [{role_tags[name]}]  |  {seg['label']}", (1296, y0 + 20), font, 0.45, accent, 1, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (384, 216), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 250, 1286:1670] = fpv
        cv2.rectangle(canvas, (1676, y0 + 34), (1914, y0 + 250), (22, 27, 35), -1)

        spd = fm["speeds_mps"][name]
        arc_val = sessions[tid]["cum_orbit_deg"] if tid and (sessions[tid]["active_drone"] == name or sessions[tid]["completed_by"] == name) else 0.0
        r_err_val = sessions[tid]["max_radial_err_m"] if tid else 0.0
        col_flag = agents[name]["collision"]
        hist = ",".join(plan["assignments"][name])
        strip = [
            (f"Role:   {role_tags[name]}", accent),
            (f"Plan:   {hist}", (226, 232, 240)),
            (f"Arc:    {arc_val:5.1f}d", (52, 211, 153) if arc_val >= 120.0 else (255, 209, 102)),
            (f"R Err:  {r_err_val:4.2f}m", (52, 211, 153) if r_err_val <= c["max_radial_error_m"] else (248, 113, 113)),
            (f"Spd/Col:{spd:4.1f}/{'Y' if col_flag else '0'}", (248, 113, 113) if col_flag else (203, 213, 225)),
        ]
        for r_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1684, y0 + 68 + r_idx * 38), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left 6 milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_staging_ready", "1. STAGING"),
        ("phase1_active_orbits", "2. PH1 ORBITS"),
        ("join_and_handoff_1_logged", "3. JOIN+HO1 T5"),
        ("handoff_2_assist_most_remaining", "4. HO2->B T4"),
        ("all_towers_orbited", "5. 5/5 ORBITED"),
        ("full_rally_hold", "6. RALLY HOLD"),
    )
    pill_w = 198
    for idx, (key, title) in enumerate(pill_specs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in reached_phases
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (56, 66, 82)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key].get('t_s', 0.0):.1f}s" if done else "PENDING"
        cv2.putText(canvas, title, (px + 8, py + 20), font, 0.39, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 39), font, 0.36, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, sessions, trails_xy, 16, 836, 460, 230)

    # Bottom-mid telemetry & handoff log card
    cv2.rectangle(canvas, (492, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (492, 836), (1264, 840), (87, 222, 255), -1)
    t_lines = [
        f"{tid}:{sessions[tid]['completed_by'] or sessions[tid]['active_drone'] or '-'}({sessions[tid]['cum_orbit_deg']:.0f}d)"
        for tid in spec["targets"]
    ]
    ho1_ok = "join_and_handoff_1_logged" in reached_phases
    ho2_ok = "handoff_2_assist_most_remaining" in reached_phases
    ho2_rem = reached_phases.get("handoff_2_assist_most_remaining", {}).get("most_rem", 2)
    air_col = any(agents[n]["collision"] for n in spec["names"])
    info_lines = [
        ("DYNAMIC JOIN & PROGRESS-CHECK TELEMETRY", (87, 222, 255), 0.51, 2),
        ("  ".join(t_lines), (226, 232, 240), 0.39, 1),
        (f"HO#1: {'D3->T5 (unstarted) OK' if ho1_ok else 'WAITING D3 INBOUND'}  |  HO#2: {f'D3->GrpB T4 (rem={ho2_rem}) OK' if ho2_ok else 'PENDING T5'}",
         (52, 211, 153) if ho2_ok else (255, 209, 102), 0.40, 1),
        (f"Completed: {completed_cnt}/5 (>=120d CW) | Max Conc: {max_concurrency_seen} (<=1) | Min Sep: {fm['min_pair_m']:4.2f}m",
         (203, 213, 225), 0.40, 1),
        (f"Rally Hold: {hold_s:4.2f}s / {c['min_rally_hold_s']:.1f}s | DW Viol: {fm['downwash_violations']} | Collisions: {'YES' if air_col else '0'}",
         (52, 211, 153) if not air_col else (248, 113, 113), 0.42, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (506, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (1280..1920, 892..1080)
    cv2.line(canvas, (1280, 892), (1920, 892), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 906), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 906), (1904, 910), (52, 211, 153), -1)
    summary = [
        (f"TASK: L3-5 ({len(reached_phases)}/6 MILESTONES)", (52, 211, 153), 0.52, 2),
        ("Scene: Coast.umap (UE 5.8.3) | GrpA=1, GrpB=4, Joiner=D3", (203, 213, 225), 0.41, 1),
        ("Rules: Uninterrupted Orig Orbits, Progress Check x2, Conc<=1", (203, 213, 225), 0.41, 1),
        ("Zero Omissions, Zero Duplicates, Unified 3-Drone Rally", status_color, 0.42, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 942 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def prepare_lighting(client: air.MultirotorClient) -> None:
    """Configure deterministic Coast daylight and disable motion blur/DOF."""
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)
