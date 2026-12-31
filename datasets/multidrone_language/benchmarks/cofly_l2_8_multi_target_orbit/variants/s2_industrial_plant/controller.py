"""Autonomous multi-target allocator, UnrealZoo closed-loop controller, and 1080p HUD compositor for L2-8 S2."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from cofly_l2_8_multi_target_orbit.variants.s2_industrial_plant.evaluator import (
    direction_az_sign,
    euler_zyx_to_quat,
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    orbit_point_ned,
    resolve_allocation_mode,
    wrap_deg,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

T_INIT_HOLD = 0.60
T_SETTLE = 2.20
ORBIT_SPEED_MPS = 3.20
T_ORBIT_RAMP = 2.80
T_FINAL_HOLD = 2.40

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (252, 132, 192),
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
        self.stream.options = {"crf": "22", "preset": "medium", "threads": "2", "bf": "0"}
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


def _transit_duration(dist_m: float) -> float:
    return max(3.6, round(dist_m / 4.0 + 1.2, 2))


def _append_target_mission(drone_state: dict, tspec: dict) -> None:
    """Append transit -> settle -> orbit segments for `tspec` onto `drone_state`."""
    tid = tspec["target_id"]
    p_cur = drone_state["pos"]
    y_cur = drone_state["yaw"]
    t_cur = drone_state["t"]

    p_start = list(tspec["start_point_ned_m"])
    t2d = tspec["center_2d_ned_m"]
    y_start = wrap_deg(inward_yaw_deg(t2d, p_start[:2]))
    for next_point in (*tspec.get("entry_waypoints_ned_m", ()), p_start):
        t_transit = _transit_duration(math.dist(p_cur, next_point))
        drone_state["segs"].append({
            "kind": "transit",
            "t0": t_cur,
            "t1": t_cur + t_transit,
            "p0": list(p_cur),
            "p1": list(next_point),
            "yaw0": y_cur,
            "yaw1": y_start,
            "target_id": tid,
            "label": f"TRANSIT -> {tid}",
        })
        t_cur += t_transit
        p_cur, y_cur = next_point, y_start

    drone_state["segs"].append({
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

    dir_sign = direction_az_sign(tspec.get("direction", "clockwise"))
    start_az = float(tspec["start_az_ned_deg"])
    target_arc = float(tspec["target_arc_deg"])
    orbit_speed = tspec.get("orbit_speed_mps", ORBIT_SPEED_MPS)
    orbit_duration = math.radians(target_arc) * tspec["orbit_radius_m"] / orbit_speed + T_ORBIT_RAMP
    end_az = start_az + dir_sign * target_arc
    p_end = orbit_point_ned(t2d, float(tspec["orbit_radius_m"]), end_az, float(tspec["orbit_z_ned_m"]))
    y_end = wrap_deg(inward_yaw_deg(t2d, p_end[:2]))

    drone_state["segs"].append({
        "kind": "orbit",
        "t0": t_cur,
        "t1": t_cur + orbit_duration,
        "target_2d": list(t2d),
        "radius_m": float(tspec["orbit_radius_m"]),
        "z_ned_m": float(tspec["orbit_z_ned_m"]),
        "start_az_deg": start_az,
        "target_arc_deg": target_arc,
        "dir_sign": dir_sign,
        "target_id": tid,
        "label": f"ORBIT {tid}",
    })
    t_cur += orbit_duration

    drone_state["t"] = t_cur
    drone_state["pos"] = p_end
    drone_state["yaw"] = y_end
    drone_state["assigned"].append(tid)


def build_allocation_schedule(spec: dict) -> dict:
    """Autonomously allocate drones to targets respecting concurrency cap <= 1 and sequential reuse."""
    mode, _, _ = resolve_allocation_mode(spec)
    names = list(spec["names"])
    targets = spec["targets"]
    unassigned = list(targets.keys())

    state = {
        n: {
            "t": T_INIT_HOLD,
            "pos": list(spec["agents"][n]["start"]["world_ned_m"]),
            "yaw": float(spec["agents"][n]["start"]["yaw_deg"]),
            "assigned": [],
            "segs": [
                {
                    "kind": "hold",
                    "t0": 0.0,
                    "t1": T_INIT_HOLD,
                    "p0": list(spec["agents"][n]["start"]["world_ned_m"]),
                    "p1": list(spec["agents"][n]["start"]["world_ned_m"]),
                    "yaw0": float(spec["agents"][n]["start"]["yaw_deg"]),
                    "yaw1": float(spec["agents"][n]["start"]["yaw_deg"]),
                    "target_id": None,
                    "label": "STAGING HOLD",
                }
            ],
        }
        for n in names
    }

    candidates = []
    for n in names:
        for tid in unassigned:
            d = math.dist(state[n]["pos"], targets[tid]["start_point_ned_m"])
            candidates.append((d, n, tid))
    candidates.sort()

    used_wave1 = set()
    for _, n, tid in candidates:
        if n in used_wave1 or tid not in unassigned:
            continue
        used_wave1.add(n)
        unassigned.remove(tid)
        _append_target_mission(state[n], targets[tid])

    standby_drones = [n for n in names if n not in used_wave1]

    while unassigned:
        best_choice = None
        for n in used_wave1:
            t_avail = state[n]["t"]
            pos_avail = state[n]["pos"]
            for tid in unassigned:
                d = math.dist(pos_avail, targets[tid]["start_point_ned_m"])
                score = (t_avail + _transit_duration(d), d, n, tid)
                if best_choice is None or score < best_choice:
                    best_choice = score
        _, _, chosen_drone, chosen_tid = best_choice
        unassigned.remove(chosen_tid)
        _append_target_mission(state[chosen_drone], targets[chosen_tid])

    max_t = max(st["t"] for st in state.values())
    total_duration = max_t + T_FINAL_HOLD
    for n, st in state.items():
        if st["t"] < total_duration:
            st["segs"].append({
                "kind": "hold",
                "t0": st["t"],
                "t1": total_duration,
                "p0": list(st["pos"]),
                "p1": list(st["pos"]),
                "yaw0": st["yaw"],
                "yaw1": st["yaw"],
                "target_id": st["assigned"][-1] if st["assigned"] else None,
                "label": "STANDBY HOLD" if n in standby_drones else "TERMINAL HOLD",
            })

    return {
        "mode": mode,
        "total_duration_s": total_duration,
        "standby_drones": standby_drones,
        "assignments": {n: list(st["assigned"]) for n, st in state.items()},
        "schedules": {n: st["segs"] for n, st in state.items()},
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
        p0 = np.array(seg["p0"], dtype=float)
        p1 = np.array(seg["p1"], dtype=float)
        dyaw = wrap_deg(seg["yaw1"] - seg["yaw0"])
        return p0 + b * (p1 - p0), wrap_deg(seg["yaw0"] + b * dyaw), seg

    prog = orbit_arc_progress(t - seg["t0"], dur, seg["target_arc_deg"])
    az = seg["start_az_deg"] + seg["dir_sign"] * prog
    pos = orbit_point_ned(seg["target_2d"], seg["radius_m"], az, seg["z_ned_m"])
    yaw = wrap_deg(inward_yaw_deg(seg["target_2d"], pos[:2]))
    return np.array(pos, dtype=float), yaw, seg


def overview_camera_spec(spec: dict) -> dict:
    """Return overview camera pose dict in working coordinates + quaternion xyzw."""
    ov = spec["overview_camera"]
    p, y, r = ov["rotation_pyr_deg"]
    return {
        "position_world_ned_m": list(ov["eye_ned_m"]),
        "quaternion_xyzw": euler_zyx_to_quat(r, p, y),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def step_wait(client, ticks=STEP_TICKS, timeout_s=15.0):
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


def command_drones(client, plan: dict, agents: dict, t_s: float) -> None:
    """Closed-loop feedforward + PD velocity & yaw tracker for BP_Drone_customized."""
    for name in sorted(agents):
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, tgt_yaw_now, seg = reference_pose(plan, name, t_s)
        tgt_next_ned, _, _ = reference_pose(plan, name, t_s + STEP)
        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next_ue = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next_ue - tgt_now_ue) / STEP
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.16 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 850.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 850.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))
        yaw_err = wrap_deg(tgt_yaw_now - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {tgt_yaw_now - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")
        agents[name]["reference_world_ned_m"] = tgt_now_ned.tolist()
        agents[name]["command_yaw_deg"] = tgt_yaw_now
        agents[name]["active_target"] = seg.get("target_id")


def _draw_minimap(canvas, spec, agents, sessions, trails_xy, x0, y0, w, h):
    """Draw top-down Chemical Plant allocation & orbit mini-map (+Y North up, +X East right)."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "XY ALLOCATION & CW ORBIT (+Y NORTH UP, +X EAST RIGHT)",
                (x0 + 10, y0 + 19), font, 0.37, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 120.0, (h - pad_t - pad_b) / 125.0)
    cx = x0 + pad_l + 0.5 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.5 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        return int(round(cx + (wx - 62.0) * scale)), int(round(cy - (wy + 5.0) * scale))

    for tid, tspec in spec["targets"].items():
        tx, ty = tspec["center_2d_ned_m"]
        r_orb = float(tspec["orbit_radius_m"])
        st = sessions[tid]
        done = st["completed"]
        active = st["active_drone"] is not None
        ring_col = (52, 211, 153) if done else ((255, 209, 102) if active else (68, 82, 102))
        pt_c = to_px(tx, ty)
        cv2.circle(canvas, pt_c, max(3, int(round(r_orb * scale))), ring_col, 1, cv2.LINE_AA)
        cv2.circle(canvas, pt_c, 4, ring_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{tid}:{tspec['label'][:6]}", (pt_c[0] + 6, pt_c[1] + 4),
                    font, 0.30, ring_col, 1, cv2.LINE_AA)

    for n in spec["names"]:
        pts = [to_px(p[0], p[1]) for p in (trails_xy.get(n) or [])[-140:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.34, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    spec,
    agents,
    elapsed_s,
    milestones,
    sessions,
    *,
    fm=None,
    hold_s=0.0,
    trails=None,
):
    """Compose 1920x1080 H.264 composite frame with overview, 3 FPVs, minimap, and L2-8 HUD."""
    if fm is None:
        fm = frame_metrics(spec, agents)
    trails = trails or {}
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    completed_n = sum(1 for st in sessions.values() if st["completed"])
    if "all_targets_orbited_and_hold" in milestones:
        status_text = f"ALL 4 TARGETS ORBITED  |  HOLD {hold_s:.2f}s"
        status_col = (52, 211, 153)
    elif "sequential_reassigned" in milestones:
        status_text = f"SEQUENTIAL REUSE ORBIT  ({completed_n}/4 DONE)"
        status_col = (87, 222, 255)
    else:
        status_text = f"WAVE 1 AUTONOMOUS ORBIT  ({completed_n}/4 DONE)"
        status_col = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        "COFLY-S L2-8 (S2)  |  FOUR LANDMARKS FULL CLOCKWISE ORBIT",
        (18, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (1085, 30), font, 0.52, status_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1750, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CHEMICAL PLANT (UE 5.7)  |  BLDG 03 + 3 TOWERS",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    y_starts = (44, 340, 636)
    for name, y0 in zip(spec["names"], y_starts):
        accent = DRONE_COLORS_BGR[name]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        tgt = agents[name].get("active_target") or "--"
        cv2.putText(canvas, f"{name}  /  ACTIVE: {tgt}  (-8d)", (1298, y0 + 19),
                    font, 0.45, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (368, 207), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 233, 1280:1648] = fpv
        cv2.rectangle(canvas, (1648, y0 + 26), (1920, y0 + 296), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        agl = 128.24 - pz
        spd = fm["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.1f}  Y:{py:+6.1f}", (226, 232, 240)),
            (f"AGL:{agl:4.1f}m Spd:{spd:4.2f}m/s", accent),
            (f"Target: {tgt}", (52, 211, 153)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1658, y0 + 58 + idx * 40), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging_ready", "1. STAGING"),
        ("first_wave_started", "2. WAVE 1 ORBIT"),
        ("sequential_reassigned", "3. SEQ REUSE"),
        ("all_targets_orbited_and_hold", "4. ALL DONE HOLD"),
    )
    pill_w = 306
    for idx, (key, title) in enumerate(pills):
        px = 14 + idx * (pill_w + 10)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.42, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, spec, agents, sessions, trails, 14, 834, 550, 232)

    cv2.rectangle(canvas, (578, 834), (1266, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (578, 834), (1266, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in spec["names"])
    safe_ok = fm["min_pair_m"] >= 2.0 and not any_col
    t_line = "  ".join(
        f"{tid}:OK" if sessions[tid]["completed"] else f"{tid}:{sessions[tid]['cum_orbit_deg']:.0f}d"
        for tid in spec["targets"]
    )
    lines = [
        ("UNDER-ALLOCATED 3v4 ALLOCATION & ORBIT HUD", (87, 222, 255), 0.48, 2),
        (t_line, (226, 232, 240), 0.41, 1),
        (f"MaxConcurrency:{fm['max_concurrency_observed']} (<=1)   Hold:{hold_s:.2f}s", (226, 232, 240), 0.41, 1),
        (f"Min3D:{fm['min_pair_m']:.2f}m (>=2.0)   DWClr:{fm['min_downwash_clearance_m']:+.2f}m   Col:{'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.41, 1),
    ]
    for idx, (txt, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, txt, (596, 878 + idx * 46), font, sc, col, th, cv2.LINE_AA)

    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), (52, 211, 153), -1)
    cv2.putText(canvas, f"TASK: {spec['task_id']}  |  {completed_n}/4 TARGETS",
                (1312, 980), font, 0.48, (52, 211, 153), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Map_ChemicalPlant_1 (UE 5.7)  |  ClockWise Inward",
                (1312, 1016), font, 0.40, (203, 213, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Sequential Reuse: 3 Drones -> 4 Structures ({HZ}Hz)",
                (1312, 1050), font, 0.40, status_col, 1, cv2.LINE_AA)
    return canvas
