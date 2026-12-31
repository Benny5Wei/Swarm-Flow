"""Closed-loop controller, UnrealZoo 5-camera capture, and 1080p HUD for CoFly-S L1-6 S3 (Cabin_Lake)."""
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    ALL_MILESTONES,
    euler_to_quat_xyzw,
    load_task_spec,
    local_to_ned,
    ned_to_local,
    ned_to_ue_cm,
    split_merge_metrics,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (182, 114, 244),  # Pink
    "Drone5": (209, 168, 103),
    "Drone6": (185, 240, 241),
}

# Smooth piecewise C1 mission timeline (total 24.5 s @ 10 Hz = 246 frames)
T_INIT_HOLD_S = 0.60
T_SPLIT_DONE_S = 8.00
T_FLANK_END_S = 14.40
T_REJOIN_DONE_S = 20.40
T_RALLY_ARRIVE_S = 22.80
T_TOTAL_S = 27.50


class DemoVideoWriter:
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
        self.stream.options = {"crf": "20", "preset": "fast", "threads": "2", "bf": "0"}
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


def step_wait(client, ticks=STEP_TICKS, timeout_s=15.0):
    res_q = client.request(f"vset /action/game/step_ticks {int(ticks)}")
    if "error" in str(res_q).lower():
        raise RuntimeError(f"step_ticks failed: {res_q}")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if str(client.request("vget /action/game/is_paused")).strip().lower() == "true":
            return
        time.sleep(0.003)
    raise RuntimeError("Timed out waiting for UnrealZoo step_ticks auto-pause")


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def reference_pose(task, name, t_s):
    fms = task["formations"]
    p_init = np.array(fms["initial_united_formation"][name]["world_ned_m"], dtype=float)
    p_split = np.array(fms["split_flank_entry"][name]["world_ned_m"], dtype=float)
    p_end = np.array(fms["split_flank_cruise_end"][name]["world_ned_m"], dtype=float)
    p_rejoin = np.array(fms["rally_zone_rejoin"][name]["world_ned_m"], dtype=float)
    p_rally = np.array(fms["rally_hold"][name]["world_ned_m"], dtype=float)
    yaw = float(task["site"]["heading_deg"])

    if t_s <= T_INIT_HOLD_S:
        return p_init, yaw
    if t_s <= T_SPLIT_DONE_S:
        u = _min_jerk((t_s - T_INIT_HOLD_S) / (T_SPLIT_DONE_S - T_INIT_HOLD_S))
        return p_init + u * (p_split - p_init), yaw
    if t_s <= T_FLANK_END_S:
        u = _min_jerk((t_s - T_SPLIT_DONE_S) / (T_FLANK_END_S - T_SPLIT_DONE_S))
        return p_split + u * (p_end - p_split), yaw
    if t_s <= T_REJOIN_DONE_S:
        u = _min_jerk((t_s - T_FLANK_END_S) / (T_REJOIN_DONE_S - T_FLANK_END_S))
        return p_end + u * (p_rejoin - p_end), yaw
    if t_s <= T_RALLY_ARRIVE_S:
        u = _min_jerk((t_s - T_REJOIN_DONE_S) / (T_RALLY_ARRIVE_S - T_REJOIN_DONE_S))
        return p_rejoin + u * (p_rally - p_rejoin), yaw
    return p_rally, yaw


def overview_camera_spec(task=None):
    spec = load_task_spec() if task is None else task
    cam = spec["overview_camera"]
    eye = list(cam["eye_ned_m"])
    look = list(cam["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch_rad = -math.atan2(dz, math.hypot(dx, dy))
    yaw_rad = math.atan2(dy, dx)
    return {
        "position_world_ned_m": eye,
        "ue_cm": list(cam["ue_cm"]),
        "rotation_pyr_deg": [math.degrees(pitch_rad), math.degrees(yaw_rad), 0.0],
        "quaternion_xyzw": euler_to_quat_xyzw(0.0, math.degrees(pitch_rad), math.degrees(yaw_rad)),
        "hfov_deg": float(cam["hfov_deg"]),
        "size_px": list(cam["size_px"]),
    }


def command_drones(client, task, agents, t_s):
    eps = 0.005
    t_prv = max(0.0, t_s - eps)
    t_nxt = t_s + eps
    pos_map = {n: np.array(agents[n]["position_ue_cm"], dtype=float) for n in task["agents"]}
    for name in task["agents"]:
        tgt_pos, desired_yaw = reference_pose(task, name, t_s)
        nxt_pos, _ = reference_pose(task, name, t_nxt)
        prv_pos, _ = reference_pose(task, name, t_prv)
        ff_ned = (nxt_pos - prv_pos) / (t_nxt - t_prv)

        pos_ue = pos_map[name]
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)
        tgt_ue = np.array(ned_to_ue_cm(tgt_pos), dtype=float)
        ff_ue = np.array([ff_ned[0] * 100.0, ff_ned[1] * 100.0, -ff_ned[2] * 100.0], dtype=float)

        if t_s >= T_RALLY_ARRIVE_S:
            err_cm = float(np.linalg.norm(tgt_ue - pos_ue))
            spd_cm = float(np.linalg.norm(vel_ue))
            if err_cm < 15.0 and spd_cm < 18.0:
                v_cmd_ue = np.zeros(3, dtype=float)
            else:
                v_cmd_ue = 0.9 * (tgt_ue - pos_ue) - 0.35 * vel_ue
        else:
            v_cmd_ue = 0.80 * ff_ue + 1.40 * (tgt_ue - pos_ue) - 0.25 * vel_ue
            for other in task["agents"]:
                if other == name:
                    continue
                diff_xy = pos_ue[:2] - pos_map[other][:2]
                d_xy = float(np.linalg.norm(diff_xy))
                if 1.0 < d_xy < 275.0:
                    rep = (275.0 - d_xy) * 2.2 * (diff_xy / d_xy)
                    v_cmd_ue[:2] += rep

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1150.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1150.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 300.0, -1.0, 1.0))

        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "LAGOON PLAN VIEW (+FWD -> UP, RIGHT -> RIGHT)", (x0 + 10, y0 + 18),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    fwd_lo, fwd_hi = -2.0, 38.0
    lat_lo, lat_hi = -15.0, 15.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 24, 12
    scale = min((w - pad_l - pad_r) / (lat_hi - lat_lo), (h - pad_t - pad_b) / (fwd_hi - fwd_lo))
    ox = x0 + 0.5 * (w - (lat_hi - lat_lo) * scale)
    oy = y0 + pad_t + 0.5 * (h - pad_t - pad_b - (fwd_hi - fwd_lo) * scale)

    def to_px(fwd_m, right_m):
        return int(round(ox + (right_m - lat_lo) * scale)), int(round(oy + (fwd_hi - fwd_m) * scale))

    # Central Pier Pavilion (s ~ 9.8 m, r ~ 0 m)
    p1, p2 = to_px(13.5, -4.0), to_px(6.0, 4.0)
    cv2.rectangle(canvas, p1, p2, (98, 72, 42), -1)
    cv2.rectangle(canvas, p1, p2, (234, 168, 96), 1)
    pc = to_px(9.8, 0.0)
    cv2.putText(canvas, "PIER PAV", (pc[0] - 24, pc[1] + 4), font, 0.28, (240, 220, 180), 1, cv2.LINE_AA)

    tc = task["track_corridor"]
    r1, r2 = to_px(tc["rally_zone_max_forward_m"], -tc["rally_zone_half_width_m"]), to_px(tc["rally_zone_min_forward_m"], tc["rally_zone_half_width_m"])
    cv2.rectangle(canvas, r1, r2, (22, 46, 44), -1)
    cv2.rectangle(canvas, r1, r2, (52, 211, 153), 1)

    site = task["site"]
    for n in task["agents"]:
        pts_list = trails.get(n, [])
        if len(pts_list) >= 2:
            arr = np.array([to_px(p[0], p[1]) for p in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, DRONE_COLORS_BGR[n], 2, cv2.LINE_AA)

    for n in task["agents"]:
        loc = ned_to_local(site, agents[n]["position_world_ned_m"])
        pt = to_px(loc[0], loc[1])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_BGR[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)


def render_demo_frame(images_bgr, task, agents, elapsed, milestones, *, trails=None, hold_s=0.0):
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    geom = split_merge_metrics(task, agents)

    if len(milestones) == len(ALL_MILESTONES):
        seg_label = "5. RALLY ABREAST HOLD COMPLETE"
    elif "rally_zone_rejoin" in milestones:
        seg_label = "4. REJOINING ABREAST AT OPPOSITE CABINS"
    elif "split_flank_entry" in milestones:
        seg_label = "3. SUBGROUPS FLANKING PIER PAVILION"
    else:
        seg_label = "1. UNITED ABREAST OVER LAGOON"

    all_done = len(milestones) == len(ALL_MILESTONES)
    status_color = (52, 211, 153) if all_done else (102, 209, 255)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  COFLY-S L1-6 S3: CABIN LAKE SPLIT & MERGE",
                (18, 30), font, 0.62, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, seg_label, (1100, 30), font, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1750, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  CABIN LAKE PIER PAVILION -> OPPOSITE STILT CABINS",
                (24, 79), font, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    loc = geom["local_by_drone"]
    row_height = min(220, 880 // len(task["agents"]))
    fpv_width = min(352, (row_height - 22) // 9 * 16)
    fpv_height = fpv_width // 16 * 9
    details_x = 1280 + fpv_width
    for idx, name in enumerate(task["agents"]):
        y0 = 44 + idx * row_height
        accent = DRONE_COLORS_BGR[name]
        grp = "LEFT" if name in geom["left_pair"] else "RIGHT"
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name} ({grp}) | FPV", (1294, y0 + 16), font, 0.42, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (fpv_width, fpv_height), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 22 + fpv_height, 1280:details_x] = fpv
        cv2.rectangle(canvas, (details_x, y0 + 22), (1920, y0 + row_height), (22, 27, 35), -1)
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        col_flag = agents[name]["collision"]
        strip = [
            (f"Fwd:{loc[name][0]:+5.2f}m  Lat:{loc[name][1]:+5.2f}m", (226, 232, 240)),
            (f"AGL:{loc[name][2]:5.2f}m", accent),
            (f"Spd:{spd:5.2f} m/s", (52, 211, 153)),
            (f"Col:{'YES' if col_flag else '0'}", (113, 113, 248) if col_flag else (176, 188, 204)),
        ]
        for r_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (details_x + 10, y0 + 40 + r_i * ((row_height - 32) // 4)), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_defs = (
        ("initial_united_formation", "1. UNITED INIT"),
        ("split_flank_entry", "2. SPLIT FLANK"),
        ("split_flank_cruise_end", "3. FLANK CRUISE"),
        ("rally_zone_rejoin", "4. RALLY REJOIN"),
        ("rally_hold", "5. RALLY HOLD"),
    )
    pill_w = 240
    for idx, (key, title) in enumerate(pill_defs):
        px = 16 + idx * (pill_w + 12)
        py = 776
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((24, 48, 58) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((102, 209, 255) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 44), border, 2)
        tag = f"OK {milestones[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 19), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 37), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails or {}, 16, 832, 520, 234)

    cv2.rectangle(canvas, (550, 832), (1268, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (550, 832), (1268, 836), (255, 222, 87), -1)
    any_col = any(agents[n]["collision"] for n in task["agents"])
    info_lines = [
        ("SUBGROUP SPLIT & ABREAST REJOIN TELEMETRY", (255, 222, 87), 0.48, 2),
        (f"Left Group: {','.join(geom['left_pair'])}  |  Right Group: {','.join(geom['right_pair'])}",
         (226, 232, 240), 0.40, 1),
        (f"Inter-Group Gap: {geom['inter_group_min_lateral_gap_m']:5.2f}m  |  Mean Fwd: {geom['mean_forward_m']:5.2f}m",
         (52, 211, 153) if geom["inter_group_min_lateral_gap_m"] >= task["criteria"]["min_inter_group_lateral_sep_m"] else (102, 209, 255), 0.41, 1),
        (f"Rally Zone: {'IN' if geom['all_in_rally_zone'] else 'OUT'}  |  Hold: {hold_s:.2f}s / {task['criteria']['joint_hold_s']:.1f}s",
         (52, 211, 153) if hold_s >= task["criteria"]["joint_hold_s"] else (226, 232, 240), 0.41, 1),
        (f"Min 3D Sep: {geom['min_pair_m']:.2f}m (>=2.0)  |  DW Viol: {geom['downwash_violations']}  |  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= 2.0 and not any_col) else (113, 113, 248), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(info_lines):
        cv2.putText(canvas, text, (564, 868 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 924), (1920, 924), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1294, 936), (1906, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 936), (1906, 940), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} S3 ({task['scene_id']})  |  {len(milestones)}/{len(ALL_MILESTONES)} MILESTONES",
         (52, 211, 153), 0.46, 2),
        (f"Map: Cabin_Lake (UE 5.7)  |  Split -> {len(task['agents'])}-Abreast @ {HZ}Hz",
         (203, 213, 225), 0.39, 1),
        (f"Rally Hold: {hold_s:.2f}s  |  UnrealZoo Live",
         status_color, 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 972 + idx * 38), font, sc, col, th, cv2.LINE_AA)
    return canvas
