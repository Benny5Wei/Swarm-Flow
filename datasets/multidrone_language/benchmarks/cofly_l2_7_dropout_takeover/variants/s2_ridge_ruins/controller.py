"""Closed-loop UnrealZoo controller, and 1920x1080 HUD renderer for CoFly-S L2-7 S2."""
from fractions import Fraction
import json
import math
from pathlib import Path

import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    PHASE_ORDER,
    body_slot_to_ned,
    euler_zyx_to_quat,
    frame_geometry,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"

# Piecewise timeline (seconds)
T_INIT_HOLD = 0.60
T_PRE_FAULT_CRUISE = 4.60
T_PRE_FAULT_SETTLE = 0.60
T_DROP_S = T_INIT_HOLD + T_PRE_FAULT_CRUISE + T_PRE_FAULT_SETTLE  # 5.80 s
T_RECONFIG = 4.20
T_ARCH_APPROACH = 2.20
T_ARCH_HOLD = 2.80
T_COLUMN_TUCK = 2.20
T_ARCH_TRANSIT = 6.20
T_GOAL_EXPAND = 4.20
T_GOAL_HOLD = 2.60
TOTAL_MOTION_S = (
    T_DROP_S
    + T_RECONFIG
    + T_ARCH_APPROACH
    + T_ARCH_HOLD
    + T_COLUMN_TUCK
    + T_ARCH_TRANSIT
    + T_GOAL_EXPAND
    + T_GOAL_HOLD
)  # 28.00 s


DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Lead / Arch Takeover)
    "Drone2": (153, 211, 52),   # Emerald (Left Wing)
    "Drone3": (102, 209, 255),  # Amber (Right Wing)
    "Drone4": (113, 113, 248),  # Coral-Red (Nominal Dropout)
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
        self.stream.options = {"crf": "17", "preset": "fast", "threads": "2", "bf": "0"}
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


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _lerp_vec(a, b, s):
    return [a[k] + s * (b[k] - a[k]) for k in range(3)]


def overview_camera_spec(task):
    """Return overview camera pose dict in world NED + quaternion xyzw."""
    ov = task["overview_camera"]
    p, y, r = ov["rotation_pyr_deg"]
    return {
        "position_world_ned_m": list(ov["eye_ned_m"]),
        "quaternion_xyzw": euler_zyx_to_quat(r, p, y),
        "hfov_deg": float(ov["hfov_deg"]),
        "size_px": list(ov["size_px"]),
    }


def _column_transit_slots(center_x, center_y, z_ned):
    """Return safe 3-drone single-file column slots through the 2.24m StoneArch opening."""
    return {
        "Drone1": [center_x + 3.2, center_y, z_ned],
        "Drone2": [center_x, center_y, z_ned],
        "Drone3": [center_x - 3.2, center_y, z_ned],
    }


def reference_pose(task, name, t):
    """Return (position_ned_np, yaw_deg) for drone `name` at time `t`."""
    site = task["site"]
    heading = float(site["heading_deg"])
    d4 = task["formations"]["diamond_4"]["slots_body_m"]
    t3 = task["formations"]["triangle_3"]["slots_body_m"]
    fz = float(task["parameters"]["flight_z_ned_m"])
    gz_goal = float(task["parameters"]["goal_z_ned_m"])

    start_c = site["start_center_ned_m"]
    pre_c = site["pre_fault_center_ned_m"]
    rec_c = site["reconfig_center_ned_m"]
    arch_c = site["arch_inspect_center_ned_m"]
    goal_c = site["goal_center_ned_m"]
    arch_y = float(site["arch"]["center_ned_m"][1])

    drop_agent = task["dropout"]["nominal_agent"]

    t0 = T_INIT_HOLD
    t1 = t0 + T_PRE_FAULT_CRUISE
    t2 = T_DROP_S
    t3_end = t2 + T_RECONFIG
    t4_end = t3_end + T_ARCH_APPROACH
    t5_end = t4_end + T_ARCH_HOLD
    t6_end = t5_end + T_COLUMN_TUCK
    t7_end = t6_end + T_ARCH_TRANSIT
    t8_end = t7_end + T_GOAL_EXPAND

    if name == drop_agent:
        if t <= t0:
            return np.array(body_slot_to_ned(start_c, heading, d4[name]), dtype=float), heading
        if t <= t1:
            s = _min_jerk((t - t0) / (t1 - t0))
            return np.array(body_slot_to_ned(_lerp_vec(start_c, pre_c, s), heading, d4[name]), dtype=float), heading
        return np.array(body_slot_to_ned(pre_c, heading, d4[name]), dtype=float), heading

    # Active surviving trio
    if t <= t0:
        return np.array(body_slot_to_ned(start_c, heading, d4[name]), dtype=float), heading
    if t <= t1:
        s = _min_jerk((t - t0) / (t1 - t0))
        return np.array(body_slot_to_ned(_lerp_vec(start_c, pre_c, s), heading, d4[name]), dtype=float), heading
    if t <= t2:
        return np.array(body_slot_to_ned(pre_c, heading, d4[name]), dtype=float), heading

    p_pre = body_slot_to_ned(pre_c, heading, d4[name])
    p_rec = body_slot_to_ned(rec_c, heading, t3[name])
    if t <= t3_end:
        s = _min_jerk((t - t2) / (t3_end - t2))
        return np.array(_lerp_vec(p_pre, p_rec, s), dtype=float), heading

    p_arch_insp = body_slot_to_ned(arch_c, heading, t3[name])
    if t <= t4_end:
        s = _min_jerk((t - t3_end) / (t4_end - t3_end))
        return np.array(_lerp_vec(p_rec, p_arch_insp, s), dtype=float), heading
    if t <= t5_end:
        return np.array(p_arch_insp, dtype=float), heading

    # Tuck from triangle at arch_c (-56.8) into staggered column centered at -54.5
    col_entry = _column_transit_slots(-54.5, arch_y, 213.55)
    if t <= t6_end:
        s = _min_jerk((t - t5_end) / (t6_end - t5_end))
        return np.array(_lerp_vec(p_arch_insp, col_entry[name], s), dtype=float), heading

    # Transit cleanly through BOTH stone arches (-50.12 and -45.49) to column exit centered at -40.5, climbing only after -43.5
    col_exit = _column_transit_slots(-40.5, arch_y, 213.55)
    if t <= t7_end:
        s = _min_jerk((t - t6_end) / (t7_end - t6_end))
        p = _lerp_vec(col_entry[name], col_exit[name], s)
        if p[0] > -43.5:
            climb = min(1.0, (p[0] - (-43.5)) / 5.0)
            p[2] = 213.55 + climb * (gz_goal - 213.55)
        return np.array(p, dtype=float), heading

    # Re-expand to symmetric triangle downstream at goal_z
    col_exit_climbed = list(col_exit[name])
    if col_exit_climbed[0] > -43.5:
        climb = min(1.0, (col_exit_climbed[0] - (-43.5)) / 5.0)
        col_exit_climbed[2] = 213.55 + climb * (gz_goal - 213.55)
    p_goal = body_slot_to_ned([goal_c[0], goal_c[1], gz_goal], heading, t3[name])
    if t <= t8_end:
        s = _min_jerk((t - t7_end) / (t8_end - t7_end))
        return np.array(_lerp_vec(col_exit_climbed, p_goal, s), dtype=float), heading
    return np.array(p_goal, dtype=float), heading


def segment_info(t, dropout_triggered=False):
    if t < T_INIT_HOLD:
        return "0. DIAMOND STAGING"
    if t < T_DROP_S:
        return "1. STONE WALL INSPECTION (PRE-FAULT)"
    if t < T_DROP_S + T_RECONFIG:
        return "2. DROPOUT & TRIANGLE RECONFIG"
    if t < T_DROP_S + T_RECONFIG + T_ARCH_APPROACH + T_ARCH_HOLD:
        return "3. ARCH TAKEOVER INSPECT"
    if t < T_DROP_S + T_RECONFIG + T_ARCH_APPROACH + T_ARCH_HOLD + T_COLUMN_TUCK + T_ARCH_TRANSIT:
        return "4. STONE ARCH TRANSIT"
    return "5. DOWNSTREAM TRIANGLE HOLD"


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 28, 36), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (58, 70, 88), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # World bounds: x in [-78, -33], y in [2, 24]
    xmin, xmax = -78.0, -33.0
    ymin, ymax = 2.0, 24.0

    def to_px(wx, wy):
        px = int(x0 + 18 + (wx - xmin) / (xmax - xmin) * (w - 36))
        py = int(y0 + 24 + (wy - ymin) / (ymax - ymin) * (h - 40))
        return px, py

    cv2.putText(canvas, "ANCIENT RUINS RIDGE TOP-DOWN (+X EAST ->)", (x0 + 12, y0 + 18),
                font, 0.38, (148, 163, 184), 1, cv2.LINE_AA)

    # StoneArch walls & opening
    arch = task["site"]["arch"]
    ax0, ax1 = arch["throat_x_range_ned_m"]
    ay0, ay1 = arch["open_y_range_ned_m"]
    cv2.rectangle(canvas, to_px(ax0, 3.0), to_px(ax1, ay0), (120, 110, 95), -1)
    cv2.rectangle(canvas, to_px(ax0, ay1), to_px(ax1, 18.0), (120, 110, 95), -1)
    cv2.rectangle(canvas, to_px(ax0, ay0), to_px(ax1, ay1), (52, 211, 153), 2)

    # Beacons
    for b_id, lbl in (("Beacon_Left", "BL"), ("Beacon_Right", "BR")):
        bx, by, _ = task["landmarks"][b_id]["world_ned_m"]
        pt = to_px(bx, by)
        cv2.circle(canvas, pt, 6, (20, 195, 250), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 7, (20, 30, 240), 2, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (pt[0] + 8, pt[1] + 4), font, 0.33, (250, 210, 40), 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-140:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.35, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    dropout_agent=None,
    reconfig_latency_s=None,
    arch_hold_s=0.0,
    goal_hold_s=0.0,
    trails=None,
):
    """Compose crisp 1920x1080 composite frame with overview, 4 FPVs, minimap, and L2-7 HUD."""
    if fm is None:
        fm = frame_geometry(task, agents, dropout_agent=dropout_agent)
    trails = trails or {}
    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "downstream_triangle_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  GOAL HOLD {goal_hold_s:.2f}s"
        status_col = (52, 211, 153)
    elif "arch_takeover_hold" in milestones:
        status_text = "5. ARCH TRANSIT -> DOWNSTREAM TRIANGLE"
        status_col = (87, 222, 255)
    elif "triangle_reconfig_converged" in milestones:
        status_text = f"4. ARCH TAKEOVER INSPECT ({arch_hold_s:.2f}s)"
        status_col = (255, 209, 102)
    else:
        status_text = segment_info(elapsed_s, dropout_agent is not None)
        status_col = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        "COFLY-S L2-7 (S2)  |  ANCIENT RUINS STONE WALLS & STONE ARCH DROPOUT TAKEOVER",
        (18, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (1085, 30), font, 0.52, status_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1750, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (620, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  ANCIENT RUINS (UE 5.7)  |  STONE ARCH & STONE WALLS",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    rows = (
        ("Drone1", "Lead / Takeover", 44),
        ("Drone2", "Left Wing", 268),
        ("Drone3", "Right Wing", 492),
        ("Drone4", "Rear Wing", 716),
    )
    for name, role, y0 in rows:
        accent = DRONE_COLORS_BGR[name]
        is_drop = dropout_agent == name
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        tag = f"{name}  /  {'CAMERA LOST' if is_drop else role}  (-12d)"
        cv2.putText(canvas, tag, (1296, y0 + 18), font, 0.44, (113, 113, 248) if is_drop else accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        agl = fm["agls_m"][name]
        spd = fm["speeds_mps"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m Y:{py:+5.2f}m", (226, 232, 240)),
            (f"AGL:{agl:4.1f}m Spd:{spd:4.2f}m/s", accent),
            (f"State: {'DROPOUT' if is_drop else 'ACTIVE'}", (113, 113, 248) if is_drop else (52, 211, 153)),
            (f"ArchDist: {math.hypot(px + 50.12, py - 10.5):4.1f}m", (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.40, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_diamond_formation", "1. DIAMOND"),
        ("pre_fault_beacons_inspected", "2. STONE WALLS"),
        ("dropout_triggered", "3. DROPOUT"),
        ("triangle_reconfig_converged", "4. TRIANGLE"),
        ("arch_takeover_hold", "5. ARCH INSP"),
        ("downstream_triangle_hold", "6. GOAL HOLD"),
    )
    pill_w = 202
    for idx, (key, title) in enumerate(pills):
        px = 14 + idx * (pill_w + 8)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 21), font, 0.40, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 40), font, 0.38, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 14, 834, 550, 232)

    cv2.rectangle(canvas, (578, 834), (1266, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (578, 834), (1266, 838), (87, 222, 255), -1)
    tri = fm["triangle"]
    reconf_txt = f"{reconfig_latency_s:.2f}s" if reconfig_latency_s is not None else "--"
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and not any_col
    lines = [
        ("DROPOUT TAKEOVER & ARCH TRANSIT HUD", (87, 222, 255), 0.48, 2),
        (f"DiamondErr:{fm['max_diamond_slot_error_m']:.2f}m   TriGeomOK:{tri['geom_ok']}   Reconf:{reconf_txt}",
         (226, 232, 240), 0.41, 1),
        (f"Walls L/R: {fm['beacons']['Beacon_Left']['inspected_now']} / {fm['beacons']['Beacon_Right']['inspected_now']}   "
         f"ArchHold:{arch_hold_s:.2f}s   GoalHold:{goal_hold_s:.2f}s", (226, 232, 240), 0.40, 1),
        (f"Min3D:{fm['min_pair_m']:.2f}m (>=2.0)   MinAGL:{fm['min_agl_m']:.2f}m   Col:{'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.42, 1),
    ]
    for idx, (txt, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, txt, (596, 878 + idx * 46), font, sc, col, th, cv2.LINE_AA)
    return canvas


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


def _parse_floats(text, expected=3):
    parts = str(text).strip().split()
    if len(parts) < expected:
        raise RuntimeError(f"Unexpected numeric response: {text!r}")
    return [float(parts[i]) for i in range(expected)]


def _parse_hit(text):
    return bool(int(json.loads(str(text)).get("Hit", 0))) if "{" in str(text) else ("true" in str(text).lower())


def command_drones(client, task, agents, t_s, failed_agent):
    """Closed-loop feedforward + PD body-frame velocity & yaw tracker for BP_Drone_customized."""
    walls = {"Drone2":"Beacon_Left","Drone3":"Beacon_Right"}
    for name in NAMES:
        if name == failed_agent:
            continue
        if name in walls:
            pitch, offset = task["camera"]["mount_pitch_deg"],90.0
            if 2.4 <= t_s < T_DROP_S:
                arm = task["landmarks"][walls[name]]["world_ned_m"]
                eye = agents[name]["camera"]["position_world_ned_m"]
                x,y,z = (a-b for a,b in zip(arm,eye,strict=True))
                yaw = math.degrees(math.atan2(y,x))
                offset += wrap(yaw-agents[name]["yaw_deg"])
                pitch = -math.degrees(math.atan2(z,math.hypot(x,y)))
            client.request(f"vbp {name} set_cam 0 40 0 0 {pitch:.2f} {offset:.2f}")
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, tgt_yaw_now = reference_pose(task, name, t_s)
        tgt_next_ned, _ = reference_pose(task, name, t_s + STEP)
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
        yaw_err = wrap(tgt_yaw_now - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {tgt_yaw_now - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")
