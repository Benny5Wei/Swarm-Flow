"""Role-agnostic closed-loop planner, UnrealZoo velocity tracker, and 1920x1080 5-drone HUD renderer for CoFly-S L1-8b."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    TARGET_NAMES,
    frame_metrics,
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

T_STAGING_S = 0.50
T_CLIMB_S = 1.80
T_TRANSIT_S = 12.20
T_HOLD_S = 3.50
TOTAL_MOTION_S = T_STAGING_S + T_CLIMB_S + T_TRANSIT_S + T_HOLD_S

DEFAULT_ACTIVE_ASSIGNMENT = {
    "Target1": "Drone1",
    "Target2": "Drone2",
    "Target3": "Drone3",
}

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (182, 114, 244),  # Pink
    "Drone5": (116, 158, 255),  # Coral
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
        self.stream.options = {"crf": "16", "preset": "fast", "threads": "2", "bf": "0"}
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


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _smooth_path_eval(waypoints, s_norm, corner_radius=3.0):
    pts = [list(waypoints[0])]
    for i in range(1, len(waypoints) - 1):
        p0, p1, p2 = waypoints[i - 1], waypoints[i], waypoints[i + 1]
        d1 = math.dist(p0, p1)
        d2 = math.dist(p1, p2)
        if d1 < 1e-6 or d2 < 1e-6:
            pts.append(list(p1))
            continue
        r = min(corner_radius, 0.30 * d1, 0.30 * d2)
        a = [p1[k] + (p0[k] - p1[k]) * (r / d1) for k in range(3)]
        b = [p1[k] + (p2[k] - p1[k]) * (r / d2) for k in range(3)]
        for j in range(17):
            u = j / 16.0
            pts.append([
                ((1.0 - u) ** 2) * a[k] + 2.0 * (1.0 - u) * u * p1[k] + (u ** 2) * b[k]
                for k in range(3)
            ])
    pts.append(list(waypoints[-1]))

    cum = [0.0]
    for pa, pb in zip(pts[:-1], pts[1:]):
        cum.append(cum[-1] + math.dist(pa, pb))
    total = cum[-1]
    target = min(total, max(0.0, float(s_norm) * total))
    for i in range(len(cum) - 1):
        if cum[i + 1] >= target or i == len(cum) - 2:
            seg = cum[i + 1] - cum[i]
            u = (target - cum[i]) / seg if seg > 1e-9 else 0.0
            return [pts[i][k] + u * (pts[i + 1][k] - pts[i][k]) for k in range(3)]
    return pts[-1]


class OverallocDispatchPlanner:
    """Role-agnostic stratified planner dispatching any 3 drones to the 3 landmarks while 2 hold in place."""

    def __init__(self, task, active_assignment=None):
        self.task = task
        assign = dict(active_assignment or DEFAULT_ACTIVE_ASSIGNMENT)
        if set(assign) != set(TARGET_NAMES):
            raise ValueError(f"Assignment must cover {TARGET_NAMES}, got {assign}")
        drones = list(assign.values())
        if len(set(drones)) != 3 or not set(drones).issubset(set(NAMES)):
            raise ValueError(f"Assignment must map 3 distinct drones from {NAMES}, got {assign}")
        self.target_to_drone = assign
        self.drone_to_target = {d: t for t, d in assign.items()}
        self.surplus_drones = tuple(n for n in NAMES if n not in self.drone_to_target)

    def pose_ned(self, name, t_s):
        stg = self.task["phases"]["staging"][name]
        p0 = list(stg["world_ned_m"])
        yaw0 = float(stg["yaw_deg"])
        if name in self.surplus_drones:
            return np.array(p0, dtype=float), yaw0, "STANDBY HOLD"

        tname = self.drone_to_target[name]
        tspec = self.task["targets"][tname]
        cruise_z = -float(tspec["cruise_alt_up_m"])
        p_climb = [p0[0], p0[1], cruise_z]
        p_goal = list(tspec["nominal_standoff_ned_m"])
        center = tspec["center_world_ned_m"]
        yaw_goal = math.degrees(math.atan2(center[1] - p_goal[1], center[0] - p_goal[0]))

        if t_s <= T_STAGING_S:
            return np.array(p0, dtype=float), yaw0, "0. STAGING"
        if t_s <= T_STAGING_S + T_CLIMB_S:
            u = _min_jerk((t_s - T_STAGING_S) / T_CLIMB_S)
            pos = [p0[k] + u * (p_climb[k] - p0[k]) for k in range(3)]
            return np.array(pos, dtype=float), yaw0, "1. CLIMB & DISPATCH"
        t_tr0 = T_STAGING_S + T_CLIMB_S
        if t_s <= t_tr0 + T_TRANSIT_S:
            u = _min_jerk((t_s - t_tr0) / T_TRANSIT_S)
            wps = [p_climb] + [list(w) for w in tspec.get("route_waypoints_ned_m", ())] + [p_goal]
            pos = _smooth_path_eval(wps, u, corner_radius=3.0)
            yaw = wrap(yaw0 + u * wrap(yaw_goal - yaw0))
            return np.array(pos, dtype=float), yaw, f"2. TRANSIT -> {tname}"
        return np.array(p_goal, dtype=float), yaw_goal, f"3. INSPECT {tname}"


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
    import json
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def command_drones(client, planner, agents, t_s):
    """Closed-loop feedforward + PD velocity & yaw tracker driving 5 UnrealZoo drones."""
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw, _ = planner.pose_ned(name, t_s)
        tgt_next_ned, desired_yaw_next, _ = planner.pose_ned(name, t_s + STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.2 * err_ue - 0.18 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        ff_yaw = wrap(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((1.8 * yaw_err + 0.8 * ff_yaw) / 36.0, -0.5, 0.5))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, trails, x0, y0, w, h):
    """Top-down Cargo Port XY mini-map showing Red Crane, Bay-2 Stack, Blue Ship, East Pad, and 5 drones."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "PORT XY MINI-MAP (+Y NORTH ^, +X EAST ->)", (x0 + 10, y0 + 20),
                font, 0.39, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - (-62.0)) / 98.0
        v = (26.0 - ym) / 72.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    # Blue cargo ship along west quay
    s1, s2 = to_px(-55.0, 20.0), to_px(-49.0, -34.0)
    cv2.rectangle(canvas, s1, s2, (145, 100, 40), -1)
    t3m = to_px(-51.94, -25.0)
    cv2.circle(canvas, t3m, 5, (255, 209, 102), -1)
    cv2.putText(canvas, "T3 SHIP", (t3m[0] + 7, t3m[1] + 4), font, 0.31, (255, 209, 102), 1, cv2.LINE_AA)

    # Red gantry crane footprint
    c1, c2 = to_px(-45.0, 19.0), to_px(-33.0, 11.0)
    cv2.rectangle(canvas, c1, c2, (55, 65, 190), -1)
    cv2.putText(canvas, "T1 CRANE", (c2[0] + 4, c1[1] + 10), font, 0.31, (110, 130, 255), 1, cv2.LINE_AA)

    # Bay-1, Bay-2 (T2), Bay-3 container stacks
    for lbl, x_rng, y_rng, fill, edge in (
        ("BAY-3", (-0.9, 14.1), (16.4, 28.6), (44, 52, 64), (95, 110, 128)),
        ("T2 BAY-2", (-0.9, 14.1), (-6.6, 5.6), (40, 88, 76), (52, 211, 153)),
        ("BAY-1", (-0.9, 14.1), (-29.6, -17.4), (44, 52, 64), (95, 110, 128)),
    ):
        b1, b2 = to_px(x_rng[0], y_rng[1]), to_px(x_rng[1], y_rng[0])
        cv2.rectangle(canvas, b1, b2, fill, -1)
        cv2.rectangle(canvas, b1, b2, edge, 1)
        if "T2" in lbl:
            cv2.putText(canvas, lbl, (b1[0] + 2, b1[1] - 4), font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    # East apron unified staging/standby zone
    sz = task["staging_zone"]
    sc_px = to_px(*sz["center_xy_ned_m"])
    sr_px = int(round(sz["radius_m"] / 98.0 * (w - pad_l - pad_r)))
    cv2.circle(canvas, sc_px, sr_px, (24, 58, 48), -1)
    cv2.circle(canvas, sc_px, sr_px, (52, 211, 153), 1)
    cv2.putText(canvas, "EAST PAD", (sc_px[0] - 26, sc_px[1] + sr_px + 12), font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in (trails.get(n) or [])[-160:]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, DRONE_COLORS_BGR[n], 1, cv2.LINE_AA)
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 4, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 5, pt[1] + 4), font, 0.34, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    joint_hold_s=0.0,
    trails=None,
    planner=None,
):
    """Compose 1920x1080 BGR frame: overview + 5 FPV rows +Cargo Port minimap & HUD."""
    if fm is None:
        fm = frame_metrics(task, agents)
    trails = trails or {}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if "inspection_complete" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  JOINT HOLD {joint_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "targets_occupied" in milestones:
        status_text = f"3-TARGET STEADY HOLD  {joint_hold_s:.2f}s / {task['criteria']['inspection_hold_s']:.1f}s"
        status_color = (255, 209, 102)
    elif "dispatch_and_standby" in milestones:
        status_text = "3 ACTIVE DISPATCHED  |  2 SURPLUS AT EAST PAD"
        status_color = (87, 222, 255)
    else:
        status_text = "0. UNIFIED EAST APRON STAGING"
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L1-8b OVER-ALLOCATION DISPATCH (CARGO PORT NIGHT)",
                (20, 30), font, 0.60, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1120, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (690, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  RED CRANE (T1), CONTAINER STACK BAY-2 (T2), BLUE SHIP (T3)",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 5 FPV rows (each 186 px high -> y=44..974)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    row_h = 186
    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * row_h
        accent = DRONE_COLORS_BGR[name]
        am = fm["agents"][name]
        at = fm["agent_target"][name]
        active_t = next((t for t in TARGET_NAMES if at[t]["on_station"]), None)
        if active_t:
            role_tag = f"ON {active_t}"
            state_col = (52, 211, 153)
        elif not am["in_staging_zone"]:
            role_tag = "ACTIVE TRANSIT"
            state_col = (87, 222, 255)
        elif planner is not None and name in planner.drone_to_target:
            role_tag = f"DISPATCH->{planner.drone_to_target[name]}"
            state_col = (255, 209, 102)
        else:
            role_tag = "STANDBY PAD"
            state_col = (182, 114, 244)

        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 22), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 22), accent, -1)
        cv2.putText(canvas, f"{name}  |  {role_tag}  (Cam -20d)", (1296, y0 + 16),
                    font, 0.43, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (288, 162), interpolation=cv2.INTER_AREA)
        canvas[y0 + 22:y0 + 184, 1280:1568] = fpv
        cv2.rectangle(canvas, (1568, y0 + 22), (1920, y0 + 184), (22, 27, 35), -1)

        px, py, pz = agents[name]["position_world_ned_m"]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m Y:{py:+6.2f}m", (226, 232, 240)),
            (f"Alt:{-pz:5.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"State: {role_tag}", state_col),
            (f"PadDist:{am['staging_xy_dist_m']:4.1f}m  Col:{'YES' if col_flag else '0'}",
             (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for j, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1578, y0 + 50 + j * 34), font, 0.40, col, 1, cv2.LINE_AA)

    # Bottom-left milestone pills (4 milestones)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "1. UNIFIED STAGING"),
        ("dispatch_and_standby", "2. 3+2 DISPATCH"),
        ("targets_occupied", "3. 3/3 TARGETS OCCUPIED"),
        ("inspection_complete", "4. INSPECTION HOLD"),
    )
    pill_w = 304
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 10)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.43, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.39, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, 16, 834, 544, 232)

    # Bottom-middle metrics card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    pt = fm["per_target"]
    t_summary = "  ".join(
        f"{t}:{','.join(pt[t]['on_station_drones']) or '--'}" for t in TARGET_NAMES
    )
    in_pad = [n for n in NAMES if fm["agents"][n]["in_staging_zone"]]
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    lines = [
        ("OVER-ALLOCATION DISPATCH (5 DRONES -> 3 LANDMARKS)", (87, 222, 255), 0.47, 2),
        (f"Landmarks: {t_summary}", (226, 232, 240), 0.41, 1),
        (f"East Pad Drones ({len(in_pad)}): [{','.join(in_pad) or '--'}]   MaxConc: {fm['max_concurrency_observed']}/1",
         (52, 211, 153) if fm["max_concurrency_observed"] <= 1 else (248, 113, 113), 0.41, 1),
        (f"Joint Hold: {joint_hold_s:.2f}s / {task['criteria']['inspection_hold_s']:.1f}s   Max Spd: {fm['max_speed_mps']:4.2f}m/s",
         (203, 213, 225), 0.41, 1),
        (f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)  DW: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card
    cv2.rectangle(canvas, (1294, 980), (1906, 1070), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1294, 980), (1906, 984), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.47, 2),
        (f"Scene: ContainerYard_Night (UE 5.7)  |  {HZ}Hz Lockstep  |  5 Drones", (203, 213, 225), 0.39, 1),
        ("Permutation-Invariant Staging Pad  |  Omnidirectional FOV Standoff", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1308, 1009 + idx * 26), font, sc, col, th, cv2.LINE_AA)
    return canvas
