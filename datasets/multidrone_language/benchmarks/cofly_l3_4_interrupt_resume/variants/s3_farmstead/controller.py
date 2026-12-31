"""Closed-loop controller, role-agnostic interrupt-resume planner, and 1920x1080 HUD renderer for CoFly-S L3-4."""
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
    frame_metrics,
    inward_yaw_deg,
    ned_m_to_ue_cm,
    ring_point_ned,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # FixedFrameRate=60.0 -> 6 ticks = 0.10 s = 10 Hz
STREAM_W = 1280
STREAM_H = 720
DEMO_W = 1920
DEMO_H = 1080

# Segment durations (seconds)
T_STAGING_S = 0.50
T_STEP1_TRANSIT_S = 4.00
T_STEP2_TRANSIT_S = 7.50
T_ORBIT_ENTRY_S = 4.60
T_ORBIT_SETTLE_S = 0.80
T_ORBIT_SWEEP_S = 11.40
T_ORBIT_RETURN_S = 4.20
T_STEP3_TRANSIT_S = 7.50
T_STEP4_TRANSIT_S = 7.00
T_RALLY_TRANSIT_S = 5.50
T_RALLY_HOLD_S = 2.20

ORBIT_SCHEDULE_TOTAL_S = T_ORBIT_ENTRY_S + T_ORBIT_SETTLE_S + T_ORBIT_SWEEP_S + T_ORBIT_RETURN_S

TOTAL_MOTION_S = (
    T_STAGING_S
    + T_STEP1_TRANSIT_S + 1.50
    + T_STEP2_TRANSIT_S + 1.50
    + ORBIT_SCHEDULE_TOTAL_S
    + T_STEP3_TRANSIT_S + 1.50
    + T_STEP4_TRANSIT_S + 1.50
    + T_RALLY_TRANSIT_S + T_RALLY_HOLD_S
)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue
    "Drone2": (153, 211, 52),   # Emerald
    "Drone3": (102, 209, 255),  # Amber
    "Drone4": (182, 114, 244),  # Pink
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
        self.stream.options = {"crf": "29", "preset": "fast", "threads": "2", "bf": "0"}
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


def _lerp_pos(p0, p1, blend):
    return [float(p0[i] + blend * (p1[i] - p0[i])) for i in range(3)]


def _lerp_yaw(y0, y1, blend):
    return wrap(y0 + blend * wrap(y1 - y0))


def build_phase_poses(task, lane_pairs=None, first_mover_lane="LaneA", rally_order=None):
    """Build concrete phase target poses for any valid pair-to-lane & first-mover assignment."""
    drones = tuple(task.get("drones", NAMES))
    if lane_pairs is None:
        roster = task.get("default_roster", {"PairA": list(drones[:2]), "PairB": list(drones[2:])})
        lane_pairs = {"LaneA": tuple(roster["PairA"]), "LaneB": tuple(roster["PairB"])}
    pair_a = tuple(lane_pairs["LaneA"])
    pair_b = tuple(lane_pairs["LaneB"])
    second_mover_lane = "LaneB" if first_mover_lane == "LaneA" else "LaneA"
    first_pair = lane_pairs[first_mover_lane]
    second_pair = lane_pairs[second_mover_lane]

    cps = task["checkpoints"]

    def make_cp_pose(cp_first, cp_second):
        pose = {}
        yaw_1 = float(cps[cp_first]["yaw_deg"])
        yaw_2 = float(cps[cp_second]["yaw_deg"])
        slots_1 = cps[cp_first][f"{first_mover_lane}_slots_ned_m"]
        slots_2 = cps[cp_second][f"{second_mover_lane}_slots_ned_m"]
        for m, sl in zip(first_pair, slots_1):
            pose[m] = {"world_ned_m": list(sl), "yaw_deg": yaw_1}
        for m, sl in zip(second_pair, slots_2):
            pose[m] = {"world_ned_m": list(sl), "yaw_deg": yaw_2}
        return pose

    rz = task["rally_zone"]
    if rally_order is None:
        rally_order = list(pair_a) + list(pair_b)
    rally_pose = {
        n: {"world_ned_m": list(rz["slots_ned_m"][idx]), "yaw_deg": float(rz["yaw_deg"])}
        for idx, n in enumerate(rally_order)
    }

    return {
        "staging": make_cp_pose("P0", "P0"),
        "step1": make_cp_pose("P1", "P0"),
        "step2": make_cp_pose("P1", "P2"),
        "step3": make_cp_pose("P3", "P2"),
        "step4": make_cp_pose("P3", "P4"),
        "rally": rally_pose,
        "first_pair": first_pair,
        "second_pair": second_pair,
        "lane_pairs": lane_pairs,
    }


def desired_state_ned(task, t_s, phase_state=None, *, lane_pairs=None, first_mover_lane="LaneA", rally_order=None):
    """Compute reference NED position, yaw_deg, and phase label for all 4 drones."""
    ps = phase_state or {}
    cfg = build_phase_poses(task, lane_pairs=lane_pairs, first_mover_lane=first_mover_lane, rally_order=rally_order)
    drones = tuple(task.get("drones", NAMES))
    mobile_pair = cfg["first_pair"]

    o1 = task["outlets"]["Outlet@P1"]
    o1_xy = o1["center_ned_m"][:2]
    o1_r = float(o1["orbit_radius_m"])
    o1_z = float(o1["orbit_z_ned_m"])
    sectors = o1["sector_pair_offsets_deg"]
    mobile_sectors = {mobile_pair[0]: sectors[0], mobile_pair[1]: sectors[1]}

    def static_phase(pname, label):
        return (
            {n: list(cfg[pname][n]["world_ned_m"]) for n in drones},
            {n: float(cfg[pname][n]["yaw_deg"]) for n in drones},
            label,
        )

    def interp_phase(p_from, p_to, blend, label):
        return (
            {n: _lerp_pos(cfg[p_from][n]["world_ned_m"], cfg[p_to][n]["world_ned_m"], blend) for n in drones},
            {n: _lerp_yaw(cfg[p_from][n]["yaw_deg"], cfg[p_to][n]["yaw_deg"], blend) for n in drones},
            label,
        )

    if t_s <= T_STAGING_S:
        return static_phase("staging", "0. STAGING AT P0")

    t1_end = T_STAGING_S + T_STEP1_TRANSIT_S
    if t_s <= t1_end:
        return interp_phase("staging", "step1", _min_jerk((t_s - T_STAGING_S) / T_STEP1_TRANSIT_S), "1. ADVANCE P0->P1")

    s1_t = ps.get("step1_t", t1_end + 1.2)
    if ps.get("step1_t") is None or t_s <= s1_t + 0.30:
        return static_phase("step1", "1. SETTLE AT P1")

    t2_start = s1_t + 0.30
    t2_end = t2_start + T_STEP2_TRANSIT_S
    if t_s <= t2_end:
        return interp_phase("step1", "step2", _min_jerk((t_s - t2_start) / T_STEP2_TRANSIT_S), "2. OVERTAKE P0->P2")

    s2_t = ps.get("step2_t", t2_end + 1.2)
    if ps.get("step2_t") is None or t_s <= s2_t + 0.20:
        return static_phase("step2", "2. SETTLE AT P2")

    cmd_t = ps.get("cmd_t", s2_t + 0.20)
    entry_end = cmd_t + T_ORBIT_ENTRY_S
    settle_end = entry_end + T_ORBIT_SETTLE_S
    sweep_end = settle_end + T_ORBIT_SWEEP_S
    ret_end = sweep_end + T_ORBIT_RETURN_S

    if t_s <= entry_end:
        u = _min_jerk((t_s - cmd_t) / T_ORBIT_ENTRY_S)
        pos, yaw = static_phase("step2", "")[:2]
        for n in mobile_pair:
            p_start = cfg["step2"][n]["world_ned_m"]
            p_ent = ring_point_ned(o1_xy, o1_r, mobile_sectors[n]["start_az_deg"], o1_z)
            pos[n] = _lerp_pos(p_start, p_ent, u)
            yaw[n] = _lerp_yaw(float(cfg["step2"][n]["yaw_deg"]), inward_yaw_deg(o1_xy, p_ent[:2]), u)
        return pos, yaw, "3A. INTERRUPT -> OUTLET@P1"

    if t_s <= settle_end:
        pos, yaw = static_phase("step2", "")[:2]
        for n in mobile_pair:
            p_ent = ring_point_ned(o1_xy, o1_r, mobile_sectors[n]["start_az_deg"], o1_z)
            pos[n] = p_ent
            yaw[n] = inward_yaw_deg(o1_xy, p_ent[:2])
        return pos, yaw, "3A. ORBIT ENTRY SETTLE"

    if t_s <= sweep_end:
        u = _min_jerk((t_s - settle_end) / T_ORBIT_SWEEP_S)
        pos, yaw = static_phase("step2", "")[:2]
        for n in mobile_pair:
            az = float(mobile_sectors[n]["start_az_deg"]) + u * float(mobile_sectors[n]["target_arc_deg"])
            p_orb = ring_point_ned(o1_xy, o1_r, az, o1_z)
            pos[n] = p_orb
            yaw[n] = inward_yaw_deg(o1_xy, p_orb[:2])
        return pos, yaw, "3B. ORBIT OUTLET@P1 (OVERWATCH@P2)"

    if t_s <= ret_end:
        u = _min_jerk((t_s - sweep_end) / T_ORBIT_RETURN_S)
        pos, yaw = static_phase("step2", "")[:2]
        for n in mobile_pair:
            p_exit = ring_point_ned(o1_xy, o1_r, mobile_sectors[n]["end_az_deg"], o1_z)
            p_ret = cfg["step2"][n]["world_ned_m"]
            pos[n] = _lerp_pos(p_exit, p_ret, u)
            yaw[n] = _lerp_yaw(inward_yaw_deg(o1_xy, p_exit[:2]), float(cfg["step2"][n]["yaw_deg"]), u)
        return pos, yaw, "3C. RETURN TO LANE"

    int_done_t = ps.get("interrupt_done_t", ret_end)
    if ps.get("interrupt_done_t") is None or t_s <= int_done_t:
        return static_phase("step2", "3C. LANE RECOVERED")

    t3_start = int_done_t
    t3_end = t3_start + T_STEP3_TRANSIT_S
    if t_s <= t3_end:
        return interp_phase("step2", "step3", _min_jerk((t_s - t3_start) / T_STEP3_TRANSIT_S), "4. RESUME P1->P3")

    s3_t = ps.get("step3_t", t3_end + 1.2)
    if ps.get("step3_t") is None or t_s <= s3_t + 0.30:
        return static_phase("step3", "4. SETTLE AT P3")

    t4_start = s3_t + 0.30
    t4_end = t4_start + T_STEP4_TRANSIT_S
    if t_s <= t4_end:
        return interp_phase("step3", "step4", _min_jerk((t_s - t4_start) / T_STEP4_TRANSIT_S), "5. OVERTAKE P2->P4")

    s4_t = ps.get("step4_t", t4_end + 1.2)
    if ps.get("step4_t") is None or t_s <= s4_t + 0.30:
        return static_phase("step4", "5. SETTLE AT P4")

    t5_start = s4_t + 0.30
    t5_end = t5_start + T_RALLY_TRANSIT_S
    if t_s <= t5_end:
        return interp_phase("step4", "rally", _min_jerk((t_s - t5_start) / T_RALLY_TRANSIT_S), "6. RENDEZVOUS -> RALLY")

    return static_phase("rally", "6. UNIFIED RALLY HOLD")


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
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def command_drones(client, task, agents, t_s, phase_state=None, *, lane_pairs=None, first_mover_lane="LaneA"):
    """Closed-loop feedforward + PD velocity tracker + yaw rotation for UnrealZoo BP_Drone_customized."""
    drones = tuple(task.get("drones", NAMES))
    pos_now_map, yaw_now_map, _ = desired_state_ned(
        task, t_s, phase_state, lane_pairs=lane_pairs, first_mover_lane=first_mover_lane
    )
    pos_next_map, _, _ = desired_state_ned(
        task, t_s + STEP, phase_state, lane_pairs=lane_pairs, first_mover_lane=first_mover_lane
    )
    for name in drones:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now = np.array(ned_m_to_ue_cm(pos_now_map[name]), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(pos_next_map[name]), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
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

        desired_yaw = float(yaw_now_map[name])
        yaw_err = wrap(desired_yaw - float(agents[name]["yaw_deg"]))
        if abs(yaw_err) > 0.4:
            client.request(f"vbp {name} set_rotation {desired_yaw - 180.0:.2f}")
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} 0.0000")


def _draw_minimap(canvas, task, agents, x0, y0, w, h):
    """Top-down PostSoviet_Village Lakeside Road XY mini-map showing Lane A/B, P0..P4, Outlet@P1 ring, Rally."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "RIVERBANK EMBANKMENT XY MAP (+Y NORTH ->, P1..P4)", (x0 + 10, y0 + 20),
                font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 14
    y_vals = [cp["y_ned_m"] for cp in task["checkpoints"].values()] + list(task["rally_zone"]["y_ned_m_range"])
    x_vals = [o["center_ned_m"][0] for o in task["outlets"].values()] + [task["criteria"]["patrol_x_max_m"]]
    y_lo, y_hi = min(y_vals) - 4.0, max(y_vals) + 4.0
    x_lo, x_hi = min(x_vals) - 8.0, max(x_vals) + 4.0
    y_span = max(10.0, y_hi - y_lo)
    x_span = max(10.0, x_hi - x_lo)

    def to_px(xm, ym):
        u = (ym - y_lo) / y_span
        v = (x_hi - xm) / x_span
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    la = task["lanes"]["LaneA"]["x_ned_m_range"]
    lb = task["lanes"]["LaneB"]["x_ned_m_range"]
    o1_x = task["outlets"]["Outlet@P1"]["center_ned_m"][0]
    cv2.rectangle(canvas, to_px(o1_x + 1.0, y_lo + 2.0), to_px(x_lo + 1.0, y_hi - 2.0), (54, 42, 32), -1)
    cv2.putText(canvas, "RIVERBANK STRUCTURES & OUTLETS", (to_px(o1_x - 3.5, y_lo + 22.0)[0], to_px(o1_x - 3.5, y_lo + 22.0)[1]),
                font, 0.31, (165, 205, 235), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, to_px(la[1], y_lo + 2.0), to_px(la[0], y_hi - 2.0), (35, 50, 62), -1)
    cv2.rectangle(canvas, to_px(lb[1], y_lo + 2.0), to_px(lb[0], y_hi - 2.0), (48, 42, 32), -1)
    cv2.putText(canvas, "A", to_px(0.5 * (la[0] + la[1]), y_lo + 1.0), font, 0.33, (153, 211, 52), 1, cv2.LINE_AA)
    cv2.putText(canvas, "B", to_px(0.5 * (lb[0] + lb[1]), y_lo + 1.0), font, 0.33, (102, 209, 255), 1, cv2.LINE_AA)

    rz = task["rally_zone"]
    ra = to_px(rz["x_ned_m_range"][1], rz["y_ned_m_range"][0])
    rb = to_px(rz["x_ned_m_range"][0], rz["y_ned_m_range"][1])
    cv2.rectangle(canvas, ra, rb, (24, 58, 48), -1)
    cv2.rectangle(canvas, ra, rb, (52, 211, 153), 1)
    cv2.putText(canvas, "RALLY", (ra[0] - 8, ra[1] - 4), font, 0.31, (52, 211, 153), 1, cv2.LINE_AA)

    for cp_name, cp in task["checkpoints"].items():
        ym = cp["y_ned_m"]
        p_t = to_px(la[0] - 2.0, ym)
        p_b = to_px(lb[1] + 2.0, ym)
        cv2.line(canvas, p_t, p_b, (110, 124, 142), 1)
        cv2.putText(canvas, cp_name, (p_b[0] - 7, p_b[1] + 12), font, 0.32, (203, 213, 225), 1, cv2.LINE_AA)

    # Outlet@P1..P4 markers + 5.5m orbit ring around Outlet@P1
    o1 = task["outlets"]["Outlet@P1"]
    o1c = o1["center_ned_m"]
    c_px = to_px(o1c[0], o1c[1])
    r_px_x = abs(to_px(o1c[0], o1c[1] + o1["orbit_radius_m"])[0] - c_px[0])
    r_px_y = abs(to_px(o1c[0] + o1["orbit_radius_m"], o1c[1])[1] - c_px[1])
    cv2.ellipse(canvas, c_px, (r_px_x, r_px_y), 0, 0, 360, (87, 222, 255), 1, cv2.LINE_AA)
    for oname, oinfo in task["outlets"].items():
        oc = oinfo["center_ned_m"]
        opx = to_px(oc[0], oc[1])
        col = (87, 222, 255) if oname == "Outlet@P1" else (160, 174, 192)
        cv2.circle(canvas, opx, 4, col, -1, cv2.LINE_AA)

    for n in task.get("drones", NAMES):
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 6, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    phase_state=None,
    lane_pairs=None,
    first_mover_lane="LaneA",
    min_orbit_arc_deg=0.0,
    overwatch_max_drift_m=0.0,
    interrupt_elapsed_s=0.0,
    role_swaps=0,
):
    """Compose crisp 1920x1080 BGR composite frame: overview + 4 FPVs + L3-4 HUD."""
    drones = tuple(task.get("drones", NAMES))
    if lane_pairs is None:
        roster = task.get("default_roster", {"PairA": list(drones[:2]), "PairB": list(drones[2:])})
        lane_pairs = {"LaneA": tuple(roster["PairA"]), "LaneB": tuple(roster["PairB"])}
    if fm is None:
        fm = frame_metrics(task, agents, lane_pairs=lane_pairs)

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = desired_state_ned(
        task, elapsed_s, phase_state, lane_pairs=lane_pairs, first_mover_lane=first_mover_lane
    )

    ps = phase_state or {}
    in_interrupt = ps.get("cmd_t") is not None and ps.get("interrupt_done_t") is None
    mobile_lane = first_mover_lane
    overwatch_lane = "LaneB" if mobile_lane == "LaneA" else "LaneA"

    if "rally_rendezvous_hold" in milestones:
        status_text = "ALL MILESTONES PASSED  |  RALLY HOLD OK"
        status_color = (52, 211, 153)
    elif in_interrupt:
        status_text = f"INTERRUPT CMD: ORBIT OUTLET@P1 ({min_orbit_arc_deg:03.0f}d) | OW@P2"
        status_color = (87, 222, 255)
    elif "interrupt_orbit_outlet_p1_completed" in milestones and "resume_patrol_p3_p4_settled" not in milestones:
        status_text = "RESUME FROM FIRST UNVISITED P3 (NO SKIP / NO REDO)"
        status_color = (255, 209, 102)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, f"COFLY-S BENCH  |  {task['task_id']} INTERRUPT ORBIT & RESUME (FARMSTEAD)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (985, 30), font, 0.53, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    # Main overview panel
    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (760, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  STONEPINEFOREST RIVERBANK: P1..P4 & CULVERT@P1",
                (24, 78), font, 0.44, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 FPV rows
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    leader_lane = fm["leader_lane"]
    pitch_lbl = int(round(float(task["camera"]["mount_pitch_deg"])))
    for idx, name in enumerate(drones):
        y0 = 44 + idx * 224
        accent = DRONE_COLORS_BGR[name]
        am = fm["agents"][name]
        dlane = am["assigned_lane"]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {dlane}  (Cam {pitch_lbl}d)", (1296, y0 + 18),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        if fm["rally_ok"]:
            role_lbl, role_col = "RALLY", (52, 211, 153)
        elif in_interrupt and dlane == mobile_lane:
            role_lbl, role_col = "ORBIT O1", (87, 222, 255)
        elif in_interrupt and dlane == overwatch_lane:
            role_lbl, role_col = "OW @ P2", (52, 211, 153)
        elif leader_lane == dlane:
            role_lbl, role_col = "LEAD", (52, 211, 153)
        elif leader_lane is not None:
            role_lbl, role_col = "REAR", (255, 209, 102)
        else:
            role_lbl, role_col = "SYNC", (87, 222, 255)
        col_flag = agents[name]["collision"]
        lane_lbl = "ORBIT" if (in_interrupt and dlane == mobile_lane) else ("OK" if am["in_assigned_lane"] else "OUT")
        strip = [
            (f"X:{px:7.1f} Y:{py:+7.1f}", (226, 232, 240)),
            (f"Alt:{-pz:5.2f}m  Spd:{am['speed_mps']:4.2f}m/s", accent),
            (f"Yaw:{am['yaw_deg']:+6.1f}d  {role_lbl}", role_col),
            (f"Lane:{lane_lbl}  RalErr:{am['rally_error_m']:4.1f}m", (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for row_i, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + row_i * 34), font, 0.39, col, 1, cv2.LINE_AA)

    # Bottom-left 5 synced milestone pills
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("initial_leapfrog_p1_p2_settled", "1. LEAPFROG P1->P2"),
        ("interrupt_orbit_outlet_p1_completed", "2. ORBIT OUTLET@P1"),
        ("resume_patrol_p3_p4_settled", "3. RESUME P3->P4"),
        ("rally_rendezvous_hold", "4. RALLY HOLD"),
    )
    pill_w = 242
    for idx, (key, title) in enumerate(pills):
        px = 16 + idx * (pill_w + 9)
        py = 774
        done = key in milestones
        active = (not done) and (idx == len(milestones))
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 8, py + 21), font, 0.40, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 40), font, 0.37, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, 16, 834, 544, 232)

    # Bottom-middle L3-4 telemetry card
    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in drones)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    ow_str = ",".join(d[-1] for d in lane_pairs[overwatch_lane])
    mob_str = ",".join(d[-1] for d in lane_pairs[mobile_lane])
    p3_y = task["checkpoints"]["P3"]["y_ned_m"]
    lines = [
        ("INTERRUPT ORBIT & BREAKPOINT RESUME HUD", (87, 222, 255), 0.48, 2),
        (f"Target: Outlet@P1 (Mob:D{mob_str})   OW@P2: D{ow_str} (Drift:{overwatch_max_drift_m:.2f}m)",
         (52, 211, 153) if overwatch_max_drift_m <= 0.85 else (248, 113, 113), 0.39, 1),
        (f"Orbit Arc: {min_orbit_arc_deg:5.1f}d (>=180)   Int Time: {interrupt_elapsed_s:4.1f}s (<=26.0s)",
         (52, 211, 153) if min_orbit_arc_deg >= 180.0 else (226, 232, 240), 0.41, 1),
        (f"Resume Point: P3 (Y={p3_y:.0f}m)   Role Swaps: {role_swaps}/3   LaneGap: {fm['lane_gap_m']:.2f}m",
         (203, 213, 225), 0.40, 1),
        (f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)  DW Clear: {fm['min_downwash_clearance_m']:+.2f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    la_s = task["lanes"]["LaneA"]["x_ned_m_slots"]
    lb_s = task["lanes"]["LaneB"]["x_ned_m_slots"]
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        (f"Scene: {task['map']} (UnrealZoo UE 5.7)  |  Autonomous Pairs", (203, 213, 225), 0.39, 1),
        (f"Lanes: A({la_s[0]:.1f},{la_s[1]:.1f}) B({lb_s[0]:.1f},{lb_s[1]:.1f})  |  {HZ}Hz Lockstep", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
