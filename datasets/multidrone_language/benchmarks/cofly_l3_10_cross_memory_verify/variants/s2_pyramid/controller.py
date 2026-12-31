"""Closed-loop controller, 3D stone pillars + color cue builder, and 1080p HUD renderer for CoFly-S L3-10 S2."""
from fractions import Fraction
import math
from pathlib import Path
import time

import av
import cv2
import numpy as np

from evaluator import (
    NAMES,
    frame_metrics,
    ned_m_to_ue_cm,
    ring_point_ned,
    wrap_deg,
    yaw_toward_xy,
)

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6
DEMO_W = 1920
DEMO_H = 1080

T_STAGING_HOLD_S = 0.40
T_R1_APPROACH_S = 2.40
T_R1_HOP_S = 4.50
T_NORTH_BYPASS_S = 5.00
T_EAST_TURN_S = 6.50
T_EAST_APPROACH_S = 4.50
T_RECALL_TRANSIT_S = 11.00
T_ORBIT_SETTLE_S = 0.50
T_ORBIT_S = 18.00
T_ORBIT_RAMP_S = 3.20
T_VERIFY_TRANSIT_S = 6.50
T_FINAL_HOLD_S = 2.40

TOTAL_MOTION_S = (
    T_STAGING_HOLD_S
    + T_R1_APPROACH_S
    + 2 * T_R1_HOP_S
    + 3 * 0.80
    + T_NORTH_BYPASS_S
    + T_EAST_TURN_S
    + T_EAST_APPROACH_S
    + 0.80
    + T_RECALL_TRANSIT_S
    + T_ORBIT_SETTLE_S
    + T_ORBIT_S
    + T_VERIFY_TRANSIT_S
    + T_FINAL_HOLD_S
)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (102, 209, 255),
}

PALETTE_BGR = {
    "red": (45, 45, 235),
    "blue": (245, 130, 45),
    "yellow": (35, 205, 245),
}

CUBE_BP_PATH = "/Game/HumanCharacter/ThirdPersonBP/Blueprints/cube.Cube"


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
        self.stream.options = {"crf": "25", "preset": "fast", "threads": "2", "bf": "0"}
        self.last_pts = None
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


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_ORBIT_S:
        return target_arc_deg
    t_const = T_ORBIT_S - 2.0 * T_ORBIT_RAMP_S
    omega = target_arc_deg / (t_const + T_ORBIT_RAMP_S)
    if s < T_ORBIT_RAMP_S:
        return omega * T_ORBIT_RAMP_S * _min_jerk_integral(s / T_ORBIT_RAMP_S)
    if s <= T_ORBIT_RAMP_S + t_const:
        return omega * (0.5 * T_ORBIT_RAMP_S + (s - T_ORBIT_RAMP_S))
    rem = T_ORBIT_S - s
    return target_arc_deg - omega * T_ORBIT_RAMP_S * _min_jerk_integral(rem / T_ORBIT_RAMP_S)


def _quad_bezier(p0, p_mid, p1, u):
    p_ctrl = 2.0 * p_mid - 0.5 * (p0 + p1)
    om = 1.0 - u
    return (om * om) * p0 + (2.0 * om * u) * p_ctrl + (u * u) * p1


def _interp_pose(p0, y0, p1, y1, u, p_mid=None):
    pos = _quad_bezier(p0, p_mid, p1, u) if p_mid is not None else (p0 + u * (p1 - p0))
    yaw = wrap_deg(y0 + u * wrap_deg(y1 - y0))
    return pos, yaw


def _pose_dicts(task):
    stg = task["staging_zone"]["staging"]
    stacks = task["stacks"]
    eg = task["east_gantry"]
    fp = task["flight_plan"]

    def west_pair(sname):
        sc = stacks[sname]
        m_xy = sc["marker_center_ned_m"][:2]
        slots = sc["west_obs_slots_ned_m"]
        return {
            "Drone1": (np.array(slots[0], dtype=float), yaw_toward_xy(slots[0][:2], m_xy)),
            "Drone2": (np.array(slots[1], dtype=float), yaw_toward_xy(slots[1][:2], m_xy)),
        }

    b_xy = eg["beacon_center_ned_m"][:2]
    e_slots = eg["east_obs_slots_ned_m"]
    ny = float(fp["north_bypass_y_ned_m"])
    ex = float(fp["east_aisle_x_ned_m"])

    return {
        "staging": {n: (np.array(stg[n]["world_ned_m"], dtype=float), float(stg[n]["yaw_deg"])) for n in NAMES},
        "Stack-1": west_pair("Stack-1"),
        "Stack-2": west_pair("Stack-2"),
        "Stack-3": west_pair("Stack-3"),
        "north_bypass": {
            "Drone1": (np.array([10.5, ny - 1.5, -16.5], dtype=float), 0.0),
            "Drone2": (np.array([7.5, ny - 5.0, -18.0], dtype=float), 0.0),
        },
        "east_turn": {
            "Drone1": (np.array([ex, ny - 1.5, -21.5], dtype=float), 0.0),
            "Drone2": (np.array([ex, ny - 5.0, -24.8], dtype=float), 0.0),
        },
        "east_vantage": {
            "Drone1": (np.array(e_slots[0], dtype=float), yaw_toward_xy(e_slots[0][:2], b_xy)),
            "Drone2": (np.array(e_slots[1], dtype=float), yaw_toward_xy(e_slots[1][:2], b_xy)),
        },
    }


def reference_pose_ned(task, name, t_s, phase_state=None):
    pd = _pose_dicts(task)
    ps = phase_state or {}

    def _gate_step(start_t, dur, src_key, dst_key, label_move, label_hold, done_key):
        if t_s <= start_t + dur:
            u = _min_jerk((t_s - start_t) / dur) if dur > 0 else 1.0
            p0, y0 = pd[src_key][name]
            p1, y1 = pd[dst_key][name]
            pos, yaw = _interp_pose(p0, y0, p1, y1, u)
            return pos, yaw, label_move, None
        done_t = ps.get(done_key)
        if done_t is None or t_s <= done_t + 0.15:
            p1, y1 = pd[dst_key][name]
            return p1, y1, label_hold, None
        return None, None, None, done_t + 0.15

    if t_s <= T_STAGING_HOLD_S:
        p0, y0 = pd["staging"][name]
        return p0, y0, "0. STAGING"

    stops = (
        (T_R1_APPROACH_S, "staging", "Stack-1", "1. R1 -> PILLAR-1", "1. MEMORIZING PILLAR-1", "stack1_obs_t"),
        (T_R1_HOP_S, "Stack-1", "Stack-2", "1. R1 -> PILLAR-2", "1. MEMORIZING PILLAR-2", "stack2_obs_t"),
        (T_R1_HOP_S, "Stack-2", "Stack-3", "1. R1 -> PILLAR-3", "1. MEMORIZING PILLAR-3", "r1_done_t"),
        (T_NORTH_BYPASS_S, "Stack-3", "north_bypass", "2. TRANSIT -> TEMPLE", "2. NORTH BYPASS", "bypass_t"),
        (T_EAST_TURN_S, "north_bypass", "east_turn", "2. TRANSIT -> TEMPLE", "2. EAST CRUISE", "east_turn_t"),
        (T_EAST_APPROACH_S, "east_turn", "east_vantage", "2. APPROACH TEMPLE", "2. OBSERVING TEMPLE BEACON", "beacon_obs_done_t"),
    )

    cur_t = T_STAGING_HOLD_S
    for dur, src_k, dst_k, lbl_m, lbl_h, d_key in stops:
        pos, yaw, lbl, nxt_t = _gate_step(cur_t, dur, src_k, dst_k, lbl_m, lbl_h, d_key)
        if pos is not None:
            return pos, yaw, lbl
        cur_t = nxt_t

    fp = task["flight_plan"]
    recalled_stack = ps.get("recalled_stack", task["expected_stack"])
    s_center = task["stacks"][recalled_stack]["center_ned_m"][:2]
    r_orb = float(fp["orbit_radius_m"])
    z_orb = float(fp["orbit_z_ned_m"])
    az_start = float(fp["orbit_start_az_deg"])
    target_arc = float(fp["orbit_target_arc_deg"])
    orbit_sign = 1.0 if fp["orbit_direction"] == "clockwise" else -1.0

    p_ev, y_ev = pd["east_vantage"][name]
    orb_entry = np.array(ring_point_ned(s_center, r_orb, az_start, z_orb), dtype=float)
    orb_entry_yaw = wrap_deg(yaw_toward_xy(orb_entry[:2], s_center))

    sb_off = fp["standby_offset_xy_m"]
    standby_pos = np.array([s_center[0] + sb_off[0], s_center[1] + sb_off[1], float(fp["standby_z_ned_m"])], dtype=float)
    standby_yaw = wrap_deg(yaw_toward_xy(standby_pos[:2], s_center))

    oh_off = fp["orbiter_hold_offset_xy_m"]
    orbiter_hold = np.array([s_center[0] + oh_off[0], s_center[1] + oh_off[1], float(fp["orbiter_hold_z_ned_m"])], dtype=float)
    orbiter_hold_yaw = wrap_deg(yaw_toward_xy(orbiter_hold[:2], s_center))

    cu_off = fp["closeup_verify_offset_xy_m"]
    closeup_pos = np.array([s_center[0] + cu_off[0], s_center[1] + cu_off[1], float(fp["closeup_verify_z_ned_m"])], dtype=float)
    closeup_yaw = wrap_deg(yaw_toward_xy(closeup_pos[:2], s_center))

    dt_q = t_s - cur_t
    arrived_orbit_t = ps.get("arrived_orbit_t")
    if name == "Drone1":
        if dt_q <= T_RECALL_TRANSIT_S:
            u = _min_jerk(dt_q / T_RECALL_TRANSIT_S)
            p_mid = np.array([38.0, float(s_center[1]) + 3.0, z_orb - 2.0], dtype=float)
            pos, yaw = _interp_pose(p_ev, y_ev, orb_entry, orb_entry_yaw, u, p_mid=p_mid)
            return pos, yaw, f"3. FIRST-SHOT -> {recalled_stack.upper()}"
        if arrived_orbit_t is None or t_s <= arrived_orbit_t + 0.15:
            return orb_entry, orb_entry_yaw, f"3. ORBIT ENTRY @ {recalled_stack.upper()}"
        s_orb = t_s - (arrived_orbit_t + 0.15)
        if s_orb <= T_ORBIT_S:
            ang = _sweep_angle_at(s_orb, target_arc)
            az = wrap_deg(az_start + orbit_sign * ang)
            pos = np.array(ring_point_ned(s_center, r_orb, az, z_orb), dtype=float)
            yaw = wrap_deg(yaw_toward_xy(pos[:2], s_center))
            return pos, yaw, f"3. ORBIT SURVEY {recalled_stack.upper()}"
        u_h = _min_jerk((s_orb - T_ORBIT_S) / 1.5)
        pos, yaw = _interp_pose(orb_entry, orb_entry_yaw, orbiter_hold, orbiter_hold_yaw, u_h)
        return pos, yaw, f"4. OVERWATCH @ {recalled_stack.upper()}"

    if dt_q <= T_RECALL_TRANSIT_S:
        u = _min_jerk(dt_q / T_RECALL_TRANSIT_S)
        p_mid2 = np.array([42.0, float(s_center[1]) + 5.5, -19.5], dtype=float)
        pos, yaw = _interp_pose(p_ev, y_ev, standby_pos, standby_yaw, u, p_mid=p_mid2)
        return pos, yaw, "3. PEER -> EAST STANDBY"

    orbit_done_t = ps.get("orbit_done_t")
    if orbit_done_t is None or t_s <= orbit_done_t + 0.15:
        return standby_pos, standby_yaw, "3. PEER STANDBY WAIT"

    dt_v = t_s - (orbit_done_t + 0.15)
    if dt_v <= T_VERIFY_TRANSIT_S:
        u = _min_jerk(dt_v / T_VERIFY_TRANSIT_S)
        p_mid_v = np.array([s_center[0], s_center[1] + 9.5, -16.5], dtype=float)
        pos, _ = _interp_pose(standby_pos, standby_yaw, closeup_pos, closeup_yaw, u, p_mid=p_mid_v)
        yaw = wrap_deg(yaw_toward_xy(pos[:2], s_center))
        return pos, yaw, f"4. VERIFIER -> CLOSE-UP {recalled_stack.upper()}"

    return closeup_pos, closeup_yaw, "4. CLOSE-UP VERIFY HOLD"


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
    import json
    return bool(int(json.loads(str(text)).get("Hit", 0)))


def spawn_pbr_cube(client, name, x_cm, y_cm, z_cm, scale_xyz, yaw_deg, rgb):
    res = client.request(f"vset /objects/spawn_from_path {CUBE_BP_PATH} {name} {x_cm:.2f} {y_cm:.2f} {z_cm:.2f}")
    if "error" in str(res).lower():
        raise RuntimeError(f"Failed to spawn {name}: {res}")
    sx, sy, sz = scale_xyz
    client.request(f"vset /object/{name}/scale {sx:.3f} {sy:.3f} {sz:.3f}")
    client.request(f"vset /object/{name}/rotation 0.00 {yaw_deg:.2f} 0.00")
    r, g, b = [int(v) for v in rgb]
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.5 0.4 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def hide_cube_physically(client, name, hidden_ue_cm):
    hx, hy, hz = [float(v) for v in hidden_ue_cm]
    client.request(f"vset /object/{name}/hide")
    client.request(f"vset /object/{name}/location {hx:.2f} {hy:.2f} {hz:.2f}")


def show_cube_physically(client, name, ue_cm, rgb):
    x, y, z = [float(v) for v in ue_cm]
    r, g, b = [int(v) for v in rgb]
    client.request(f"vset /object/{name}/location {x:.2f} {y:.2f} {z:.2f}")
    client.request(f"vset /object/{name}/show")
    client.request(f"vbp {name} set_mat 0 {r / 255.0:.3f} {g / 255.0:.3f} {b / 255.0:.3f} 0.0 0.5 0.4 1 None")
    client.request(f"vset /object/{name}/color {r} {g} {b}")


def spawn_l3_10_props(client, task):
    """Spawn 3 real 3D sandstone pillars, west Red/Blue/Yellow boards, and hidden TempleDispatchBeacon."""
    palette = task["color_palette"]
    stack_colors = task["stack_colors"]
    for sname in task["stack_order"]:
        sc = task["stacks"][sname]
        cx, cy, _ = sc["center_ue_cm"]
        h_m = float(sc["height_up_m"])
        # Sandstone stone pedestal + base plinth
        spawn_pbr_cube(client, sc["pillar_actor"], cx, cy, -58.0 + 0.5 * h_m * 100.0, (4.8, 4.8, h_m), 0.0, (194, 166, 120))
        spawn_pbr_cube(client, f"{sc['pillar_actor']}_Cap", cx, cy, -58.0 + h_m * 100.0 + 35.0, (5.4, 5.4, 0.7), 0.0, (164, 138, 96))

        col = stack_colors[sname]
        rgb = palette[col]["rgb"]
        mx, my, mz = sc["marker_center_ue_cm"]
        sx, sy, sz = sc["marker_size_m"]
        spawn_pbr_cube(client, f"{sc['marker_actor']}_Frame", mx + 12.0, my, mz, (0.25, sy + 0.5, sz + 0.5), 0.0, (242, 242, 242))
        spawn_pbr_cube(client, sc["marker_actor"], mx, my, mz, (sx, sy, sz), 0.0, rgb)

    eg = task["east_gantry"]
    t_col = task["target_color"]
    t_rgb = palette[t_col]["rgb"]
    hx, hy, hz = eg["hidden_ue_cm"]
    bx, by, bz = eg["beacon_center_ue_cm"]
    bsx, bsy, bsz = eg["beacon_size_m"]
    spawn_pbr_cube(client, "TempleBeaconFrame", bx + 40.0, by, bz, (0.6, bsy + 0.8, bsz + 0.8), 0.0, (240, 240, 240))
    spawn_pbr_cube(client, eg["beacon_actor"], hx, hy, hz, (bsx, bsy, bsz), 0.0, t_rgb)
    client.request(f"vset /object/{eg['beacon_actor']}/hide")


def command_drones(client, task, agents, t_s, phase_state=None):
    for name in NAMES:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now, desired_yaw, _ = reference_pose_ned(task, name, t_s, phase_state)
        tgt_next, desired_yaw_next, _ = reference_pose_ned(task, name, t_s + STEP, phase_state)
        tgt_now_ue = np.array(ned_m_to_ue_cm(tgt_now), dtype=float)
        tgt_next_ue = np.array(ned_m_to_ue_cm(tgt_next), dtype=float)
        ff_ue = (tgt_next_ue - tgt_now_ue) / STEP
        err_ue = tgt_now_ue - pos_ue
        v_cmd_ue = ff_ue + 2.00 * err_ue - 0.55 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 1350.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 1350.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 500.0, -1.0, 1.0))
        ff_yaw = wrap_deg(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((2.2 * yaw_err + 1.0 * ff_yaw) / 38.0, -1.0, 1.0))
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")


def _draw_minimap(canvas, task, agents, phase_state, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "PYRAMID XY MINI-MAP (+Y N^, +X E->)", (x0 + 10, y0 + 20), font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - 2.0) / 74.0
        v = (40.0 - ym) / 80.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    ps = phase_state or {}
    boards_removed = bool(ps.get("boards_removed"))
    beacon_lit = bool(ps.get("beacon_revealed"))
    exp_stack = task["expected_stack"]

    for sname in task["stack_order"]:
        sc = task["stacks"][sname]
        bx0, bx1 = sc["bounds_x_ned_m"]
        by0, by1 = sc["bounds_y_ned_m"]
        p1, p2 = to_px(bx0, by1), to_px(bx1, by0)
        is_target = (sname == exp_stack) and bool(ps.get("beacon_observed"))
        border = (87, 222, 255) if is_target else (110, 125, 148)
        cv2.rectangle(canvas, p1, p2, (48, 56, 70), -1)
        cv2.rectangle(canvas, p1, p2, border, 2 if is_target else 1)

        col_name = task["stack_colors"][sname]
        bgr = PALETTE_BGR[col_name]
        if not boards_removed:
            m1 = to_px(bx0 - 1.2, (by0 + by1) * 0.5 + 2.2)
            m2 = to_px(bx0, (by0 + by1) * 0.5 - 2.2)
            cv2.rectangle(canvas, m1, m2, bgr, -1)
        lbl = f"P{sname[-1]}({col_name.upper()[0]})" if not boards_removed else f"P{sname[-1]}[REM]"
        cv2.putText(canvas, lbl, (p1[0] + 2, (p1[1] + p2[1]) // 2 + 4), font, 0.30, (235, 240, 248), 1, cv2.LINE_AA)

    if ps.get("beacon_observed"):
        sc_c = task["stacks"][exp_stack]["center_ned_m"]
        rx_px = max(8, int(round(task["flight_plan"]["orbit_radius_m"] / 74.0 * (w - pad_l - pad_r))))
        ry_px = max(8, int(round(task["flight_plan"]["orbit_radius_m"] / 80.0 * (h - pad_t - pad_b))))
        cv2.ellipse(canvas, to_px(sc_c[0], sc_c[1]), (rx_px, ry_px), 0, 0, 360, (87, 222, 255), 1, cv2.LINE_AA)

    bx, by, _ = task["east_gantry"]["beacon_center_ned_m"]
    bpt = to_px(bx, by)
    b_col = PALETTE_BGR[task["target_color"]] if beacon_lit else (90, 96, 108)
    cv2.circle(canvas, bpt, 7, b_col, -1 if beacon_lit else 1, cv2.LINE_AA)
    cv2.putText(canvas, "TEMPLE", (bpt[0] - 24, bpt[1] + 18), font, 0.28, b_col, 1, cv2.LINE_AA)

    for n in NAMES:
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR[n]
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    phase_state=None,
    orbit_arc_deg=0.0,
    verify_hold_s=0.0,
):
    if fm is None:
        fm = frame_metrics(task, agents)
    if phase_state is None:
        phase_state = {}

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = reference_pose_ned(task, "Drone1", elapsed_s, phase_state)

    t_col = task["target_color"].upper()
    exp_stack = task["expected_stack"]
    if "closeup_verify_hold_complete" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  {t_col}->{exp_stack} VERIFIED"
        status_color = (52, 211, 153)
    elif "first_shot_target_and_orbit" in milestones:
        status_text = f"CLOSE-UP VERIFY {exp_stack}  {verify_hold_s:.2f}s / {task['criteria']['verify_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif phase_state.get("first_visited_stack") == exp_stack:
        status_text = f"ORBIT SURVEY {exp_stack}  ({orbit_arc_deg:5.1f} / 360 deg)"
        status_color = (87, 222, 255)
    elif phase_state.get("beacon_observed"):
        status_text = f"TEMPLE BEACON {t_col} -> 1ST-SHOT {exp_stack}"
        status_color = (255, 209, 102)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-10 (S2) PYRAMID 3D COLOR MEMORY & DELAYED VERIFY",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (690, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  PYRAMID PLAZA: 3 STONE PILLARS & TEMPLE ROOF BEACON",
                (24, 78), font, 0.43, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Memory Scout & Orbit Survey", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Memory Peer & Close-Up Verifier", 354, DRONE_COLORS_BGR["Drone2"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 28), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 28), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}", (1296, y0 + 20), font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (428, 240), interpolation=cv2.INTER_AREA)
        canvas[y0 + 32:y0 + 272, 1286:1714] = fpv
        cv2.rectangle(canvas, (1718, y0 + 30), (1916, y0 + 296), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        spd = fm["speeds_mps"][name]
        yaw = fm["yaws_deg"][name]
        col_flag = agents[name]["collision"]
        strip = [
            (f"X:{px:6.2f}m", (226, 232, 240)),
            (f"Y:{py:+6.2f}m", (226, 232, 240)),
            (f"AGL:{fm['agls_m'][name]:4.1f}m", accent),
            (f"Spd:{spd:4.2f}m/s", (203, 213, 225)),
            (f"Yaw:{yaw:+6.1f}d", (203, 213, 225)),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1726, y0 + 62 + idx * 40), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (1292, 668), (1908, 932), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1292, 668), (1908, 672), (87, 222, 255), -1)
    boards_rem = bool(phase_state.get("boards_removed"))
    beacon_lit = bool(phase_state.get("beacon_revealed"))
    pairs = "  ".join(f"P{s[-1]}={task['stack_colors'][s].upper()}" for s in task["stack_order"])
    b_str = "PHYSICALLY REMOVED" if boards_rem else f"VISIBLE ({len(phase_state.get('west_obs_done', ())) }/3 obs)"
    e_str = f"LIT: {t_col}" if beacon_lit else "OFF (Hidden until R1 complete)"
    first_st = phase_state.get("first_visited_stack", "--")
    mem_lines = [
        ("3D PHYSICAL CUES & MEMORY RECALL STATUS", (87, 222, 255), 0.47, 2),
        (f"West Pairing: {pairs}", (52, 211, 153) if len(phase_state.get("west_obs_done", ())) == 3 else (203, 213, 225), 0.41, 1),
        (f"West Color Boards: {b_str}", (255, 209, 102) if boards_rem else (52, 211, 153), 0.41, 1),
        (f"Temple Roof Beacon: {e_str}", PALETTE_BGR[task["target_color"]] if beacon_lit else (203, 213, 225), 0.42, 1),
        (f"First Pillar Visited: {first_st}  (Wrong First = FAIL)", (52, 211, 153) if first_st == exp_stack else (226, 232, 240), 0.41, 1),
        (f"Orbit Survey: {orbit_arc_deg:5.1f} / 300+ deg", (52, 211, 153) if orbit_arc_deg >= 300.0 else (203, 213, 225), 0.41, 1),
        (f"Close-Up Steady Hold: {verify_hold_s:.2f}s / {task['criteria']['verify_hold_s']:.1f}s", (52, 211, 153) if verify_hold_s >= task["criteria"]["verify_hold_s"] else (203, 213, 225), 0.41, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(mem_lines):
        cv2.putText(canvas, text, (1308, 700 + idx * 36), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("round1_west_boards_observed", "1. WEST BOARDS"),
        ("east_beacon_observed", "2. TEMPLE BEACON"),
        ("first_shot_target_and_orbit", "3. 1ST-SHOT+ORBIT"),
        ("closeup_verify_hold_complete", "4. CLOSEUP HOLD"),
    )
    pill_w = 240
    for idx, (m_key, label) in enumerate(pills):
        px = 18 + idx * (pill_w + 10)
        py = 776
        done = m_key in milestones
        bg = (22, 78, 56) if done else (32, 40, 52)
        bd = (52, 211, 153) if done else (74, 88, 108)
        fg = (236, 253, 245) if done else (148, 163, 184)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 34), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 34), bd, 1)
        cv2.putText(canvas, label, (px + 12, py + 23), font, 0.40, fg, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (18, 824), (860, 1064), (24, 30, 40), -1)
    cv2.rectangle(canvas, (18, 824), (860, 1064), (50, 62, 78), 1)
    hud_lines = [
        (f"Target Color: {t_col}  ->  Recalled Pillar: {exp_stack}   |   Min Sep: {fm['min_pair_m']:.2f} m (>= 2.0 m)", (235, 242, 248), 0.48, 1),
        (f"Downwash Clearance: {fm['min_downwash_clearance_m']:+.2f} m   |   Min AGL: {fm['min_agl_m']:.2f} m", (52, 211, 153) if fm["downwash_violations"] == 0 else (248, 113, 113), 0.47, 1),
        (f"Pillar AABB Clearance: {fm['min_stack_aabb_clearance_m']:+.2f} m   |   Collisions: {sum(1 for n in NAMES if agents[n]['collision'])}", (52, 211, 153), 0.47, 1),
        ("UnrealZoo UE 5.7 Pyramid  |  3 Stone Pillars & Temple Roof Beacon  |  10 Hz Lockstep", (148, 163, 184), 0.42, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(hud_lines):
        cv2.putText(canvas, text, (34, 868 + idx * 50), font, sc, col, th, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, phase_state, 876, 824, 390, 240)

    cv2.rectangle(canvas, (1292, 944), (1908, 1064), (24, 30, 40), -1)
    cv2.rectangle(canvas, (1292, 944), (1908, 1064), (50, 62, 78), 1)
    cv2.putText(canvas, "MISSION FLOW:", (1308, 974), font, 0.46, (87, 222, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "1. Observe Red/Blue/Yellow boards on 3 Stone Pillars", (1308, 1002), font, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "2. Boards removed -> Temple Roof Beacon lights target color", (1308, 1026), font, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "3. First-shot direct flight -> >=300d Orbit -> >=1.5s Close-up", (1308, 1050), font, 0.42, (226, 232, 240), 1, cv2.LINE_AA)
    return canvas
