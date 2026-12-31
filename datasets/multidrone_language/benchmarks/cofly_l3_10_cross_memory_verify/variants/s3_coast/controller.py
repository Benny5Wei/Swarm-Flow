"""Closed-loop controller, AirSim Coast helpers, and 1080p HUD renderer for CoFly-S L3-10 S3."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
if (DATA / "service").is_dir():
    sys.path.insert(0, str(DATA / "service"))
    try:
        import cosysairsim as air  # noqa: E402
        from image_capture import ImageCapture  # noqa: E402
        from landmark_framing import quaternion, xyz  # noqa: E402
        from runtime import CameraRig, apply_collection_lighting  # noqa: E402
    except Exception:  # pragma: no cover - offline unit test environments without airsim
        air = None
        ImageCapture = None
        CameraRig = None
        apply_collection_lighting = None
        quaternion = xyz = None
else:  # pragma: no cover
    air = None
    ImageCapture = None
    CameraRig = None
    apply_collection_lighting = None
    quaternion = xyz = None

from evaluator import (  # noqa: E402
    NAMES,
    frame_metrics,
    ring_point_ned,
    wrap_deg,
    yaw_toward_xy,
)

HZ = 10
STEP = 1.0 / HZ
MAX_SPEED_MPS = 13.5
DEMO_W = 1920
DEMO_H = 1080

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

T_STAGING_HOLD_S = 0.40
T_R1_APPROACH_S = 7.00
T_R1_HOP_S = 6.00
T_LIGHTHOUSE_BYPASS_S = 3.50
T_EAST_APPROACH_S = 4.50
T_RECALL_TRANSIT_S = 13.00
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
    + T_LIGHTHOUSE_BYPASS_S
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


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _interp_pose(p0, y0, p1, y1, u, *, p_mid=None):
    b = _min_jerk(u)
    p0_a = np.asarray(p0, dtype=float)
    p1_a = np.asarray(p1, dtype=float)
    if p_mid is None:
        pos = p0_a + b * (p1_a - p0_a)
    else:
        pm_a = np.asarray(p_mid, dtype=float)
        pos = ((1.0 - b) ** 2) * p0_a + 2.0 * (1.0 - b) * b * pm_a + (b**2) * p1_a
    yaw = wrap_deg(y0 + b * wrap_deg(y1 - y0))
    return pos, yaw


def _sweep_angle_at(s_orb, target_arc_deg):
    s_orb = min(T_ORBIT_S, max(0.0, float(s_orb)))
    t_r = T_ORBIT_RAMP_S
    v_peak = target_arc_deg / (T_ORBIT_S - t_r)
    if s_orb <= t_r:
        u = s_orb / t_r
        return v_peak * t_r * (u**3 - 0.5 * u**4)
    if s_orb <= T_ORBIT_S - t_r:
        return v_peak * (0.5 * t_r + (s_orb - t_r))
    rem = T_ORBIT_S - s_orb
    u = rem / t_r
    return target_arc_deg - v_peak * t_r * (u**3 - 0.5 * u**4)


def _pose_dicts(task):
    stg = task["staging_zone"]["staging"]
    stacks = task["stacks"]

    def west_pair(sname):
        sc = stacks[sname]
        m_xy = sc["marker_center_ned_m"][:2]
        p1, p2 = sc["west_obs_slots_ned_m"]
        return {
            "Drone1": (np.array(p1, dtype=float), yaw_toward_xy(p1[:2], m_xy)),
            "Drone2": (np.array(p2, dtype=float), yaw_toward_xy(p2[:2], m_xy)),
        }

    eg = task["east_gantry"]
    b_xy = eg["beacon_center_ned_m"][:2]
    e_slots = eg["east_obs_slots_ned_m"]

    return {
        "staging": {n: (np.array(stg[n]["world_ned_m"], dtype=float), float(stg[n]["yaw_deg"])) for n in NAMES},
        "Stack-1": west_pair("Stack-1"),
        "Stack-2": west_pair("Stack-2"),
        "Stack-3": west_pair("Stack-3"),
        "lighthouse_turn": {
            "Drone1": (np.array([72.0, -6.0, -24.5], dtype=float), -160.0),
            "Drone2": (np.array([68.0, -3.0, -26.0], dtype=float), -160.0),
        },
        "east_vantage": {
            "Drone1": (np.array(e_slots[0], dtype=float), yaw_toward_xy(e_slots[0][:2], b_xy)),
            "Drone2": (np.array(e_slots[1], dtype=float), yaw_toward_xy(e_slots[1][:2], b_xy)),
        },
    }


def _recall_midpoint(recalled_stack: str) -> tuple[list[float], list[float]]:
    if recalled_stack == "Stack-1":
        return [42.0, 16.0, -16.0], [39.0, 12.0, -18.5]
    if recalled_stack == "Stack-2":
        return [78.0, 28.0, -14.0], [74.0, 25.0, -17.5]
    return [71.0, 2.0, -14.0], [68.0, -1.0, -17.5]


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
        ready_t = max(start_t + dur, done_t) + 0.15 if done_t is not None else None
        if ready_t is None or t_s <= ready_t:
            p1, y1 = pd[dst_key][name]
            return p1, y1, label_hold, None
        return None, None, None, ready_t

    if t_s <= T_STAGING_HOLD_S:
        p0, y0 = pd["staging"][name]
        return p0, y0, "0. STAGING"

    stops = (
        (T_R1_APPROACH_S, "staging", "Stack-1", "1. R1 -> TURBINE-1", "1. MEMORIZING TURBINE-1", "stack1_obs_t"),
        (T_R1_HOP_S, "Stack-1", "Stack-2", "1. R1 -> TURBINE-2", "1. MEMORIZING TURBINE-2", "stack2_obs_t"),
        (T_R1_HOP_S, "Stack-2", "Stack-3", "1. R1 -> TURBINE-3", "1. MEMORIZING TURBINE-3", "r1_done_t"),
        (T_LIGHTHOUSE_BYPASS_S, "Stack-3", "lighthouse_turn", "2. TRANSIT -> LIGHTHOUSE", "2. LIGHTHOUSE APPROACH", "bypass_t"),
        (T_EAST_APPROACH_S, "lighthouse_turn", "east_vantage", "2. APPROACH LIGHTHOUSE", "2. OBSERVING LIGHTHOUSE BEACON", "beacon_obs_done_t"),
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

    mid1, mid2 = _recall_midpoint(recalled_stack)
    dt_q = t_s - cur_t
    arrived_orbit_t = ps.get("arrived_orbit_t")
    if name == "Drone1":
        if dt_q <= T_RECALL_TRANSIT_S:
            u = _min_jerk(dt_q / T_RECALL_TRANSIT_S)
            pos, yaw = _interp_pose(p_ev, y_ev, orb_entry, orb_entry_yaw, u, p_mid=mid1)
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
        pos, yaw = _interp_pose(p_ev, y_ev, standby_pos, standby_yaw, u, p_mid=mid2)
        return pos, yaw, "3. PEER -> WEST STANDBY"

    orbit_done_t = ps.get("orbit_done_t")
    if orbit_done_t is None or t_s <= orbit_done_t + 0.15:
        return standby_pos, standby_yaw, "3. PEER STANDBY WAIT"

    dt_v = t_s - (orbit_done_t + 0.15)
    if dt_v <= T_VERIFY_TRANSIT_S:
        u = _min_jerk(dt_v / T_VERIFY_TRANSIT_S)
        p_mid_v = np.array([s_center[0] - 11.0, s_center[1] - 15.0, -14.5], dtype=float)
        pos, _ = _interp_pose(standby_pos, standby_yaw, closeup_pos, closeup_yaw, u, p_mid=p_mid_v)
        yaw = wrap_deg(yaw_toward_xy(pos[:2], s_center))
        return pos, yaw, f"4. VERIFIER -> CLOSE-UP {recalled_stack.upper()}"

    return closeup_pos, closeup_yaw, "4. CLOSE-UP VERIFY HOLD"


def setup_cameras(client, task, spawn_origins):
    """Configure Drone1/Drone2 downward-pitched cameras and static overview camera."""
    cam_cfg = task["camera"]
    ov_cfg = task["overview_camera"]
    pitch = math.radians(float(cam_cfg["mount_pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in NAMES:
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
    anchor_drone = NAMES[0]
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name=anchor_drone,
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name=anchor_drone)
    return ImageCapture(client, tuple(NAMES), mode="batch")


def read_observations(client, spawn_origins):
    """Read synchronized kinematics and collision flags across paused Coast drones."""
    agents = {}
    stamps = []
    for name in NAMES:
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


def read_images(capture, task, spawn_origins, agents, stamp):
    """Read synchronized RGB frames (returned as BGR) for Drone1, Drone2, and overview."""
    _, channels, responses, _, _ = next(capture.groups())
    hfov = float(task["camera"]["hfov_deg"])
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        rgb = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        images[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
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


def prepare_lighting(client):
    apply_collection_lighting(client, {"scene_id": "coast", "capture": {}})
    for cmd in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(cmd)


def command_drones(client, task, agents, t_s, phase_state=None):
    """Send closed-loop feedforward + PD velocity commands in Coast AirSim NED."""
    t_query = t_s + 0.5 * STEP
    for name in NAMES:
        pos = np.array(agents[name]["position_world_ned_m"], dtype=float)
        vel = np.array(agents[name]["velocity_world_ned_mps"], dtype=float)
        tgt_pos, tgt_yaw, _ = reference_pose_ned(task, name, t_query, phase_state)
        tgt_next, _, _ = reference_pose_ned(task, name, t_query + STEP, phase_state)
        tgt_vel = (tgt_next - tgt_pos) / STEP
        velocity = tgt_vel + 2.80 * (tgt_pos - pos) - 0.35 * (vel - tgt_vel)
        spd = float(np.linalg.norm(velocity))
        if spd > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / spd
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.4,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(tgt_yaw)),
            vehicle_name=name,
        )


def _draw_minimap(canvas, task, agents, phase_state, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "COAST XY MINI-MAP (+N UP, +E ->)", (x0 + 10, y0 + 20), font, 0.36, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(x_north, y_east):
        u = (y_east + 16.0) / 102.0
        v = (102.0 - x_north) / 92.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    ps = phase_state or {}
    boards_removed = bool(ps.get("boards_removed"))
    beacon_lit = bool(ps.get("beacon_revealed"))
    exp_stack = task["expected_stack"]

    for sname in task["stack_order"]:
        sc = task["stacks"][sname]
        cx_m, cy_m = sc["center_ned_m"][:2]
        pt = to_px(cx_m, cy_m)
        is_target = (sname == exp_stack) and bool(ps.get("beacon_observed"))
        border = (87, 222, 255) if is_target else (110, 125, 148)
        cv2.circle(canvas, pt, 8, (48, 56, 70), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 8, border, 2 if is_target else 1, cv2.LINE_AA)

        col_name = task["stack_colors"][sname]
        bgr = PALETTE_BGR[col_name]
        if not boards_removed:
            m_pt = to_px(cx_m, cy_m - 5.0)
            cv2.rectangle(canvas, (m_pt[0] - 4, m_pt[1] - 6), (m_pt[0] + 1, m_pt[1] + 6), bgr, -1)
        lbl = f"T{sname[-1]}({col_name.upper()[0]})" if not boards_removed else f"T{sname[-1]}[REM]"
        cv2.putText(canvas, lbl, (pt[0] + 10, pt[1] + 4), font, 0.30, (235, 240, 248), 1, cv2.LINE_AA)

    if ps.get("beacon_observed"):
        sc_c = task["stacks"][exp_stack]["center_ned_m"]
        rx_px = max(8, int(round(task["flight_plan"]["orbit_radius_m"] / 102.0 * (w - pad_l - pad_r))))
        ry_px = max(8, int(round(task["flight_plan"]["orbit_radius_m"] / 92.0 * (h - pad_t - pad_b))))
        cv2.ellipse(canvas, to_px(sc_c[0], sc_c[1]), (rx_px, ry_px), 0, 0, 360, (87, 222, 255), 1, cv2.LINE_AA)

    bx, by, _ = task["east_gantry"]["beacon_center_ned_m"]
    bpt = to_px(bx, by)
    b_col = PALETTE_BGR[task["target_color"]] if beacon_lit else (90, 96, 108)
    cv2.circle(canvas, bpt, 7, b_col, -1 if beacon_lit else 1, cv2.LINE_AA)
    cv2.putText(canvas, "LH", (bpt[0] - 8, bpt[1] + 17), font, 0.28, b_col, 1, cv2.LINE_AA)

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
        status_text = f"LIGHTHOUSE BEACON {t_col} -> 1ST-SHOT {exp_stack}"
        status_color = (255, 209, 102)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-10 (S3) COAST 3D COLOR MEMORY & DELAYED VERIFY",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.52, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.62, (226, 232, 240), 2, cv2.LINE_AA)

    ov_bgr = cv2.resize(images_bgr["overview"], (1260, 709), interpolation=cv2.INTER_AREA)
    canvas[52:761, 16:1276] = ov_bgr
    cv2.rectangle(canvas, (16, 52), (1276, 761), (60, 72, 90), 1)
    cv2.putText(canvas, "STATIC PANORAMA: COAST WIND TURBINES + LIGHTHOUSE", (28, 76),
                font, 0.48, (238, 242, 248), 1, cv2.LINE_AA)

    for idx, n in enumerate(NAMES):
        x0 = 1292
        y0 = 52 + idx * 362
        tile = cv2.resize(images_bgr[n], (612, 344), interpolation=cv2.INTER_AREA)
        canvas[y0:y0 + 344, x0:x0 + 612] = tile
        col = DRONE_COLORS_BGR[n]
        cv2.rectangle(canvas, (x0, y0), (x0 + 612, y0 + 344), col, 2)
        p = fm["positions"][n]
        role_tag = "ORBITER" if n == "Drone1" else "VERIFIER"
        cv2.rectangle(canvas, (x0 + 4, y0 + 4), (x0 + 400, y0 + 32), (18, 22, 28), -1)
        cv2.putText(canvas, f"{n} ({role_tag})  N={p[0]:.1f} E={p[1]:.1f} AGL={fm['agls_m'][n]:.1f}m",
                    (x0 + 10, y0 + 23), font, 0.44, col, 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (16, 774), (1904, 1066), (24, 29, 38), -1)
    cv2.rectangle(canvas, (16, 774), (1904, 1066), (52, 62, 78), 1)

    cv2.putText(canvas, "L3-10 MEMORY & RECALL CHECKLIST", (30, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    labels = [
        ("initial_staging", "1. Initial staging at SW Coast zone"),
        ("round1_west_boards_observed", "2. R1 west boards observed (T1=R, T2=B, T3=Y)"),
        ("east_beacon_observed", f"3. Boards removed & lighthouse {t_col} beacon observed"),
        ("first_shot_target_and_orbit", f"4. First-shot direct -> {exp_stack} & 360 deg orbit"),
        ("closeup_verify_hold_complete", f"5. Close-up verify hold >= 1.5s @ {exp_stack}"),
    ]
    for i, (mkey, lbl) in enumerate(labels):
        done = mkey in milestones
        y_row = 830 + i * 28
        cv2.circle(canvas, (40, y_row - 5), 6, (52, 211, 153) if done else (75, 85, 99), -1, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (56, y_row), font, 0.44, (236, 244, 240) if done else (150, 162, 178), 1, cv2.LINE_AA)

    cv2.putText(canvas, "RECALL PAIRINGS:", (30, 992), font, 0.42, (160, 174, 192), 1, cv2.LINE_AA)
    for idx, sn in enumerate(task["stack_order"]):
        sc_col = task["stack_colors"][sn]
        bgr = PALETTE_BGR[sc_col]
        bx = 30 + idx * 175
        cv2.rectangle(canvas, (bx, 1004), (bx + 20, 1024), bgr, -1)
        mark = " <-- TARGET" if (phase_state.get("beacon_observed") and sn == exp_stack) else ""
        cv2.putText(canvas, f"T{sn[-1]}={sc_col.upper()[0]}{mark}", (bx + 26, 1020), font, 0.40, (226, 232, 240), 1, cv2.LINE_AA)

    cv2.putText(canvas, "LIVE METRICS", (640, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    cards = [
        f"Target Cue: {t_col} -> {exp_stack}",
        f"1st Visit: {phase_state.get('first_visited_stack') or '--'}",
        f"Orbit Arc: {orbit_arc_deg:.1f} / 360 deg",
        f"Close-up Hold: {verify_hold_s:.2f} s",
        f"Min Pair Sep: {fm['min_pair_m']:.2f} m",
        f"Min AGL: {fm['min_agl_m']:.2f} m",
    ]
    for i, txt in enumerate(cards):
        cv2.putText(canvas, txt, (640, 832 + i * 32), font, 0.45, (235, 240, 246), 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, phase_state, 1020, 782, 420, 276)

    cv2.putText(canvas, "PROMPT", (1460, 800), font, 0.48, (186, 198, 214), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Memorize West Red/Blue/Yellow boards,", (1460, 834), font, 0.42, (220, 228, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "recall from Lighthouse dispatch beacon.", (1460, 860), font, 0.42, (220, 228, 238), 1, cv2.LINE_AA)
    cv2.putText(canvas, "AirSim UE 5.8.3 Coast  |  2 Drones  |  10 Hz", (1460, 1046), font, 0.40, (148, 163, 184), 1, cv2.LINE_AA)
    return canvas
