"""Closed-loop controller, AirSim Coast capture/kinematics, and 1080p HUD for L3-14 (S2 Coast)."""
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
DATA = next(p for p in BENCH_DIR.parents if p.name == "multidrone_language")
if str(DATA / "service") not in sys.path:
    sys.path.insert(0, str(DATA / "service"))

try:
    import cosysairsim as air  # noqa: E402
    from image_capture import ImageCapture  # noqa: E402
    from landmark_framing import quaternion, xyz  # noqa: E402
    from runtime import CameraRig  # noqa: E402
except ImportError:
    air = None
    quaternion = None
    xyz = None
    CameraRig = None
    ImageCapture = None

from evaluator import NAMES, frame_metrics, wrap  # noqa: E402

HZ = 20
STEP = 1.0 / HZ
DEMO_W, DEMO_H = 1920, 1080
MAX_SPEED_MPS = 12.0

T_STAGING_S = 0.50
T_S1_TRANSIT_S = 2.60
T_S2_TRANSIT_S = 5.40
T_S3_TRANSIT_S = 6.80
T_S4_TRANSIT_S = 7.40
TOTAL_MOTION_S = 52.0

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),
    "Drone2": (153, 211, 52),
    "Drone3": (102, 209, 255),
    "Drone4": (182, 114, 244),
}


class ProgressAlarmTracker:
    """Progress-triggered sequential red-beacon flash controller across T1..T3."""

    def __init__(self, task, *, flash_duration_s=1.40, inter_gap_s=0.30):
        self.task = task
        self.alarm_order = list(task["alarm_order"])
        self.flash_duration_s = float(flash_duration_s)
        self.inter_gap_s = float(inter_gap_s)
        self.next_idx = 0
        self.active_station = None
        self.active_on_s = None
        self.last_off_s = None
        self.completed = []

    @property
    def all_extinguished(self):
        return self.next_idx >= len(self.alarm_order) and self.active_station is None

    @property
    def all_flashes(self):
        flashes = list(self.completed)
        if self.active_station is not None:
            flashes.append({
                "station": self.active_station,
                "t_on_s": self.active_on_s,
                "t_off_s": None,
                "triggered_by_fov": True,
            })
        return flashes

    def step(self, t_s, fm, patrol_active):
        if self.active_station is not None:
            if t_s - self.active_on_s >= self.flash_duration_s - 1e-9:
                self.completed.append({
                    "station": self.active_station,
                    "t_on_s": float(self.active_on_s),
                    "t_off_s": float(t_s),
                    "triggered_by_fov": True,
                })
                self.active_station = None
                self.active_on_s = None
                self.last_off_s = float(t_s)

        if self.active_station is None and self.next_idx < len(self.alarm_order) and patrol_active:
            gap_ok = (self.last_off_s is None) or (t_s - self.last_off_s >= self.inter_gap_s - 1e-9)
            cand = self.alarm_order[self.next_idx]
            any_steady_obs = any(
                fm["pair_stations"][tag][sname]["steady"]
                for tag in ("Pair1", "Pair2")
                for sname in self.task["alarm_candidates"]
            )
            if gap_ok and fm["station_in_frame"][cand]["any_drone"] and any_steady_obs and fm["lanes_ok"]:
                self.active_station = cand
                self.active_on_s = float(t_s)
                self.next_idx += 1

        return self.active_station


def build_scene_props_metadata(task):
    vis = task["beacon_visuals"]
    towers = {}
    for sname in task["station_order"]:
        st = task["stations"][sname]
        towers[sname] = {
            "spawned": True,
            "center_world_ned_m": list(st["pos_ned_m"]),
            "tower_rgb": list(vis["tower_shaft_rgb"]),
            "beacon_rgb": list(vis["alarm_beacon_rgb"]),
        }
    return {"towers": towers}


def _min_jerk(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _lerp_pos(p0, p1, blend):
    return [float(p0[i] + blend * (p1[i] - p0[i])) for i in range(3)]


def _lerp_yaw(y0, y1, blend):
    return wrap(y0 + blend * wrap(y1 - y0))


def _station_pose_map(task):
    corr = task["corridor"]
    iy0, iy1 = corr["inner_y_slots_m"]
    oy0, oy1 = corr["outer_y_slots_m"]
    pz = float(corr["patrol_z_ned_m"])
    pyaw = float(corr["patrol_yaw_deg"])
    stg_x = float(corr["staging_x_ned_m"])

    t1_x = float(task["stations"]["T1"]["standoff_x_ned_m"])
    t2_x = float(task["stations"]["T2"]["standoff_x_ned_m"])
    t3_x = float(task["stations"]["T3"]["standoff_x_ned_m"])
    t4_x = float(task["stations"]["T4"]["standoff_x_ned_m"])

    return {
        "staging": {
            "Drone1": ([stg_x, iy0, pz], pyaw),
            "Drone2": ([stg_x, iy1, pz], pyaw),
            "Drone3": ([stg_x, oy0, pz], pyaw),
            "Drone4": ([stg_x, oy1, pz], pyaw),
        },
        "t1": {
            "Drone1": ([t1_x, iy0, pz], pyaw),
            "Drone2": ([t1_x, iy1, pz], pyaw),
            "Drone3": ([stg_x, oy0, pz], pyaw),
            "Drone4": ([stg_x, oy1, pz], pyaw),
        },
        "t2": {
            "Drone1": ([t1_x, iy0, pz], pyaw),
            "Drone2": ([t1_x, iy1, pz], pyaw),
            "Drone3": ([t2_x, oy0, pz], pyaw),
            "Drone4": ([t2_x, oy1, pz], pyaw),
        },
        "t3": {
            "Drone1": ([t3_x, iy0, pz], pyaw),
            "Drone2": ([t3_x, iy1, pz], pyaw),
            "Drone3": ([t2_x, oy0, pz], pyaw),
            "Drone4": ([t2_x, oy1, pz], pyaw),
        },
        "t4": {
            "Drone1": ([t3_x, iy0, pz], pyaw),
            "Drone2": ([t3_x, iy1, pz], pyaw),
            "Drone3": ([t4_x, oy0, pz], pyaw),
            "Drone4": ([t4_x, oy1, pz], pyaw),
        },
    }


def desired_state_ned(task, t_s, phase_state=None):
    ps = phase_state or {}
    poses = _station_pose_map(task)
    corr = task["corridor"]
    earliest = task["expected_earliest_station"]
    target_x = float(task["stations"][earliest]["standoff_x_ned_m"])
    ret_z = float(corr["return_z_ned_m"])
    ret_yaw = float(corr["return_yaw_deg"])
    express_y = float(corr["express_return_y_ned_m"])

    def static_phase(pname, label):
        return (
            {n: list(poses[pname][n][0]) for n in NAMES},
            {n: float(poses[pname][n][1]) for n in NAMES},
            label,
        )

    def interp_phase(p_from, p_to, blend, label):
        return (
            {n: _lerp_pos(poses[p_from][n][0], poses[p_to][n][0], blend) for n in NAMES},
            {n: _lerp_yaw(poses[p_from][n][1], poses[p_to][n][1], blend) for n in NAMES},
            label,
        )

    if t_s <= T_STAGING_S:
        return static_phase("staging", "0. STAGING OFFSHORE SOUTH")

    t1_end = T_STAGING_S + T_S1_TRANSIT_S
    if t_s <= t1_end:
        return interp_phase("staging", "t1", _min_jerk((t_s - T_STAGING_S) / T_S1_TRANSIT_S), "1. PAIR1 -> T1 TURBINE")

    t1_t = ps.get("t1_t")
    if t1_t is None or t_s <= t1_t + 0.15:
        return static_phase("t1", "1. PAIR1 WATCH @ T1")

    t2_start = t1_t + 0.15
    t2_end = t2_start + T_S2_TRANSIT_S
    if t_s <= t2_end:
        return interp_phase("t1", "t2", _min_jerk((t_s - t2_start) / T_S2_TRANSIT_S), "2. PAIR2 OVERTAKE -> T2 (HANDOVER #1)")

    t2_t = ps.get("t2_t")
    if t2_t is None or t_s <= t2_t + 0.15:
        return static_phase("t2", "2. OVERLAP WATCH @ T1/T2 (RED BEACONS)")

    t3_start = t2_t + 0.15
    t3_end = t3_start + T_S3_TRANSIT_S
    if t_s <= t3_end:
        return interp_phase("t2", "t3", _min_jerk((t_s - t3_start) / T_S3_TRANSIT_S), "3. PAIR1 OVERTAKE -> T3 (HANDOVER #2)")

    t3_t = ps.get("t3_t")
    all_off_t = ps.get("all_alarms_off_t")
    if t3_t is None or all_off_t is None:
        return static_phase("t3", "3. HANDOVER #2 @ T2/T3 (RED ALARMS)")
    t4_start = max(t3_t + 0.15, all_off_t + 0.10)
    if t_s <= t4_start:
        return static_phase("t3", "3. ALARMS COMPLETE -> CLEARED FOR T4")

    t4_end = t4_start + T_S4_TRANSIT_S
    if t_s <= t4_end:
        return interp_phase("t3", "t4", _min_jerk((t_s - t4_start) / T_S4_TRANSIT_S), "4. PAIR2 OVERTAKE -> T4 (FINAL SHIFT)")

    t4_t = ps.get("t4_t")
    if t4_t is None or t_s <= t4_t + 0.25:
        return static_phase("t4", "4. NORTH TURBINE T4 SETTLED (ALARMS OFF)")

    t_ret_start = t4_t + 0.25
    ow_pos = {n: list(poses["t4"][n][0]) for n in ("Drone1", "Drone2")}
    ow_yaw = {n: float(poses["t4"][n][1]) for n in ("Drone1", "Drone2")}
    t4_d3, t4_y3 = poses["t4"]["Drone3"]
    t4_d4, t4_y4 = poses["t4"]["Drone4"]
    ret_goal = {
        "Drone3": [target_x - 1.8, -17.0, ret_z],
        "Drone4": [target_x + 1.8, -17.0, ret_z],
    }

    if earliest == "T3":
        ret_goal = {
            "Drone3": [target_x - 1.8, -21.5, ret_z],
            "Drone4": [target_x + 1.8, -21.5, ret_z],
        }
        t_fly = 4.60
        dt = t_s - t_ret_start
        if dt <= t_fly:
            b = _min_jerk(dt / t_fly)
            return (
                {**ow_pos, "Drone3": _lerp_pos(t4_d3, ret_goal["Drone3"], b), "Drone4": _lerp_pos(t4_d4, ret_goal["Drone4"], b)},
                {**ow_yaw, "Drone3": _lerp_yaw(t4_y3, ret_yaw, b), "Drone4": _lerp_yaw(t4_y4, ret_yaw, b)},
                f"5. FIRST-SHOT RETURN -> {earliest}",
            )
        return (
            {**ow_pos, **ret_goal},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"5. STEADY VERIFY HOLD @ {earliest}",
        )

    exp_entry = {
        "Drone3": [t4_d3[0] - 1.8, express_y, ret_z],
        "Drone4": [t4_d4[0] + 1.8, express_y, ret_z],
    }
    exp_south = {
        "Drone3": [target_x - 1.8, express_y, ret_z],
        "Drone4": [target_x + 1.8, express_y, ret_z],
    }
    t_west = 2.60
    t_south = max(4.20, abs(exp_entry["Drone3"][0] - exp_south["Drone3"][0]) / 10.0)
    t_east = 2.80

    dt = t_s - t_ret_start
    if dt <= t_west:
        b = _min_jerk(dt / t_west)
        return (
            {**ow_pos, "Drone3": _lerp_pos(t4_d3, exp_entry["Drone3"], b), "Drone4": _lerp_pos(t4_d4, exp_entry["Drone4"], b)},
            {**ow_yaw, "Drone3": t4_y3, "Drone4": t4_y4},
            f"5. BYPASSING OFFSHORE LANE -> {earliest}",
        )
    dt -= t_west
    if dt <= t_south:
        b = _min_jerk(dt / t_south)
        return (
            {**ow_pos, "Drone3": _lerp_pos(exp_entry["Drone3"], exp_south["Drone3"], b), "Drone4": _lerp_pos(exp_entry["Drone4"], exp_south["Drone4"], b)},
            {**ow_yaw, "Drone3": _lerp_yaw(t4_y3, ret_yaw, b), "Drone4": _lerp_yaw(t4_y4, ret_yaw, b)},
            f"5. EXPRESS DIRECT RETURN -> {earliest}",
        )
    dt -= t_south
    if dt <= t_east:
        b = _min_jerk(dt / t_east)
        return (
            {**ow_pos, "Drone3": _lerp_pos(exp_south["Drone3"], ret_goal["Drone3"], b), "Drone4": _lerp_pos(exp_south["Drone4"], ret_goal["Drone4"], b)},
            {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
            f"5. ENTERING {earliest} VERIFY STANDOFF",
        )
    return (
        {**ow_pos, **ret_goal},
        {**ow_yaw, "Drone3": ret_yaw, "Drone4": ret_yaw},
        f"5. STEADY VERIFY HOLD @ {earliest} (OW @ T3)",
    )


def _quat_yaw_deg(quat_xyzw):
    qx, qy, qz, qw = quat_xyzw
    return math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))


def setup_cameras(client, task, spawn_origins):
    cam_cfg = task["camera_mount"]
    ov = task["overview_camera"]
    pitch = math.radians(float(cam_cfg["pitch_deg"]))
    hfov = float(cam_cfg["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)

    rig = CameraRig(client, spawn_origins)
    eye = list(ov["eye_ned_m"])
    look = list(ov["look_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov["hfov_deg"]), vehicle_name="Drone1")
    return ImageCapture(client, tuple(NAMES), mode="batch")


def read_observations(client, task, spawn_origins):
    agents = {}
    stamps = []
    for name in NAMES:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        q = quaternion(k.orientation)
        pos_ned = [h + p for h, p in zip(home, xyz(k.position))]
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": q,
            "yaw_deg": _quat_yaw_deg(q),
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized 4-drone state: {stamps}")
    return stamps[0], agents


def read_images_bgr(capture_dev, task, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture_dev.groups())
    cam_cfg = task["camera_mount"]
    hfov = float(cam_cfg["hfov_deg"])
    pitch_deg = float(cam_cfg["pitch_deg"])
    images_bgr = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        rgb = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        images_bgr[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "width_px": response.width,
                "height_px": response.height,
                "pitch_deg": pitch_deg,
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images_bgr


def command_drones(client, task, agents, t_s, phase_state=None):
    eps = 0.005
    t_eval = t_s + 0.5 * STEP
    pos_now, yaw_now, _ = desired_state_ned(task, t_eval, phase_state)
    pos_nxt, _, _ = desired_state_ned(task, t_eval + eps, phase_state)
    pos_prv, _, _ = desired_state_ned(task, max(0.0, t_eval - eps), phase_state)
    denom = (t_eval + eps) - max(0.0, t_eval - eps)
    for name in NAMES:
        pos = np.array(agents[name]["position_world_ned_m"], dtype=float)
        vel = np.array(agents[name]["velocity_world_ned_mps"], dtype=float)
        tgt_pos = np.array(pos_now[name], dtype=float)
        ff = (np.array(pos_nxt[name], dtype=float) - np.array(pos_prv[name], dtype=float)) / denom
        v_cmd = ff + 3.00 * (tgt_pos - pos) - 0.35 * (vel - ff)
        spd = float(np.linalg.norm(v_cmd))
        if spd > MAX_SPEED_MPS:
            v_cmd *= MAX_SPEED_MPS / spd
        client.moveByVelocityAsync(
            *map(float, v_cmd),
            0.35,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(yaw_now[name])),
            vehicle_name=name,
        )


def _draw_minimap(canvas, task, agents, active_alarm, flashes, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "COAST XY MAP (+X NORTH ->, OFFSHORE W=-Y / TURBINES E=+Y)", (x0 + 10, y0 + 20),
                font, 0.34, (176, 188, 204), 1, cv2.LINE_AA)
    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - 10.0) / 205.0
        v = (48.0 - ym) / 92.0
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    rec_rank = {ev["station"]: idx + 1 for idx, ev in enumerate(flashes)}
    earliest = task["expected_earliest_station"]
    for sname in task["station_order"]:
        st = task["stations"][sname]
        sx, sy, _ = st["pos_ned_m"]
        pt = to_px(sx, sy)
        if sname == active_alarm:
            col, r = (50, 50, 255), 8
        elif sname in rec_rank:
            col = (87, 222, 255) if sname == earliest else (255, 209, 102)
            r = 5
        else:
            col, r = (150, 165, 185), 4
        cv2.circle(canvas, pt, r, col, -1, cv2.LINE_AA)
        tag = f"{sname}#{rec_rank[sname]}" if sname in rec_rank else sname
        cv2.putText(canvas, tag, (pt[0] - 12, pt[1] + 15), font, 0.32, col, 1, cv2.LINE_AA)

    for n in NAMES:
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
    active_alarm=None,
    beacon_flashes=None,
    handover_count=0,
    lead_swap_count=0,
    return_hold_s=0.0,
):
    if fm is None:
        fm = frame_metrics(task, agents)
    flashes = beacon_flashes or []
    earliest = task["expected_earliest_station"]

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label = desired_state_ned(task, elapsed_s, phase_state)

    if "return_verify_hold_complete" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  {earliest} VERIFY HOLD {return_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif active_alarm is not None:
        status_text = f"RED ALARM ACTIVE: {active_alarm} @ t={elapsed_s:.1f}s"
        status_color = (68, 92, 255)
    elif "north_relay_complete" in milestones:
        status_text = f"FINAL SHIFT RETURN -> {earliest} ({return_hold_s:.1f}s)"
        status_color = (87, 222, 255)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S BENCH  |  L3-14 MULTI-SHIFT RELAY & ALARM TRACEBACK (COAST TURBINES)",
                (20, 30), font, 0.56, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1010, 30), font, 0.50, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (760, 88), (18, 22, 28), -1)
    ov_banner = (
        f"OVERVIEW / LIVE RED BEACON ACTIVE ON {active_alarm}"
        if active_alarm is not None
        else f"OVERVIEW / COAST TURBINES T1..T4 (EARLIEST ALARM: {earliest})"
    )
    cv2.putText(canvas, ov_banner, (24, 78), font, 0.44,
                (100, 120, 255) if active_alarm is not None else (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Pair-In", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Pair-In", 268, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Pair-Out", 492, DRONE_COLORS_BGR["Drone3"]),
        ("Drone4", "Pair-Out", 716, DRONE_COLORS_BGR["Drone4"]),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -14d)", (1296, y0 + 18),
                    font, 0.46, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        px, py, _ = agents[name]["position_world_ned_m"]
        role_lbl, role_col = (
            (f"RET->{earliest}", (87, 222, 255))
            if "north_relay_complete" in milestones and name in ("Drone3", "Drone4")
            else (("HOLD NORTH", (52, 211, 153)) if "north_relay_complete" in milestones else ("RELAY", (255, 209, 102)))
        )
        col_flag = agents[name]["collision"]
        in_al = active_alarm if (active_alarm and fm["station_in_frame"][active_alarm]["by_drone"][name]) else None
        fov_lbl = f"RED:{in_al}" if in_al else (f"{earliest}-FOV" if fm["station_in_frame"][earliest]["by_drone"][name] else "-")
        strip = [
            (f"X:{px:7.1f} Y:{py:+7.1f}", (226, 232, 240)),
            (f"AGL:{fm['agl_m'][name]:4.1f}m  Spd:{fm['speed_mps'][name]:4.2f}m/s", accent),
            (f"Yaw:{fm['yaw'][name]:+6.1f}d  {role_lbl}", role_col),
            (f"FOV:{fov_lbl}", (87, 222, 255) if in_al else (203, 213, 225)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.39, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_staging", "0. STAGING"),
        ("alarms_observed_in_overlap", "1. 3 RED ALARMS"),
        ("north_relay_complete", "2. NORTH RELAY T4"),
        ("first_shot_return_earliest", f"3. 1ST RET -> {earliest}"),
        ("return_verify_hold_complete", f"4. {earliest} HOLD OK"),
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
        cv2.putText(canvas, title, (px + 8, py + 21), font, 0.41, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 8, py + 40), font, 0.38, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, active_alarm, flashes, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    rec_str = "->".join(f"{e['station']}({e['t_on_s']:.1f}s)" for e in flashes) or "WAIT"
    lines = [
        ("MULTI-SHIFT RELAY & ALARM TRACEBACK HUD", (87, 222, 255), 0.47, 2),
        (f"Alarms: {rec_str}   Earliest: {earliest}", (52, 211, 153) if len(flashes) == 3 else (255, 209, 102), 0.40, 1),
        (f"Handovers: {handover_count} (>=2, 0 gap)   Lead Swaps: {lead_swap_count} (>=2)", (226, 232, 240), 0.40, 1),
        (f"First-Shot Return: {earliest}   Verify Hold: {return_hold_s:.2f}s / 1.50s",
         (52, 211, 153) if return_hold_s >= 1.5 else (203, 213, 225), 0.40, 1),
        (f"MinSep: {fm['min_pair_m']:.2f}m  LaneGap: {fm['lane_gap_m']:.2f}m  AGL: {fm['min_agl_m']:.1f}m  Col: {'YES' if any_col else '0'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.49, 2),
        ("Scene: Coast (UE 5.8.3)  |  High-Contrast Turbine Towers", (203, 213, 225), 0.39, 1),
        (f"Alarm Order: {' -> '.join(task['alarm_order'])}  |  {HZ}Hz Lockstep", status_color, 0.39, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas


class DemoVideoWriter:
    def __init__(self, out_path, width=DEMO_W, height=DEMO_H, fps=HZ):
        self.out_path = Path(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, bgr_frame):
        if bgr_frame.shape[:2] != (self.height, self.width):
            bgr_frame = cv2.resize(bgr_frame, (self.width, self.height))
        self.proc.stdin.write(bgr_frame.tobytes())

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")
