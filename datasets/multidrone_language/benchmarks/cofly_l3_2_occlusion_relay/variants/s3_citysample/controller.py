"""Closed-loop AirSim controller, 3D prop builder/updater, and 1920x1080 HUD renderer for CoFly-S L3-2 (CitySample)."""
from fractions import Fraction
import math
from pathlib import Path
import sys

import av
import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3]
sys.path.insert(0, str(DATA / "service"))
from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, xyz  # noqa: E402
from runtime import CameraRig  # noqa: E402

from evaluator import (  # noqa: E402
    NAMES,
    frame_metrics,
    ned_m_to_ue_cm,
    wrap,
)

HZ = 10
STEP = 1.0 / HZ
MAX_SPEED_MPS = 8.0
DEMO_W = 1920
DEMO_H = 1080

# Nominal timeline schedule (22.6 s = 226 frames @ 10 Hz)
T_STAGING_HOLD_S = 1.00
T_VACATE_S = 2.40
T_APPROACH_S = 2.40
T_ENTER_WINDOW_S = 2.60
T_OVERLAP_HOLD_S = 1.60
T_RETREAT_S = 2.80
T_FINAL_HOLD_S = 9.80

SEGMENTS = (
    ("staging", "staging", T_STAGING_HOLD_S, "0. INITIAL WATCH & WINDOW OCCUPIED"),
    ("staging", "backup_vacated", T_VACATE_S, "1. BOX VAN ADVANCING: VACATING WINDOW"),
    ("backup_vacated", "backup_approach", T_APPROACH_S, "2A. RELIEF ALIGNING TO NORTH WINDOW"),
    ("backup_approach", "relief_overlap", T_ENTER_WINDOW_S, "2B. RELIEF ENTERING WINDOW APERTURE"),
    ("relief_overlap", "relief_overlap", T_OVERLAP_HOLD_S, "3. ZERO-GAP OVERLAP RELAY HOLD"),
    ("relief_overlap", "final_retreated", T_RETREAT_S, "4. PRIMARY RETREATING PRE-OCCLUSION"),
    ("final_retreated", "final_retreated", T_FINAL_HOLD_S, "5. POST-RETREAT STEADY RELIEF HOLD"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)

DRONE_COLORS_BGR = {
    "Drone1": (255, 222, 87),   # Cyan-Blue (Outgoing Primary)
    "Drone2": (102, 209, 255),  # Amber (Window Occupant)
    "Drone3": (153, 211, 52),   # Emerald (Incoming Relief)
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
        self.stream.options = {"crf": "23", "preset": "fast", "threads": "2", "bf": "0"}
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


def occluder_pose_at(task, t_s):
    """Compute nominal 3D pose of MovingVan_Occluder at time t_s."""
    occ = task["occluder"]
    p0 = [float(v) for v in occ["start_ned_m"]]
    p1 = [float(v) for v in occ["end_ned_m"]]
    t0 = float(occ["motion_start_t_s"])
    spd = float(occ["speed_mps"])
    dist = math.dist(p0, p1)
    if t_s <= t0 or dist < 1e-9 or spd <= 0.0:
        u = 0.0
    else:
        u = min(1.0, (spd * (t_s - t0)) / dist)
    center_ned = [p0[k] + u * (p1[k] - p0[k]) for k in range(3)]
    return {
        "center_ned_m": center_ned,
        "center_ue_cm": ned_m_to_ue_cm(center_ned),
        "size_m": list(occ["size_m"]),
        "yaw_deg": 0.0,
    }


def _van_parts_ned(task, center_ned):
    """Compute box-van cargo body + front cab NED poses and scales."""
    occ = task["occluder"]
    cx, cy, cz = [float(v) for v in center_ned]
    sx, sy, sz = [float(v) for v in occ["size_m"]]
    cab_z = float(task["site"]["ground_z_ned_m"]) - 1.65
    return {
        occ["actor_name"]: ([cx, cy, cz], [sx, sy, sz]),
        "MovingVan_Cab": ([cx + 0.5 * sx + 1.05, cy, cab_z], [2.1, sy * 0.92, 3.3]),
    }


def update_occluder_airsim(client, task, t_s, occ_actors=None):
    """Translate MovingVan_Occluder and its cab in AirSim world NED at t_s."""
    pose = occluder_pose_at(task, t_s)
    q_zero = air.euler_to_quaternion(0.0, 0.0, 0.0)
    for pname, (pos, _) in _van_parts_ned(task, pose["center_ned_m"]).items():
        actor_name = occ_actors.get(pname, pname) if occ_actors else pname
        client.simSetObjectPose(actor_name, air.Pose(air.Vector3r(*pos), q_zero), teleport=True)
    return pose


def segment_info(t_s, phase_state=None):
    """Return (src_phase, dst_phase, blend, label) with strict closed-loop state gating."""
    if phase_state is not None:
        mot_t = phase_state.get("motion_start_t")
        if mot_t is None or t_s < mot_t:
            return "staging", "staging", 1.0, SEGMENTS[0][3]

        vac_start = mot_t
        vac_end = vac_start + T_VACATE_S
        vacated_t = phase_state.get("vacated_t")
        if vacated_t is None or t_s < vac_end:
            u = _min_jerk((t_s - vac_start) / T_VACATE_S)
            return "staging", "backup_vacated", u, SEGMENTS[1][3]

        app_start = max(vac_end, vacated_t + 0.30)
        app_end = app_start + T_APPROACH_S
        approach_ready_t = phase_state.get("approach_ready_t")
        if approach_ready_t is None or t_s < app_end:
            u = _min_jerk((t_s - app_start) / T_APPROACH_S)
            return "backup_vacated", "backup_approach", u, SEGMENTS[2][3]

        ent_start = max(app_end, approach_ready_t)
        ent_end = ent_start + T_ENTER_WINDOW_S
        if t_s < ent_end:
            u = _min_jerk((t_s - ent_start) / T_ENTER_WINDOW_S)
            return "backup_approach", "relief_overlap", u, SEGMENTS[3][3]

        overlap_t = phase_state.get("overlap_t")
        if overlap_t is None or t_s < overlap_t + 0.40:
            return "relief_overlap", "relief_overlap", 1.0, SEGMENTS[4][3]

        ret_start = overlap_t + 0.40
        ret_end = ret_start + T_RETREAT_S
        if t_s < ret_end:
            u = _min_jerk((t_s - ret_start) / T_RETREAT_S)
            return "relief_overlap", "final_retreated", u, SEGMENTS[5][3]
        return "final_retreated", "final_retreated", 1.0, SEGMENTS[6][3]

    elapsed = 0.0
    for src, dst, dur, label in SEGMENTS:
        if t_s <= elapsed + dur:
            u = (t_s - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "final_retreated", "final_retreated", 1.0, SEGMENTS[-1][3]


def reference_pose_ned(task, name, t_s, phase_state=None):
    """Desired world NED position & yaw_deg for drone `name` at time `t_s`."""
    src, dst, blend, _ = segment_info(t_s, phase_state)
    phases = task["phases"]
    p0 = phases[src][name]["world_ned_m"]
    p1 = phases[dst][name]["world_ned_m"]
    y0 = float(phases[src][name]["yaw_deg"])
    y1 = float(phases[dst][name]["yaw_deg"])
    pos = [p0[i] + blend * (p1[i] - p0[i]) for i in range(3)]
    yaw = wrap(y0 + blend * wrap(y1 - y0))
    return pos, yaw


def setup_cameras(client, task, spawn_origins):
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
    eye = list(ov_cfg["world_ned_m"])
    p_deg, y_deg, r_deg = [float(v) for v in ov_cfg["rotation_pyr_deg"]]
    rot = air.euler_to_quaternion(math.radians(r_deg), math.radians(p_deg), math.radians(y_deg))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov_cfg["hfov_deg"]), vehicle_name="Drone1")
    return ImageCapture(client, tuple(NAMES), mode="batch")


def _quat_to_yaw_pitch_deg(q):
    qx, qy, qz, qw = q
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.degrees(math.asin(sinp))
    return wrap(yaw), pitch


def read_observations(client, task, spawn_origins, occ_actors=None):
    agents = {}
    stamps = []
    for name in NAMES:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        st = client.getMultirotorState(vehicle_name=name)
        home = spawn_origins[name]
        col = client.simGetCollisionInfo(vehicle_name=name)
        pos_ned = [h + p for h, p in zip(home, xyz(k.position))]
        q = quaternion(k.orientation)
        yaw_deg, _ = _quat_to_yaw_pitch_deg(q)
        agents[name] = {
            "position_world_ned_m": pos_ned,
            "position_ue_cm": ned_m_to_ue_cm(pos_ned),
            "velocity_world_ned_mps": xyz(k.linear_velocity),
            "quaternion_xyzw": q,
            "yaw_deg": yaw_deg,
            "collision": bool(col.has_collided),
            "collision_object": col.object_name,
        }
        stamps.append(int(st.timestamp))
    if len(set(stamps)) != 1 or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")

    if "native_relay" in task:
        return stamps[0], agents, None

    occ_actor = task["occluder"]["actor_name"]
    query_actor = occ_actors.get(occ_actor, occ_actor) if occ_actors else occ_actor
    occ_p = client.simGetObjectPose(query_actor)
    occ_ned = xyz(occ_p.position)
    occluder_pose = {
        "center_ned_m": occ_ned,
        "center_ue_cm": ned_m_to_ue_cm(occ_ned),
        "size_m": list(task["occluder"]["size_m"]),
        "yaw_deg": 0.0,
    }
    return stamps[0], agents, occluder_pose


def read_images_bgr(capture_dev, task, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture_dev.groups())
    cam_cfg = task["camera"]
    hfov = float(cam_cfg["hfov_deg"])
    images_bgr = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        rgb = np.frombuffer(response.image_data_uint8, np.uint8).reshape((response.height, response.width, 3))
        images_bgr[name] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if name in agents:
            home = spawn_origins[name]
            cq = quaternion(response.camera_orientation)
            _, cpitch = _quat_to_yaw_pitch_deg(cq)
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": cq,
                "hfov_deg": hfov,
                "size_px": [response.width, response.height],
                "pitch_deg": cpitch,
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images_bgr


def command_drones(client, task, agents, t_s, phase_state=None):
    """Closed-loop feedforward + PD velocity tracker for AirSim SimpleFlight."""
    eps = 0.005
    t_eval = t_s + 0.5 * STEP
    for name in NAMES:
        des_pos, des_yaw = reference_pose_ned(task, name, t_eval, phase_state)
        nxt_pos, _ = reference_pose_ned(task, name, t_eval + eps, phase_state)
        prv_pos, _ = reference_pose_ned(task, name, max(0.0, t_eval - eps), phase_state)
        denom = (t_eval + eps) - max(0.0, t_eval - eps)

        pos = np.array(agents[name]["position_world_ned_m"], dtype=float)
        vel = np.array(agents[name]["velocity_world_ned_mps"], dtype=float)
        ff = (np.array(nxt_pos, dtype=float) - np.array(prv_pos, dtype=float)) / denom
        v_cmd = ff + 3.00 * (np.array(des_pos, dtype=float) - pos) - 0.35 * (vel - ff)
        spd = float(np.linalg.norm(v_cmd))
        if spd > MAX_SPEED_MPS:
            v_cmd = v_cmd * (MAX_SPEED_MPS / spd)
        client.moveByVelocityAsync(
            float(v_cmd[0]),
            float(v_cmd[1]),
            float(v_cmd[2]),
            STEP + 0.05,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=float(des_yaw)),
            vehicle_name=name,
        )


def _draw_minimap(canvas, task, agents, fm, x0, y0, w, h):
    """Top-down CitySample Plaza XY mini-map showing Clock, Tower, live Box Van, Window, and Drones."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        canvas,
        "CITYSAMPLE PLAZA XY MINI-MAP (+Y NORTH ^, +X EAST ->)",
        (x0 + 10, y0 + 20),
        font,
        0.35,
        (176, 188, 204),
        1,
        cv2.LINE_AA,
    )

    xs = [float(task["target"]["center_ned_m"][0]), float(task["backup_window"]["center_ned_m"][0])]
    ys = [float(task["target"]["center_ned_m"][1]), float(task["backup_window"]["center_ned_m"][1])]
    for s in task["slots"].values():
        xs.append(float(s["world_ned_m"][0]))
        ys.append(float(s["world_ned_m"][1]))
    for a in agents.values():
        xs.append(float(a["position_world_ned_m"][0]))
        ys.append(float(a["position_world_ned_m"][1]))
    xmin, xmax = min(xs) - 8.0, max(xs) + 8.0
    ymin, ymax = min(ys) - 8.0, max(ys) + 8.0
    dx_span = max(20.0, xmax - xmin)
    dy_span = max(20.0, ymax - ymin)

    pad_l, pad_r, pad_t, pad_b = 14, 14, 28, 12

    def to_px(xm, ym):
        u = (xm - xmin) / dx_span
        v = (ymax - ym) / dy_span
        return int(round(x0 + pad_l + u * (w - pad_l - pad_r))), int(round(y0 + pad_t + v * (h - pad_t - pad_b)))

    td = task["target"]["center_ned_m"]
    td_px = to_px(td[0], td[1])
    cv2.circle(canvas, td_px, 6, (87, 222, 255), -1)
    cv2.putText(canvas, "CLOCK", (td_px[0] - 20, td_px[1] - 9), font, 0.31, (87, 222, 255), 1, cv2.LINE_AA)

    g = task["crane"]["gantry_aabb_ned_m"]
    g1, g2 = to_px(g["x_min"], g["y_max"]), to_px(g["x_max"], g["y_min"])
    cv2.rectangle(canvas, g1, g2, (48, 42, 120), -1)
    cv2.rectangle(canvas, g1, g2, (80, 95, 220), 1)
    gcx = 0.5 * (g["x_min"] + g["x_max"])
    gcy = 0.5 * (g["y_min"] + g["y_max"])
    cv2.putText(canvas, "TOWER", (to_px(gcx, gcy)[0] - 18, to_px(gcx, gcy)[1] + 4),
                font, 0.30, (180, 195, 255), 1, cv2.LINE_AA)

    occ_aabb = fm.get("occluder_aabb_ned_m")
    if occ_aabb is not None:
        o1 = to_px(occ_aabb["x_min"], occ_aabb["y_max"])
        o2 = to_px(occ_aabb["x_max"], occ_aabb["y_min"])
        cv2.rectangle(canvas, o1, o2, (40, 110, 255), -1)
        cv2.rectangle(canvas, o1, o2, (120, 190, 255), 1)
        cv2.putText(canvas, "VAN", (o1[0] + 2, o2[1] - 3), font, 0.28, (255, 255, 255), 1, cv2.LINE_AA)

    r_px = max(9, int(round(4.5 / dx_span * (w - pad_l - pad_r))))
    pri = task["slots"]["Slot_Primary"]["world_ned_m"]
    bak = task["backup_window"]["center_ned_m"]
    occ = task["slots"]["Slot_Occluded"]["world_ned_m"]

    pri_col = (90, 90, 240) if fm["primary_slot_occluded"] else (255, 209, 102)
    cv2.circle(canvas, to_px(pri[0], pri[1]), r_px, pri_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, "PRI", (to_px(pri[0], pri[1])[0] - 10, to_px(pri[0], pri[1])[1] + r_px + 10),
                font, 0.30, pri_col, 1, cv2.LINE_AA)

    bak_px = to_px(bak[0], bak[1])
    cv2.circle(canvas, bak_px, r_px, (52, 211, 153), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (bak_px[0] - 8, bak_px[1] - 6), (bak_px[0] + 8, bak_px[1] + 6), (52, 211, 153), 2)
    cv2.putText(canvas, "WIN(1-CAP)", (bak_px[0] + r_px + 3, bak_px[1] + 4),
                font, 0.30, (52, 211, 153), 1, cv2.LINE_AA)

    occ_px = to_px(occ[0], occ[1])
    cv2.circle(canvas, occ_px, r_px, (80, 80, 235), 1, cv2.LINE_AA)
    cv2.line(canvas, (occ_px[0] - 5, occ_px[1] - 5), (occ_px[0] + 5, occ_px[1] + 5), (80, 80, 235), 2)
    cv2.line(canvas, (occ_px[0] - 5, occ_px[1] + 5), (occ_px[0] + 5, occ_px[1] - 5), (80, 80, 235), 2)
    cv2.putText(canvas, "OCC", (occ_px[0] + r_px + 2, occ_px[1] + 4), font, 0.30, (120, 120, 245), 1, cv2.LINE_AA)

    for n in sorted(agents.keys()):
        px, py, _ = agents[n]["position_world_ned_m"]
        pt = to_px(px, py)
        col = DRONE_COLORS_BGR.get(n, (220, 220, 220))
        cv2.circle(canvas, pt, 5, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.36, col, 1, cv2.LINE_AA)


def render_demo_frame(
    images_bgr,
    task,
    agents,
    elapsed_s,
    milestones,
    *,
    fm=None,
    occluder_pose=None,
    overlap_hold_s=0.0,
    final_hold_s=0.0,
    dual_occ_frames=0,
    obs_gap_frames=0,
    phase_state=None,
):
    """Compose 1920x1080 BGR composite frame: overview + 3 FPVs + L3-2 3D occlusion-relay HUD."""
    if fm is None:
        fm = frame_metrics(task, agents, occluder_pose=occluder_pose)

    canvas = np.full((DEMO_H, DEMO_W, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, _, seg_label = segment_info(elapsed_s, phase_state)

    if "primary_retreated_before_occlusion_final_hold" in milestones:
        status_text = f"ALL MILESTONES PASSED  |  RELIEF HOLD {final_hold_s:.2f}s"
        status_color = (52, 211, 153)
    elif "overlap_relay_hold_complete" in milestones:
        status_text = f"PRIMARY RETREATING PRE-OCCLUSION  {fm['primary_retreat_dist_m']:.1f}m"
        status_color = (87, 222, 255)
    elif "relief_entered_window_slot" in milestones:
        status_text = f"OVERLAP RELAY HOLD  {overlap_hold_s:.2f}s / {task['criteria']['min_overlap_hold_s']:.1f}s"
        status_color = (52, 211, 153)
    elif "occluder_advancing_and_window_vacated" in milestones:
        status_text = "RELIEF -> NORTH NARROW WINDOW (1-CAP)"
        status_color = (255, 209, 102)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(
        canvas,
        "COFLY-S BENCH  |  L3-2 (S3) CITYSAMPLE CLOCK: MOVING VAN & WINDOW RELAY",
        (20, 30),
        font,
        0.57,
        (242, 245, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, status_text, (1060, 30), font, 0.54, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed_s:05.2f} s", (1745, 30), font, 0.64, (226, 232, 240), 2, cv2.LINE_AA)

    ov = images_bgr["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (720, 88), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        "OVERVIEW  /  CITYSAMPLE PLAZA CLOCK: MOVING VAN & NORTH WINDOW",
        (24, 78),
        font,
        0.44,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "Primary Watch", 44, DRONE_COLORS_BGR["Drone1"]),
        ("Drone2", "Window Occupant", 342, DRONE_COLORS_BGR["Drone2"]),
        ("Drone3", "Incoming Relief", 640, DRONE_COLORS_BGR["Drone3"]),
    )
    ground_z_up = float(task["site"]["ground_z_up_m"])
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -25d)", (1296, y0 + 19),
                    font, 0.49, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images_bgr[name], (424, 238), interpolation=cv2.INTER_AREA)
        canvas[y0 + 30:y0 + 268, 1286:1710] = fpv
        cv2.rectangle(canvas, (1714, y0 + 28), (1916, y0 + 288), (22, 27, 35), -1)
        px, py, pz = agents[name]["position_world_ned_m"]
        am = fm["agents"][name]
        if am["in_primary_slot"]:
            slot_lbl, slot_col = "IN PRI", (87, 222, 255)
        elif am["in_backup_window"]:
            slot_lbl, slot_col = "IN WIN", (52, 211, 153)
        elif am["in_occluded_slot"]:
            slot_lbl, slot_col = "IN OCC!", (100, 100, 245)
        else:
            slot_lbl, slot_col = "OUTSIDE", (203, 213, 225)
        los_lbl = "CLEAR" if am["clear_los"] else ("OCCL" if am["sightline_occluded"] else "NO_VIS")
        los_col = (52, 211, 153) if am["clear_los"] else (248, 113, 113)
        col_flag = agents[name]["collision"]
        agl = (-float(pz)) - ground_z_up
        strip = [
            (f"X:{px:6.1f} Y:{py:+5.1f}", (226, 232, 240)),
            (f"AGL:{agl:5.2f}m", accent),
            (f"Spd:{am['speed_mps']:4.2f}m/s", (203, 213, 225)),
            (f"Yaw:{am['yaw_deg']:+6.1f}d", (203, 213, 225)),
            (f"Slot:{slot_lbl}", slot_col),
            (f"LOS:{los_lbl} ({am['visible_anchors']}/3)", los_col),
            (f"Col:{'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1722, y0 + 54 + idx * 34), font, 0.41, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pills = (
        ("initial_watch_and_window_occupied", "0. INITIAL"),
        ("occluder_advancing_and_window_vacated", "1. VACATE WIN"),
        ("relief_entered_window_slot", "2. IN WINDOW"),
        ("overlap_relay_hold_complete", "3. OVERLAP"),
        ("primary_retreated_before_occlusion_final_hold", "4. RETREAT"),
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
        tag = f"OK {milestones[key]['t_s']:.2f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.44, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, fm, 16, 834, 544, 232)

    cv2.rectangle(canvas, (574, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (574, 834), (1264, 838), (87, 222, 255), -1)
    any_col = any(agents[n]["collision"] for n in NAMES)
    safe_ok = fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not any_col
    occ_x = (
        fm["occluder_aabb_ned_m"]["x_min"] + 0.5 * task["occluder"]["size_m"][0]
        if fm.get("occluder_aabb_ned_m")
        else 0.0
    )
    pri_los_str = "OCCLUDED BY VAN" if fm["primary_slot_occluded"] else "CLEAR"
    lines = [
        ("3D RAY-BOX OCCLUSION & WINDOW RELAY HUD", (87, 222, 255), 0.49, 2),
        (
            f"MovingVan X={occ_x:5.2f}m  |  Pri Slot LOS: {pri_los_str}",
            (248, 113, 113) if fm["primary_slot_occluded"] else (52, 211, 153),
            0.42,
            1,
        ),
        (
            f"Dual-Occ Frames: {dual_occ_frames}   Obs-Gap Frames: {obs_gap_frames}   "
            f"WinOcc: {len(fm['backup_occupants'])}/1",
            (52, 211, 153) if (dual_occ_frames == 0 and obs_gap_frames == 0) else (248, 113, 113),
            0.39,
            1,
        ),
        (
            f"Overlap: {overlap_hold_s:.2f}/{task['criteria']['min_overlap_hold_s']:.1f}s   "
            f"Pri Retreat: {fm['primary_retreat_dist_m']:4.1f}m   FinalHold: {final_hold_s:.2f}s",
            (226, 232, 240),
            0.40,
            1,
        ),
        (
            f"Min 3D Sep: {fm['min_pair_m']:.2f}m (>=2.0)   DW Clear: {fm['min_downwash_clearance_m']:+.2f}m   "
            f"Col: {'YES' if any_col else '0'}",
            (52, 211, 153) if safe_ok else (248, 113, 113),
            0.41,
            1,
        ),
    ]
    for idx, (text, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, text, (590, 870 + idx * 42), font, sc, col, th, cv2.LINE_AA)

    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    summary = [
        (f"TASK: CoFly-S {task['task_id']}  |  {len(milestones)}/{len(task['milestone_order'])} MILESTONES", (52, 211, 153), 0.47, 2),
        ("Scene: Big_City_LVL (AirSim UE 5.8.3)  |  3 Drones", (203, 213, 225), 0.39, 1),
        (f"Physical 3D Moving Box Van + North Narrow Window  |  {HZ}Hz", status_color, 0.40, 1),
    ]
    for idx, (text, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, sc, col, th, cv2.LINE_AA)
    return canvas
