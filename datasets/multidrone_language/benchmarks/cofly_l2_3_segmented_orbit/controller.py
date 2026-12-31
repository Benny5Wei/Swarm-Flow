"""Privileged SimpleFlight controller, synchronized 3-drone sensors, and 1080p HUD composer for L2-3."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import sys

import cosysairsim as air
import cv2
import numpy as np

from evaluator import (
    NAMES,
    add_arc_interval,
    evaluate,
    frame_geometry,
    inward_yaw_deg,
    merge_circle_intervals,
    ring_point_ned,
    wrap_deg,
    wrap_360,
    write_json,
)

SERVICE_DIR = Path(__file__).resolve().parents[2] / "service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
from image_capture import ImageCapture  # noqa: E402
from landmark_framing import quaternion, xyz  # noqa: E402
from runtime import CameraRig, apply_collection_lighting  # noqa: E402

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 5.2

T_INIT_HOLD = 0.50
T_DEPLOY = 11.00
T_ENTRY_HOLD = 1.60
T_SWEEP = 16.00
T_SWEEP_RAMP = 3.50
T_FINAL_HOLD = 2.40

DEPLOY_END_S = T_INIT_HOLD + T_DEPLOY
SWEEP_START_S = DEPLOY_END_S + T_ENTRY_HOLD
SWEEP_END_S = SWEEP_START_S + T_SWEEP
TOTAL_MOTION_S = SWEEP_END_S + T_FINAL_HOLD

DRONE_COLORS_RGB = {
    "Drone1": (87, 222, 255),
    "Drone2": (52, 211, 153),
    "Drone3": (255, 209, 102),
}


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def _min_jerk_integral(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * u * (2.5 - 3.0 * u + u * u)


def _sweep_angle_at(s, target_arc_deg):
    if s <= 0.0:
        return 0.0
    if s >= T_SWEEP:
        return target_arc_deg
    t_const = T_SWEEP - 2.0 * T_SWEEP_RAMP
    omega = target_arc_deg / (t_const + T_SWEEP_RAMP)
    if s < T_SWEEP_RAMP:
        return omega * T_SWEEP_RAMP * _min_jerk_integral(s / T_SWEEP_RAMP)
    if s <= T_SWEEP_RAMP + t_const:
        return omega * (0.5 * T_SWEEP_RAMP + (s - T_SWEEP_RAMP))
    rem = T_SWEEP - s
    return target_arc_deg - omega * T_SWEEP_RAMP * _min_jerk_integral(rem / T_SWEEP_RAMP)


def trajectory_state_at(t, target_arc_deg=128.0):
    if t <= T_INIT_HOLD:
        return "staging", 0.0, "1. WEST GLADE STAGING", "initial_staging"
    if t <= DEPLOY_END_S:
        return "deploy", 0.0, "2. FLY TO START SECTORS", "sector_start_arrival"
    if t <= SWEEP_START_S:
        return "entry_hold", 0.0, "2. STABILIZE AT START SECTORS", "sector_start_arrival"
    if t <= SWEEP_END_S:
        ang = _sweep_angle_at(t - SWEEP_START_S, target_arc_deg)
        ms = "arc_mid_sweep" if ang < 120.0 else "full_coverage_and_hold"
        return "sweep", ang, f"3. CW SEGMENTED SWEEP ({ang:05.1f}/{target_arc_deg:.0f} deg)", ms
    return "hold", target_arc_deg, "4. 360 FULL COVERAGE HOLD", "full_coverage_and_hold"


def reference_pose(task, name, t):
    """Smooth 3D NED reference position and inward yaw (deg) for `name` at time `t`."""
    t2d = task["target"]["target_2d_ned_m"]
    z_ned = task["parameters"]["orbit_z_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    sec = task["sectors"][name]
    r0, az0 = sec["staging_polar"]
    az_start = sec["start_az_deg"]
    target_arc = sec["target_arc_deg"]
    orbit_sign = 1.0 if sec["direction"] == "clockwise" else -1.0

    if t <= T_INIT_HOLD:
        r, az = r0, az0
    elif t <= DEPLOY_END_S:
        s = (t - T_INIT_HOLD) / T_DEPLOY
        u_r = _min_jerk(min(1.0, s / sec["r_pull_frac"]))
        u_az = _min_jerk(s)
        r = r0 + u_r * (r_orb - r0)
        d_az = az_start - az0
        az = wrap_deg(az0 + u_az * d_az)
    elif t <= SWEEP_START_S:
        r, az = r_orb, az_start
    elif t <= SWEEP_END_S:
        ang = _sweep_angle_at(t - SWEEP_START_S, target_arc)
        r, az = r_orb, wrap_deg(az_start + orbit_sign * ang)
    else:
        r, az = r_orb, wrap_deg(az_start + orbit_sign * target_arc)

    pos = ring_point_ned(t2d, r, az, z_ned)
    yaw_deg = wrap_deg(inward_yaw_deg(t2d, pos[:2]))
    return np.array(pos, dtype=float), yaw_deg


def overview_camera_spec(task):
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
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


def observations(client, spawn_origins):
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
        raise RuntimeError(f"Unsynchronized 3-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t):
    eps = 0.005
    for name, state in agents.items():
        target, yaw = reference_pose(task, name, t)
        nxt, _ = reference_pose(task, name, t + eps)
        prv, _ = reference_pose(task, name, max(0.0, t - eps))
        denom = (t + eps) - max(0.0, t - eps)
        feedforward = (nxt - prv) / denom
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


def cameras(client, task, spawn_origins):
    pitch = math.radians(task["camera_mount"]["pitch_deg"])
    hfov = float(task["camera_mount"]["hfov_deg"])
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", hfov, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    ov = task["overview_camera"]
    eye = list(ov["position_world_ned_m"])
    look = list(ov["look_at_world_ned_m"])
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", float(ov["hfov_deg"]), vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": list(ov["size_px"]),
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - hfov) > 0.05:
            raise RuntimeError(f"{n} camera FOV mismatch")
    return ImageCapture(client, NAMES, mode="batch"), overview


def read_images(capture, spawn_origins, agents, stamp, hfov_deg):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} timestamp mismatch: {stamp} vs {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": hfov_deg,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_segmented_minimap(canvas, task, agents, trails_xy, per_drone_intervals, x0, y0, w, h):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "SEGMENTED ARC COVERAGE (+N UP, +E RIGHT)", (x0 + 10, y0 + 19),
                font, 0.40, (176, 188, 204), 1, cv2.LINE_AA)

    t2d = task["target"]["target_2d_ned_m"]
    r_orb = task["parameters"]["orbit_radius_m"]
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 12
    scale = min((w - pad_l - pad_r) / 26.0, (h - pad_t - pad_b) / 20.0)
    cx = x0 + pad_l + 0.62 * (w - pad_l - pad_r)
    cy = y0 + pad_t + 0.50 * (h - pad_t - pad_b)

    def to_px(wx, wy):
        dn = wx - t2d[0]
        de = wy - t2d[1]
        return int(round(cx + de * scale)), int(round(cy - dn * scale))

    tc_px = to_px(t2d[0], t2d[1])
    ring_px = max(1, int(round(r_orb * scale)))
    cv2.circle(canvas, tc_px, ring_px, (58, 72, 92), 1, cv2.LINE_AA)

    # Highlight each drone's swept arc on the orbit circle
    for n in NAMES:
        col = DRONE_COLORS_RGB[n]
        for a, b in per_drone_intervals.get(n, []):
            pts = []
            steps = max(2, int(abs(b - a) / 4.0) + 1)
            for k in range(steps + 1):
                az = a + (b - a) * k / steps
                p = ring_point_ned(t2d, r_orb + 0.6, az, 0.0)
                pts.append(to_px(p[0], p[1]))
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, 3, cv2.LINE_AA)

    half_deck = int(round(4.0 * scale))
    cv2.rectangle(canvas, (tc_px[0] - half_deck, tc_px[1] - half_deck),
                  (tc_px[0] + half_deck, tc_px[1] + half_deck), (239, 68, 68), 1)
    cv2.circle(canvas, tc_px, 4, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.putText(canvas, "TOWER", (tc_px[0] + 6, tc_px[1] + 4), font, 0.34, (252, 165, 165), 1, cv2.LINE_AA)

    for n in NAMES:
        pts_list = trails_xy.get(n, [])
        if len(pts_list) >= 2:
            pts = np.array([to_px(px, py) for px, py in pts_list], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        cv2.circle(canvas, pt, 5, DRONE_COLORS_RGB[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, DRONE_COLORS_RGB[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_phases, *,
              cum_deg, per_drone_intervals, covered_deg, gap_deg, hold_s, trails_xy, active_milestone):
    """Compose 1920x1080 RGB frame: 720p overview + 3x 400x225 FPVs + telemetry HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, _, seg_label, traj_ms = trajectory_state_at(elapsed, task["parameters"]["target_arc_deg"])
    banner_ms = active_milestone or traj_ms
    hold_target = task["criteria"]["joint_hold_s"]
    all_done = len(reached_phases) == len(task["phase_order"])
    status_text = (
        f"360 UNION HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        if (all_done and hold_s > 0.0) else seg_label
    )
    status_color = (52, 211, 153) if (all_done and hold_s > 0.0) else (255, 209, 102)

    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "COFLY-S  |  L2-3 SEGMENTED COOPERATIVE TOWER ORBIT",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1080, 30), font, 0.60, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    ov_img = images["overview"]
    if ov_img.shape[:2] != (720, 1280):
        ov_img = cv2.resize(ov_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov_img
    cv2.rectangle(canvas, (14, 56), (550, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  FOREST TOWER (46, 14) 3-SECTOR ORBIT",
                (24, 79), font, 0.50, (235, 240, 245), 1, cv2.LINE_AA)

    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    geom = frame_geometry(task, agents)
    for idx, name in enumerate(NAMES):
        sec = task["sectors"][name]
        y0 = 44 + idx * 298
        accent = DRONE_COLORS_RGB[name]
        s_az = int(round(sec["start_az_deg"]))
        e_az = int(round(sec["end_az_deg"]))
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        cv2.putText(canvas, f"{name}  |  SECTOR {s_az}->{e_az} deg (CW 128d)",
                    (1296, y0 + 18), font, 0.48, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (400, 225), interpolation=cv2.INTER_AREA)
        canvas[y0 + 26:y0 + 251, 1280:1680] = fpv
        cv2.rectangle(canvas, (1680, y0 + 26), (1920, y0 + 251), (22, 27, 35), -1)

        r_d = geom["radii_m"][name]
        r_err = geom["radius_errors_m"][name]
        az = geom["azimuths_deg"][name]
        spd = geom["speeds_mps"][name]
        yerr = geom["heading_errors_deg"][name]
        seen = geom["target_in_frame"][name]
        agl = geom["agls_m"][name]
        arc_d = cum_deg[name]
        col_flag = agents[name]["collision"] and agl > task["criteria"]["ground_contact_margin_m"]
        strip = [
            (f"Arc: {arc_d:5.1f} / 128d", (52, 211, 153) if arc_d >= 120.0 else accent),
            (f"R: {r_d:5.2f}m (e={r_err:.2f})", (52, 211, 153) if r_err <= 0.60 else (255, 209, 102)),
            (f"Az: {az:5.1f}d  {spd:4.2f}m/s", (203, 213, 225)),
            (f"Z:{agents[name]['position_world_ned_m'][2]:6.2f} AGL:{agl:4.1f}", (203, 213, 225)),
            (f"YawE:{yerr:4.1f}d {'IN' if seen else 'OUT'}",
             (52, 211, 153) if (yerr <= 15.0 and seen) else (255, 209, 102)),
            (f"Col: {'YES' if col_flag else '0'}", (248, 113, 113) if col_flag else (52, 211, 153)),
        ]
        for s_idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1690, y0 + 54 + s_idx * 35), font, 0.43, col, 1, cv2.LINE_AA)

    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    pill_specs = (
        ("initial_staging", "1. GLADE STAGING"),
        ("sector_start_arrival", "2. START SECTORS"),
        ("arc_mid_sweep", "3. ARC SWEEP"),
        ("full_coverage_and_hold", "4. 360 UNION+HOLD"),
    )
    pill_w = 296
    for idx, (key, title) in enumerate(pill_specs):
        px = 18 + idx * (pill_w + 18)
        py = 776
        done = key in reached_phases
        active = (not done) and (banner_ms == key)
        bg = (24, 62, 50) if done else ((58, 48, 24) if active else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_phases[key]['t_s']:.1f}s" if done else ("ACTIVE" if active else "WAIT")
        cv2.putText(canvas, title, (px + 12, py + 21), font, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 12, py + 40), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_segmented_minimap(canvas, task, agents, trails_xy, per_drone_intervals, 18, 836, 460, 230)

    cv2.rectangle(canvas, (494, 836), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (494, 836), (1264, 840), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and geom["agls_m"][n] > task["criteria"]["ground_contact_margin_m"]
        for n in NAMES
    )
    arc_txt = "  ".join(f"D{i+1}:{cum_deg[n]:.1f}d" for i, n in enumerate(NAMES))
    info_lines = [
        ("SEGMENTED COOPERATIVE COVERAGE TELEMETRY", (87, 222, 255), 0.54, 2),
        (f"Union Coverage: {covered_deg:5.1f} / 360.0 deg   |   Uncovered Gap: {gap_deg:4.1f} deg",
         (52, 211, 153) if gap_deg <= 0.05 else (255, 209, 102), 0.48, 1),
        (f"Swept Arcs: {arc_txt} (req >= 120d each)", (226, 232, 240), 0.45, 1),
        (f"Max R Err: {geom['max_radius_error_m']:.2f}m  |  Max Z Err: {geom['max_z_error_m']:.2f}m  |  Tower in FPVs: {'YES' if geom['all_target_in_frame'] else 'NO'}",
         (203, 213, 225), 0.44, 1),
        (f"Min Sep: {geom['min_pair_m']:.2f} m (lim >= 2.5m)   |   Airborne Collisions: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (geom["min_pair_m"] >= task["criteria"]["min_separation_m"] and not airborne_col)
         else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (510, 872 + idx * 41), font, scale, col, thick, cv2.LINE_AA)

    cv2.line(canvas, (1280, 938), (1920, 938), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 948), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 948), (1904, 952), (52, 211, 153), -1)
    t2d = task["target"]["target_2d_ned_m"]
    summary = [
        (f"TASK: {task['id']} ({task['level']})  |  {len(reached_phases)}/{len(task['phase_order'])} MILESTONES",
         (52, 211, 153), 0.50, 2),
        (f"Forest Tower ({t2d[0]:.1f}, {t2d[1]:.1f})  |  R={task['parameters']['orbit_radius_m']:.1f}m  Z={task['parameters']['orbit_z_ned_m']:.1f}m",
         (203, 213, 225), 0.43, 1),
        (f"Endpoint Hold: {hold_s:.2f}s / {hold_target:.1f}s   |   3-Drone Segmented Orbit",
         status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 33), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def _ffmpeg_writer(output_mp4, width, height, fps=HZ):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
        str(output_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def capture(client, task, work, spawn_origins, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    apply_collection_lighting(client, {"scene_id": "forest", "capture": {}})
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)

    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")

    hfov = float(task["camera_mount"]["hfov_deg"])
    sensor, overview = cameras(client, task, spawn_origins)
    for step in range(20):
        stamp, agents = observations(client, spawn_origins)
        command(client, task, agents, 0.0)
        if step in (0, 10, 19):
            read_images(sensor, spawn_origins, agents, stamp, hfov)
        client.simContinueForTime(STEP)

    frames = []
    reached_phases = {}
    phase_idx = 0
    arrived = False
    entry_hold_since = None
    prev_az = {}
    cum_deg = dict.fromkeys(NAMES, 0.0)
    swept_intervals = []
    per_drone_intervals = {n: [] for n in NAMES}
    hold_since = None
    trails_xy = {n: [] for n in NAMES}
    c = task["criteria"]
    orbit_sign = 1.0 if task["parameters"]["orbit_direction"] == "clockwise" else -1.0
    max_frames = int((TOTAL_MOTION_S + 2.5) * HZ)

    tmp_mp4 = out_dir / ".tmp_demo_video.mp4"
    proc = _ffmpeg_writer(tmp_mp4, 1920, 1080, fps=HZ)
    try:
        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp, hfov)

            geom = frame_geometry(task, agents)
            for n in NAMES:
                trails_xy[n].append(agents[n]["position_world_ned_m"][:2])
                if agents[n]["collision"] and geom["agls_m"][n] > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s")

            z_ok = geom["max_z_error_m"] <= c["altitude_error_m"]
            heading_ok = geom["max_heading_error_deg"] <= c["heading_error_deg"]

            if index == 0:
                start_pos_err = max(
                    math.dist(agents[n]["position_world_ned_m"], task["milestones"]["initial_staging"][n]["world_ned_m"])
                    for n in NAMES
                )
                if not (
                    start_pos_err <= c["start_pos_error_m"]
                    and min(geom["radii_m"].values()) >= c["min_staging_radius_m"]
                    and geom["max_speed_mps"] <= c["start_speed_mps"]
                    and z_ok
                    and heading_ok
                ):
                    raise RuntimeError(f"Initial staging rejected: err={start_pos_err:.3f}m")
                reached_phases["initial_staging"] = {"frame": index, "t_s": t}
                phase_idx = 1

            if not arrived and phase_idx == 1:
                at_start = (
                    geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                    and geom["max_start_az_error_deg"] <= c["entry_az_error_deg"]
                    and geom["max_speed_mps"] <= c["entry_speed_mps"]
                    and z_ok
                    and heading_ok
                )
                if at_start:
                    if entry_hold_since is None:
                        entry_hold_since = stamp
                    if (stamp - entry_hold_since) / 1e9 >= c["entry_hold_s"] - 1e-6:
                        arrived = True
                        prev_az = dict(geom["azimuths_deg"])
                        reached_phases["sector_start_arrival"] = {"frame": index, "t_s": t}
                        phase_idx = 2
                        print(f"Reached sector_start_arrival at frame {index} (t={t:.2f}s)", flush=True)
                else:
                    entry_hold_since = None

            hold_s = 0.0
            covered_now, gap_now = 0.0, 360.0
            if arrived:
                for name in NAMES:
                    az_prev = prev_az[name]
                    az_curr = geom["azimuths_deg"][name]
                    d_az = wrap_deg(az_curr - az_prev)
                    prev_az[name] = az_curr
                    step_signed = orbit_sign * d_az
                    cum_deg[name] += step_signed
                    if (
                        step_signed > 0.0
                        and geom["radius_errors_m"][name] <= c["orbit_radius_error_m"]
                        and geom["z_errors_m"][name] <= c["altitude_error_m"]
                    ):
                        add_arc_interval(swept_intervals, az_prev, d_az)
                        add_arc_interval(per_drone_intervals[name], az_prev, d_az)

                orbit_geom_ok = geom["max_radius_error_m"] <= c["orbit_radius_error_m"] and z_ok and heading_ok
                if phase_idx == 2 and min(cum_deg.values()) >= 60.0 - 1e-6 and orbit_geom_ok:
                    reached_phases["arc_mid_sweep"] = {"frame": index, "t_s": t}
                    phase_idx = 3
                    print(f"Reached arc_mid_sweep at frame {index} (t={t:.2f}s)", flush=True)

                _, covered_now, _, gap_now = merge_circle_intervals(swept_intervals)
                terminal_ok = (
                    all((c["min_arc_deg"] - 1e-6) <= v <= c["max_arc_deg"] for v in cum_deg.values())
                    and gap_now <= c["max_uncovered_gap_deg"]
                    and geom["max_end_az_error_deg"] <= c["endpoint_az_error_deg"]
                    and geom["max_radius_error_m"] <= c["entry_radius_error_m"]
                    and z_ok
                    and heading_ok
                    and geom["max_speed_mps"] <= c["max_hold_speed_mps"]
                )
                if phase_idx == 3 and terminal_ok:
                    reached_phases["full_coverage_and_hold"] = {"frame": index, "t_s": t}
                    phase_idx = 4
                    print(f"Reached full_coverage_and_hold at frame {index} (t={t:.2f}s)", flush=True)
                hold_since = (hold_since if hold_since is not None else t) if (phase_idx == 4 and terminal_ok) else None
                hold_s = (t - hold_since) if hold_since is not None else 0.0

            active_ms = (
                task["phase_order"][phase_idx]
                if phase_idx < len(task["phase_order"])
                else task["phase_order"][-1]
            )
            hud_img = demo_view(
                images, task, agents, t, reached_phases,
                cum_deg=cum_deg, per_drone_intervals=per_drone_intervals,
                covered_deg=covered_now, gap_deg=gap_now, hold_s=hold_s,
                trails_xy=trails_xy, active_milestone=active_ms,
            )
            proc.stdin.write(hud_img.tobytes())

            command(client, task, agents, t)
            frames.append({"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents})
            if index % 40 == 0:
                print(
                    f"Frame {index:3}  t={t:5.2f}s  cov={covered_now:5.1f}d  gap={gap_now:4.1f}d  "
                    f"r_err={geom['max_radius_error_m']:.2f}m  hold={hold_s:.2f}s",
                    flush=True,
                )
            if phase_idx == len(task["phase_order"]) and hold_since is not None and hold_s >= c["joint_hold_s"] + 0.30:
                break
            client.simContinueForTime(STEP)
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    result = evaluate(task, frames)
    if not result["success"]:
        write_json(out_dir / "metrics.json", result)
        raise RuntimeError(f"Episode failed evaluation: {json.dumps(result['checks'])}")

    write_json(out_dir / "trajectory.json", {
        "schema": "cofly-trajectory-v1",
        "task_id": task["task_id"],
        "hz": HZ,
        "overview_camera": overview,
        "frames": frames,
    })
    write_json(out_dir / "metrics.json", result)
    tmp_mp4.replace(out_dir / "demo_video.mp4")
    print(
        f"L2-3 PASS: {len(frames)} frames, duration {result['duration_s']:.2f}s, "
        f"coverage={result['covered_union_deg']:.2f} deg (gap={result['uncovered_gap_deg']:.4f} deg), "
        f"min_sep={result['min_separation_m']:.2f}m",
        flush=True,
    )
    return result
