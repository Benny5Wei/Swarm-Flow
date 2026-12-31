"""Privileged SimpleFlight controller, synchronized 4-drone sensors, and 6-stream episode writer for L2 M01."""
from contextlib import ExitStack
from itertools import product
import json
import math
from pathlib import Path
import shutil
import time

import cosysairsim as air
import cv2
import numpy as np

from task import (
    CAMERA_HFOV_DEG,
    CAMERA_MOUNT_PITCH_DEG,
    MILESTONE_ORDER,
    NAMES,
    car_to_ned,
    evaluate,
    frame_metrics,
    local_to_ned,
    ned_to_local,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import projection, quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
HFOV = CAMERA_HFOV_DEG
CAMERA_PITCH_DEG = CAMERA_MOUNT_PITCH_DEG
MAX_SPEED_MPS = 3.2

# (from_phase, to_phase, duration_s, display_label)
SEGMENTS = (
    ("ground_start", "ground_start", 0.50, "0. GROUND START"),
    ("ground_start", "cruise_start", 4.00, "1. TAKEOFF 3.6m"),
    ("cruise_start", "cruise_start", 0.80, "1. CRUISE HOLD"),
    ("cruise_start", "target_hover", 10.00, "2. APPROACH TARGET"),
    ("target_hover", "target_hover", 7.00, "3. TARGET HOVER HOLD"),
)
TOTAL_MOTION_S = sum(seg[2] for seg in SEGMENTS)
APPROACH_END_S = sum(seg[2] for seg in SEGMENTS[:-1])
ARM_TIME_S = 0.40

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

OVERVIEW_EYE_LOCAL_M = [-14.0, -7.5, 17.5]
OVERVIEW_LOOK_LOCAL_M = [9.5, 0.0, 1.5]
OVERVIEW_HFOV_DEG = 76.0


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def segment_info(t):
    """Return (from_phase, to_phase, blend, label) at simulation time t."""
    elapsed = 0.0
    for src, dst, dur, label in SEGMENTS:
        if t <= elapsed + dur:
            u = (t - elapsed) / dur if dur > 0 else 1.0
            return src, dst, _min_jerk(u), label
        elapsed += dur
    return "target_hover", "target_hover", 1.0, "3. TARGET HOVER HOLD"


def reference(task, name, t):
    """Smooth piecewise minimum-jerk 3D NED reference position for drone `name` at time `t`."""
    src, dst, blend, _ = segment_info(t)
    p0 = np.array(task["formations"][src][name]["world_ned_m"], dtype=float)
    p1 = np.array(task["formations"][dst][name]["world_ned_m"], dtype=float)
    return p0 + blend * (p1 - p0)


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
        raise RuntimeError(f"Unsynchronized 4-drone state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t, *, armed=True):
    yaw = float(task["site"]["heading_deg"])
    for name, state in agents.items():
        target = reference(task, name, t)
        if not armed:
            state["reference_world_ned_m"] = target.tolist()
            state["command_velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
            state["command_yaw_deg"] = yaw
            continue
        feedforward = (reference(task, name, t + STEP) - target) / STEP
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 1.35 * delta - 0.35 * (vel - feedforward)
        speed = float(np.linalg.norm(velocity))
        if speed > MAX_SPEED_MPS:
            velocity *= MAX_SPEED_MPS / speed
        client.moveByVelocityAsync(
            *map(float, velocity),
            0.5,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw


def overview_camera_spec(task):
    eye = local_to_ned(task["site"], OVERVIEW_EYE_LOCAL_M)
    look = local_to_ned(task["site"], OVERVIEW_LOOK_LOCAL_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    pitch = -math.atan2(dz, math.hypot(dx, dy))
    yaw = math.atan2(dy, dx)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    return {
        "position_world_ned_m": eye,
        "quaternion_xyzw": [-sy * sp, cy * sp, sy * cp, cy * cp],
        "hfov_deg": OVERVIEW_HFOV_DEG,
        "size_px": [1280, 720],
        "eye_local_m": list(OVERVIEW_EYE_LOCAL_M),
        "look_local_m": list(OVERVIEW_LOOK_LOCAL_M),
    }


def cameras(client, task, spawn_origins):
    """Configure fixed downward-tilted front RGB cameras (-18 deg, no gimbal) and elevated overview."""
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", HFOV, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye = local_to_ned(task["site"], OVERVIEW_EYE_LOCAL_M)
    look = local_to_ned(task["site"], OVERVIEW_LOOK_LOCAL_M)
    dx, dy, dz = (v - p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose(
        "overview",
        air.Pose(air.Vector3r(*(np.array(eye) - np.array(rig.offset))), rot),
        vehicle_name="Drone1",
    )
    client.simSetCameraFov("overview", OVERVIEW_HFOV_DEG, vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {
        "position_world_ned_m": [h + p for h, p in zip(spawn_origins["Drone1"], xyz(readback.pose.position))],
        "quaternion_xyzw": quaternion(readback.pose.orientation),
        "hfov_deg": float(readback.fov),
        "size_px": [1280, 720],
    }
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - HFOV) > 0.05:
            raise RuntimeError(f"{n} forward camera does not have configured FOV {HFOV}")
    return ImageCapture(client, NAMES, mode="batch"), overview


def ue_position(task, point):
    return [o + s * v * 100.0 for o, s, v in zip(task["frame"]["ue_origin_cm"], (1.0, 1.0, -1.0), point)]


class SceneProbe:
    """Query live UE 5.8.3 target mesh identity and per-drone visibility ray traces."""

    def __init__(self, work, task):
        self.script = work / "query-visibility.py"
        self.request = work / "probe-request.json"
        self.response = work / "probe-response.json"
        source = str(Path(__file__).resolve().parent)
        self.script.write_text(
            f"import sys\nif {source!r} not in sys.path: sys.path.insert(0, {source!r})\n"
            f"from visibility_ue import run\nrun({str(self.request)!r})\n",
            encoding="utf-8",
        )
        self.anchors = [
            ue_position(task, car_to_ned(task["target"], point))
            for point in task["target"]["anchor_samples_car_m"]
        ]

    def read(self, client, task, agents, stamp):
        write_json(
            self.request,
            {
                "stamp": stamp,
                "response": str(self.response),
                "label": task["target"]["label"],
                "anchors_ue_cm": self.anchors,
                "agents": {
                    n: {"camera_ue_cm": ue_position(task, row["camera"]["position_world_ned_m"])}
                    for n, row in agents.items()
                },
            },
        )
        if not client.simRunConsoleCommand('py "' + str(self.script) + '"'):
            raise RuntimeError("UE rejected the scene visibility query")
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if self.response.is_file():
                result = json.loads(self.response.read_text(encoding="utf-8"))
                if result.get("stamp") == stamp:
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError("UE did not return the visibility query")
        if "error" in result:
            raise RuntimeError(result["error"])
        target = task["target"]
        actual = result["target"]
        if (
            actual["label"] != target["label"]
            or actual["mesh"] != target["body_mesh"]
            or actual["material"] != target["paint_material"]
            or math.dist(actual["pivot_ue_cm"], target["pivot_ue_cm"]) > 2.0
            or abs(wrap(actual["yaw_deg"] - target["yaw_deg"])) > 0.5
        ):
            raise RuntimeError(f"Unexpected live target actor: {actual}")
        for n, row in agents.items():
            body = result["agents"][n]["body_ue_cm"]
            expected = ue_position(task, row["position_world_ned_m"])
            if math.dist(body, expected) > 25.0:
                raise RuntimeError(f"{n} UE body {body} does not match NED readback {expected}")
            row["camera"]["first_hit_actor"] = result["agents"][n]["hits"]
        return actual


def measure_red(camera, rgb, target, bounds):
    corners = product(*zip(*bounds))
    projected = [
        projection(
            car_to_ned(target, [v / 100.0 for v in corner]),
            camera["position_world_ned_m"],
            camera["quaternion_xyzw"],
            camera["hfov_deg"],
            rgb.shape[1] / rgb.shape[0],
        )
        for corner in corners
    ]
    pixels = [(p["u"] * rgb.shape[1], p["v"] * rgb.shape[0]) for p in projected if p["in_front"]]
    if not pixels:
        return 0, []
    lo = np.maximum(np.floor(np.min(pixels, axis=0)).astype(int), (0, 0))
    hi = np.minimum(np.ceil(np.max(pixels, axis=0)).astype(int), (rgb.shape[1], rgb.shape[0]))
    if np.any(hi <= lo):
        return 0, []
    hsv = cv2.cvtColor(rgb[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 85, 45), (12, 255, 255)) | cv2.inRange(hsv, (168, 85, 45), (179, 255, 255))
    return cv2.countNonZero(red), [*lo.tolist(), *hi.tolist()]


def read_images(capture, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs. {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "mount_pitch_deg": CAMERA_PITCH_DEG,
                "hfov_deg": HFOV,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_minimap(canvas, task, agents, x0, y0, w, h):
    """Draw live top-down XY approach corridor, target landmark, standoff circle, and Diamond formation."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY APPROACH (+X TOWARD TARGET ->)", (x0 + 10, y0 + 20),
                font, 0.43, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 30, 18
    # Map s_fwd in [-5.0, +28.0] (33 m), s_right in [-6.5, +6.5] (13 m)
    scale = min((w - pad_l - pad_r) / 33.0, (h - pad_t - pad_b) / 13.0)
    ox = x0 + pad_l + 5.0 * scale
    oy = y0 + pad_t + 6.5 * scale

    def to_px(dx, dy):
        return int(round(ox + dx * scale)), int(round(oy + dy * scale))

    for gx, lbl in ((0.0, "SPAWN 0m"), (16.0, "HOVER +16m"), (24.0, "TARGET +24m")):
        px, _ = to_px(gx, 0.0)
        cv2.line(canvas, (px, y0 + pad_t), (px, y0 + h - pad_b), (38, 46, 58), 1)
        cv2.putText(canvas, lbl, (px - 24, y0 + h - 4), font, 0.34, (125, 138, 156), 1, cv2.LINE_AA)
    _, py0 = to_px(0.0, 0.0)
    cv2.line(canvas, (x0 + pad_l, py0), (x0 + w - pad_r, py0), (38, 46, 58), 1)

    # Target landmark & 8.0 m standoff ring
    target_loc = ned_to_local(task["site"], task["target"]["pivot_world_ned_m"])
    t_px = to_px(target_loc[0], target_loc[1])
    standoff_px = int(round(task["parameters"]["target_standoff_m"] * scale))
    cv2.circle(canvas, t_px, standoff_px, (120, 62, 68), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (t_px[0] - 11, t_px[1] - 6), (t_px[0] + 11, t_px[1] + 6), (239, 68, 68), -1)
    cv2.putText(canvas, "RED SEDAN", (t_px[0] - 34, t_px[1] - 12), font, 0.34, (248, 113, 113), 1, cv2.LINE_AA)

    # Ghost target hover Diamond slots
    ghost_pts = {}
    for n in NAMES:
        tx, ty, _ = task["formations"]["target_hover"][n]["local_m"]
        pt = to_px(tx, ty)
        ghost_pts[n] = pt
        cv2.circle(canvas, pt, 6, (95, 108, 128), 1, cv2.LINE_AA)
    for a, b in task["formation_template"]["adjacency_edges"]:
        cv2.line(canvas, ghost_pts[a], ghost_pts[b], (68, 78, 94), 1, cv2.LINE_AA)

    # Live 4-drone Diamond polygon + dots
    colors = {
        "Drone1": (87, 222, 255),
        "Drone2": (52, 211, 153),
        "Drone3": (255, 209, 102),
        "Drone4": (196, 181, 253),
    }
    live_pts = {}
    for n in NAMES:
        lx, ly, _ = ned_to_local(task["site"], agents[n]["position_world_ned_m"])
        live_pts[n] = to_px(lx, ly)
    for a, b in task["formation_template"]["adjacency_edges"]:
        cv2.line(canvas, live_pts[a], live_pts[b], (180, 195, 215), 2, cv2.LINE_AA)
    for n in NAMES:
        pt = live_pts[n]
        cv2.circle(canvas, pt, 5, colors[n], -1, cv2.LINE_AA)
        cv2.putText(canvas, n[-1], (pt[0] + 7, pt[1] + 4), font, 0.38, colors[n], 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, milestones_reached, fm=None, hold_s=0.0, t_arr_s=None):
    """6-panel 1920x1080 RGB composite: native 720p overview + 4x 352x198 FPVs + live M01 HUD."""
    if fm is None:
        fm = frame_metrics(task, agents)
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    _, dst, _, seg_label = segment_info(elapsed)
    hold_target = task["criteria"]["joint_hold_s"]
    if "target_hover_hold" in milestones_reached:
        status_text = f"HOLD PASSED  {hold_s:04.2f}s / {hold_target:.1f}s"
        status_color = (52, 211, 153)
    elif "approach_target" in milestones_reached and hold_s > 0.0:
        status_text = f"TARGET HOVER HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
        status_color = (52, 211, 153)
    else:
        status_text = seg_label
        status_color = (255, 209, 102)

    # Top header bar (y=0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW BENCH  |  L2 M01 FLY TO TARGET & HOLD (4-DRONE DIAMOND)",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1185, 30), font, 0.64, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.66, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (480, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  AVENUE APPROACH TO RED SEDAN", (24, 79),
                font, 0.54, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked rows x 224 px (y=44..940)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", "FRONT APEX", 44, (87, 222, 255)),
        ("Drone2", "LEFT WING", 268, (52, 211, 153)),
        ("Drone3", "RIGHT WING", 492, (255, 209, 102)),
        ("Drone4", "REAR TAIL", 716, (196, 181, 253)),
    )
    for name, role, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name}  /  {role}  (Cam -18d)", (1296, y0 + 18),
                    font, 0.48, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        m = fm["agents"][name]
        lx, ly, lagl = m["local_pos_m"]
        air_col = agents[name]["collision"] and lagl > task["criteria"]["ground_contact_margin_m"]
        strip = [
            (f"dX:{lx:+5.2f}m  dY:{ly:+5.2f}m", (226, 232, 240)),
            (f"AGL:{lagl:4.2f}m  Spd:{m['speed_mps']:4.2f}m/s", accent),
            (f"SlotErr:{m['formation_slot_error_m']:4.2f}m  Goal:{m['target_hover_slot_error_m']:4.2f}m",
             (52, 211, 153) if m["formation_slot_error_m"] <= task["criteria"]["formation_slot_error_m"]
             else (255, 209, 102)),
            (f"YawErr:{m['heading_error_deg']:4.1f}d  Col:{'YES' if air_col else '0'}",
             (248, 113, 113) if air_col else (203, 213, 225)),
            (f"VisAnch:{m['visible_anchors']}/5"
             + (f"  Red:{100.0 * m['red_fraction']:4.2f}%" if m["red_fraction"] is not None else ""),
             (52, 211, 153) if m["visible"] else (176, 188, 204)),
        ]
        for idx, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1642, y0 + 52 + idx * 34), font, 0.43, col, 1, cv2.LINE_AA)

    # Bottom-left panel (x=0..1280, y=764..1080): 4 milestones + mini-map + metrics card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    milestone_pills = (
        ("initial_formation", "1. INITIAL DIAMOND", dst == "ground_start"),
        ("takeoff_cruise", "2. TAKEOFF 3.6m", dst == "cruise_start"),
        ("approach_target", "3. APPROACH 8.0m", dst == "target_hover" and "approach_target" not in milestones_reached),
        ("target_hover_hold", "4. HOVER HOLD 5.0s", "approach_target" in milestones_reached),
    )
    pill_w = 298
    for idx, (key, title, active_flag) in enumerate(milestone_pills):
        px = 18 + idx * (pill_w + 14)
        py = 774
        done = key in milestones_reached
        bg = (24, 62, 50) if done else ((58, 48, 24) if active_flag else (26, 32, 42))
        border = (52, 211, 153) if done else ((255, 209, 102) if active_flag else (56, 66, 82))
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones_reached[key]['t_s']:.2f}s" if done else ("ACTIVE" if active_flag else "WAIT")
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, 18, 834, 542, 232)

    # Metrics card (x=576..1264, y=834..1066)
    cv2.rectangle(canvas, (576, 834), (1264, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (576, 834), (1264, 838), (87, 222, 255), -1)
    airborne_col = any(
        agents[n]["collision"] and ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2] > 0.5
        for n in NAMES
    )
    e = fm["edge_lengths_m"]
    info_lines = [
        ("FORMATION, TARGET ARRIVAL & SAFETY (OBSERVED)", (87, 222, 255), 0.54, 2),
        (f"Target horiz dist: {fm['target_horiz_dist_m']:5.2f} m (standoff 8.00 +/- 0.50 m)   Mean AGL: {fm['mean_agl_m']:4.2f} m",
         (226, 232, 240), 0.45, 1),
        (f"Diamond slot err: {fm['max_formation_slot_error_m']:4.2f} m (<=0.45)   Hover slot err: {fm['max_target_hover_slot_error_m']:5.2f} m",
         (226, 232, 240), 0.45, 1),
        (f"Edges: 1-2 {e['Drone1-Drone2']:.2f}m  1-3 {e['Drone1-Drone3']:.2f}m  2-4 {e['Drone2-Drone4']:.2f}m  3-4 {e['Drone3-Drone4']:.2f}m",
         (203, 213, 225), 0.43, 1),
        (f"Min sep: {fm['min_pair_m']:.2f} m (>=2.0)   Downwash clear: {fm['min_downwash_clearance_m']:+.2f} m   Col: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (fm["min_pair_m"] >= 2.0 and fm["downwash_violations"] == 0 and not airborne_col)
         else (248, 113, 113), 0.45, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(info_lines):
        cv2.putText(canvas, text, (592, 870 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=940..1080)
    cv2.line(canvas, (1280, 940), (1920, 940), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 950), (1904, 1068), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 950), (1904, 954), (52, 211, 153), -1)
    tp = task["target"]["pivot_world_ned_m"]
    t_arr_txt = f"{t_arr_s:.2f}s" if t_arr_s is not None else "--"
    summary = [
        (f"TASK: L2 {task['id']}  |  {len(milestones_reached)}/{len(MILESTONE_ORDER)} MILESTONES PASSED",
         (52, 211, 153), 0.52, 2),
        (f"Target: {task['target']['label']}  NED ({tp[0]:.2f}, {tp[1]:.2f}, {tp[2]:.2f})  |  Cam -18d",
         (203, 213, 225), 0.43, 1),
        (f"t_arr: {t_arr_txt}  |  Continuous hold: {hold_s:.2f}s / {hold_target:.1f}s  |  4 Drones  |  UE 5.8.3",
         status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1310, 982 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def settle_ground(client, spawn_origins):
    """Let unarmed drones rest stably on the loaded road surface using fine 20 ms steps."""
    client.simPause(True)
    client.reset()
    client.simPause(True)
    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        client.armDisarm(False, vehicle_name=name)
    for _ in range(100):
        client.simContinueForTime(0.020)
        client.simPause(True)
    _, agents = observations(client, spawn_origins)
    summary = {
        n: {
            "pos": [round(v, 3) for v in agents[n]["position_world_ned_m"]],
            "spd": round(math.hypot(*agents[n]["velocity_world_ned_mps"]), 3),
        }
        for n in NAMES
    }
    zs = {}
    for name in NAMES:
        p = agents[name]["position_world_ned_m"]
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        if spd > 0.15 or abs(p[2] - spawn_origins[name][2]) > 3.0:
            raise RuntimeError(f"{name} did not settle stably on road surface: {summary}")
        zs[name] = p[2]
    spread = max(zs.values()) - min(zs.values())
    if spread > 0.40:
        raise RuntimeError(f"Ground Z spread too large across 4 drones ({spread:.3f} m): {summary}")
    return sum(zs.values()) / len(zs), zs, agents


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)
    sensor, overview = cameras(client, task, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    for _ in range(4):
        stamp, agents = observations(client, spawn_origins)
        read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    probe = SceneProbe(work, task)
    frames = []
    milestones_reached = {}
    t_arr_s = None
    cur_hold_start = None
    armed = False
    c = task["criteria"]
    max_frames = int((TOTAL_MOTION_S + 4.0) * HZ)

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp)
            live_target = probe.read(client, task, agents, stamp)
            for name, row in agents.items():
                camera = row["camera"]
                red, box = measure_red(camera, images[name], task["target"], live_target["local_bounds_cm"])
                camera.update(red_pixels_in_car_roi=red, car_roi_xyxy_px=box)

            if index == 0:
                write_json(episode / "scene_target.json", live_target)
            for n in NAMES:
                agl = ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2]
                if agents[n]["collision"] and agl > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s (agl={agl:.2f}m): {agents[n]}")

            fm = frame_metrics(task, agents)
            if index == 0:
                init_ok = all(
                    m["start_xy_error_m"] <= c["start_xy_error_m"]
                    and m["agl_m"] <= c["max_landed_agl_m"]
                    and m["speed_mps"] <= c["max_hold_speed_mps"]
                    for m in fm["agents"].values()
                )
                if not init_ok:
                    for n in NAMES:
                        cv2.imwrite(str(work / f"initial-{n}.jpg"), cv2.cvtColor(images[n], cv2.COLOR_RGB2BGR))
                    raise RuntimeError(f"Initial ground Diamond rejected: {fm['agents']}")
                milestones_reached["initial_formation"] = {"frame": index, "t_s": t}
                print(f"Reached milestone initial_formation at t={t:.2f}s", flush=True)

            if "initial_formation" in milestones_reached and "takeoff_cruise" not in milestones_reached:
                if (
                    fm["max_agl_error_m"] <= c["alt_error_m"]
                    and fm["max_formation_slot_error_m"] <= c["formation_slot_error_m"]
                    and fm["max_heading_error_deg"] <= c["heading_error_deg"]
                    and fm["target_horiz_dist_m"] >= c["takeoff_min_target_dist_m"]
                ):
                    milestones_reached["takeoff_cruise"] = {"frame": index, "t_s": t}
                    print(f"Reached milestone takeoff_cruise at frame {index} (t={t:.2f}s)", flush=True)

            station_ok = (
                fm["arrival_dist_error_m"] <= c["arrival_dist_error_m"]
                and fm["max_agl_error_m"] <= c["alt_error_m"]
                and fm["max_formation_slot_error_m"] <= c["formation_slot_error_m"]
                and fm["max_target_hover_slot_error_m"] <= c["world_slot_error_m"]
                and fm["max_heading_error_deg"] <= c["heading_error_deg"]
                and fm["all_visible"]
            )
            if "takeoff_cruise" in milestones_reached and "approach_target" not in milestones_reached and station_ok:
                t_arr_s = t
                milestones_reached["approach_target"] = {"frame": index, "t_s": t}
                print(f"Reached milestone approach_target (t_arr) at frame {index} (t={t:.2f}s)", flush=True)

            hold_ok = (
                "approach_target" in milestones_reached
                and station_ok
                and fm["max_speed_mps"] <= c["max_hold_speed_mps"]
            )
            cur_hold_start = (cur_hold_start if cur_hold_start is not None else t) if hold_ok else None
            hold_s = (t - cur_hold_start) if cur_hold_start is not None else 0.0
            if "target_hover_hold" not in milestones_reached and hold_s >= c["joint_hold_s"]:
                milestones_reached["target_hover_hold"] = {"frame": index, "t_s": t}
                print(f"Reached milestone target_hover_hold at frame {index} (t={t:.2f}s, hold={hold_s:.2f}s)",
                      flush=True)

            images["demo"] = demo_view(
                images,
                task,
                agents,
                t,
                milestones_reached,
                fm=fm,
                hold_s=hold_s,
                t_arr_s=t_arr_s,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            if not armed and t >= ARM_TIME_S:
                for n in NAMES:
                    if not client.armDisarm(True, vehicle_name=n):
                        raise RuntimeError(f"Failed to arm {n}")
                armed = True

            command(client, task, agents, t, armed=armed)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  dist {fm['target_horiz_dist_m']:5.2f} m  "
                    f"milestones {len(milestones_reached)}/{len(MILESTONE_ORDER)}  hold {hold_s:4.2f} s",
                    flush=True,
                )
            if t >= APPROACH_END_S and hold_s >= c["joint_hold_s"] + 0.5:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"M01 PASS: {len(frames)} frames, duration {result['duration_s']:.2f} s, "
        f"t_arr {result['t_arr_s']:.2f} s, hold {result['max_continuous_hold_s']:.3f} s, "
        f"min sep {result['min_separation_m']:.2f} m",
        flush=True,
    )
