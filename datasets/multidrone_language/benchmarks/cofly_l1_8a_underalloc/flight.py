"""Batch-scheduled SimpleFlight controller, synchronized 2-drone sensors, and 4-stream episode writer for L1-8a."""
from contextlib import ExitStack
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
    STATION_IDS,
    evaluate,
    frame_metrics,
    local_to_ned,
    ned_to_ue_cm,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
HFOV = CAMERA_HFOV_DEG
CAMERA_PITCH_DEG = CAMERA_MOUNT_PITCH_DEG
MAX_SPEED_MPS = 11.5
ARM_TIME_S = 0.40

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

OVERVIEW_EYE_NED_M = [-48.0, -32.0, -82.0]
OVERVIEW_LOOK_NED_M = [68.0, 35.0, -18.0]
OVERVIEW_HFOV_DEG = 80.0

# Safe rotor-disc bypass waypoints staying >= 25 m clear of all 21 m turbine rotor discs.
BYPASS_T1_T3_NED_M = [19.0, 62.0, -31.0]
BYPASS_T2_T4_A_NED_M = [62.0, -14.0, -28.0]
BYPASS_T2_T4_B_NED_M = [111.0, -14.0, -32.0]


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def build_batch_schedule(task):
    """Build per-drone piecewise minimum-jerk schedules respecting under-allocation batching."""
    stations = task["stations"]
    start_d1 = list(task["agents"]["Drone1"]["start"]["world_ned_m"])
    start_d2 = list(task["agents"]["Drone2"]["start"]["world_ned_m"])

    # Maintain explicit station pool & concurrency <= 1 lock during dispatch
    unassigned = list(STATION_IDS)
    b1_d1 = task["batch_assignments"]["batch1"]["Drone1"]
    b1_d2 = task["batch_assignments"]["batch1"]["Drone2"]
    b2_d1 = task["batch_assignments"]["batch2"]["Drone1"]
    b2_d2 = task["batch_assignments"]["batch2"]["Drone2"]
    assert set([b1_d1, b1_d2, b2_d1, b2_d2]) == set(unassigned)

    takeoff_d1 = [start_d1[0], start_d1[1], start_d1[2] - 10.0]
    takeoff_d2 = [start_d2[0], start_d2[1], start_d2[2] - 10.0]

    v1 = list(stations[b1_d1]["vantage_world_ned_m"])
    v2 = list(stations[b1_d2]["vantage_world_ned_m"])
    v3 = list(stations[b2_d1]["vantage_world_ned_m"])
    v4 = list(stations[b2_d2]["vantage_world_ned_m"])

    y1 = float(stations[b1_d1]["vantage_yaw_deg"])
    y2 = float(stations[b1_d2]["vantage_yaw_deg"])
    y3 = float(stations[b2_d1]["vantage_yaw_deg"])
    y4 = float(stations[b2_d2]["vantage_yaw_deg"])

    # (start_pos, end_pos, duration_s, yaw_deg, batch_idx, target_tid, label)
    d1_segs = [
        (start_d1, start_d1, 0.50, 0.0, 0, None, "GROUND READY"),
        (start_d1, takeoff_d1, 2.50, 0.0, 1, b1_d1, "TAKEOFF"),
        (takeoff_d1, v1, 12.00, y1, 1, b1_d1, f"B1 -> {b1_d1}"),
        (v1, v1, 3.60, y1, 1, b1_d1, f"INSPECT {b1_d1}"),
        (v1, BYPASS_T1_T3_NED_M, 6.00, 0.0, 2, b2_d1, f"B2 BYPASS -> {b2_d1}"),
        (BYPASS_T1_T3_NED_M, v3, 7.50, y3, 2, b2_d1, f"B2 -> {b2_d1}"),
        (v3, v3, 3.60, y3, 2, b2_d1, f"INSPECT {b2_d1}"),
        (v3, v3, 14.00, y3, 2, b2_d1, "HOLD COMPLETE"),
    ]
    d2_segs = [
        (start_d2, start_d2, 0.50, 0.0, 0, None, "GROUND READY"),
        (start_d2, takeoff_d2, 2.50, 0.0, 1, b1_d2, "TAKEOFF"),
        (takeoff_d2, v2, 13.50, y2, 1, b1_d2, f"B1 -> {b1_d2}"),
        (v2, v2, 3.60, y2, 1, b1_d2, f"INSPECT {b1_d2}"),
        (v2, BYPASS_T2_T4_A_NED_M, 5.50, 0.0, 2, b2_d2, f"B2 BYPASS -> {b2_d2}"),
        (BYPASS_T2_T4_A_NED_M, BYPASS_T2_T4_B_NED_M, 8.50, 0.0, 2, b2_d2, f"B2 COAST -> {b2_d2}"),
        (BYPASS_T2_T4_B_NED_M, v4, 9.50, y4, 2, b2_d2, f"B2 -> {b2_d2}"),
        (v4, v4, 3.60, y4, 2, b2_d2, f"INSPECT {b2_d2}"),
        (v4, v4, 2.00, y4, 2, b2_d2, "HOLD COMPLETE"),
    ]
    return {"Drone1": d1_segs, "Drone2": d2_segs}


def total_motion_duration(schedule):
    return max(sum(seg[2] for seg in segs) for segs in schedule.values())


def segment_state(schedule, name, t):
    """Return (pos_ned_np, yaw_deg, batch_idx, target_tid, label) at simulation time t."""
    elapsed = 0.0
    for p0, p1, dur, yaw, batch_idx, tid, label in schedule[name]:
        if t <= elapsed + dur:
            u = (t - elapsed) / dur if dur > 0 else 1.0
            b = _min_jerk(u)
            pos = np.array(p0, dtype=float) + b * (np.array(p1, dtype=float) - np.array(p0, dtype=float))
            return pos, float(yaw), batch_idx, tid, label
        elapsed += dur
    _, p1, _, yaw, batch_idx, tid, label = schedule[name][-1]
    return np.array(p1, dtype=float), float(yaw), batch_idx, tid, label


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
        raise RuntimeError(f"Unsynchronized 2-drone state: {stamps}")
    return stamps[0], agents


def command(client, schedule, agents, t, *, armed=True):
    for name, state in agents.items():
        target, yaw, _, _, _ = segment_state(schedule, name, t)
        if not armed:
            state["reference_world_ned_m"] = target.tolist()
            state["command_velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
            state["command_yaw_deg"] = yaw
            continue
        nxt, _, _, _, _ = segment_state(schedule, name, t + STEP)
        feedforward = (nxt - target) / STEP
        pos = np.array(state["position_world_ned_m"], dtype=float)
        vel = np.array(state["velocity_world_ned_mps"], dtype=float)
        delta = target - pos
        velocity = feedforward + 1.50 * delta - 0.30 * (vel - feedforward)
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


def overview_camera_spec():
    eye = list(OVERVIEW_EYE_NED_M)
    look = list(OVERVIEW_LOOK_NED_M)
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
    }


def cameras(client, spawn_origins):
    """Configure fixed horizontal forward RGB cameras (0 deg) and elevated wind-farm overview."""
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", HFOV, vehicle_name=n)
    rig = CameraRig(client, spawn_origins)
    eye = list(OVERVIEW_EYE_NED_M)
    look = list(OVERVIEW_LOOK_NED_M)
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


class SceneProbe:
    """Query live UE 5.8.3 Coast turbine actors and per-drone visibility ray traces."""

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
        self.stations_req = {
            tid: {"mast_xy_m": spec["mast_xy_m"]} for tid, spec in task["stations"].items()
        }
        self.anchors_ue_cm = {
            tid: [ned_to_ue_cm(pt) for pt in spec["anchor_samples_world_ned_m"]]
            for tid, spec in task["stations"].items()
        }

    def read(self, client, task, agents, stamp):
        write_json(
            self.request,
            {
                "stamp": stamp,
                "response": str(self.response),
                "stations": self.stations_req,
                "anchors_ue_cm": self.anchors_ue_cm,
                "agents": {
                    n: {"camera_ue_cm": ned_to_ue_cm(row["camera"]["position_world_ned_m"])}
                    for n, row in agents.items()
                },
            },
        )
        if not client.simRunConsoleCommand('py "' + str(self.script) + '"'):
            raise RuntimeError("UE rejected the Coast visibility query")
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if self.response.is_file():
                result = json.loads(self.response.read_text(encoding="utf-8"))
                if result.get("stamp") == stamp:
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError("UE did not return the Coast visibility query")
        if "error" in result:
            raise RuntimeError(result["error"])
        for n, row in agents.items():
            body = result["agents"][n]["body_ue_cm"]
            expected = ned_to_ue_cm(row["position_world_ned_m"])
            if math.dist(body, expected) > 35.0:
                raise RuntimeError(f"{n} UE body {body} does not match NED readback {expected}")
            row["camera"]["hits_by_turbine"] = result["agents"][n]["hits_by_turbine"]
        return result["masts"]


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


def _draw_minimap(canvas, task, agents, trails, station_verified, x0, y0, w, h):
    """Draw live top-down XY wind farm map with 4 turbines, rotor clearance rings, and 2-drone trails."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY WIND FARM MAP (+X NORTH / +Y EAST)", (x0 + 10, y0 + 20),
                font, 0.42, (176, 188, 204), 1, cv2.LINE_AA)

    pad_l, pad_r, pad_t, pad_b = 18, 18, 30, 16
    # Map X in [-8, 152] (160 m), Y in [-22, 86] (108 m)
    scale = min((w - pad_l - pad_r) / 160.0, (h - pad_t - pad_b) / 108.0)
    ox = x0 + pad_l + 8.0 * scale
    oy = y0 + pad_t + 22.0 * scale

    def to_px(wx, wy):
        return int(round(ox + wx * scale)), int(round(oy + wy * scale))

    # Grid lines
    for gx in (0, 50, 100, 140):
        px, _ = to_px(gx, 0)
        cv2.line(canvas, (px, y0 + pad_t), (px, y0 + h - pad_b), (35, 42, 54), 1)
    for gy in (0, 40, 80):
        _, py = to_px(0, gy)
        cv2.line(canvas, (x0 + pad_l, py), (x0 + w - pad_r, py), (35, 42, 54), 1)

    # Lighthouse reference at (54, -7)
    lh_px = to_px(54.0, -7.0)
    cv2.circle(canvas, lh_px, 4, (239, 68, 68), -1, cv2.LINE_AA)
    cv2.putText(canvas, "LH", (lh_px[0] + 6, lh_px[1] + 4), font, 0.32, (248, 113, 113), 1, cv2.LINE_AA)

    # 4 Wind turbines + rotor clearance circles + vantage markers
    for tid in STATION_IDS:
        st = task["stations"][tid]
        mx, my = st["mast_xy_m"]
        vx, vy, _ = st["vantage_world_ned_m"]
        m_px = to_px(mx, my)
        v_px = to_px(vx, vy)
        done = tid in station_verified
        t_col = (52, 211, 153) if done else (255, 209, 102)
        rotor_px = max(4, int(round(21.0 * scale)))
        cv2.circle(canvas, to_px(mx - 3.2, my), rotor_px, (72, 62, 54), 1, cv2.LINE_AA)
        cv2.line(canvas, v_px, m_px, (70, 82, 98), 1, cv2.LINE_AA)
        cv2.circle(canvas, v_px, 4, t_col, 1, cv2.LINE_AA)
        cv2.circle(canvas, m_px, 5, t_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, tid, (m_px[0] + 7, m_px[1] + 4), font, 0.38, t_col, 1, cv2.LINE_AA)

    colors = {"Drone1": (87, 222, 255), "Drone2": (196, 181, 253)}
    for n in NAMES:
        pts = [to_px(p[0], p[1]) for p in trails[n]]
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, colors[n], 2, cv2.LINE_AA)
        cur = to_px(agents[n]["position_world_ned_m"][0], agents[n]["position_world_ned_m"][1])
        cv2.circle(canvas, cur, 5, colors[n], -1, cv2.LINE_AA)
        dy_lbl = -5 if n == "Drone1" else 11
        cv2.putText(canvas, f"D{n[-1]}", (cur[0] + 7, cur[1] + dy_lbl), font, 0.38, colors[n], 1, cv2.LINE_AA)


def demo_view(
    images,
    task,
    agents,
    elapsed,
    milestones_reached,
    fm,
    station_hold_s,
    station_verified,
    trails,
    schedule_info,
    max_concurrency_seen,
):
    """Compose crisp 1920x1080 RGB demo frame with overview, 2 FPVs, mini-map, and live HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    c = task["criteria"]
    deadline_s = c["deadline_s"]

    if "all_stations_verified_within_deadline" in milestones_reached:
        status_text = f"ALL 4/4 VERIFIED  |  CAP <= 1 PASS"
        status_color = (52, 211, 153)
    elif "batch1_dispatched_and_inspected" in milestones_reached:
        status_text = "BATCH 2 ACTIVE: D1->T3, D2->T4"
        status_color = (87, 222, 255)
    else:
        status_text = "BATCH 1 ACTIVE: D1->T1, D2->T2"
        status_color = (255, 209, 102)

    # Top header bar (y=0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW BENCH  |  L1-8a UNDER-ALLOCATION (2 DRONES -> 4 WIND TURBINES)",
                (20, 30), font, 0.66, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1180, 30), font, 0.60, status_color, 2, cv2.LINE_AA)
    timer_col = (52, 211, 153) if elapsed <= deadline_s else (248, 113, 113)
    cv2.putText(canvas, f"t = {elapsed:05.2f} / {deadline_s:.0f}s", (1695, 30), font, 0.62, timer_col, 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (520, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  COAST WIND FARM (UE 5.8.3)", (24, 79),
                font, 0.54, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column (x=1280..1920): 2 drone FPV + telemetry rows (y=44..604)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    drone_rows = (
        ("Drone1", 44, (87, 222, 255)),
        ("Drone2", 324, (196, 181, 253)),
    )
    for name, y0, accent in drone_rows:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 26), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 26), accent, -1)
        batch_idx, target_tid, seg_lbl = schedule_info[name]
        cv2.putText(canvas, f"{name}  |  {seg_lbl}  (Cam 0d)", (1296, y0 + 19),
                    font, 0.48, accent, 1, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (416, 234), interpolation=cv2.INTER_AREA)
        canvas[y0 + 34:y0 + 268, 1286:1702] = fpv
        cv2.rectangle(canvas, (1708, y0 + 34), (1914, y0 + 268), (22, 27, 35), -1)
        m = fm["agents"][name]
        lx, ly, lagl = m["local_pos_m"]
        air_col = agents[name]["collision"] and lagl > c["ground_contact_margin_m"]
        vis_cnt = m["visibility_by_station"][target_tid]["visible"] if target_tid else 0
        vdist = m["visibility_by_station"][target_tid]["vdist"] if target_tid else 0.0
        lines = [
            (f"Batch: {batch_idx if batch_idx else '-'}  Tgt: {target_tid or '--'}", accent),
            (f"X:{lx:5.1f}  Y:{ly:5.1f}", (226, 232, 240)),
            (f"AGL:{lagl:4.1f}m", (226, 232, 240)),
            (f"Spd:{m['speed_mps']:4.2f}m/s", (226, 232, 240)),
            (f"Dist:{vdist:4.1f}m" if target_tid else "Dist: --", (203, 213, 225)),
            (f"Vis:{vis_cnt}/5  Col:{'YES' if air_col else '0'}",
             (52, 211, 153) if vis_cnt >= 3 and not air_col else (203, 213, 225)),
        ]
        for idx, (txt, col) in enumerate(lines):
            cv2.putText(canvas, txt, (1716, y0 + 62 + idx * 34), font, 0.43, col, 1, cv2.LINE_AA)

    # Right mid card: Per-station inspection hold & concurrency (x=1288..1912, y=612..932)
    cv2.rectangle(canvas, (1288, 612), (1912, 932), (24, 30, 39), -1)
    cv2.rectangle(canvas, (1288, 612), (1912, 616), (255, 209, 102), -1)
    cv2.putText(canvas, "STATION PROGRESS & CONCURRENCY (CAP <= 1 / STATION)", (1302, 642),
                font, 0.50, (255, 209, 102), 1, cv2.LINE_AA)

    req_hold = c["required_hold_s"]
    for idx, tid in enumerate(STATION_IDS):
        ry = 660 + idx * 66
        conc = fm["concurrency_by_station"][tid]
        done = tid in station_verified
        hold_val = req_hold if done else station_hold_s[tid]
        frac = min(1.0, hold_val / req_hold)
        occupants = ",".join(fm["occupancy_by_station"][tid]) or "--"
        state_lbl = f"DONE ({station_verified[tid]['agent']})" if done else (
            f"ACTIVE ({occupants})" if conc > 0 else "QUEUED"
        )
        col = (52, 211, 153) if done else ((87, 222, 255) if conc > 0 else (160, 172, 188))
        cv2.putText(canvas, f"{tid}  {state_lbl}", (1304, ry + 18), font, 0.46, col, 1, cv2.LINE_AA)
        conc_col = (52, 211, 153) if conc <= 1 else (248, 113, 113)
        cv2.putText(canvas, f"Conc {conc}/1   Hold {hold_val:4.2f}/{req_hold:.1f}s", (1648, ry + 18),
                    font, 0.44, conc_col, 1, cv2.LINE_AA)
        # Progress bar
        bar_x0, bar_x1, bar_y0, bar_y1 = 1304, 1894, ry + 28, ry + 46
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (36, 44, 58), -1)
        fill_x = bar_x0 + int(round((bar_x1 - bar_x0) * frac))
        if fill_x > bar_x0:
            cv2.rectangle(canvas, (bar_x0, bar_y0), (fill_x, bar_y1), col, -1)
        cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y1), (62, 74, 92), 1)

    # Bottom-left panel (x=0..1280, y=764..1080): 4 milestones + mini-map + safety card
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    milestone_pills = (
        ("initial_ready", "1. INITIAL READY"),
        ("batch1_dispatched_and_inspected", "2. BATCH 1 (2/4)"),
        ("batch2_reassigned_and_inspected", "3. BATCH 2 (4/4)"),
        ("all_stations_verified_within_deadline", "4. DEADLINE PASS"),
    )
    pill_w = 298
    for idx, (key, title) in enumerate(milestone_pills):
        px = 18 + idx * (pill_w + 14)
        py = 774
        done = key in milestones_reached
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (70, 82, 98)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {milestones_reached[key]['t_s']:.2f}s" if done else "WAIT"
        cv2.putText(canvas, title, (px + 10, py + 21), font, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.42, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, trails, station_verified, 18, 834, 650, 234)

    # Bottom-mid safety card (x=682..1266, y=834..1068)
    cv2.rectangle(canvas, (682, 834), (1266, 1068), (24, 30, 39), -1)
    cv2.rectangle(canvas, (682, 834), (1266, 838), (87, 222, 255), -1)
    air_col_any = any(
        agents[n]["collision"] and fm["agents"][n]["agl_m"] > c["ground_contact_margin_m"]
        for n in NAMES
    )
    safe_ok = (
        fm["min_pair_m"] >= c["min_separation_m"]
        and fm["downwash_violations"] == 0
        and fm["min_mast_clearance_m"] >= c["min_mast_clearance_m"]
        and fm["min_rotor_clearance_m"] >= c["min_rotor_clearance_m"]
        and max_concurrency_seen <= c["max_concurrency_per_site"]
        and not air_col_any
    )
    safety_lines = [
        ("SCHEDULING & SAFETY TELEMETRY (OBSERVED)", (87, 222, 255), 0.50, 1),
        (f"Verified Stations: {len(station_verified)} / 4   |   Max Conc: {max_concurrency_seen} / 1",
         (52, 211, 153) if max_concurrency_seen <= 1 else (248, 113, 113), 0.46, 1),
        (f"Inter-Drone Sep: {fm['min_pair_m']:5.2f} m (>= 2.0)   DW Clear: {fm['min_downwash_clearance_m']:+.2f} m",
         (226, 232, 240), 0.45, 1),
        (f"Mast Clear: {fm['min_mast_clearance_m']:5.2f} m (>=12)   Rotor Clear: {fm['min_rotor_clearance_m']:5.2f} m (>=22)",
         (226, 232, 240), 0.45, 1),
        (f"Airborne Collisions: {'YES' if air_col_any else '0'}   |   Status: {'SAFE' if safe_ok else 'CHECK'}",
         (52, 211, 153) if safe_ok else (248, 113, 113), 0.46, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(safety_lines):
        cv2.putText(canvas, text, (698, 868 + idx * 42), font, scale, col, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1288..1912, y=944..1068)
    cv2.rectangle(canvas, (1288, 944), (1912, 1068), (24, 30, 39), -1)
    cv2.rectangle(canvas, (1288, 944), (1912, 948), (52, 211, 153), -1)
    summary = [
        (f"TASK: {task['id']} UNDER-ALLOC  |  {len(milestones_reached)}/{len(MILESTONE_ORDER)} MILESTONES",
         (52, 211, 153), 0.50, 1),
        (f"Scene: Coast.umap (4/12 Wind Turbines)  |  2 Drones  |  Cap <= 1",
         (203, 213, 225), 0.44, 1),
        (f"Hold >= {req_hold:.1f}s / station  |  Elapsed {elapsed:.2f}s <= {deadline_s:.1f}s  |  UE 5.8.3",
         status_color, 0.44, 1),
    ]
    for idx, (text, col, scale, thick) in enumerate(summary):
        cv2.putText(canvas, text, (1304, 978 + idx * 34), font, scale, col, thick, cv2.LINE_AA)
    return canvas


def settle_ground(client, spawn_origins):
    """Let unarmed drones rest stably on the Coast terrain surface using 20 ms steps."""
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
    zs = {}
    for name in NAMES:
        p = agents[name]["position_world_ned_m"]
        spd = math.hypot(*agents[name]["velocity_world_ned_mps"])
        if spd > 0.15 or abs(p[2] - spawn_origins[name][2]) > 3.0:
            raise RuntimeError(f"{name} did not settle stably on Coast terrain: pos={p}, spd={spd}")
        zs[name] = p[2]
    spread = max(zs.values()) - min(zs.values())
    if spread > 0.45:
        raise RuntimeError(f"Ground Z spread too large ({spread:.3f} m): {zs}")
    return sum(zs.values()) / len(zs), zs, agents


def capture(client, task, work, spawn_origins):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)
    sensor, overview = cameras(client, spawn_origins)
    write_json(episode / "overview-camera.json", overview)
    for _ in range(4):
        stamp, agents = observations(client, spawn_origins)
        read_images(sensor, spawn_origins, agents, stamp)
        client.simContinueForTime(STEP)

    schedule = build_batch_schedule(task)
    total_s = total_motion_duration(schedule)
    probe = SceneProbe(work, task)
    frames = []
    milestones_reached = {}
    active_hold_start_ns = {n: {tid: None for tid in STATION_IDS} for n in NAMES}
    best_hold_s = {tid: 0.0 for tid in STATION_IDS}
    station_verified = {}
    batch1_stations = None
    max_concurrency_seen = 0
    trails = {n: [] for n in NAMES}
    armed = False
    c = task["criteria"]
    max_frames = int((total_s + 2.0) * HZ)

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
            masts = probe.read(client, task, agents, stamp)
            if index == 0:
                write_json(episode / "scene_turbines.json", masts)

            for n in NAMES:
                trails[n].append(list(agents[n]["position_world_ned_m"]))
                agl = task["site"]["ground_z_ned_m"] - agents[n]["position_world_ned_m"][2]
                if agents[n]["collision"] and agl > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s: {agents[n]}")

            fm = frame_metrics(task, agents)
            max_concurrency_seen = max(max_concurrency_seen, fm["max_concurrency"])
            if index == 0:
                init_ok = all(
                    m["start_xy_error_m"] <= c["start_xy_error_m"]
                    and m["agl_m"] <= c["max_landed_agl_m"]
                    and m["speed_mps"] <= c["max_start_speed_mps"]
                    for m in fm["agents"].values()
                )
                if not init_ok:
                    raise RuntimeError(f"Initial ground staging rejected: {fm['agents']}")
                milestones_reached["initial_ready"] = {"frame": 0, "t_s": t}
                print(f"Reached milestone initial_ready at t={t:.2f}s", flush=True)

            cur_hold_s = {tid: best_hold_s[tid] for tid in STATION_IDS}
            for name in NAMES:
                insp = fm["inspecting_by_agent"][name]
                for tid in STATION_IDS:
                    if insp == tid:
                        if active_hold_start_ns[name][tid] is None:
                            active_hold_start_ns[name][tid] = stamp
                        dur = (stamp - active_hold_start_ns[name][tid]) / 1e9
                        cur_hold_s[tid] = max(cur_hold_s[tid], dur)
                        best_hold_s[tid] = max(best_hold_s[tid], dur)
                        if dur >= c["required_hold_s"] and tid not in station_verified:
                            station_verified[tid] = {"frame": index, "t_s": t, "agent": name, "hold_s": dur}
                            print(f"Station {tid} verified by {name} at t={t:.2f}s (hold={dur:.2f}s)", flush=True)
                    else:
                        active_hold_start_ns[name][tid] = None

            if "initial_ready" in milestones_reached and "batch1_dispatched_and_inspected" not in milestones_reached:
                if len(station_verified) >= 2:
                    batch1_stations = sorted(station_verified)
                    milestones_reached["batch1_dispatched_and_inspected"] = {"frame": index, "t_s": t}
                    print(f"Reached milestone batch1_dispatched_and_inspected at t={t:.2f}s", flush=True)

            if (
                "batch1_dispatched_and_inspected" in milestones_reached
                and "batch2_reassigned_and_inspected" not in milestones_reached
                and len(station_verified) == len(STATION_IDS)
            ):
                milestones_reached["batch2_reassigned_and_inspected"] = {"frame": index, "t_s": t}
                print(f"Reached milestone batch2_reassigned_and_inspected at t={t:.2f}s", flush=True)

            if (
                "batch2_reassigned_and_inspected" in milestones_reached
                and "all_stations_verified_within_deadline" not in milestones_reached
                and len(station_verified) == len(STATION_IDS)
                and t <= c["deadline_s"]
            ):
                milestones_reached["all_stations_verified_within_deadline"] = {"frame": index, "t_s": t}
                print(f"Reached milestone all_stations_verified_within_deadline at t={t:.2f}s", flush=True)

            sched_info = {
                n: segment_state(schedule, n, t)[2:] for n in NAMES
            }
            images["demo"] = demo_view(
                images,
                task,
                agents,
                t,
                milestones_reached,
                fm,
                cur_hold_s,
                station_verified,
                trails,
                sched_info,
                max_concurrency_seen,
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            if not armed and t >= ARM_TIME_S:
                for n in NAMES:
                    if not client.armDisarm(True, vehicle_name=n):
                        raise RuntimeError(f"Failed to arm {n}")
                armed = True

            command(client, schedule, agents, t, armed=armed)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 40 == 0:
                print(
                    f"Frame {index:3}  sim {t:5.2f} s  verified {len(station_verified)}/4  "
                    f"max_conc {max_concurrency_seen}/1  milestones {len(milestones_reached)}/{len(MILESTONE_ORDER)}",
                    flush=True,
                )
            if (
                "all_stations_verified_within_deadline" in milestones_reached
                and t >= milestones_reached["all_stations_verified_within_deadline"]["t_s"] + 1.0
            ):
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L1-8a PASS: {len(frames)} frames, completion {result['completion_t_s']:.2f}s / {result['deadline_s']:.1f}s, "
        f"max_conc {result['max_concurrency_observed']}, min_sep {result['min_separation_m']:.2f}m, "
        f"mast_clr {result['min_mast_clearance_m']:.2f}m, rotor_clr {result['min_rotor_clearance_m']:.2f}m",
        flush=True,
    )
