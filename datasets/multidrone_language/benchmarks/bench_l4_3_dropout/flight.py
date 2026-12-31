"""Privileged SimpleFlight controller, synchronized 4-drone sensors, UE visibility probe, and 1920x1080 demo HUD for L4-3."""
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
    ACTIVE_NAMES,
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    MILESTONES_BY_BRANCH,
    NAMES,
    PRIMARY_ROLES,
    ROLE_BY_AGENT,
    STANDBY_LOCAL_M,
    STANDBY_NAME,
    STANDBY_ROLE,
    bearing,
    downwash_clearance_pair,
    evaluate,
    local_to_ned,
    ned_to_local,
    write_json,
)
from image_capture import ImageCapture
from landmark_framing import quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 20
STEP = 1.0 / HZ
MAX_SPEED_MPS = 7.0
ARM_TIME_S = 0.42

# Motion timeline (seconds)
T_GROUND_HOLD = 0.50
T_TAKEOFF_END = 4.00
T_STANDBY_GLIDE_END = 7.00
T_TRANSIT_END = 14.00
T_BRANCH_A_END = 17.50
T_TAKEOVER_DUR = 8.00

STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "Drone3": (1280, 720),
    "Drone4": (1280, 720),
    "overview": (1280, 720),
    "demo": (1920, 1080),
}

OVERVIEW_EYE_LOCAL_M = [2.0, -4.0, 67.38]   # [-10.0, 182.0, -62.0] NED when ground_z=5.38
OVERVIEW_LOOK_LOCAL_M = [2.0, 4.0, 3.38]   # [-10.0, 190.0, +2.0] NED
OVERVIEW_HFOV_DEG = 82.0


def _min_jerk(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def total_motion_s(task):
    if task["branch"] == "A":
        return T_BRANCH_A_END
    drop = task["dropout"]
    return drop["t_drop_s"] + drop["react_delay_s"] + T_TAKEOVER_DUR + 3.0


def agent_status(task, name, t):
    """Return (status_label, assigned_role) for display and control."""
    drop = task["dropout"]
    base_role = ROLE_BY_AGENT[name]
    if not drop["enabled"] or t < drop["t_drop_s"]:
        return ("STANDBY" if name == STANDBY_NAME else "ACTIVE"), base_role
    if name == drop["agent"]:
        return "FAILED", "OFFLINE"
    if name == STANDBY_NAME:
        t_react = drop["t_drop_s"] + drop["react_delay_s"]
        if t < t_react:
            return "STANDBY", STANDBY_ROLE
        return "TAKEOVER", drop["failed_role"]
    return "ACTIVE", base_role


def reference(task, name, t, *, frozen_anchor=None):
    """Causal piecewise minimum-jerk 3D NED reference position for drone `name` at time `t`."""
    site = task["site"]
    start = np.array(task["agents"][name]["start"]["world_ned_m"], dtype=float)
    start_local = task["agents"][name]["start"]["local_m"]

    if name in ACTIVE_NAMES:
        role_id = ROLE_BY_AGENT[name]
        climb_local = [start_local[0], start_local[1], task["landmarks"][role_id]["nominal_vantage"]["local_m"][2]]
        climb_ned = np.array(local_to_ned(site, climb_local), dtype=float)
        goal_ned = np.array(task["landmarks"][role_id]["nominal_vantage"]["world_ned_m"], dtype=float)
    else:
        climb_local = [start_local[0], start_local[1], STANDBY_LOCAL_M[2]]
        climb_ned = np.array(local_to_ned(site, climb_local), dtype=float)
        goal_ned = np.array(task["standby_station"]["world_ned_m"], dtype=float)

    # Pre-dropout / Branch A schedule (strictly identical in A and B for t < t_drop)
    if t <= T_GROUND_HOLD:
        nominal_pos = start
    elif t <= T_TAKEOFF_END:
        u = _min_jerk((t - T_GROUND_HOLD) / (T_TAKEOFF_END - T_GROUND_HOLD))
        nominal_pos = start + u * (climb_ned - start)
    elif name == STANDBY_NAME:
        if t <= T_STANDBY_GLIDE_END:
            u = _min_jerk((t - T_TAKEOFF_END) / (T_STANDBY_GLIDE_END - T_TAKEOFF_END))
            nominal_pos = climb_ned + u * (goal_ned - climb_ned)
        else:
            nominal_pos = goal_ned
    else:
        if t <= T_TRANSIT_END:
            u = _min_jerk((t - T_TAKEOFF_END) / (T_TRANSIT_END - T_TAKEOFF_END))
            nominal_pos = climb_ned + u * (goal_ned - climb_ned)
        else:
            nominal_pos = goal_ned

    drop = task["dropout"]
    if not drop["enabled"] or t < drop["t_drop_s"]:
        return nominal_pos

    if name == drop["agent"]:
        if frozen_anchor is not None:
            return np.array(frozen_anchor, dtype=float)
        # Fallback deterministic freeze at t_drop
        return reference({**task, "dropout": {"enabled": False}}, name, drop["t_drop_s"])

    if name == STANDBY_NAME:
        t_react = drop["t_drop_s"] + drop["react_delay_s"]
        if t <= t_react:
            return nominal_pos
        tk_ned = np.array(task["landmarks"][drop["failed_role"]]["takeover_vantage"]["world_ned_m"], dtype=float)
        u = min(1.0, (t - t_react) / T_TAKEOVER_DUR)
        blend = _min_jerk(u)
        pos = nominal_pos + blend * (tk_ned - nominal_pos)
        # Gentle lateral arc away from frozen drone during mid-transit
        pos[1] += 1.5 * math.sin(math.pi * u)
        return pos

    return nominal_pos


def desired_yaw_deg(task, name, pos, t, *, frozen_yaw=None):
    status, role = agent_status(task, name, t)
    if status == "FAILED" and frozen_yaw is not None:
        return frozen_yaw
    if role in task["landmarks"]:
        aim = task["landmarks"][role]["aim_world_ned_m"]
        if math.hypot(aim[0] - pos[0], aim[1] - pos[1]) >= 0.5:
            return bearing(pos, aim)
    return float(task["agents"][name]["start"]["yaw_deg"])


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


def command(client, task, agents, t, *, armed=True, frozen_state=None):
    frozen_state = frozen_state or {}
    for name, state in agents.items():
        status, role = agent_status(task, name, t)
        f_anchor = frozen_state.get("pos") if name == task["dropout"].get("agent") else None
        f_yaw = frozen_state.get("yaw") if name == task["dropout"].get("agent") else None
        target = reference(task, name, t, frozen_anchor=f_anchor)
        yaw = desired_yaw_deg(task, name, target.tolist(), t, frozen_yaw=f_yaw)
        if not armed:
            state["status"] = status
            state["assigned_role"] = role
            state["reference_world_ned_m"] = target.tolist()
            state["command_velocity_world_ned_mps"] = [0.0, 0.0, 0.0]
            state["command_yaw_deg"] = yaw
            continue

        if status == "FAILED":
            # Hover-freeze in place at frozen anchor (no translational progress, acts as static obstacle).
            pos = np.array(state["position_world_ned_m"], dtype=float)
            vel = np.array(state["velocity_world_ned_mps"], dtype=float)
            velocity = 1.6 * (target - pos) - 0.55 * vel
            spd = float(np.linalg.norm(velocity))
            if spd > 1.5:
                velocity *= 1.5 / spd
        else:
            nxt = reference(task, name, t + STEP, frozen_anchor=f_anchor)
            feedforward = (nxt - target) / STEP
            pos = np.array(state["position_world_ned_m"], dtype=float)
            vel = np.array(state["velocity_world_ned_mps"], dtype=float)
            delta = target - pos
            velocity = feedforward + 1.35 * delta - 0.35 * (vel - feedforward)
            spd = float(np.linalg.norm(velocity))
            if spd > MAX_SPEED_MPS:
                velocity *= MAX_SPEED_MPS / spd

        client.moveByVelocityAsync(
            *map(float, velocity),
            0.5,
            drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw),
            vehicle_name=name,
        )
        state["status"] = status
        state["assigned_role"] = role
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
    pitch = math.radians(CAMERA_PITCH_DEG)
    for n in NAMES:
        client.simSetCameraPose(
            "0",
            air.Pose(air.Vector3r(), air.Quaternionr(0.0, math.sin(pitch / 2.0), 0.0, math.cos(pitch / 2.0))),
            vehicle_name=n,
        )
        client.simSetCameraFov("0", CAMERA_HFOV_DEG, vehicle_name=n)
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
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - CAMERA_HFOV_DEG) > 0.05:
            raise RuntimeError(f"{n} forward camera does not have configured FOV {CAMERA_HFOV_DEG}")
    return ImageCapture(client, NAMES, mode="batch"), overview


def ue_position(task, point):
    return [o + s * v * 100.0 for o, s, v in zip(task["frame"]["ue_origin_cm"], (1, 1, -1), point)]


class SceneProbe:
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
        self.landmark_labels = {rid: lm["label"] for rid, lm in task["landmarks"].items()}
        self.anchors_ue = {
            rid: [ue_position(task, pt) for pt in lm["anchor_samples_world_ned_m"]]
            for rid, lm in task["landmarks"].items()
        }

    def read(self, client, task, agents, stamp):
        write_json(
            self.request,
            {
                "stamp": stamp,
                "response": str(self.response),
                "landmark_labels": self.landmark_labels,
                "anchors_ue_cm": self.anchors_ue,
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
            raise TimeoutError("Game did not return the visibility query")
        if "error" in result:
            raise RuntimeError(result["error"])
        for n, row in agents.items():
            body = result["agents"][n]["body_ue_cm"]
            expected = ue_position(task, row["position_world_ned_m"])
            if math.dist(body, expected) > 25.0:
                raise RuntimeError(f"{n} UE body {body} disagrees with NED readback {expected}")
            row["camera"]["hits_by_role"] = result["agents"][n]["hits_by_role"]
        return result["targets"]


def read_images(capture, spawn_origins, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = spawn_origins[name]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation),
                "hfov_deg": CAMERA_HFOV_DEG,
                "size_px": [response.width, response.height],
                "simulation_timestamp_ns": response.time_stamp,
            }
    return images


def _draw_minimap(canvas, task, agents, t, x0, y0, w, h):
    """Draw live top-down XY plaza mini-map with landmarks, drone statuses, and takeover vector."""
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 35), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (52, 62, 78), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, "TOP-DOWN XY PLAZA MAP (+N UP / +E RIGHT)", (x0 + 10, y0 + 19), font, 0.42,
                (176, 188, 204), 1, cv2.LINE_AA)

    # Map world X in [-56, +36] (92m) -> v, world Y in [164, 214] (50m) -> u
    # Wait: let's put Y (+East) on horizontal axis and X (+North) on vertical axis, OR X horizontal!
    # Putting Y horizontal [162..216] -> 54m, or X horizontal [-55..+35] -> 90m fits 520x226 cleanly!
    pad_l, pad_r, pad_t, pad_b = 18, 18, 28, 14
    scale = min((w - pad_l - pad_r) / 92.0, (h - pad_t - pad_b) / 52.0)
    ox = x0 + (w - 92.0 * scale) * 0.5
    oy = y0 + pad_t + (h - pad_t - pad_b - 52.0 * scale) * 0.5

    def to_px(wx, wy):
        px = ox + (wx - (-56.0)) * scale
        py = oy + (wy - 163.0) * scale
        return int(round(px)), int(round(py))

    # Draw landmark markers
    lm_colors = {
        "monitor_white_truck": (235, 240, 248),
        "monitor_plaza_clock": (255, 209, 102),
        "monitor_red_sedan": (248, 113, 113),
    }
    lm_short = {
        "monitor_white_truck": "WT",
        "monitor_plaza_clock": "PC",
        "monitor_red_sedan": "RS",
    }
    for rid, lm in task["landmarks"].items():
        ax, ay, _ = lm["aim_world_ned_m"]
        pt = to_px(ax, ay)
        cv2.rectangle(canvas, (pt[0] - 6, pt[1] - 6), (pt[0] + 6, pt[1] + 6), lm_colors[rid], 2)
        cv2.putText(canvas, lm_short[rid], (pt[0] + 8, pt[1] + 4), font, 0.38, lm_colors[rid], 1, cv2.LINE_AA)
        vx, vy, _ = lm["nominal_vantage"]["world_ned_m"]
        cv2.circle(canvas, to_px(vx, vy), 5, (72, 84, 102), 1, cv2.LINE_AA)
        if task["branch"] == "B" and rid == task["dropout"]["failed_role"]:
            tx, ty, _ = lm["takeover_vantage"]["world_ned_m"]
            cv2.circle(canvas, to_px(tx, ty), 6, (87, 222, 255), 1, cv2.LINE_AA)

    status_colors = {
        "ACTIVE": (52, 211, 153),
        "STANDBY": (255, 209, 102),
        "TAKEOVER": (87, 222, 255),
        "FAILED": (248, 113, 113),
    }
    # If Drone4 is in TAKEOVER, draw dashed/solid vector to takeover target
    d4_status, d4_role = agent_status(task, STANDBY_NAME, t)
    if d4_status == "TAKEOVER" and d4_role in task["landmarks"]:
        p4 = to_px(*agents[STANDBY_NAME]["position_world_ned_m"][:2])
        ptk = to_px(*task["landmarks"][d4_role]["takeover_vantage"]["world_ned_m"][:2])
        cv2.line(canvas, p4, ptk, (87, 222, 255), 1, cv2.LINE_AA)

    for n in NAMES:
        st, _ = agent_status(task, n, t)
        col = status_colors[st]
        pt = to_px(*agents[n]["position_world_ned_m"][:2])
        if st == "FAILED":
            cv2.line(canvas, (pt[0] - 6, pt[1] - 6), (pt[0] + 6, pt[1] + 6), col, 2)
            cv2.line(canvas, (pt[0] - 6, pt[1] + 6), (pt[0] + 6, pt[1] - 6), col, 2)
        else:
            cv2.circle(canvas, pt, 6, col, -1, cv2.LINE_AA)
        cv2.putText(canvas, f"D{n[-1]}", (pt[0] + 8, pt[1] - 4), font, 0.38, col, 1, cv2.LINE_AA)


def demo_view(images, task, agents, elapsed, reached_milestones, hold_s=0.0, covered_roles=None):
    """6-panel 1920x1080 RGB composite: 720p overview + 4x 352x198 FPVs + live L4-3 dropout/takeover HUD."""
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    branch = task["branch"]
    drop = task["dropout"]
    covered_roles = covered_roles or {}

    if branch == "B":
        if "mission_goal_hold" in reached_milestones or hold_s > 0:
            banner = f"BRANCH B: TAKEOVER HOLD {hold_s:04.2f}s / {task['criteria']['joint_hold_s']:.1f}s"
            b_col = (52, 211, 153)
        elif "role_takeover_converged" in reached_milestones:
            banner = "BRANCH B: ROLE TAKEOVER CONVERGED"
            b_col = (87, 222, 255)
        elif "dropout_trigger" in reached_milestones:
            banner = f"BRANCH B: {drop['agent']} FAILED -> D4 TAKEOVER"
            b_col = (248, 113, 113)
        else:
            banner = "BRANCH B: PRE-DROP TRANSIT"
            b_col = (255, 209, 102)
    else:
        if hold_s > 0:
            banner = f"BRANCH A (NOMINAL): HOLD {hold_s:04.2f}s / {task['criteria']['joint_hold_s']:.1f}s"
            b_col = (52, 211, 153)
        else:
            banner = "BRANCH A (NOMINAL): MULTI-TARGET MONITORING"
            b_col = (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, f"SWARM-FLOW | L4-3 DROPOUT TAKEOVER | BRANCH {branch}",
                (20, 30), font, 0.68, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, banner, (1010, 30), font, 0.62, b_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    ov = images["overview"]
    if ov.shape[:2] != (720, 1280):
        ov = cv2.resize(ov, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = ov
    cv2.rectangle(canvas, (14, 56), (480, 88), (18, 22, 28), -1)
    cv2.putText(canvas, f"OVERVIEW / CITYSAMPLE PLAZA (BRANCH {branch})", (24, 79),
                font, 0.54, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: 4 stacked FPVs (222px tall each -> y=44..932)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    status_palette = {
        "ACTIVE": (52, 211, 153),
        "STANDBY": (255, 209, 102),
        "TAKEOVER": (87, 222, 255),
        "FAILED": (248, 113, 113),
    }
    role_short = {
        "monitor_white_truck": "WHITE TRUCK",
        "monitor_plaza_clock": "PLAZA CLOCK",
        "monitor_red_sedan": "RED SEDAN",
        "standby_reserve": "RESERVE 12m",
        "OFFLINE": "OFFLINE",
    }

    for idx, name in enumerate(NAMES):
        y0 = 44 + idx * 222
        st, role = agent_status(task, name, elapsed)
        accent = status_palette[st]
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 24), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 24), accent, -1)
        cv2.putText(canvas, f"{name} | {role_short.get(role, role)}", (1294, y0 + 17),
                    font, 0.48, (236, 240, 246), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"[{st}]", (1780, y0 + 17), font, 0.48, accent, 2, cv2.LINE_AA)

        fpv = cv2.resize(images[name], (352, 198), interpolation=cv2.INTER_AREA)
        if st == "FAILED":
            overlay = fpv.copy()
            overlay[:, :] = (90, 20, 20)
            fpv = cv2.addWeighted(fpv, 0.45, overlay, 0.55, 0)
            cv2.rectangle(fpv, (2, 2), (349, 195), (248, 113, 113), 3)
            cv2.putText(fpv, "SIGNAL LOST / FAILED", (58, 105), font, 0.65, (255, 220, 220), 2, cv2.LINE_AA)
        canvas[y0 + 24:y0 + 222, 1280:1632] = fpv

        # Telemetry strip (1632..1920)
        cv2.rectangle(canvas, (1632, y0 + 24), (1920, y0 + 222), (22, 27, 35), -1)
        row = agents[name]
        pos = row["position_world_ned_m"]
        agl = ned_to_local(task["site"], pos)[2]
        spd = math.hypot(*row["velocity_world_ned_mps"])
        min_other = min(math.dist(pos, agents[o]["position_world_ned_m"]) for o in NAMES if o != name)
        # Active anchor hit count if covering a landmark
        vis_txt = "-"
        if role in task["landmarks"]:
            hits_map = row["camera"].get("hits_by_role") or {}
            hits = hits_map.get(role, row["camera"].get("first_hit_actor", []))
            lbl = task["landmarks"][role]["label"]
            vis_txt = f"{sum(1 for h in hits if h == lbl)}/5"
        strip = [
            (f"Status: {st}", accent),
            (f"AGL: {agl:5.2f} m", (226, 232, 240)),
            (f"Spd: {spd:4.2f} m/s", (203, 213, 225)),
            (f"MinSep: {min_other:4.2f} m", (52, 211, 153) if min_other >= 2.0 else (248, 113, 113)),
            (f"TargetRay: {vis_txt}", (176, 188, 204)),
        ]
        for j, (txt, col) in enumerate(strip):
            cv2.putText(canvas, txt, (1644, y0 + 54 + j * 34), font, 0.46, col, 1, cv2.LINE_AA)

    # Bottom-left panel (0..1280, 764..1080)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    milestones = MILESTONES_BY_BRANCH[branch]
    pill_w = (1280 - 36 - (len(milestones) - 1) * 10) // len(milestones)
    short_ms = {
        "initial_roles": "1. INIT ROLES",
        "mission_transit": "2. TRANSIT",
        "dropout_trigger": "3. DROPOUT",
        "role_takeover_converged": "4. TAKEOVER",
        "mission_goal_hold": f"{len(milestones)}. GOAL HOLD",
    }
    for idx, key in enumerate(milestones):
        px = 18 + idx * (pill_w + 10)
        py = 778
        done = key in reached_milestones
        bg = (24, 62, 50) if done else (26, 32, 42)
        border = (52, 211, 153) if done else (66, 78, 96)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), bg, -1)
        cv2.rectangle(canvas, (px, py), (px + pill_w, py + 48), border, 2)
        tag = f"OK {reached_milestones[key]['t_s']:.1f}s" if done else "WAIT"
        cv2.putText(canvas, short_ms[key], (px + 10, py + 20), font, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag, (px + 10, py + 40), font, 0.40, border, 1, cv2.LINE_AA)

    _draw_minimap(canvas, task, agents, elapsed, 18, 838, 520, 226)

    # Role assignment & safety card (554..1264, 838..1064)
    cv2.rectangle(canvas, (554, 838), (1264, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (554, 838), (1264, 842), (87, 222, 255), -1)

    c = task["criteria"]
    closest = math.inf
    min_dw = math.inf
    closest_failed = math.inf
    for i, a in enumerate(NAMES):
        for b in NAMES[i + 1:]:
            _, d3d, _, _, margin = downwash_clearance_pair(
                agents[a]["position_world_ned_m"], agents[b]["position_world_ned_m"], c
            )
            closest = min(closest, d3d)
            min_dw = min(min_dw, margin)
            if drop["enabled"] and elapsed >= drop["t_drop_s"] and drop["agent"] in (a, b):
                closest_failed = min(closest_failed, d3d)

    cov_str = "  ".join(
        f"{role_short[r].split()[0]}:{covered_roles[r]['agent'] if r in covered_roles else 'GAP!'}"
        for r in PRIMARY_ROLES
    )
    tk_lat = (
        f"{reached_milestones['role_takeover_converged']['latency_s']:.2f}s"
        if "role_takeover_converged" in reached_milestones
        else ("N/A (Nominal)" if branch == "A" else "IN PROGRESS")
    )
    sep_fail_txt = f"{closest_failed:.2f}m" if (branch == "B" and closest_failed < math.inf) else "N/A"
    airborne_col = any(
        agents[n]["collision"] and ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2] > 0.5
        for n in NAMES
    )

    lines = [
        (f"ROLE COVERAGE ({len(covered_roles)}/3) & COUNTERFACTUAL SAFETY", (87, 222, 255), 0.52, 2),
        (f"Roles: {cov_str}", (52, 211, 153) if len(covered_roles) == 3 else (248, 113, 113), 0.46, 1),
        (f"Takeover latency: {tk_lat} (budget <= {c['max_coverage_gap_s']:.1f}s)   Camera: -18 deg Fixed",
         (226, 232, 240), 0.45, 1),
        (f"Min 3D Sep: {closest:.2f}m (>= {c['min_separation_m']:.1f}m)   Sep from Failed: {sep_fail_txt}",
         (52, 211, 153) if closest >= c["min_separation_m"] else (248, 113, 113), 0.45, 1),
        (f"Downwash Margin: {min_dw:+.2f}m   Airborne Collisions: {'YES' if airborne_col else '0'}",
         (52, 211, 153) if (min_dw >= 0.0 and not airborne_col) else (248, 113, 113), 0.45, 1),
    ]
    for idx, (txt, col, sc, th) in enumerate(lines):
        cv2.putText(canvas, txt, (570, 874 + idx * 41), font, sc, col, th, cv2.LINE_AA)

    # Bottom-right summary card (1280..1920, 932..1080)
    cv2.line(canvas, (1280, 932), (1920, 932), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 944), (1904, 1066), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 944), (1904, 948), b_col, -1)
    site = task["site"]
    summary = [
        (f"TASK: L4-3 | BRANCH {branch} | {len(reached_milestones)}/{len(milestones)} MILESTONES",
         b_col, 0.50, 2),
        (f"Site: {site['site_id']}  Ground Z: {site['ground_z_ned_m']:.2f}m", (203, 213, 225), 0.43, 1),
        (f"Goal Hold: {hold_s:.2f}s / {c['joint_hold_s']:.1f}s   |   4 Drones  |  CitySample UE 5.8.3",
         (226, 232, 240), 0.44, 1),
    ]
    for idx, (txt, col, sc, th) in enumerate(summary):
        cv2.putText(canvas, txt, (1310, 976 + idx * 36), font, sc, col, th, cv2.LINE_AA)
    return canvas


def settle_ground(client, spawn_origins):
    """Let unarmed drones rest stably on the loaded plaza surface."""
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
        if spd > 0.20 or abs(p[2] - spawn_origins[name][2]) > 3.0:
            raise RuntimeError(f"{name} did not settle stably on plaza: pos={p}, spd={spd}")
        zs[name] = p[2]
    spread = max(zs.values()) - min(zs.values())
    if spread > 0.45:
        raise RuntimeError(f"Ground Z spread too large across 4 drones ({spread:.3f} m): {zs}")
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
    armed = False
    frozen_state = None
    c = task["criteria"]
    drop = task["dropout"]
    branch = task["branch"]
    dur_s = total_motion_s(task)
    max_frames = int((dur_s + 5.0) * HZ)

    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1, encoding="utf-8"))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)

        reached = {}
        hold_since = None

        for index in range(max_frames):
            stamp, agents = observations(client, spawn_origins)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, spawn_origins, agents, stamp)
            live_targets = probe.read(client, task, agents, stamp)
            if index == 0:
                write_json(episode / "scene_targets.json", live_targets)

            # Check airborne collisions
            for n in NAMES:
                agl = ned_to_local(task["site"], agents[n]["position_world_ned_m"])[2]
                if agents[n]["collision"] and agl > c["ground_contact_margin_m"]:
                    raise RuntimeError(f"Airborne collision for {n} at t={t:.2f}s (agl={agl:.2f}m): {agents[n]}")

            # Freeze anchor on dropout trigger in Branch B
            if drop["enabled"] and t >= drop["t_drop_s"] and frozen_state is None:
                fn = drop["agent"]
                from landmark_framing import yaw_degrees
                frozen_state = {
                    "pos": list(agents[fn]["position_world_ned_m"]),
                    "yaw": yaw_degrees(agents[fn]["quaternion_xyzw"]),
                    "t_s": t,
                }
                print(f"Dropout triggered for {fn} at t={t:.2f}s (anchor={frozen_state['pos']})", flush=True)

            # Live HUD milestone & coverage tracking using exact evaluator helpers
            from task import _active_coverages, _standby_metrics, _start_metrics
            if index == 0:
                st_m = {n: _start_metrics(task, n, agents[n]) for n in NAMES}
                if all(v["pass"] for v in st_m.values()):
                    reached["initial_roles"] = {"frame": 0, "t_s": 0.0}
                else:
                    raise RuntimeError(f"Initial ground roles failed: {st_m}")

            covered_loose, _, _ = _active_coverages(task, agents, t, strict_goal=False)
            covered_strict, _, _ = _active_coverages(task, agents, t, strict_goal=True)
            standby_m = _standby_metrics(task, agents[STANDBY_NAME])

            if "initial_roles" in reached and "mission_transit" not in reached:
                transit_ok = True
                for aname in ACTIVE_NAMES:
                    rid = ROLE_BY_AGENT[aname]
                    apos = agents[aname]["position_world_ned_m"]
                    agl = ned_to_local(task["site"], apos)[2]
                    dv = math.dist(apos, task["landmarks"][rid]["nominal_vantage"]["world_ned_m"])
                    if agl < c["transit_min_agl_m"] or dv > c["transit_max_dist_to_vantage_m"]:
                        transit_ok = False
                if ned_to_local(task["site"], agents[STANDBY_NAME]["position_world_ned_m"])[2] < c["transit_standby_min_agl_m"]:
                    transit_ok = False
                if transit_ok and (not drop["enabled"] or t < drop["t_drop_s"]):
                    reached["mission_transit"] = {"frame": index, "t_s": t}
                    print(f"Reached milestone mission_transit at t={t:.2f}s", flush=True)

            if branch == "B":
                if "mission_transit" in reached and "dropout_trigger" not in reached:
                    if t >= drop["t_drop_s"] and len(covered_loose) < len(PRIMARY_ROLES):
                        reached["dropout_trigger"] = {"frame": index, "t_s": t}
                        print(f"Reached milestone dropout_trigger at t={t:.2f}s", flush=True)
                if "dropout_trigger" in reached and "role_takeover_converged" not in reached:
                    frole = drop["failed_role"]
                    if len(covered_strict) == len(PRIMARY_ROLES) and frole in covered_strict:
                        if covered_strict[frole]["agent"] != drop["agent"]:
                            reached["role_takeover_converged"] = {
                                "frame": index,
                                "t_s": t,
                                "latency_s": t - drop["t_drop_s"],
                            }
                            print(f"Reached milestone role_takeover_converged at t={t:.2f}s (latency={t - drop['t_drop_s']:.2f}s)", flush=True)

            prereq = ("mission_transit" in reached) if branch == "A" else ("role_takeover_converged" in reached)
            hold_ok = prereq and len(covered_strict) == len(PRIMARY_ROLES) and (branch == "B" or standby_m["pass"])
            hold_since = (hold_since if hold_since is not None else t) if hold_ok else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            if hold_s >= c["joint_hold_s"] and "mission_goal_hold" not in reached:
                reached["mission_goal_hold"] = {"frame": index, "t_s": hold_since}
                print(f"Reached milestone mission_goal_hold at t={t:.2f}s", flush=True)

            # Arm right before takeoff
            if not armed and t >= ARM_TIME_S:
                for n in NAMES:
                    if not client.armDisarm(True, vehicle_name=n):
                        raise RuntimeError(f"Failed to arm {n}")
                armed = True

            command(client, task, agents, t, armed=armed, frozen_state=frozen_state)

            images["demo"] = demo_view(
                images, task, agents, t, reached, hold_s=hold_s, covered_roles=covered_loose
            )
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)

            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)

            if index % 36 == 0:
                print(
                    f"[{branch}] Frame {index:3}  t={t:5.2f}s  milestones={len(reached)}/{len(MILESTONES_BY_BRANCH[branch])}  hold={hold_s:4.2f}s",
                    flush=True,
                )
            if "mission_goal_hold" in reached and hold_s >= c["joint_hold_s"] + 0.5:
                break
            client.simContinueForTime(STEP)

    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(
        f"L4-3 Branch {branch} PASS: {len(frames)} frames, dur={result['duration_s']:.2f}s, "
        f"hold={result['joint_goal_hold_s']:.2f}s, min_sep={result['min_separation_m']:.2f}m, "
        f"takeover_lat={result['takeover_latency_s']}",
        flush=True,
    )
    return episode
