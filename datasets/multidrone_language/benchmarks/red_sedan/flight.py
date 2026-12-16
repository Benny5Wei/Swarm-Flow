"""Privileged SimpleFlight controller, synchronized sensors and episode writer."""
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

from task import NAMES, bearing, car_to_ned, evaluate, pose_metrics, write_json
from image_capture import ImageCapture
from landmark_framing import projection, quaternion, wrap, xyz
from runtime import CameraRig, VideoSink

HZ = 12
STEP = 1 / HZ
MOTION_START = 0.65
MOTION_DURATION = 9.6
HFOV = 72.0
STREAM_SIZES = {
    "Drone1": (1280, 720),
    "Drone2": (1280, 720),
    "overview": (1280, 720),
    "dual_fpv": (1920, 586),
    "demo": (1920, 1080),
}


def reference(task, name, t):
    station = task["agents"][name]
    x, y, up = station["start"]["car_m"]
    gx, gy, gu = station["goal"]["car_m"]
    # Smooth polar arcs stay outside the car footprint on the assigned side.
    u = min(1.0, max(0.0, (t - MOTION_START) / MOTION_DURATION))
    blend = u**3 * (10 - 15 * u + 6 * u*u)
    start_angle = math.atan2(y, x)
    difference = math.radians(wrap(math.degrees(math.atan2(gy, gx) - start_angle)))
    angle = start_angle + blend * difference
    radius = math.hypot(x, y) + blend * (math.hypot(gx, gy) - math.hypot(x, y))
    return np.array(car_to_ned(task["car"], [radius * math.cos(angle), radius * math.sin(angle),
                                            up + blend * (gu - up)]))


def observations(client, task):
    agents = {}
    stamps = []
    for name in NAMES:
        k = client.simGetGroundTruthKinematics(vehicle_name=name)
        stamp = client.getMultirotorState(vehicle_name=name).timestamp
        home = task["agents"][name]["start"]["world_ned_m"]
        col = client.simGetCollisionInfo(vehicle_name=name)
        agents[name] = {"position_world_ned_m": [h + p for h, p in zip(home, xyz(k.position))],
                        "velocity_world_ned_mps": xyz(k.linear_velocity),
                        "quaternion_xyzw": quaternion(k.orientation),
                        "collision": bool(col.has_collided), "collision_object": col.object_name}
        stamps.append(int(stamp))
    if stamps[0] != stamps[1] or not client.simIsPause():
        raise RuntimeError(f"Unsynchronized multirotor state: {stamps}")
    return stamps[0], agents


def command(client, task, agents, t):
    for name, state in agents.items():
        target = reference(task, name, t)
        feedforward = (reference(task, name, t + STEP) - target) / STEP
        delta = target - state["position_world_ned_m"]
        velocity = feedforward + 1.0 * delta - 0.32 * (state["velocity_world_ned_mps"] - feedforward)
        magnitude = np.linalg.norm(velocity)
        if magnitude > 2.4:
            velocity *= 2.4 / magnitude
        yaw = bearing(state["position_world_ned_m"], task["look_at_world_ned_m"])
        client.moveByVelocityAsync(*map(float, velocity), .5, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                   yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw), vehicle_name=name)
        state["reference_world_ned_m"] = target.tolist()
        state["command_velocity_world_ned_mps"] = velocity.tolist()
        state["command_yaw_deg"] = yaw


def cameras(client, task):
    homes = {n: task["agents"][n]["start"]["world_ned_m"] for n in NAMES}
    pitch = math.radians(-15)
    for n in NAMES:
        client.simSetCameraPose("0", air.Pose(air.Vector3r(), air.Quaternionr(0, math.sin(pitch/2), 0,
                                                                           math.cos(pitch/2))), vehicle_name=n)
        client.simSetCameraFov("0", HFOV, vehicle_name=n)
    rig = CameraRig(client, homes)
    eye = car_to_ned(task["car"], [0, -8, 20])
    look = car_to_ned(task["car"], [0, -4.5, 1.7])
    dx, dy, dz = (v-p for p, v in zip(eye, look))
    rot = air.euler_to_quaternion(0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx))
    client.simSetCameraPose("overview", air.Pose(air.Vector3r(*(np.array(eye) - rig.offset)), rot),
                            vehicle_name="Drone1")
    client.simSetCameraFov("overview", 65, vehicle_name="Drone1")
    readback = client.simGetCameraInfo("overview", vehicle_name="Drone1")
    overview = {"position_world_ned_m": [h + p for h, p in zip(homes["Drone1"], xyz(readback.pose.position))],
                "quaternion_xyzw": quaternion(readback.pose.orientation), "hfov_deg": float(readback.fov),
                "size_px": [1280, 720]}
    for n in NAMES:
        if abs(client.simGetCameraInfo("0", vehicle_name=n).fov - HFOV) > .01:
            raise RuntimeError(f"{n} forward camera does not have the configured FOV")
    return ImageCapture(client, NAMES, mode="batch"), overview


def ue_position(task, point):
    return [o + s * v * 100 for o, s, v in zip(task["frame"]["ue_origin_cm"], (1, 1, -1), point)]


class SceneProbe:
    def __init__(self, work, task):
        self.script = work / "query-visibility.py"
        self.request = work / "probe-request.json"
        self.response = work / "probe-response.json"
        source = str(Path(__file__).resolve().parent)
        self.script.write_text(
            f"import sys\nif {source!r} not in sys.path: sys.path.insert(0, {source!r})\n"
            f"from visibility_ue import run\nrun({str(self.request)!r})\n")
        self.anchors = [ue_position(task, car_to_ned(task["car"], point))
                        for point in task["car"]["anchor_samples_car_m"]]

    def read(self, client, task, agents, stamp):
        write_json(self.request, {"stamp": stamp, "response": str(self.response), "label": task["car"]["label"],
                                  "anchors_ue_cm": self.anchors, "agents": {
                                      n: {"camera_ue_cm": ue_position(task, row["camera"]["position_world_ned_m"])}
                                      for n, row in agents.items()}})
        if not client.simRunConsoleCommand('py "' + str(self.script) + '"'):
            raise RuntimeError("UE rejected the scene query")
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if self.response.is_file():
                result = json.loads(self.response.read_text())
                if result["stamp"] == stamp:
                    break
            time.sleep(.02)
        else:
            raise TimeoutError("Game did not return the visibility query")
        if "error" in result:
            raise RuntimeError(result["error"])
        car = task["car"]
        actual = result["target"]
        if (actual["label"] != car["label"] or actual["mesh"] != car["body_mesh"] or
                actual["material"] != car["paint_material"] or
                math.dist(actual["pivot_ue_cm"], car["pivot_ue_cm"]) > 2 or
                abs(wrap(actual["yaw_deg"] - car["yaw_deg"])) > 0.5):
            raise RuntimeError(f"Unexpected live car: {actual}")
        for n, row in agents.items():
            body = result["agents"][n]["body_ue_cm"]
            expected = ue_position(task, row["position_world_ned_m"])
            if math.dist(body, expected) > 15:
                raise RuntimeError(f"{n} UE body {body} does not match NED readback {expected}")
            row["camera"]["first_hit_actor"] = result["agents"][n]["hits"]
        return actual


def measure_red(camera, rgb, car, bounds):
    corners = product(*zip(*bounds))
    projected = [projection(car_to_ned(car, [v/100 for v in corner]),
                            camera["position_world_ned_m"], camera["quaternion_xyzw"],
                            camera["hfov_deg"], rgb.shape[1] / rgb.shape[0]) for corner in corners]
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


def read_images(capture, task, agents, stamp):
    _, channels, responses, _, _ = next(capture.groups())
    images = {}
    for (name, _), response in zip(channels, responses):
        if response.time_stamp != stamp:
            raise RuntimeError(f"{name} state/image stamp mismatch: {stamp} vs. {response.time_stamp}")
        buf = response.image_data_uint8
        images[name] = np.frombuffer(buf, np.uint8).reshape((response.height, response.width, 3))
        if name in agents:
            home = task["agents"][name]["start"]["world_ned_m"]
            agents[name]["camera"] = {
                "position_world_ned_m": [h + p for h, p in zip(home, xyz(response.camera_position))],
                "quaternion_xyzw": quaternion(response.camera_orientation), "hfov_deg": HFOV,
                "size_px": [response.width, response.height], "simulation_timestamp_ns": response.time_stamp}
    return images


def split_view(images, elapsed):
    canvas = np.full((586, 1920, 3), [27, 32, 39], np.uint8)
    for i, (name, role) in enumerate(zip(NAMES, ("FRONT", "REAR"))):
        x = i * 960
        canvas[46:, x:x+960] = cv2.resize(images[name], (960, 540), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, f"{name}  /  {role}", (x+20, 30), cv2.FONT_HERSHEY_SIMPLEX, .72,
                    (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{elapsed:05.2f} s", (1780, 30), cv2.FONT_HERSHEY_SIMPLEX, .65,
                (220, 225, 228), 1, cv2.LINE_AA)
    return canvas


def demo_view(images, task, agents, elapsed, goal_metrics=None, hold_s=0.0):
    """3-panel 1920x1080 RGB composite: native 720p overview + Drone1/Drone2 FPVs + privileged HUD."""
    if goal_metrics is None:
        goal_metrics = {n: pose_metrics(task, n, agents[n], "goal") for n in NAMES}
    canvas = np.full((1080, 1920, 3), [18, 22, 28], np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    aligned = all(m["pass"] for m in goal_metrics.values())
    hold_target = task["criteria"]["joint_hold_s"]
    status_text = (f"JOINT HOLD  {hold_s:04.2f}s / {hold_target:.1f}s"
                   if aligned else "IN TRANSIT -> HEAD & TAIL")
    status_color = (52, 211, 153) if aligned else (255, 209, 102)

    # Top header bar (0..44)
    cv2.rectangle(canvas, (0, 0), (1920, 44), (26, 32, 42), -1)
    cv2.putText(canvas, "SWARM-FLOW  |  RED SEDAN 2-DRONE BENCHMARK (PRIVILEGED DEMO)",
                (20, 30), font, 0.72, (242, 245, 248), 2, cv2.LINE_AA)
    cv2.putText(canvas, status_text, (1180, 30), font, 0.68, status_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f"t = {elapsed:05.2f} s", (1745, 30), font, 0.68, (226, 232, 240), 2, cv2.LINE_AA)

    # Left main panel: native 1280x720 overview (x=0..1280, y=44..764)
    overview_img = images["overview"]
    if overview_img.shape[:2] != (720, 1280):
        overview_img = cv2.resize(overview_img, (1280, 720), interpolation=cv2.INTER_AREA)
    canvas[44:764, 0:1280] = overview_img
    cv2.rectangle(canvas, (14, 56), (370, 88), (18, 22, 28), -1)
    cv2.putText(canvas, "OVERVIEW  /  AERIAL TRACKING", (24, 79), font, 0.58, (235, 240, 245), 1, cv2.LINE_AA)

    # Right column: stacked 640x360 FPV panels (Drone1 FRONT top, Drone2 REAR bottom)
    panels = (
        ("Drone1", "FRONT (HEAD) FPV", 44, (87, 222, 255)),
        ("Drone2", "REAR (TAIL) FPV", 436, (255, 209, 102)),
    )
    for name, label, y0, accent in panels:
        cv2.rectangle(canvas, (1280, y0), (1920, y0 + 32), (26, 32, 42), -1)
        cv2.rectangle(canvas, (1280, y0), (1286, y0 + 32), accent, -1)
        m = goal_metrics[name]
        badge = "PASS" if m["pass"] else "FLY"
        badge_color = (52, 211, 153) if m["pass"] else (180, 190, 204)
        cv2.putText(canvas, f"{name}  /  {label}", (1298, y0 + 23), font, 0.58, accent, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"[{badge}]", (1825, y0 + 23), font, 0.56, badge_color, 2, cv2.LINE_AA)
        fpv = cv2.resize(images[name], (640, 360), interpolation=cv2.INTER_AREA)
        canvas[y0 + 32:y0 + 392, 1280:1920] = fpv

    # Bottom-left telemetry cards (x=0..1280, y=764..1080)
    cv2.line(canvas, (0, 764), (1280, 764), (48, 58, 72), 2)
    cv2.line(canvas, (1280, 44), (1280, 1080), (48, 58, 72), 2)
    for idx, (name, role_title, accent) in enumerate((
        ("Drone1", "DRONE 1  ->  CAR HEAD (+FRONT)", (87, 222, 255)),
        ("Drone2", "DRONE 2  ->  CAR TAIL (-REAR)", (255, 209, 102)),
    )):
        x0 = 18 + idx * 632
        y0 = 782
        cv2.rectangle(canvas, (x0, y0), (x0 + 612, 1064), (26, 32, 42), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 612, y0 + 4), accent, -1)
        m = goal_metrics[name]
        fx, fy, fz = m["car_local_pos_m"]
        gx, gy, gz = task["agents"][name]["goal"]["car_m"]
        state_color = (52, 211, 153) if m["pass"] else (226, 232, 240)
        lines = [
            (role_title, accent, 0.62, 2),
            (f"Car-local (F,R,U): ({fx:+5.2f}, {fy:+5.2f}, {fz:+5.2f}) m   Goal: ({gx:+.1f}, {gy:+.1f}, {gz:+.1f})",
             (226, 232, 240), 0.48, 1),
            (f"Goal err: {m['position_error_m']:5.2f} m (<= {task['criteria']['goal_error_m']:.2f})   "
             f"Speed: {m['speed_mps']:4.2f} m/s (<= {task['criteria']['max_hold_speed_mps']:.2f})",
             state_color, 0.52, 1),
            (f"Yaw err: {m['heading_error_deg']:5.2f} deg (<= {task['criteria']['heading_error_deg']:.0f})   "
             f"Facing dot: {m['facing_dot']:+.4f}",
             state_color, 0.52, 1),
            (f"Visible anchors: {m['visible_anchors']}/5   Red ROI: {100.0 * m['red_fraction']:5.2f}%   "
             f"Dist to car: {m['distance_to_car_m']:4.2f} m",
             (203, 213, 225), 0.50, 1),
            (f"Yaw: {m['yaw_deg']:+6.1f} deg   Target bearing: {m['target_bearing_deg']:+6.1f} deg   "
             f"Collision: {agents[name]['collision']}",
             (176, 188, 204), 0.48, 1),
        ]
        for row_i, (text, color, scale, thick) in enumerate(lines):
            cv2.putText(canvas, text, (x0 + 16, y0 + 34 + row_i * 42), font, scale, color, thick, cv2.LINE_AA)

    # Bottom-right summary card (x=1280..1920, y=828..1080)
    cv2.line(canvas, (1280, 828), (1920, 828), (48, 58, 72), 2)
    cv2.rectangle(canvas, (1296, 842), (1904, 1064), (26, 32, 42), -1)
    cv2.rectangle(canvas, (1296, 842), (1904, 846), (239, 68, 68), -1)
    car = task["car"]
    p1 = agents["Drone1"]["position_world_ned_m"]
    p2 = agents["Drone2"]["position_world_ned_m"]
    sep = math.dist(p1, p2)
    any_col = any(agents[n]["collision"] for n in NAMES)
    summary_lines = [
        (f"TARGET: {car['label']}  ({car['paint_material']})", (248, 113, 113), 0.58, 2),
        (f"Car pivot NED: ({car['pivot_world_ned_m'][0]:.2f}, {car['pivot_world_ned_m'][1]:.2f}, "
         f"{car['pivot_world_ned_m'][2]:.2f}) m", (226, 232, 240), 0.48, 1),
        (f"Car yaw: {car['yaw_deg']:.2f} deg   Fwd NED: ({car['forward_unit_ned'][0]:+.3f}, "
         f"{car['forward_unit_ned'][1]:+.3f}, 0)", (203, 213, 225), 0.48, 1),
        (f"Inter-drone separation: {sep:.2f} m (min {task['criteria']['min_separation_m']:.1f} m)   "
         f"Collisions: {'YES' if any_col else '0'}",
         (52, 211, 153) if (sep >= task["criteria"]["min_separation_m"] and not any_col) else (248, 113, 113),
         0.48, 1),
        (f"Task: {task['id']}   |   Joint hold: {hold_s:.2f}s / {hold_target:.1f}s",
         status_color, 0.48, 1),
    ]
    for row_i, (text, color, scale, thick) in enumerate(summary_lines):
        cv2.putText(canvas, text, (1312, 876 + row_i * 40), font, scale, color, thick, cv2.LINE_AA)
    return canvas


def capture(client, task, work):
    episode = work / "episode"
    episode.mkdir()
    write_json(episode / "task.json", task)
    client.simPause(True)
    client.reset()
    client.simPause(True)
    client.simSetTimeOfDay(False, "", False, 0.0, 0.1, False)
    for setting in ("r.MotionBlurQuality 0", "r.DepthOfFieldQuality 0", "r.LensFlareQuality 0"):
        client.simRunConsoleCommand(setting)
    for name in NAMES:
        client.enableApiControl(True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")
    sensor, overview = cameras(client, task)
    write_json(episode / "overview-camera.json", overview)
    # Hold the actual starting slots while the velocity controller and sensors settle.
    for step in range(30):
        stamp, agents = observations(client, task)
        command(client, task, agents, -2)
        if step in (0, 10, 20, 29):
            read_images(sensor, task, agents, stamp)
        client.simContinueForTime(STEP)
    probe = SceneProbe(work, task)
    frames = []
    hold_since = None
    with ExitStack() as stack:
        trajectory = stack.enter_context((episode / "trajectory.jsonl").open("w", buffering=1))
        sinks = {}
        for name, size in STREAM_SIZES.items():
            sinks[name] = VideoSink(episode / "video" / name, *size, nominal_hz=HZ)
            stack.callback(sinks[name].close)
        for index in range(320):
            stamp, agents = observations(client, task)
            if not frames:
                zero = stamp
            t = (stamp - zero) / 1e9
            images = read_images(sensor, task, agents, stamp)
            live_car = probe.read(client, task, agents, stamp)
            for name, row in agents.items():
                camera = row["camera"]
                red, box = measure_red(camera, images[name], task["car"], live_car["local_bounds_cm"])
                camera.update(red_pixels_in_car_roi=red, car_roi_xyxy_px=box)
            if index == 0:
                write_json(episode / "scene.json", live_car)
                initial = {n: pose_metrics(task, n, agents[n], "start") for n in NAMES}
                if not all(r["pass"] for r in initial.values()):
                    for n in NAMES:
                        cv2.imwrite(str(work / f"initial-{n}.jpg"), cv2.cvtColor(images[n], cv2.COLOR_RGB2BGR))
                    raise RuntimeError(f"Initial observation rejected: {initial}")
            if any(a["collision"] for a in agents.values()):
                raise RuntimeError(f"Collision at {t:.3f}s: {agents}")
            goal_metrics = {n: pose_metrics(task, n, agents[n], "goal") for n in NAMES}
            aligned = all(m["pass"] for m in goal_metrics.values())
            hold_since = (hold_since if hold_since is not None else t) if aligned else None
            hold_s = (t - hold_since) if hold_since is not None else 0.0
            images["dual_fpv"] = split_view(images, t)
            images["demo"] = demo_view(images, task, agents, t, goal_metrics, hold_s)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)
            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)
            if index % 30 == 0:
                print(f"Frame {index:3}  sim {t:5.2f} s  terminal {aligned}", flush=True)
            if t > MOTION_START + MOTION_DURATION and hold_since is not None and hold_s >= 2.0:
                break
            client.simContinueForTime(STEP)
    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(f"Joint hold {result['joint_terminal_hold_s']:.3f} s; {len(frames)} frames", flush=True)
