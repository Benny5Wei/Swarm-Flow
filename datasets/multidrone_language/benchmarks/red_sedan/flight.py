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
        for name in (*NAMES, "overview", "dual_fpv"):
            size = (1920, 586) if name == "dual_fpv" else (1280, 720)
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
            images["dual_fpv"] = split_view(images, t)
            for name, image in images.items():
                sinks[name].add(image.tobytes(), stamp, zero, raw_rgb=True)
            command(client, task, agents, t)
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
            trajectory.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
            frames.append(frame)
            aligned = all(pose_metrics(task, n, agents[n], "goal")["pass"] for n in NAMES)
            hold_since = (hold_since if hold_since is not None else t) if aligned else None
            if index % 30 == 0:
                print(f"Frame {index:3}  sim {t:5.2f} s  terminal {aligned}", flush=True)
            if t > MOTION_START + MOTION_DURATION and hold_since is not None and t - hold_since >= 2.0:
                break
            client.simContinueForTime(STEP)
    result = evaluate(task, frames)
    write_json(episode / "success.json", result)
    if not result["success"]:
        raise RuntimeError(f"Episode failed. See {episode / 'success.json'}")
    shutil.copy(work / "airsim-settings.json", episode)
    print(f"Joint hold {result['joint_terminal_hold_s']:.3f} s; {len(frames)} frames", flush=True)
