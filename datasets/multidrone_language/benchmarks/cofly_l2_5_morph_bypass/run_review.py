"""Survey existing city corridors, then capture and re-score coordinated L2 flight."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import json
import math
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

import cosysairsim as air
import cv2
from msgpackrpc.error import TransportError
import numpy as np

from review_corridor import (
    CorridorPlan, centerline_offset, corridor_coordinates, corridor_point, evaluate, interpolate_offset, scout_can_see,
)
from review_probe import select_site, surface_rays, trace_initial_views

DATA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA.parents[1]))
sys.path.insert(0, str(DATA / "service"))
sys.path.insert(0, str(DATA / "skills/multidrone-benchmark/scripts"))

from capture_streaming import wait_ready
from image_capture import ImageCapture
from landmark_framing import projection, quaternion, rotate, xyz
from runtime import CameraRig, SCENES, launch_args_for, settings_for
from tools.cofly_eval.video_compose import FaststartVideoWriter
from verify_media import verify_media

STEP_S = 0.05
FPV_HFOV_DEG = 86.0
FPV_CLEAR_BODY_NED_M = [0.52, 0.0, -0.035]
CITY_ORIGIN = [-72172.265625, -38796.578125, 599.999755859375]


class StagingPoseMismatch(RuntimeError):
    """A surveyed pose could not be materialized in the current session."""


class CorridorViewWriter:
    """Record native RGB views against the joint simulation clock."""

    def __init__(self, directory, width, height):
        directory.mkdir(parents=True)
        self.video = FaststartVideoWriter(directory / "video.mp4", width=width, height=height)
        self.timeline = (directory / "timestamps.csv").open("w", newline="")
        self.rows = csv.writer(self.timeline)
        self.rows.writerow(["frame", "simulation_timestamp_ns"])

    def add(self, image, stamp, first_stamp):
        index = self.video.count
        self.video.add_bgr(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), stamp, first_stamp)
        self.rows.writerow([index, stamp])

    def close(self):
        try:
            self.video.close()
        finally:
            self.timeline.close()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def normalized_depth_capture(samples):
    """Identify color-like captures that require an independent UE sightline."""
    if not np.isfinite(samples).all() or np.min(samples) < 0.0:
        return False
    peak = float(np.max(samples))
    if peak <= 1.01:
        return peak > 0.0
    # Bloom can lift a few bright pixels above 1. A valid aerial depth map
    # does not put a tenth of the scene within a centimetre of the lens.
    return bool(peak <= 1.1 and np.mean(samples > 1.01) < 0.01 and np.mean(samples < 0.01) > 0.1)


def surface_sample_count(samples, point, expected, hfov):
    """Count depth points within half a metre of the projected surface in camera space."""
    height, width = samples.shape
    focal = width / (2.0 * math.tan(math.radians(hfov / 2.0)))
    u, v = point["u"] * width, point["v"] * height
    radius = min(64, math.ceil(focal / expected))
    x0, x1 = max(0, int(u) - radius), min(width, int(u) + radius + 1)
    y0, y1 = max(0, int(v) - radius), min(height, int(v) + radius + 1)
    z = samples[y0:y1, x0:x1]
    y, x = np.mgrid[y0:y1, x0:x1]
    right = ((x + 0.5 - width / 2) * z - (u - width / 2) * expected) / focal
    down = ((y + 0.5 - height / 2) * z - (v - height / 2) * expected) / focal
    return int(np.count_nonzero((z - expected) ** 2 + right ** 2 + down ** 2 <= 0.5 ** 2))


def camera_frame_origin(position, body, settings_home):
    origins = ([0.0, 0.0, 0.0], settings_home)
    distances = [math.dist(body, [a + b for a, b in zip(position, origin, strict=True)]) for origin in origins]
    index = int(distances[1] < distances[0])
    if not math.isfinite(distances[index]) or distances[index] > 1.5:
        raise ValueError(f"camera pose matches neither world nor settings home: {position}, distances={distances}")
    return origins[index]


@contextmanager
def city_session(task, work, gpu, port, timeout, *, spawn_at_staging=False):
    scene_id = task["scene_id"]
    scene = SCENES[scene_id]
    center = task["candidate_sites"][0]["origin_ned_m"]
    heading = task["candidate_sites"][0]["heading_deg"]
    if spawn_at_staging:
        center = task["site"]["origin_ned_m"]
        heading = task["site"]["heading_deg"]
        spawns = {n: a["start"]["world_ned_m"] for n, a in task["agents"].items()}
    else:
        spawns = {n: [center[0] - 5.0, center[1] + 2.5 * i, center[2] - 8.0] for i, n in enumerate(task["agents"])}
    req = {
        "scene_id": scene_id, "capture": {}, "initial_state": {"mode": "airborne_formation", "heading_degrees": heading},
        "spawn_positions_ned_m": [{"vehicle_name": n, **dict(zip("xyz", p))} for n, p in spawns.items()],
    }
    initial_headings = {n: a["start"]["yaw_deg"] for n, a in task["agents"].items()} if spawn_at_staging else None
    settings = settings_for(req, initial_headings=initial_headings)
    if task["maneuver"] in ("batch", "morph", "scout", "zipper"):
        fpv = settings["CameraDefaults"]["CaptureSettings"]
        settings["CameraDefaults"]["CaptureSettings"] = [dict(fpv[0], FOV_Degrees=FPV_HFOV_DEG),
                                                        dict(fpv[0], ImageType=1, FOV_Degrees=FPV_HFOV_DEG)]
    if not port:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
    token = uuid.uuid4().hex
    settings.update(ApiServerPort=port, BenchmarkInstance=token)
    settings_file = work / "airsim-settings.json"
    write_json(settings_file, settings)
    streaming = None
    if scene_id == "citysample":
        streaming = work / "streaming-request.json"
        write_json(streaming, {"schema": "capture-region-streaming-v1", "nonce": token,
                   "result_path": str(work / "streaming-response.json"), "radius_m": 170.0,
                   "center_world_ned_m": center})
    cmd = launch_args_for(scene, settings_file, work / "ue.log", capture={}, streaming_request=streaming)
    if task["maneuver"] == "morph":
        cmd = [
            arg + ",r.LensFlareQuality=0,r.BloomQuality=0,r.SceneColorFringeQuality=0"
            if arg.startswith("-dpcvars=") else arg
            for arg in cmd
        ]
    cmd += ["-unattended", "-Multiprocess", f"-saveddirsuffix=l2review_{port}"]
    if gpu is not None:
        cmd.append(f"-graphicsadapter={gpu}")
    print(f"Simulator port={port} GPU={gpu}, log={work / 'ue.log'}", flush=True)
    with (work / "launcher.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    client = None
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Unreal exited with {proc.returncode}, see {work / 'ue.log'}")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    pass
                client = air.MultirotorClient(ip="127.0.0.1", port=port, timeout_value=180)
                settings_readback = json.loads(client.getSettingsString())
                if settings_readback["BenchmarkInstance"] != token:
                    raise RuntimeError("Unexpected AirSim instance")
                break
            except (OSError, TransportError):
                # The TCP listener can open before the RPC workers accept calls.
                if client is not None:
                    client.client.close()
                    client = None
                time.sleep(0.6)
        else:
            raise TimeoutError(f"AirSim connection timed out at port {port}")
        client.simPause(True)
        origin = task.get("origin_ue_cm")
        if streaming is not None:
            report = wait_ready(streaming, proc, timeout=timeout)
            frame = report["coordinate_frame"]
            if frame["world_to_meters"] != 100 or any(frame["world_origin_location_ue"]) or math.dist(frame["origin_ue_cm"], CITY_ORIGIN) > 2.0:
                raise RuntimeError(f"Unexpected City Sample world coordinate frame: {frame}")
            origin = frame["origin_ue_cm"]
        level = scene["map"]
        yield client, spawns, f"{level}.{level.rsplit('/', 1)[-1]}", origin
    finally:
        if client is not None:
            client.client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class AirSimCapture:
    def __init__(self, client, task, spawn, work, scene, world):
        self.client = client
        self.task = task
        self.spawn = dict(spawn)
        self.camera_homes = dict(spawn)
        self.world = world
        self.work = work
        self.scene = scene
        self.plan = CorridorPlan(task)
        self.heading = task["site"]["heading_deg"]
        self.sizes = {}
        self.camera_offsets = {}
        self.capture = ImageCapture(client, tuple(task["agents"]), mode="serial")
        self.morph_clock_s = 0.0
        self.morph_clock_stamp_s = 0.0
        self.morph_climb_gates = None
        self.morph_gate_index = 0
        self.previous_turn_commands = {}
        self.previous_turn_velocities = {}

    def native_position(self, name):
        position = xyz(self.client.simGetObjectPose(name, ned=True).position)
        if not all(math.isfinite(v) for v in position):
            raise RuntimeError(f"{name} native level actor pose is unavailable")
        return position

    def mount_forward_camera(self, name, pitch):
        client = self.client
        orientation = air.euler_to_quaternion(0.0, pitch, 0.0)
        site = self.task["site"]
        if site.get("verify_measured_route") or site.get("verify_scout_route"):
            state = client.simGetGroundTruthKinematics(vehicle_name=name)
            rotation = quaternion(state.orientation)
            body = self.native_position(name)
            client.simSetCameraPose("0", air.Pose(air.Vector3r(), orientation), vehicle_name=name)
            camera_zero = xyz(client.simGetCameraInfo("0", vehicle_name=name).pose.position)
            try:
                frame_offset = camera_frame_origin(camera_zero, body, self.camera_homes[name])
            except ValueError as error:
                raise RuntimeError(f"{name} {error}") from error
            self.camera_offsets[name] = frame_offset

            def read_mount(command):
                client.simSetCameraPose("0", air.Pose(air.Vector3r(*map(float, command)), orientation), vehicle_name=name)
                camera = [a + b for a, b in zip(xyz(client.simGetCameraInfo("0", vehicle_name=name).pose.position),
                                                frame_offset, strict=True)]
                world_delta = [a - b for a, b in zip(camera, body, strict=True)]
                return np.asarray(rotate(rotation, world_delta, inverse=True))

            origin = read_mount([0.0, 0.0, 0.0])
            probe_step = 0.30
            basis = np.column_stack([(read_mount(probe_step * axis) - origin) / probe_step for axis in np.eye(3)])
            if not np.isfinite(basis).all() or not np.allclose(basis.T @ basis, np.eye(3), atol=0.05):
                raise RuntimeError(f"{name} camera mount probes do not define a stable coordinate frame: {basis.tolist()}")
            command = np.linalg.solve(basis, np.asarray(FPV_CLEAR_BODY_NED_M) - origin)
            offset = read_mount(command)
            if math.dist(FPV_CLEAR_BODY_NED_M, offset) > 0.035:
                raise RuntimeError(f"{name} forward camera mount readback differs from its body-relative target: {offset.tolist()}")
            self.task["camera_mount"]["position_body_ned_m"] = FPV_CLEAR_BODY_NED_M
            self.scene.setdefault("fpv_mount_readback_ned_m", {})[name] = {
                "position_body_ned_m": offset.tolist(), "camera_command_ned_m": command.tolist(),
                "camera_command_to_body_rotation": basis.tolist(),
                "camera_ned_to_world_offset": frame_offset,
                "settings_home_ned_m": self.camera_homes[name],
                "kinematics_home_ned_m": self.spawn[name],
            }
        else:
            client.simSetCameraPose("0", air.Pose(air.Vector3r(), orientation), vehicle_name=name)
        client.simSetCameraFov("0", FPV_HFOV_DEG, vehicle_name=name)

    def position_fleet(self, targets, yaw_q, *, spawn_at_staging):
        client = self.client
        native_stage = {}
        displaced = False
        for name, start in targets.items():
            client.enableApiControl(True, vehicle_name=name)
            native_before = self.native_position(name)
            local_before = xyz(client.simGetGroundTruthKinematics(vehicle_name=name).position)
            self.spawn[name] = [a - b for a, b in zip(native_before, local_before, strict=True)]
            native_stage[name] = {"requested_world_ned_m": start, "before_world_ned_m": native_before}
            if math.dist(start, native_before) > 0.12 and not spawn_at_staging:
                displaced = True
                offset = np.asarray(start) - self.spawn[name]
                client.simSetVehiclePose(air.Pose(air.Vector3r(*offset), yaw_q), False, vehicle_name=name)

        actual_positions = {name: self.native_position(name) for name in targets}
        if displaced:
            for _ in range(4):
                if all(math.dist(targets[name], pos) <= 0.12 for name, pos in actual_positions.items()):
                    break
                client.simContinueForTime(STEP_S)
                client.simPause(True)
                actual_positions = {name: self.native_position(name) for name in targets}

        for name, actual in actual_positions.items():
            local = xyz(client.simGetGroundTruthKinematics(vehicle_name=name).position)
            self.spawn[name] = [a - b for a, b in zip(actual, local, strict=True)]
            native_stage[name].update(native_pose_world_ned_m=actual, kinematics_home_world_ned_m=self.spawn[name])
        result_name = "native_spawn_readback.json" if spawn_at_staging else "native_reposition_readback.json"
        write_json(self.work / result_name, native_stage)
        wrong = [name for name, pos in actual_positions.items() if math.dist(targets[name], pos) > 0.12]
        if wrong:
            raise StagingPoseMismatch(f"Native actors remain outside their staging tolerances: {wrong}; evidence {result_name}")
        return native_stage

    def stage(self, *, spawn_at_staging=False):
        client = self.client
        yaw = math.radians(self.heading)
        yaw_q = air.euler_to_quaternion(0.0, 0.0, yaw)
        pitch = math.radians(self.task["camera_pitch_deg"])
        targets = self.plan.targets(0.0)
        native_stage = self.position_fleet(targets, yaw_q, spawn_at_staging=spawn_at_staging)
        for name in targets:
            if not client.armDisarm(True, vehicle_name=name):
                raise RuntimeError(f"Failed to arm {name}")
        stable_steps = 0
        for step in range(200):
            _, native_agents = self.states(native_positions=True)
            within_target = all(math.dist(row["position_world_ned_m"], targets[name]) <= 0.25
                                and math.hypot(*row["velocity_world_ned_mps"]) <= self.task["criteria"]["max_hold_speed_mps"]
                                and not row["collision"] for name, row in native_agents.items())
            stable_steps = stable_steps + 1 if within_target else 0
            if step >= 45 and stable_steps >= 8:
                break
            self.command(0.0, native_agents, None, staging=True)
            client.simContinueForTime(STEP_S)
        else:
            write_json(self.work / "staging_readback.json",
                       {"requested": native_stage, "final_observation": native_agents, "stable_steps": stable_steps})
            raise RuntimeError("Fleet did not hold its staged native position for eight consecutive physics steps")
        for name, state in native_agents.items():
            native = state["position_world_ned_m"]
            local = xyz(client.simGetGroundTruthKinematics(vehicle_name=name).position)
            self.spawn[name] = [a - b for a, b in zip(native, local, strict=True)]
            native_stage[name]["settled_home_world_ned_m"] = self.spawn[name]
        for name in targets:
            self.mount_forward_camera(name, pitch)
        rig = CameraRig(client, self.camera_homes)
        eye = self.task["overview_camera"]["eye_ned_m"]
        look = self.task["overview_camera"]["look_ned_m"]
        dx, dy, dz = [a - b for a, b in zip(look, eye)]
        pose = air.Pose(air.Vector3r(*(np.asarray(eye) - rig.offset)),
                        air.euler_to_quaternion(0.0, -math.atan2(dz, math.hypot(dx, dy)), math.atan2(dy, dx)))
        client.simSetCameraPose("overview", pose, vehicle_name="Drone1")
        client.simSetCameraFov("overview", 100.0, vehicle_name="Drone1")
        for _ in range(5):
            _, agents = self.states()
            self.command(0.0, agents, None, staging=True)
            client.simContinueForTime(STEP_S)
        _, agents = self.states()
        for name, start in self.plan.targets(0.0).items():
            actual = self.native_position(name)
            estimated = agents[name]["position_world_ned_m"]
            native_stage[name].update(settled_actor_ned_m=actual, settled_kinematic_ned_m=estimated)
            if (math.dist(actual, start) > 0.25 or math.dist(actual, estimated) > 0.12
                    or math.hypot(*agents[name]["velocity_world_ned_mps"]) > self.task["criteria"]["max_hold_speed_mps"]):
                write_json(self.work / "staging_readback.json", native_stage)
                raise RuntimeError(f"{name} failed to settle at staged native pose {start}: actor={actual}, kinematics={estimated}")
        write_json(self.work / "staging_readback.json", native_stage)
        write_json(self.work / "scene.json", self.scene)

    def states(self, *, native_positions=False):
        agents, stamps = {}, []
        for name, origin in self.spawn.items():
            client = self.client
            state = client.simGetGroundTruthKinematics(vehicle_name=name)
            stamp = client.getMultirotorState(vehicle_name=name).timestamp
            collision = client.simGetCollisionInfo(vehicle_name=name)
            world_position = (self.native_position(name) if native_positions else
                              [a + b for a, b in zip(origin, xyz(state.position), strict=True)])
            agents[name] = {"position_world_ned_m": world_position,
                            "velocity_world_ned_mps": xyz(state.linear_velocity),
                            "quaternion_xyzw": quaternion(state.orientation), "collision": bool(collision.has_collided)}
            if collision.has_collided:
                agents[name]["collision_object"] = collision.object_name
            stamps.append(int(stamp))
        if len(set(stamps)) != 1 or not self.client.simIsPause():
            raise RuntimeError(f"Unsynchronized multirotor state: {stamps}")
        return stamps[0], agents

    def images(self, agents, stamp):
        images = {}
        for _, channels, responses, _, _ in self.capture.groups():
            for (name, _), response in zip(channels, responses):
                if response.time_stamp != stamp:
                    raise RuntimeError(f"{name} image and state timestamps differ")
                images[name] = np.frombuffer(response.image_data_uint8, np.uint8).reshape(response.height, response.width, 3)
                self.sizes[name] = (response.width, response.height)
                if name in agents:
                    agents[name]["camera"] = {
                        "position_world_ned_m": [a + b for a, b in zip(
                            self.camera_offsets.get(name, self.spawn[name]), xyz(response.camera_position), strict=True)],
                        "quaternion_xyzw": quaternion(response.camera_orientation), "hfov_deg": FPV_HFOV_DEG,
                        "size_px": [response.width, response.height], "simulation_timestamp_ns": stamp,
                    }
        return images

    def morph_command_time(self, t, agents, progress):
        if self.morph_climb_gates is None:
            site = self.task["site"]
            gates = []
            # Pause on the crest while the active aircraft is still in the opening.
            for name in self.plan.names[-1:]:
                lower, upper = 0.0, self.plan.duration()
                for _ in range(30):
                    middle = (lower + upper) / 2.0
                    station, _ = corridor_coordinates(site, self.plan.targets(middle)[name])
                    if station < progress["crest_s_m"]:
                        lower = middle
                    else:
                        upper = middle
                gates.append((upper, name))
            self.morph_climb_gates = sorted(gates)
            self.morph_lead_track = [corridor_coordinates(site, self.plan.targets(phase / 20)[self.plan.names[0]])
                                     for phase in range(math.ceil(self.plan.duration() * 20) + 1)]

        step = max(0.0, t - self.morph_clock_stamp_s)
        self.morph_clock_stamp_s = t
        proposed = self.morph_clock_s + step
        tail = self.plan.names[-1]
        state = agents[tail]
        position = state["position_world_ned_m"]
        along, _ = corridor_coordinates(self.task["site"], position)
        if self.morph_gate_index < len(self.morph_climb_gates):
            gate_time, name = self.morph_climb_gates[self.morph_gate_index]
            if proposed >= gate_time:
                active = agents[name]
                if (active["position_world_ned_m"][2] <= progress["clearance_z_ned_m"]
                        and abs(active["velocity_world_ned_mps"][2]) <= progress["release_vertical_speed_mps"]):
                    self.morph_gate_index += 1
                else:
                    proposed = gate_time
        if self.morph_gate_index == len(self.morph_climb_gates) and along <= progress["lag_check_end_s_m"]:
            target = self.plan.targets(proposed)[tail]
            target_along, _ = corridor_coordinates(self.task["site"], target)
            if target_along > along:
                late = max(0.0, math.dist(target[:2], position[:2]) - progress["catchup_tolerance_m"])
                proposed = self.morph_clock_s + step / (1.0 + progress["lag_gain"] * late)
        self.morph_clock_rate = min(1.0, (proposed - self.morph_clock_s) / step) if step else 1.0
        self.morph_clock_s = proposed
        return proposed

    def command(self, t, agents, release, *, staging=False):
        control = self.task.get("flight_control", {})
        turn = None if staging else control.get("morph_turn_tracking")
        progress = turn.get("progress") if turn else None
        if progress:
            observed_step = max(.02, t - self.morph_clock_stamp_s)
            t = self.morph_command_time(t, agents, progress)
        rate = self.morph_clock_rate if progress else 1.0
        maximum_time = math.inf
        if progress and self.morph_gate_index < len(self.morph_climb_gates):
            maximum_time = self.morph_climb_gates[self.morph_gate_index][0]
        poses = self.plan.targets(t, release)
        next_pose = self.plan.targets(min(t + STEP_S * rate, maximum_time), release)
        position_gain = 1.0 if staging else control.get("position_gain", 2.1)
        velocity_gain = 0.20 if staging else control.get("velocity_feedback_gain", 0.0)
        speed_limit = 0.8 if staging else 8.0
        if turn:
            preview_time = min(t + turn["preview_s"] * rate, maximum_time)
            preview = self.plan.targets(preview_time, release)
            next_preview = self.plan.targets(min(preview_time + STEP_S * rate, maximum_time), release)
            site = self.task["site"]
            heading = math.radians(site["heading_deg"])
            forward = np.array([math.cos(heading), math.sin(heading), 0.0])
            right = np.array([-forward[1], forward[0], 0.0])
            coordinates = {name: corridor_coordinates(site, state["position_world_ned_m"])
                           for name, state in agents.items()}
            tail = min(coordinates, key=lambda name: coordinates[name][0])
            rear_ready = (turn["hold_s_m"] <= coordinates[tail][0] <= turn["resume_end_s_m"]
                          and agents[tail]["position_world_ned_m"][2] <= turn["clearance_z_ned_m"])
            minimum_z = (site["origin_ned_m"][2] - self.task["criteria"]["max_altitude_error_m"]
                         + turn["altitude_headroom_m"])
        for name, target in poses.items():
            state = agents[name]
            measured_velocity = np.asarray(state["velocity_world_ned_mps"])
            error = np.asarray(target) - state["position_world_ned_m"]
            ff = (np.asarray(next_pose[name]) - target) / STEP_S
            velocity_error = ff - measured_velocity
            if turn and turn["preview_range_s_m"][0] < coordinates[name][0] < turn["preview_range_s_m"][1]:
                future_ff = (np.asarray(next_preview[name]) - preview[name]) / STEP_S
                velocity = (ff + turn["preview_gain"] * (future_ff - ff)
                            + turn["position_gain"] * error + turn["velocity_feedback_gain"] * velocity_error)
            else:
                velocity = ff + position_gain * error + velocity_gain * velocity_error
            if turn:
                along, lateral = coordinates[name]
                x, y, z = state["position_world_ned_m"]
                if (x <= turn["volume_hold_x_ned_m"] and y < turn["volume_exit_y_ned_m"]
                        and z <= turn["volume_capture_z_ned_m"]):
                    hold_speed = 2.4 * (turn["volume_hold_z_ned_m"] - z) - .55 * measured_velocity[2]
                    velocity[2] = min(velocity[2], hold_speed)
                if (name == self.plan.names[-1] and y >= turn["volume_exit_y_ned_m"]
                        and along >= turn["tail_descent_start_s_m"]):
                    if progress:
                        descent = 4.5 * (turn["tail_descent_z_ned_m"] - z) - 1.48 * measured_velocity[2]
                        velocity[2] = min(3.6, max(-.80, descent))
                    elif z < turn["tail_descent_z_ned_m"]:
                        descent = 2.8 * (turn["tail_descent_z_ned_m"] - z) - .65 * measured_velocity[2]
                        velocity[2] = max(velocity[2], min(1.7, descent))
                if progress:
                    brake_z = minimum_z
                    if name != self.plan.names[-1] and .5 <= along <= 1.1:
                        brake_z -= progress["corner_climb_allowance_m"]
                    climb_brake = (progress["vertical_position_gain"] * (brake_z - z)
                                   - progress["vertical_velocity_gain"] * measured_velocity[2])
                    climb_speed_limit = (progress["climb_speed_limit_mps"] if name == self.plan.names[-1]
                                         else progress["lead_climb_speed_limit_mps"])
                    velocity[2] = max(velocity[2], -climb_speed_limit, climb_brake)
                else:
                    velocity[2] = max(velocity[2], 1.45 * (minimum_z - z) - 0.35 * measured_velocity[2])
                along_speed = float(velocity @ forward)
                lateral_speed = float(velocity @ right)
                desired_along, desired_lateral = along_speed, lateral_speed
                waiting_for_climb = (progress and self.morph_gate_index < len(self.morph_climb_gates)
                                     and self.morph_climb_gates[self.morph_gate_index][1] == name
                                     and maximum_time - t <= .15)
                if name == self.plan.names[-1] or waiting_for_climb:
                    approach_start, approach_end = turn["tail_approach_s_m"]
                    if (approach_start <= along <= approach_end and z > turn["clearance_z_ned_m"]
                            and lateral < turn["tail_capture_r_m"]):
                        desired_along = min(desired_along, 3.0 * (turn["hold_s_m"] - along)
                                            - .65 * float(measured_velocity @ forward))
                        desired_lateral = min(desired_lateral, 3.0 * (turn["hold_r_m"] - lateral)
                                              - .38 * float(measured_velocity @ right))
                if name == self.plan.names[-1]:
                    if turn["gate_guard_start_s_m"] <= along <= site["length_m"]:
                        desired_lateral = min(desired_lateral, 3.55 * (turn["gate_r_m"] - lateral)
                                              - .65 * float(measured_velocity @ right))
                if name == self.plan.names[-1]:
                    if (site["length_m"] < along < turn["resume_end_s_m"]
                            and z <= turn["clearance_z_ned_m"] and lateral < turn["exit_target_r_m"]):
                        desired_lateral += turn["turn_lateral_feed_forward_mps"]
                if rear_ready:
                    desired_along = max(desired_along, turn["resume_speed_mps"])
                if name == self.plan.names[-1] and z <= turn["clearance_z_ned_m"]:
                    if (turn["hold_s_m"] <= along < turn["tail_cruise_end_s_m"]
                            and lateral < turn["tail_cruise_end_r_m"]):
                        desired_along = turn["tail_cruise_speed_mps"]
                    if site["length_m"] < along < turn["shelf_end_s_m"] and lateral > turn["shelf_start_r_m"]:
                        supported_r = centerline_offset(site, along) + turn["shelf_tracking_margin_m"]
                        desired_lateral = min(desired_lateral, 3.4 * (supported_r - lateral)
                                              - .55 * float(measured_velocity @ right))
                        if lateral > turn["shelf_resume_r_m"]:
                            desired_along = max(desired_along, turn["shelf_resume_speed_mps"])
                if progress and coordinates[tail][0] >= site["length_m"]:
                    if name == self.plan.names[0] and along >= progress["advance_start_s_m"]:
                        target_speed = min(progress["advance_speed_mps"], max(0.0, 1.3 * (self.plan.goal - along)))
                        if coordinates[tail][0] < progress["lead_pacing_until_tail_s_m"] and along < self.plan.goal:
                            desired_along = target_speed
                        else:
                            desired_along = max(desired_along, target_speed)
                        if (self.plan.goal - .5 <= along < progress["lead_followthrough_end_s_m"]
                                and along - coordinates[tail][0] >= 1.05):
                            desired_along = max(desired_along, progress["lead_followthrough_speed_mps"])
                        if along < self.plan.goal:
                            station = along + target_speed * .30
                            path_lateral = interpolate_offset(self.morph_lead_track, station)
                            desired_lateral = 3.4 * (path_lateral - lateral) - .7 * float(measured_velocity @ right)
                    if name == self.plan.names[1] and 4.1 <= along < 9.7:
                        desired_along = max(desired_along, progress["follower_advance_speed_mps"])
                velocity += (desired_along - along_speed) * forward + (desired_lateral - lateral_speed) * right
                if progress:
                    speed_xy = np.linalg.norm(velocity[:2])
                    cap_range = progress["catchup_control_s_m"]
                    if name == self.plan.names[-1] and cap_range[0] <= along <= cap_range[1]:
                        velocity[:2] *= min(1.0, progress["catchup_speed_limit_mps"] / max(speed_xy, 1e-9))
                        if name in self.previous_turn_commands:
                            old = self.previous_turn_commands[name]
                            change = velocity[:2] - old
                            advance = progress["catchup_command_acceleration_mps2"] * observed_step
                            velocity[:2] = old + change * min(1.0, advance / max(np.linalg.norm(change), 1e-9))
                    if (name == self.plan.names[-1] and y >= turn["volume_exit_y_ned_m"]
                            and z < progress["descent_complete_z_ned_m"] and 5.5 <= along < 8.9):
                        velocity[:2] *= min(1.0, progress["descent_travel_speed_mps"] / max(speed_xy, 1e-9))
                    self.previous_turn_commands[name] = velocity[:2].copy()
                    previous_velocity = self.previous_turn_velocities.get(name)
                    if (progress["lift_compensation_s_m"][0] <= along <= progress["lift_compensation_s_m"][1]
                            and z <= progress["lift_compensation_z_ned_m"] and previous_velocity is not None):
                        horizontal_acceleration = np.linalg.norm(measured_velocity[:2] - previous_velocity) / observed_step
                        velocity[2] += progress["lift_compensation_s"] * min(horizontal_acceleration, 5.0)
                        if name != self.plan.names[-1] and .91 <= along <= 2.6:
                            # The outbound turn lifts the leading aircraft while they are already above the wall.
                            velocity[2] += min(.95, 5.5 * (progress["lift_compensation_z_ned_m"] - z))
                    self.previous_turn_velocities[name] = measured_velocity[:2].copy()
            size = np.linalg.norm(velocity)
            if size > speed_limit:
                velocity *= speed_limit / size
            self.client.moveByVelocityAsync(
                *map(float, velocity), 0.3, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=self.plan.yaw(name, t, release)), vehicle_name=name,
            )

    def verify_initial(self, agents, images):
        for name, image in images.items():
            cv2.imwrite(str(self.work / f"initial_{name}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        site = self.task["site"]
        if site.get("verify_measured_route"):
            return self.verify_native_surfaces(agents, images, site["entrance_surfaces"], "entrance")
        hit = self.scene["probe"]["reference"]["point_ned_m"]
        along, side = corridor_coordinates(site, hit)
        anchors = [corridor_point(site, along, side + r, hit[2] + z) for r in (-0.7, 0.7) for z in (-0.85, 0.85)]
        for n, state in agents.items():
            cam = state["camera"]
            projected = [projection(p, cam["position_world_ned_m"], cam["quaternion_xyzw"], cam["hfov_deg"]) for p in anchors]
            if any(not p["in_frame"] or not (0.015 < p["u"] < 0.985 and 0.015 < p["v"] < 0.985) for p in projected):
                raise RuntimeError(f"{n} initial RGB does not contain the surveyed entrance or landmark: {projected}")
        if site.get("verify_scout_route"):
            self.verify_native_surfaces(agents, images, [site["landmark_surface_ned_m"]], "landmark")

    def verify_native_surfaces(self, agents, images, anchors, feature):
        request = air.ImageRequest("0", air.ImageType.DepthPlanar, True, False)
        evidence, view_rays, pending = {}, [], []
        for name, state in agents.items():
            camera = state["camera"]
            depth, = self.client.simGetImages([request], vehicle_name=name)
            pos = [a + b for a, b in zip(self.camera_offsets.get(name, self.spawn[name]), xyz(depth.camera_position), strict=True)]
            orientation = quaternion(depth.camera_orientation)
            if (depth.time_stamp != camera["simulation_timestamp_ns"]
                    or math.dist(pos, camera["position_world_ned_m"]) > 0.05
                    or abs(np.dot(orientation, camera["quaternion_xyzw"])) < 0.9999):
                raise RuntimeError(f"{name} RGB and corridor depth readbacks are not synchronized")
            samples = np.asarray(depth.image_data_float, dtype=np.float32).reshape(depth.height, depth.width)
            use_collision_ray = normalized_depth_capture(samples)
            if np.std(images[name][::16, ::16]) < 4.0:
                raise RuntimeError(f"{name} initial RGB is blank")
            rows = []
            for anchor in anchors:
                rgb_width, rgb_height = camera["size_px"]
                pixel = projection(anchor, pos, orientation, camera["hfov_deg"], rgb_width / rgb_height)
                if not pixel["in_frame"] or not (0.045 < pixel["u"] < 0.955 and 0.045 < pixel["v"] < 0.955):
                    raise RuntimeError(f"{name} initial RGB clips a native {feature} surface: {pixel}")
                point = projection(anchor, pos, orientation, camera["hfov_deg"], depth.width / depth.height)
                if not point["in_frame"] or not (0.025 < point["v"] < 0.975):
                    raise RuntimeError(f"{name} native {feature} surface is outside the matched depth frame: {point}")
                x, y = int(point["u"] * depth.width), int(point["v"] * depth.height)
                expected = rotate(orientation, [a - b for a, b in zip(anchor, pos, strict=True)], inverse=True)[0]
                row = {"rgb_position_uv": [pixel["u"], pixel["v"]], "expected_plane_depth_m": expected}
                rows.append(row)
                observed = float(np.median(samples[y - 1:y + 2, x - 1:x + 2]))
                # The measured edge of a tree can fall between visible branches.
                # Require local depth support AND a hit along the exact camera ray.
                sparse_edge = False
                if (feature == "entrance" and math.isfinite(observed) and observed > expected + 2.0):
                    count = surface_sample_count(samples, point, expected, camera["hfov_deg"])
                    row.update(center_depth_m=observed, surface_samples_within_half_m=count)
                    sparse_edge = count >= 25
                if use_collision_ray or sparse_edge:
                    ray, = surface_rays([pos], [anchor])
                    view_rays.append([name, ray])
                    pending.append((name, anchor, row, camera))
                    row["source"] = "unreal_camera_sightline"
                    continue
                if not math.isfinite(observed) or abs(observed - expected) > 2.0:
                    np.save(self.work / f"initial_{name}_depth.npy", samples)
                    write_json(self.work / "initial_occlusion_readback.json", {
                        "camera": camera, "feature": feature, "anchor_ned_m": anchor, "rgb_position_uv": [pixel["u"], pixel["v"]],
                        "depth_position_xy_px": [x, y], "expected_plane_depth_m": expected,
                        "observed_plane_depth_m": observed if math.isfinite(observed) else None,
                        "native_actor_poses_world_ned_m": {n: self.native_position(n) for n in agents},
                    })
                    raise RuntimeError(f"{name} initial {feature} is occluded or mismatched: {observed:.2f}m vs {expected:.2f}m")
                row.update(observed_plane_depth_m=observed, source="depth_planar")
            evidence[name] = {"simulation_timestamp_ns": depth.time_stamp, "surfaces": rows}
        if view_rays:
            hits = trace_initial_views(self.client, self.task, self.work, self.world, feature, view_rays)
            stamp, _ = self.states()
            for (name, anchor, row, camera), hit in zip(pending, hits, strict=True):
                observed = None
                if hit is not None and hit["actor"]:
                    delta = [a - b for a, b in zip(hit["point_ned_m"], camera["position_world_ned_m"], strict=True)]
                    observed = float(rotate(camera["quaternion_xyzw"], delta, inverse=True)[0])
                row.update(observed_plane_depth_m=observed, native_surface_hit=hit)
                if (stamp != camera["simulation_timestamp_ns"] or observed is None
                        or abs(observed - row["expected_plane_depth_m"]) > 2.0
                        or math.dist(hit["point_ned_m"], anchor) > 2.0):
                    write_json(self.work / f"initial_{feature}_visibility.json", evidence)
                    raise RuntimeError(f"{name} initial {feature} is occluded or mismatched in live camera sightline: {hit}")
        write_json(self.work / f"initial_{feature}_visibility.json", evidence)
        write_json(self.work / "scene.json", self.scene)
        write_json(self.work / "task.json", self.task)
        write_json(self.work / "task_spec.json", self.task)

    def composite(self, images, t):
        canvas = np.full((1080, 1920, 3), (24, 28, 35), dtype=np.uint8)
        canvas[:720, :1280] = cv2.resize(images["overview"], (1280, 720), interpolation=cv2.INTER_AREA)
        for i, n in enumerate(self.task["agents"]):
            y = i * 270
            canvas[y:y + 270, 1280:1760] = cv2.resize(images[n], (480, 270), interpolation=cv2.INTER_AREA)
            cv2.putText(canvas, n, (1770, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (232, 237, 248), 1, cv2.LINE_AA)
        label = f"{self.task['task_id']}   {self.task['scene_slot']}   {t:.2f} s"
        cv2.putText(canvas, label, (30, 775), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (232, 237, 248), 2, cv2.LINE_AA)
        return canvas

    def record(self):
        frames = []
        release = None
        scout_visible_since = None
        stamp0, first_agents = self.states()
        first_images = self.images(first_agents, stamp0)
        self.verify_initial(first_agents, first_images)
        self.sizes["demo"] = (1920, 1080)
        turn = self.task.get("flight_control", {}).get("morph_turn_tracking", {})
        progress = turn.get("progress")
        extra_time = progress["max_extra_time_s"] if progress else 0.0
        with ExitStack() as stack:
            sinks = {}
            for n, (width, height) in self.sizes.items():
                sinks[n] = CorridorViewWriter(self.work / "video" / n, width, height)
                stack.callback(sinks[n].close)
            timeline = stack.enter_context((self.work / "trajectory.jsonl").open("w", encoding="utf-8"))
            limit = round((self.plan.duration(self.plan.nominal_release()) + 16.0 + extra_time) / STEP_S)
            for i in range(limit):
                if i == 0:
                    stamp, agents, images = stamp0, first_agents, first_images
                else:
                    stamp, agents = self.states()
                    images = self.images(agents, stamp)
                t = (stamp - stamp0) / 1e9
                if any(a["collision"] for a in agents.values()):
                    command_time = self.morph_clock_s if progress else t
                    collision = {"t_s": t, "simulation_timestamp_ns": stamp, "agents": agents,
                                 "planned": self.plan.targets(command_time, release)}
                    if progress:
                        collision["command_time_s"] = command_time
                    write_json(self.work / "collision.json", collision)
                    raise RuntimeError(f"Airborne collision at {t:.2f}s: {agents}")
                coords = [corridor_coordinates(self.task["site"], a["position_world_ned_m"]) for a in agents.values()]
                if release is None and self.plan.mode == "batch" and min(p[0] for p in coords[:2]) >= self.plan.end + 0.35:
                    release = t + STEP_S
                if release is None and self.plan.mode == "scout":
                    scout_name = self.plan.names[0]
                    peek = scout_can_see(self.task, agents[scout_name])
                    scout_visible_since = (t if scout_visible_since is None else scout_visible_since) if peek else None
                    if scout_visible_since is not None and t - scout_visible_since >= 0.4:
                        release = t + STEP_S
                images["demo"] = self.composite(images, t)
                for n, image in images.items():
                    sinks[n].add(image, stamp, stamp0)
                frame = {"frame": i, "simulation_timestamp_ns": stamp, "t_s": t, "agents": agents}
                if progress:
                    frame["command_time_s"] = self.morph_clock_s
                frames.append(frame)
                timeline.write(json.dumps(frame, allow_nan=False, separators=(",", ":")) + "\n")
                completion_time = self.morph_clock_s if progress else t
                if (release is not None or self.plan.mode not in ("batch", "scout")) and completion_time >= self.plan.duration(release):
                    break
                self.command(t, agents, release)
                self.client.simContinueForTime(STEP_S)
        write_json(self.work / "trajectory.json", {"frames": frames})
        result = evaluate(self.task, frames)
        write_json(self.work / "metrics.json", result)
        write_json(self.work / "media_verification.json", verify_media(self.work, ["overview", "demo"]))
        shutil.copyfile(self.work / "video" / "demo" / "video.mp4", self.work / "demo_video.mp4")
        if not result["success"]:
            raise RuntimeError(f"Trajectory failed independent offline scoring: {result['checks']}")


def capture_surveyed_task(client, task, spawn, work, scene, world, args, *, spawn_at_staging=False):
    recorder = AirSimCapture(client, task, spawn, work, scene, world)
    recorder.stage(spawn_at_staging=spawn_at_staging)
    if args.survey_only:
        stamp, agents = recorder.states()
        recorder.verify_initial(agents, recorder.images(agents, stamp))
    else:
        recorder.record()


def main(spec_path=None, *, prepare_task=None, survey_site=select_site):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, default=spec_path, required=spec_path is None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--graphics-adapter", type=int)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--startup-timeout", type=float, default=600.0)
    p.add_argument("--surveyed-scene", type=Path, help="Reuse measurements from the same native scene and task specification.")
    p.add_argument("--survey-only", action="store_true")
    p.add_argument("--offline-verify", action="store_true")
    args = p.parse_args()
    output = args.output_dir.resolve()
    if args.offline_verify:
        task = json.loads((output / "task.json").read_text())
        frames = json.loads((output / "trajectory.json").read_text())["frames"]
        result = evaluate(task, frames)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if result["success"] else 1)
    if output.exists():
        p.error(f"Existing output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".cofly-reviewed-corridor-", dir=output.parent))
    task = json.loads(args.spec.read_text())
    if prepare_task is not None:
        prepare_task(task)
    print(f"Capture workspace: {work}", flush=True)
    if args.surveyed_scene:
        scene = json.loads(args.surveyed_scene.read_text(encoding="utf-8"))
        write_json(work / "scene.json", scene)
        write_json(work / "task.json", task)
        write_json(work / "task_spec.json", task)
        with city_session(task, work, args.graphics_adapter, args.port, args.startup_timeout,
                          spawn_at_staging=True) as (client, spawn, world, origin):
            if origin is not None and math.dist(origin, scene["origin_ue_cm"]) > 0.05:
                raise RuntimeError("Simulator coordinate origin changed after the native survey")
            capture_surveyed_task(client, task, spawn, work, scene, world, args, spawn_at_staging=True)
        work.rename(output)
        return
    retry_at_staging = False
    with city_session(task, work, args.graphics_adapter, args.port, args.startup_timeout) as (client, spawn, world, origin):
        scene = survey_site(client, task, work, world, origin)
        write_json(work / "scene.json", scene)
        accepted = scene["site"]
        task["camera_mount"] = {"pitch_deg": task["camera_pitch_deg"], "hfov_deg": FPV_HFOV_DEG, "size_px": [1280, 720]}
        task["overview_camera"] = {
            "eye_ned_m": corridor_point(accepted, (accepted["length_m"] - 18.0) / 2.0, -27.0, accepted["origin_ned_m"][2] - 26.0),
            "look_ned_m": corridor_point(accepted, accepted["length_m"] / 2.0, 0.0),
            "hfov_deg": 100.0,
        }
        if task.get("overhead_corridor_view"):
            # Keep the overview above the pavement, out of the adjacent building.
            task["overview_camera"]["eye_ned_m"] = corridor_point(
                accepted, accepted["length_m"] / 2, 1.0, accepted["origin_ned_m"][2] - 27.0
            )
        task["origin_ue_cm"] = scene["origin_ue_cm"]
        plan = CorridorPlan(task)
        starts = plan.targets(0.0)
        if task.get("face_corridor_entrance") or task.get("face_staging_landmark"):
            if task.get("face_corridor_entrance"):
                x, y, _ = corridor_point(accepted, 0.5, 0.0)
            else:
                x, y, _ = accepted["landmark_surface_ned_m"]
            accepted["staging_landmark_heading_deg"] = {
                name: math.degrees(math.atan2(y - pos[1], x - pos[0])) for name, pos in starts.items()
            }
        task["agents"] = {n: {"start": {"world_ned_m": pos, "yaw_deg": plan.yaw(n, 0.0)}} for n, pos in starts.items()}
        write_json(work / "task.json", task)
        write_json(work / "task_spec.json", task)
        try:
            capture_surveyed_task(client, task, spawn, work, scene, world, args)
        except StagingPoseMismatch as error:
            print(f"{error}. Restarting with surveyed staging positions in the simulator settings.", flush=True)
            retry_at_staging = True
    if retry_at_staging:
        startup = work / "staging-session"
        startup.mkdir()
        with city_session(task, startup, args.graphics_adapter, args.port, args.startup_timeout,
                          spawn_at_staging=True) as (client, spawn, world, origin):
            if origin is not None and math.dist(origin, scene["origin_ue_cm"]) > 0.05:
                raise RuntimeError("Simulator coordinate origin changed after native staging restart")
            capture_surveyed_task(client, task, spawn, work, scene, world, args, spawn_at_staging=True)
    work.rename(output)


if __name__ == "__main__":
    main()
