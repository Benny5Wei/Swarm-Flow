"""Record original City Sample vehicles crossing a native bridge."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_6_hold_and_orbit.city_scene import CityFleet, owned_city
from cofly_l3_4_interrupt_resume.native_patrol_capture import DemoVideo, write_json
from cofly_l3_9_reid_complementary.evaluator import projection, rotate_vec
from .native_city_vehicles import NativeVehicles
from .native_reid import NativeReidentification

STEP = 0.1
CAMERA_STATIONS = {"Drone1": (1.0, -1.0), "Drone2": (-1.0, 1.0)}


def directions(heading_deg):
    radians = math.radians(heading_deg)
    return np.array([math.cos(radians), math.sin(radians), 0.0]), np.array([-math.sin(radians), math.cos(radians), 0.0])


def bridge_coordinates(config):
    axis, side = directions(config["heading_deg"])
    anchor = np.asarray(config["structure_center_ned_m"])
    base = np.array([anchor[0], anchor[1], config["ground_z_ned_m"] - 0.95])
    vehicle_lanes = [base - config["initial_distance_m"] * axis + offset * side for offset in config["lane_offsets_m"]]
    middle = np.mean(vehicle_lanes, axis=0)
    starts = {"Drone1": (middle + 13.0 * axis).tolist(), "Drone2": (middle - 13.0 * axis).tolist()}
    for goal in starts.values():
        goal[2] = config["ground_z_ned_m"] - config.get("view_height_agl_m", 3.9)
    return axis, side, base, [point.tolist() for point in vehicle_lanes], starts


def camera_view(camera, vehicle, rays):
    eye = camera["position_world_ned_m"]
    center = np.asarray(vehicle["center_ned_m"])
    points = vehicle["body_corners_ned_m"]
    w, h = camera["size_px"]
    def project(point):
        return projection(point, eye, camera["quaternion_xyzw"], camera["hfov_deg"], w / h)

    coords = [project(point) for point in points]
    true_hits = sum(hit is not None and hit["actor"] == vehicle["name"] for hit in rays)
    if true_hits < 2 or not all(point["in_frame"] for point in coords):
        return None
    width_px = (max(p["u"] for p in coords) - min(p["u"] for p in coords)) * w
    height_px = (max(p["v"] for p in coords) - min(p["v"] for p in coords)) * h
    aim = project(center)
    forward = rotate_vec(camera["quaternion_xyzw"], [1.0, 0.0, 0.0])
    target_yaw = math.atan2(center[1] - eye[1], center[0] - eye[0])
    camera_yaw = math.atan2(forward[1], forward[0])
    error = abs((math.degrees(target_yaw - camera_yaw) + 180.0) % 360.0 - 180.0)
    return {"complete": width_px >= 38 and height_px >= 24,
            "image_center_distance": math.hypot(aim["u"] - 0.5, aim["v"] - 0.5),
            "framing_heading_error_deg": error, "native_surface_hits": true_hits}


def read_camera_eyes(client, origins):
    eyes = {}
    for name, origin in origins.items():
        pose = client.simGetCameraInfo("0", vehicle_name=name).pose.position
        eyes[name] = [a + b for a, b in zip(origin, (pose.x_val, pose.y_val, pose.z_val))]
    return eyes


def look_angles(agents, target, *, stabilize=False):
    yaws, pitches = {}, {}
    for name, row in agents.items():
        dx, dy, dz = np.asarray(target) - row["position_world_ned_m"]
        yaws[name] = math.degrees(math.atan2(dy, dx))
        if stabilize:
            ray = np.asarray(target) - row["camera"]["position_world_ned_m"]
            dx, dy, dz = rotate_vec(row["quaternion_xyzw"], ray, inverse=True)
        pitches[name] = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    return yaws, pitches


def view_position(target, axis, side, name, height):
    sign, flank = CAMERA_STATIONS[name]
    distance = 9.0 if sign > 0.0 else 8.0
    point = target + sign * distance * axis + flank * 3.2 * side
    point[2] = height
    return point


def command_views(client, agents, goals, yaws, descending, feedforward=None):
    for name, row in agents.items():
        error = np.asarray(goals[name]) - row["position_world_ned_m"]
        feed = feedforward[name] if feedforward else np.zeros(3)
        velocity = feed + 1.55 * error + 1.20 * (feed - row["velocity_world_ned_mps"])
        if name in descending:
            velocity[2] = np.clip(velocity[2], -1.25, 1.25)
        speed = math.hypot(*velocity)
        if speed > 4.0:
            velocity *= 4.0 / speed
        client.moveByVelocityAsync(*velocity.tolist(), 0.4, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                   yaw_mode=air.YawMode(False, yaws[name]), vehicle_name=name)
    client.simContinueForTime(STEP)


def frame_visibility(frame, engine, config):
    for name, row in frame["agents"].items():
        camera = row["camera"]
        visible, hidden = {}, []
        floor = engine["ground"][name]
        row["ground_clearance_m"] = floor["point_ned_m"][2] - row["position_world_ned_m"][2] if floor else 0.0
        row["native_surface_below"] = floor
        for actor, vehicle in frame["vehicles"].items():
            rays = vehicle["sight_rays"][name]
            observed = camera_view(camera, vehicle, rays)
            if observed:
                visible[actor] = observed
            else:
                native = [hit for hit in rays if hit and hit["actor"] not in frame["vehicles"]
                          and abs(hit["point_ned_m"][2] - engine["roof_ned_m"][2]) <= 1.8
                          and math.dist(hit["point_ned_m"][:2], config["structure_center_ned_m"][:2]) <= 14.0]
                if len(native) >= 2:
                    hidden.append(actor)
        camera["visible_vehicles"] = visible
        camera["native_occlusion_vehicles"] = hidden
        camera["selected_vehicle"] = min(visible, key=lambda actor: visible[actor]["image_center_distance"], default=None)


def vehicle_speed(config, remaining, current):
    acceleration = config["acceleration_mps2"]
    stop_speed = math.sqrt(2.0 * config.get("stop_deceleration_mps2", acceleration) * remaining)
    track_dist = config["slow_tail_distance_m"]
    track_speed = config["post_bridge_speed_mps"]
    approach_speed = math.sqrt(track_speed * track_speed + 2.0 * acceleration * max(0.0, remaining - track_dist))
    return min(config["speed_limit_mps"], stop_speed, approach_speed, current + acceleration * STEP)


def observe_descent_candidates(agents, vehicles, scorer, axis, lateral, target, height, speed, config):
    if (config.get("hold_bridge_altitude_for_tracking") or not scorer.interruption
            or any(row["overhead_structure_hits"] for row in vehicles.values())):
        return {}
    descents = {}
    for name, row in agents.items():
        current = row["position_world_ned_m"]
        goal = view_position(target, axis, lateral, name, height)
        if (name in scorer.crossed_bridge and math.dist(current[:2], goal[:2]) <= 0.85
                and math.dist(row["velocity_world_ned_mps"][:2], (speed * axis)[:2]) <= 0.55):
            descents[name] = [current, goal.tolist()]
    return descents


def run(client, origin, task, work, output):
    config = task["native_reid"]
    axis, lateral, bridge, vehicle_lanes, origins = bridge_coordinates(config)
    native = NativeVehicles(client, work, origin, config)
    state = native.spawn(vehicle_lanes, config["heading_deg"])
    profile = state["bridge_profile"]
    if profile is None:
        raise RuntimeError("The native bridge profile is required for L3-9 overflight")
    scorer = NativeReidentification(task, native.poses, profile)
    if not scorer.distinct or any(row["body_sweep_blocked"] or not row["grounded"] for row in state["vehicles"].values()):
        raise RuntimeError(f"Original vehicles failed shape, grounding or departure clearance: {state}")
    write_json(output / "scene.json", {"registered_vehicles": native.poses, "native_roof_ned_m": state["roof_ned_m"],
                                      "bridge_profile": profile})
    overview = {"eye_ned_m": (bridge + 30.0 * lateral + [0, 0, -27.0]).tolist(),
                "look_at_ned_m": bridge.tolist(), "hfov_deg": 97.0}
    fleet = CityFleet(client, origins, overview, -18.0, 74.0)
    starts = {name: np.asarray(point) for name, point in origins.items()}
    for _ in range(32):
        _, agents = fleet.observations()
        focus = np.mean([vehicle["center_ned_m"] for vehicle in state["vehicles"].values()], axis=0)
        yaws, pitch = look_angles(agents, focus)
        fleet.set_pitches(pitch)
        command_views(client, agents, starts, yaws, ())

    output_data = {"registered_vehicles": native.poses, "bridge_profile": profile, "frames": []}
    view_height = config["ground_z_ned_m"] - config.get("post_bridge_view_height_agl_m", config["view_height_agl_m"])
    high = profile["highest_z_ned_m"] - config["bridge_flight_height_m"]
    lowering = set()
    video = DemoVideo(output / "demo_video.mp4")
    speed = travel = 0.0
    zero = None
    try:
        for index in range(round(config["duration_s"] / STEP)):
            stamp, agents = fleet.observations()
            zero = stamp if zero is None else zero
            now = (stamp - zero) / 1e9
            ready = scorer.initial and travel < config["drive_distance_m"]
            remaining = max(0.0, config["drive_distance_m"] - travel)
            speed = vehicle_speed(config, remaining, speed) if ready else 0.0
            step = min(speed * STEP, remaining)
            eyes = read_camera_eyes(client, origins)
            target = np.asarray(state["vehicles"][scorer.target]["center_ned_m"]) + step * axis
            descents = observe_descent_candidates(
                agents, state["vehicles"], scorer, axis, lateral, target, view_height, speed, config)
            state = native.measure(dict.fromkeys(native.poses, step), eyes,
                                   {name: row["position_world_ned_m"] for name, row in agents.items()}, descents=descents)
            advance = min(vehicle["actual_advance_m"] for vehicle in state["vehicles"].values())
            travel = min(config["drive_distance_m"], travel + max(0.0, advance))
            rgb = fleet.images(stamp, agents)
            if any(math.dist(eyes[name], row["camera"]["position_world_ned_m"]) > 0.15 for name, row in agents.items()):
                raise RuntimeError("Native visibility rays and captured camera poses diverged")
            images = {name: cv2.cvtColor(image, cv2.COLOR_RGB2BGR) for name, image in rgb.items()}
            frame = {"frame": index, "t_s": now, "simulation_timestamp_ns": stamp,
                     "agents": agents, "vehicles": state["vehicles"], "descent_clearance": state["descent_clearance"]}
            frame_visibility(frame, state, config)
            scorer.observe(frame)
            output_data["frames"].append(frame)
            video.add(frame, images, "Cofly-S L3-9 Same vehicle from both sides", f"Native occlusion {scorer.hidden_hold:.1f}s")
            if index == 0:
                for name, image in images.items():
                    cv2.imwrite(str(output / f"first_{name}.png"), image)
            if scorer.result()["success"] or not scorer.safe or not scorer.geometry or not scorer.bridge_ok:
                break
            target = np.asarray(state["vehicles"][scorer.target]["center_ned_m"])
            focus = target if scorer.interruption else np.mean([v["center_ned_m"] for v in state["vehicles"].values()], axis=0)
            goals = dict(starts)
            descending = set()
            feeds = {name: np.zeros(3) for name in agents}
            if scorer.initial:
                for name in CAMERA_STATIONS:
                    observed = np.asarray(agents[name]["position_world_ned_m"])
                    permitted = state["descent_clearance"].get(name, {}).get("clear", False)
                    goal = np.asarray(descents[name][-1]) if permitted else view_position(target, axis, lateral, name, high)
                    feeds[name] = max(0.0, advance) / STEP * axis
                    if permitted:
                        descending.add(name)
                        lowering.add(name)
                    elif name in lowering:
                        goal[2] = observed[2]
                    if travel < config["early_climb_distance_m"]:
                        goal[:2] = starts[name][:2]
                        feeds[name] = np.zeros(3)
                    if name not in lowering and observed[2] > high + 0.8:
                        goal[:2] = observed[:2]
                        feeds[name] = np.zeros(3)
                    goals[name] = goal
            yaws, pitch = look_angles(agents, focus, stabilize=(
                scorer.interruption and ("post_bridge_view_height_agl_m" in config
                                         or config.get("hold_bridge_altitude_for_tracking"))))
            fleet.set_pitches({name: round(value, 1) for name, value in pitch.items()})
            command_views(client, agents, goals, yaws, descending, feeds)
    finally:
        video.close()
        write_json(output / "trajectory.json", output_data)
        write_json(output / "metrics.json", scorer.result())
    if not scorer.result()["success"]:
        raise RuntimeError(f"Native vehicle re-identification did not meet recorded criteria; see {output / 'metrics.json'}")


def main(spec_path):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=spec_path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=420.0)
    args = parser.parse_args()
    task = json.loads(args.spec.read_text())
    config = task["native_reid"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "task_spec.json", task)
    _, _, _, _, origins = bridge_coordinates(config)
    with owned_city(args.work_dir.resolve(), task["names"], origins, config["heading_deg"],
                    config["structure_center_ned_m"], args.port, args.graphics_adapter, args.startup_timeout) as (client, origin):
        run(client, origin, task, args.work_dir.resolve(), args.output_dir)
