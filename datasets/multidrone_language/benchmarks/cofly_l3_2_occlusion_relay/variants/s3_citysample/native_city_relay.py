"""Record a native City Sample clock relay with camera-pose site traces."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import cosysairsim as air
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
from controller import DemoVideoWriter, HZ, STEP, read_images_bgr, read_observations, setup_cameras
from cofly_l3_2_occlusion_relay.native_relay import RelayScorer
from evaluator import projection, write_json
from runtime import apply_collection_lighting

UE_TRACE = r"""
import json
from pathlib import Path
import traceback
import unreal as u

def run(req_path):
    req = json.loads(Path(req_path).read_text())
    try:
        world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        ignore = u.GameplayStatics.get_all_actors_of_class(world, u.Pawn)
        origin = req["origin"]

        def ue(point):
            return u.Vector(origin[0] + 100 * point[0], origin[1] + 100 * point[1], origin[2] - 100 * point[2])

        def hit(a, b, radius):
            args = (u.TraceTypeQuery.ECC_VISIBILITY, True, ignore, u.DrawDebugTrace.NONE, False)
            if radius:
                res = u.SystemLibrary.sphere_trace_single_by_profile(
                    world, ue(a), ue(b), radius * 100, "Pawn", False, ignore, u.DrawDebugTrace.NONE, False
                )
                if not res:
                    res = u.SystemLibrary.sphere_trace_single(world, ue(a), ue(b), radius * 100, *args)
            else:
                res = u.SystemLibrary.line_trace_single(world, ue(a), ue(b), *args)
            if res:
                data = res.to_dict()
                actor = data.get("hit_actor")
                p = data["impact_point"]
                return {
                    "actor": actor.get_name() if actor else None,
                    "point_ned_m": [(p.x - origin[0]) / 100, (p.y - origin[1]) / 100, (origin[2] - p.z) / 100],
                }
            return None

        result = {"stamp": req["stamp"], "hits": {
            key: hit(*ray) for key, ray in req["rays"].items()
        }}
    except Exception:
        result = {"stamp": req["stamp"], "error": traceback.format_exc()}
    output = Path(req["response"])
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.replace(output)
"""


def ray_to_clock(eye, anchor):
    eye, anchor = np.asarray(eye), np.asarray(anchor)
    vector = anchor - eye
    return [eye.tolist(), (anchor + 0.80 * vector / np.linalg.norm(vector)).tolist(), 0.0]


def clock_eye(point, anchor):
    """Predict the observed 0.46 m forward offset of the level flight camera."""
    dx, dy = anchor[0] - point[0], anchor[1] - point[1]
    length = math.hypot(dx, dy)
    return [point[0] + 0.46 * dx / length, point[1] + 0.46 * dy / length, point[2]]


def candidate_retreat(starts, aim, candidates, criteria, trace):
    primary = starts["Drone1"]
    rays = {}
    for name, point in starts.items():
        rays[f"{name}_clock"] = ray_to_clock(clock_eye(point, aim), aim)
        rays[f"{name}_ground"] = [point, [point[0], point[1], point[2] + 35.0], 0.0]
    samples = {}
    for i, waypoints in enumerate(candidates):
        dest = waypoints[-1]
        if math.dist(dest, primary) < criteria["min_retreat_distance_m"] + 0.25:
            continue
        eye = clock_eye(dest, aim)
        for j, dz in enumerate((0.0, -0.25, 0.25)):
            rays[f"{i}_blocked_{j}"] = ray_to_clock([eye[0], eye[1], eye[2] + dz], aim)
        points = []
        for j, (start, end) in enumerate(zip([primary, *waypoints], waypoints)):
            rays[f"{i}_route_{j}"] = [start, end, 0.8]
            intervals = max(1, math.ceil(math.dist(start, end) / 0.75))
            points.extend([a + (b - a) * k / intervals for a, b in zip(start, end)] for k in range(intervals))
        points.append(dest)
        samples[i] = points
        for k, point in enumerate(points):
            rays[f"{i}_ground_{k}"] = [point, [point[0], point[1], point[2] + 35.0], 0.0]
    hits = trace("scene_preflight", rays)
    for name, point in starts.items():
        clock = hits[f"{name}_clock"]
        if clock is None or math.dist(clock["point_ned_m"], aim) > 0.75:
            raise RuntimeError(f"{name} first view misses the registered native clock")
        ground = hits[f"{name}_ground"]
        if ground is None or ground["point_ned_m"][2] - point[2] < criteria["min_agl_m"]:
            raise RuntimeError(f"{name} starts without sufficient ground clearance")
    for i, points in samples.items():
        waypoints = candidates[i]
        blockers = [hits[f"{i}_blocked_{j}"] for j in range(3)]
        if any(hit is None or math.dist(hit["point_ned_m"], aim) < 2.0 for hit in blockers):
            continue
        blocker = blockers[0]["point_ned_m"]
        if any(math.dist(hit["point_ned_m"], blocker) >= 2.0 for hit in blockers[1:]):
            continue
        if any(hits[f"{i}_route_{j}"] for j in range(len(waypoints))):
            continue
        floor = [hits[f"{i}_ground_{k}"] for k in range(len(points))]
        if any(hit is None or hit["point_ned_m"][2] - point[2] < criteria["min_agl_m"]
               for point, hit in zip(points, floor)):
            continue
        if any(math.dist(point, start) < criteria["min_separation_m"]
               for point in points for name, start in starts.items() if name != "Drone1"):
            continue
        return waypoints, blocker
    raise RuntimeError("Surveyed City Sample clock rays found no clear route behind a building")


def retreat_position(waypoints, duration_s, elapsed_s):
    for start, end, duration in zip(waypoints, waypoints[1:], duration_s):
        if elapsed_s <= duration:
            fraction = max(0.0, elapsed_s / duration)
            return start + (end - start) * (fraction ** 2 * (3 - 2 * fraction))
        elapsed_s -= duration
    return waypoints[-1]


def run_city(client, task, work, starts, origin, output, request_ue):
    config = task["native_relay"]
    names = task["roster"]
    anchor = task["target"]["center_ned_m"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "task_spec.json", task)

    def trace(label, rays):
        return request_ue(client, work, label, UE_TRACE, {"origin": origin, "rays": rays})["hits"]

    def route_trace(label, rays):
        hits = trace(label, rays)
        write_json(output / f"{label}.json", {"rays_ned_m": rays, "hits": hits})
        return hits

    retreat, blocker = candidate_retreat(starts, anchor, config["retreat_routes_ned_m"], task["criteria"], route_trace)
    write_json(output / "scene.json", {"registered_clock_point_ned_m": anchor, "native_blocking_surface_ned_m": blocker,
                                      "route_goal_ned_m": retreat[-1], "route_waypoints_ned_m": retreat})
    apply_collection_lighting(client, {"scene_id": task["scene_id"]})
    for name in names:
        client.enableApiControl(True, vehicle_name=name)
        yaw = task["phases"]["staging"][name]["yaw_deg"]
        rotation = air.euler_to_quaternion(0.0, 0.0, math.radians(yaw))
        client.simSetVehiclePose(air.Pose(air.Vector3r(), rotation), True, vehicle_name=name)
        if not client.armDisarm(True, vehicle_name=name):
            raise RuntimeError(f"Failed to arm {name}")
    capture = setup_cameras(client, task, starts)
    positions = {name: np.asarray(pos) for name, pos in starts.items()}
    waypoints = [positions[names[0]], *map(np.asarray, retreat)]
    durations = [max(3.0, math.dist(start, end) / 2.0) for start, end in zip(waypoints, waypoints[1:])]
    departure = math.inf

    def command(agents, now):
        for name in names:
            pos = np.asarray(agents[name]["position_world_ned_m"])
            vel = np.asarray(agents[name]["velocity_world_ned_mps"])
            goal = retreat_position(waypoints, durations, now - departure) if name == names[0] else positions[name]
            velocity = np.clip(2.8 * (goal - pos) - 0.25 * vel, -3.0, 3.0)
            yaw = math.degrees(math.atan2(anchor[1] - pos[1], anchor[0] - pos[0]))
            client.moveByVelocityAsync(*velocity.tolist(), STEP + 0.05,
                                       drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                       yaw_mode=air.YawMode(is_rate=False, yaw_or_rate=yaw), vehicle_name=name)
        client.simContinueForTime(STEP)

    settled = 0
    for _ in range(5 * HZ):
        _, agents, _ = read_observations(client, task, starts)
        if any(row["collision"] for row in agents.values()):
            raise RuntimeError("A City Sample relay aircraft collided during staging")
        ready = all(math.dist(positions[name], row["position_world_ned_m"]) <= task["criteria"]["start_pos_error_m"]
                    and math.hypot(*row["velocity_world_ned_mps"]) <= task["criteria"]["max_start_speed_mps"]
                    for name, row in agents.items())
        settled = settled + 1 if ready else 0
        if settled >= 3:
            break
        command(agents, 0.0)
    else:
        raise RuntimeError("City Sample clock relay aircraft failed to stabilize at their starts")
    scorer = RelayScorer(task)
    payload = {"registered_targets_ned_m": {"street_clock_surface": anchor}, "frames": []}
    writer = DemoVideoWriter(output / "demo_video.mp4", width=1920, height=1080, nominal_hz=HZ)
    zero = None
    try:
        for index in range(round(config["duration_s"] * HZ)):
            stamp, agents, _ = read_observations(client, task, starts)
            zero = stamp if zero is None else zero
            now = (stamp - zero) / 1e9
            images = read_images_bgr(capture, task, starts, agents, stamp)
            rays = {}
            for name, row in agents.items():
                eye = row["camera"]["position_world_ned_m"]
                rays[f"{name}_clock"] = ray_to_clock(eye, anchor)
                point = row["position_world_ned_m"]
                ground_ray = [point, [point[0], point[1], point[2] + 35.0], 0.0]
                rays[f"{name}_ground"] = ground_ray
            hits = trace("frame_trace", rays)
            for name, row in agents.items():
                camera = row["camera"]
                width, height = camera["size_px"]
                point = projection(anchor, camera["position_world_ned_m"], camera["quaternion_xyzw"],
                                   camera["hfov_deg"], width / height)
                hit = hits[f"{name}_clock"]
                point_ned = hit["point_ned_m"] if hit else None
                camera["landmark_visible"] = bool(point["in_frame"] and point_ned and math.dist(point_ned, anchor) < 0.8)
                camera["native_occlusion"] = bool(point["in_frame"] and point_ned and math.dist(point_ned, blocker) < 2.0)
                camera["native_view_trace"] = hit
                ground = hits[f"{name}_ground"]
                if ground is None:
                    raise RuntimeError(f"Missing floor measurement for {name} at {row['position_world_ned_m']}")
                row["ground_z_ned_m"] = ground["point_ned_m"][2]
            frame = {"frame": index, "t_s": now, "simulation_timestamp_ns": stamp, "agents": agents}
            payload["frames"].append(frame)
            scorer.observe(frame)
            canvas = np.zeros((1080, 1920, 3), np.uint8)
            canvas[:720, :1280] = cv2.resize(images["overview"], (1280, 720))
            for j, name in enumerate(names):
                canvas[j * 360:(j + 1) * 360, 1280:] = cv2.resize(images[name], (640, 360))
            writer.add_bgr(canvas, stamp, zero)
            if index == 0:
                for name, image in images.items():
                    cv2.imwrite(str(output / f"first_{name}.png"), image)
            if scorer.result()["success"] or not scorer.safe or not scorer.initial_visible or not scorer.coverage:
                break
            if scorer.best_overlap_s >= task["criteria"]["min_overlap_hold_s"] + 0.3:
                departure = min(departure, now)
            command(agents, now)
    finally:
        writer.close()
        write_json(output / "trajectory.json", payload)
        write_json(output / "metrics.json", scorer.result())
    if not scorer.result()["success"]:
        raise RuntimeError(f"City Sample clock relay failed; see {output / 'metrics.json'}")
