"""Record native City Sample bridge takeover with a real AirSim motor loss."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import cv2
import cosysairsim as air
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cofly_l2_6_hold_and_orbit.city_scene import CityFleet, owned_city, probe_site
from cofly_l2_7_dropout_takeover.city_binding import BridgeBinding, load_task
from cofly_l2_7_dropout_takeover.bridge_video import BridgeVideo
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.controller import (
    HZ, STEP, TOTAL_MOTION_S, T_GATE_APPROACH, T_GATE_HOLD, T_INIT_HOLD, T_RECONFIG,
)
from cofly_l2_7_dropout_takeover.variants.s3_industrial_plant.evaluator import NAMES, projection, yaw_degrees, yaw_quat


SUPPORT_CAMERAS = {"Drone2": "Beacon_Right", "Drone3": "Beacon_Left"}
SUPPORT_RAY_EXTENSION_M = 0.45
LANDING_RADIUS_M = 0.82
PRE_DROP_POSITION_M = 0.22
PRE_DROP_SPEED_MPS = 0.18
MAX_PRE_DROP_SETTLE_S = 6.0
MAX_FINAL_SETTLE_S = 4.0


def fitted_camera(binding, name, t):
    point, yaw = binding.pose(name, t)
    task = binding.task
    drop = task["dropout"]["t_drop_s"]
    label = SUPPORT_CAMERAS.get(name)
    if label and T_INIT_HOLD + 1.0 <= t <= drop + T_RECONFIG + T_GATE_APPROACH + T_GATE_HOLD:
        anchor = binding.world(task["landmarks"][label]["world_ned_m"])
        dx, dy, dz = anchor - point
        target_yaw = math.degrees(math.atan2(dy, dx))
        pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
    else:
        target_yaw = yaw
        pitch = task["camera_mount"]["pitch_deg"]
    return point, yaw, target_yaw, pitch


def probe_support_views(binding):
    task = binding.task
    hfov = task["camera_mount"]["hfov_deg"]
    drop = task["dropout"]["t_drop_s"]
    start_views = {}
    inspections = {}
    for label in SUPPORT_CAMERAS.values():
        anchors = [binding.world(point) for point in task["landmarks"][label]["anchor_samples_ned_m"]]
        start_views[label] = []
        inspections[label] = []
        for name in NAMES:
            for elapsed in (0.0, drop - 0.6, drop + T_RECONFIG, drop + T_RECONFIG + T_GATE_APPROACH):
                if name == task["dropout"]["nominal_agent"] and elapsed >= drop:
                    continue
                point, heading, view_yaw, pitch = fitted_camera(binding, name, elapsed)
                rad = math.radians(heading)
                eye = point + 0.46 * np.array([math.cos(rad), math.sin(rad), 0.0])
                quaternion = yaw_quat(view_yaw, pitch)
                distance = math.dist(point[:2], anchors[1][:2])
                if elapsed and not (task["criteria"]["beacon_min_clearance_m"] <= distance
                                    <= task["criteria"]["beacon_inspect_radius_m"]):
                    continue
                views = start_views[label] if elapsed == 0.0 else inspections[label]
                for target in anchors:
                    frame = projection(target, eye, quaternion, hfov)
                    if frame["in_frame"] and 0.025 <= frame["u"] <= 0.975 and 0.025 <= frame["v"] <= 0.975:
                        direction = target - eye
                        endpoint = target + SUPPORT_RAY_EXTENSION_M * direction / np.linalg.norm(direction)
                        views.append([eye.tolist(), endpoint.tolist()])
    return start_views, inspections


def probe_bridge(client, work, origin, binding):
    spec = binding.task
    drop = spec["dropout"]
    criteria = spec["criteria"]
    paths = {
        name: [binding.pose(name, t)[0].tolist() for t in np.linspace(0.0, drop["t_drop_s"] if name == drop["nominal_agent"] else TOTAL_MOTION_S, 101)]
        for name in NAMES
    }
    gate = spec["site"]["gate"]
    x, y, z = gate["center_ned_m"]
    lanes = [x, x - 2.2, x + 2.2]
    gate_rays = [[binding.world([lane, y - 8.0, z]).tolist(), binding.world([lane, y + 8.0, z]).tolist()]
                 for lane in lanes]
    roof_rays = [[binding.world([lane, row, z]).tolist(), binding.world([lane, row, z - 8.0]).tolist()]
                 for lane in lanes for row in gate["throat_y_range_ned_m"]]
    goals = [path[-1] for name, path in paths.items() if name != drop["nominal_agent"]]
    exit_rays = [[point, [point[0], point[1], point[2] - 10.0]] for point in goals]
    points = {tuple(round(v, 3) for v in point) for path in paths.values() for point in path}
    floor_rays = [[point, [point[0], point[1], point[2] + criteria["max_agl_m"] + 1.0]] for point in sorted(points)]
    start_views, inspections = probe_support_views(binding)
    failed = binding.pose(drop["nominal_agent"], drop["t_drop_s"])[0].tolist()
    offsets = [(0.0, 0.0)]
    offsets.extend((r * math.cos(k * math.pi / 4.0), r * math.sin(k * math.pi / 4.0))
                   for r in (LANDING_RADIUS_M / 2.0, LANDING_RADIUS_M) for k in range(8))
    fall_rays = [[[failed[0] + dx, failed[1] + dy, failed[2]],
                  [failed[0] + dx, failed[1] + dy, failed[2] + criteria["max_agl_m"] + 1.0]] for dx, dy in offsets]
    rays = {"open_throat": gate_rays, "roof": roof_rays, "exit_sky": exit_rays, "route_floor": floor_rays,
            "failure_ground": fall_rays}
    rays.update((f"initial_{label}", views) for label, views in start_views.items())
    rays.update((f"inspect_{label}", views) for label, views in inspections.items())
    visibility = probe_site(client, work, origin, paths, rays)
    support_views = {}
    for label in SUPPORT_CAMERAS.values():
        for phase in ("initial", "inspect"):
            key = f"{phase}_{label}"
            count = sum(hit is not None and abs(math.dist(*ray) * (1.0 - hit["fraction"])
                                                - SUPPORT_RAY_EXTENSION_M) <= 1.5
                        for ray, hit in zip(rays[key], visibility[key]))
            if not count:
                raise RuntimeError(f"Could not see native bridge support {label} during {phase}")
            support_views[key] = count
    if any(visibility["open_throat"]):
        raise RuntimeError(f"Bridge opening obstructed: {visibility['open_throat']}")
    if any(hit is None or 8.0 * hit["fraction"] < criteria["gate_ceiling_margin_m"] for hit in visibility["roof"]):
        raise RuntimeError("No native overhead deck with sufficient clearance across all three gate lanes")
    roof_clearance = min(8.0 * hit["fraction"] for hit in visibility["roof"])
    gate["ceiling_z_ned_m"] = z - roof_clearance
    ground_clearances = []
    for ray, hit in zip(floor_rays, visibility["route_floor"]):
        clearance = None if hit is None else math.dist(*ray) * hit["fraction"]
        if clearance is None or not criteria["min_agl_m"] <= clearance <= criteria["max_agl_m"]:
            raise RuntimeError(f"Insufficient measured ground clearance along the route at {ray[0]}")
        ground_clearances.append(clearance)
    landing_hits = visibility["failure_ground"]
    if any(hit is None for hit in landing_hits) or len({hit["object"] for hit in landing_hits}) != 1:
        raise RuntimeError("Could not verify one continuous native surface under the failure footprint")
    landing_floors = [a[2] + math.dist(a, b) * hit["fraction"] for (a, b), hit in zip(fall_rays, landing_hits)]
    if (max(landing_floors) - min(landing_floors) > 0.16
            or min(landing_floors) - failed[2] < criteria["dropout_exit_vertical_margin_m"] + 0.75):
        raise RuntimeError(f"Failure footprint is uneven or too high at {failed}: {landing_floors}")
    floor_z = landing_floors[0]
    floor = landing_hits[0]
    spec["site"]["ground_z_ned_m"] = floor_z - binding.offset[2]
    spec["city_binding"]["verified_geometry"] = {
        "support_view_rays": support_views,
        "bridge_ceiling_clearance_m": roof_clearance,
        "route_height_range_agl_m": [min(ground_clearances), max(ground_clearances)],
        "downstream_goal_positions_ned_m": goals,
        "downstream_overhead_hits": visibility["exit_sky"],
        "failure_landing": {"center_world_xy_m": failed[:2], "radius_m": LANDING_RADIUS_M,
                            "floor_z_ned_m": floor_z, "floor_z_range_ned_m": [min(landing_floors), max(landing_floors)]},
    }
    return [floor["actor"], floor["object"]]


def choose_bridge(client, work, origin, task):
    for index, placement in enumerate(task["city_binding"]["placements"]):
        candidate = deepcopy(task)
        geom = candidate["city_binding"]
        shift = np.asarray(placement["gate_center_world_ned_m"]) - geom["gate_center_world_ned_m"]
        geom["gate_center_world_ned_m"] = placement["gate_center_world_ned_m"]
        geom["heading_deg"] = placement.get("heading_deg", geom["heading_deg"])
        view = candidate["overview_camera"]
        for key in ("eye_ned_m","look_at_ned_m"):
            view[key] = (np.asarray(view[key]) + shift).tolist()
        binding = BridgeBinding(candidate)
        probe_work = work / f"bridge-candidate-{index:02d}"
        probe_work.mkdir()
        for label, points in placement["supports_world_ned_m"].items():
            support = candidate["landmarks"][label]
            support["world_ned_m"] = binding.local(points[1]).tolist()
            support["anchor_samples_ned_m"] = [binding.local(point).tolist() for point in points]
        try:
            ground = probe_bridge(client, probe_work, origin, binding)
        except RuntimeError as error:
            print(f"Rejected native bridge placement {index}: {error}", flush=True)
            continue
        candidate["initial_state"]["spawn_positions_ned_m"] = {n: binding.pose(n, 0)[0].tolist() for n in NAMES}
        candidate["initial_state"]["heading_degrees"] = geom["heading_deg"]
        return binding, ground
    raise RuntimeError("No sampled bridge approach, throat and landing site clears native geometry")


def bridge_velocity(error, velocity, feedforward):
    """Damp the SimpleFlight tracking response in the measured bridge corridor."""
    command = 0.90 * feedforward + np.array([1.65, 1.65, 1.50]) * error
    command += np.array([1.30, 1.30, 1.40]) * (feedforward - velocity)
    speed = math.hypot(*command)
    return command * (7.5 / speed) if speed > 7.5 else command


def command_bridge(client, binding, agents, planned_t, next_t, failed):
    for name, row in agents.items():
        if name == failed:
            continue
        target, yaw = binding.pose(name, planned_t)
        next_target, _ = binding.pose(name, next_t)
        velocity = bridge_velocity(target - row["position_world_ned_m"], np.asarray(row["velocity_world_ned_mps"]),
                                   (next_target - target) / STEP)
        client.moveByVelocityAsync(*velocity.tolist(), 0.4, drivetrain=air.DrivetrainType.MaxDegreeOfFreedom,
                                   yaw_mode=air.YawMode(False, yaw), vehicle_name=name)
    client.simContinueForTime(STEP)


def settled_at(agents, binding, at, names, position_limit, speed_limit):
    return all(not agents[name]["collision"]
               and math.dist(agents[name]["position_world_ned_m"], binding.pose(name, at)[0]) <= position_limit
               and math.hypot(*agents[name]["velocity_world_ned_mps"]) <= speed_limit
               for name in names)


def record(client, binding, out, ground_actor, origins):
    spec = binding.task
    drop = spec["dropout"]
    for n in NAMES:
        pose,yaw = binding.pose(n,0)
        p = air.Vector3r(*(pose-origins[n]))
        q = air.euler_to_quaternion(0.0,0.0,math.radians(yaw))
        client.simSetVehiclePose(air.Pose(p,q),False,vehicle_name=n)
    fleet = CityFleet(client,origins,spec["overview_camera"],spec["camera_mount"]["pitch_deg"],spec["camera_mount"]["hfov_deg"])
    stable = 0
    for _ in range(5 * HZ):
        _, agents = fleet.observations()
        ready = settled_at(agents, binding, 0.0, NAMES, spec["criteria"]["start_slot_error_m"], spec["criteria"]["start_speed_mps"])
        stable = stable + 1 if ready else 0
        if stable >= 3:
            break
        command_bridge(client, binding, agents, 0.0, 0.0, None)
    else:
        raise RuntimeError("City Sample bridge formation did not stabilize at its surveyed start points")
    writer = cv2.VideoWriter(str(out / "demo_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), HZ, (1920, 1080))
    if not writer.isOpened():
        raise RuntimeError("Could not create demo video")
    video = BridgeVideo(binding)
    frames = []
    failed = None
    camera_angles = {}
    plan_frame = 0
    drop_frame = round(drop["t_drop_s"] * HZ)
    last_plan_frame = round(TOTAL_MOTION_S * HZ)
    pre_drop_settled = pre_drop_wait = 0
    final_since = final_began = None
    try:
        for index in range(last_plan_frame + round((MAX_PRE_DROP_SETTLE_S + MAX_FINAL_SETTLE_S) * HZ) + 1):
            planned_t = plan_frame * STEP
            stamp, agents = fleet.observations(failed)
            at_drop = failed is None and plan_frame == drop_frame
            if at_drop:
                stable = settled_at(agents, binding, planned_t, NAMES, PRE_DROP_POSITION_M, PRE_DROP_SPEED_MPS)
                pre_drop_settled = pre_drop_settled + 1 if stable else 0
                pre_drop_wait += 1
            inject = at_drop and pre_drop_settled >= 3
            if inject:
                failed = drop["nominal_agent"]
                client.moveByMotorPWMsAsync(0.0, 0.0, 0.0, 0.0, TOTAL_MOTION_S + MAX_PRE_DROP_SETTLE_S + MAX_FINAL_SETTLE_S,
                                            vehicle_name=failed)
                agents[failed]["camera_lost"] = True
            if not frames:
                start_ns = stamp
            t_s = (stamp - start_ns) / 1e9
            frame = {"frame": index, "simulation_timestamp_ns": stamp, "t_s": t_s, "agents": agents}
            if inject:
                frame["dropout_event"] = {
                    "event_type": "logical_node_dropout", "mechanism": "simulator_power_loss",
                    "agent": failed, "frame": index, "t_s": t_s, "simulation_timestamp_ns": stamp,
                }
            if failed is not None and agents[failed]["collision"]:
                contact = client.simGetCollisionInfo(vehicle_name=failed)
                point = contact.impact_point
                normal = contact.normal
                agents[failed]["ground_contact_readback"] = {
                    "world_point_ned_m": (np.asarray(origins[failed]) + [point.x_val, point.y_val, point.z_val]).tolist(),
                    "normal_ned": [normal.x_val, normal.y_val, normal.z_val],
                }
            for name in SUPPORT_CAMERAS:
                _, _, view_yaw, pitch = fitted_camera(binding, name, planned_t)
                body_yaw = yaw_degrees(agents[name]["quaternion_xyzw"])
                azimuth = (view_yaw - body_yaw + 180.0) % 360.0 - 180.0
                angles = (round(pitch, 1), round(azimuth, 1))
                if angles != camera_angles.get(name):
                    rotation = air.euler_to_quaternion(0.0, math.radians(angles[0]), math.radians(angles[1]))
                    client.simSetCameraPose("0", air.Pose(air.Vector3r(), rotation), vehicle_name=name)
                    camera_angles[name] = angles
            images = fleet.images(stamp, agents, failed)
            if index == 0:
                for name, image in images.items():
                    cv2.imwrite(str(out / f"first_{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            canvas = video.render(frame, images)
            writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            frames.append(frame)
            if at_drop and not inject and pre_drop_wait > round(MAX_PRE_DROP_SETTLE_S * HZ):
                raise RuntimeError("Aircraft did not settle above the surveyed failure footprint before power loss")
            if plan_frame == last_plan_frame:
                survivors = tuple(name for name in NAMES if name != failed)
                stable = settled_at(agents, binding, planned_t, survivors, 0.35, spec["criteria"]["goal_hold_max_speed_mps"])
                final_began = stamp if final_began is None else final_began
                final_since = (stamp if final_since is None else final_since) if stable else None
                if final_since is not None and (stamp - final_since) / 1e9 >= spec["criteria"]["joint_hold_s"]:
                    break
                if (stamp - final_began) / 1e9 >= MAX_FINAL_SETTLE_S:
                    break
            next_plan_frame = plan_frame if at_drop and not inject else min(plan_frame + 1, last_plan_frame)
            command_bridge(client, binding, agents, planned_t, next_plan_frame * STEP, failed)
            plan_frame = next_plan_frame
    finally:
        writer.release()
        trajectory = {"failure_ground_actor": ground_actor, "frames": frames}
        (out / "trajectory.json").write_text(json.dumps(trajectory, ensure_ascii=False, indent=2))
    return trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=HERE / "task_spec.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=41591)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=2400.0)
    parser.add_argument("--survey-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    task = load_task(args.spec)
    binding = BridgeBinding(task)
    starts = {n: binding.pose(n, 0)[0].tolist() for n in NAMES}
    gate = task["city_binding"]
    with owned_city(args.work_dir, NAMES, starts, gate["heading_deg"], gate["gate_center_world_ned_m"],
                    args.port, args.graphics_adapter, args.startup_timeout) as (client, origin):
        binding, ground = choose_bridge(client, args.work_dir, origin, task)
        task = binding.task
        (args.output_dir / "task_spec.json").write_text(json.dumps(task, ensure_ascii=False, indent=2))
        if args.survey_only:
            return
        trajectory = record(client, binding, args.output_dir, ground, starts)
    metrics = binding.evaluate(trajectory)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps(metrics, ensure_ascii=False))
    sys.exit(0 if metrics["success"] else 1)


if __name__ == "__main__":
    main()
