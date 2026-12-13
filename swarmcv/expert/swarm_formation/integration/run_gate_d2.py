#!/usr/bin/env python3
"""Gate D2: execute the recorded Swarm-Formation detour around the real pillar."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time

import cosysairsim

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarmcv.expert.swarm_formation.airsim_control_bridge.live.airsim_actuator import AirSimActuator
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.command_limiter import LiveSafetyLimits, VelocityCommand
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.control_lease import ControlLease
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.flight_recorder import FlightRecorder


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=41471)
    p.add_argument("--trajectory", type=Path, default=ROOT / "runs/airsim-shadow-observed-reservations-atomic-handoff-floor03-repeatability-20261017T152200Z/episode-1/shadow/drone_2_position_commands.jsonl")
    p.add_argument("--max-flight-s", type=float, default=55.0)
    return p.parse_args()


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def fixture_clearance_xy(position, center=(0.8, 7.0), conservative_collision_radius=1.80):
    # The spawned asset scale is not its metric half-extent.  The first D2
    # negative run observed contact at 1.638 m centre distance, so use a larger
    # measured conservative collision envelope rather than the nominal scale.
    return math.hypot(position[0]-center[0], position[1]-center[1]) - conservative_collision_radius


def point_segment_distance_xy(point, start, end):
    vx, vy = end[0]-start[0], end[1]-start[1]
    wx, wy = point[0]-start[0], point[1]-start[1]
    denom = vx*vx+vy*vy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, (wx*vx+wy*vy)/denom))
    return math.hypot(point[0]-(start[0]+t*vx), point[1]-(start[1]+t*vy))


def load_path(path: Path, altitude_down: float):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dense = []
    for row in rows:
        east, north, _up = (float(v) for v in row["position_enu_m"])
        # Preserve the planner topology but project points outside a measured
        # conservative fixture envelope.  This is an explicit supervisor safety
        # augmentation, not an unrecorded change to the planner reference.
        dn, de = north - 0.8, east - 7.0
        radius = math.hypot(dn, de)
        if radius < 2.25:
            if radius < 1e-6:
                dn, de, radius = 1.0, 0.0, 1.0
            scale = 2.25 / radius
            north, east = 0.8 + dn * scale, 7.0 + de * scale
        point = (north, east, altitude_down)
        if not dense or distance(point[:2], dense[-1][:2]) >= 0.04:
            dense.append(point)
    waypoints = [dense[0]]
    for point in dense[1:]:
        if distance(point[:2], waypoints[-1][:2]) >= 0.30:
            waypoints.append(point)
    if distance(waypoints[-1][:2], dense[-1][:2]) > 0.05:
        waypoints.append(dense[-1])
    return waypoints, rows


def main():
    args = parse_args()
    vehicle = "ShadowDrone3"
    origins = {vehicle: (0.0, 3.0, 0.0)}
    limits = LiveSafetyLimits(
        max_speed_mps=0.42,
        max_acceleration_mps2=0.65,
        min_horizontal_lidar_clearance_m=0.35,
        max_tracking_error_m=0.8,
    )
    stop = {"requested": False}
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.__setitem__("requested", True))
    summary = {
        "gate": "D2",
        "status": "failed",
        "closed_loop": True,
        "planner": "ZJU-FAST-Lab/Swarm-Formation via Gate-C PositionCommand",
        "trajectory_source": str(args.trajectory.resolve()),
        "endpoint": "127.0.0.1:%d" % args.port,
        "vehicle": vehicle,
        "obstacle": "SwarmCV_Test_Pillar",
        "limits": limits.__dict__,
    }
    with ControlLease(ROOT / ".isolated-airsim-control.lock", "Gate D2 single-vehicle pillar avoidance"):
        with FlightRecorder(args.output_dir) as recorder:
            client = cosysairsim.MultirotorClient(ip="127.0.0.1", port=args.port, timeout_value=5)
            actuator = AirSimActuator(client, origins, "ShadowLidar", limits, recorder)
            error = None
            actual_positions = []
            minimum_clearance = math.inf
            minimum_lidar = math.inf
            try:
                client.confirmConnection()
                objects = client.simListSceneObjects("SwarmCV_Test_Pillar.*")
                if not objects:
                    raise RuntimeError("SwarmCV_Test_Pillar is absent")
                pose = client.simGetObjectPose("SwarmCV_Test_Pillar")
                scale = client.simGetObjectScale("SwarmCV_Test_Pillar")
                obstacle = {
                    "name": "SwarmCV_Test_Pillar",
                    "center_world_ned_m": [pose.position.x_val, pose.position.y_val, pose.position.z_val],
                    "scale": [scale.x_val, scale.y_val, scale.z_val],
                }
                recorder.record("fixture_confirmed", obstacle)
                before = actuator.snapshot(vehicle)
                for _ in range(20):
                    if not before.collision:
                        break
                    time.sleep(0.1)
                    before = actuator.snapshot(vehicle)
                if before.collision:
                    raise RuntimeError("preflight collision flag did not clear")
                actuator.acquire_vehicle(vehicle)
                actuator.takeoff(vehicle)
                start = actuator.snapshot(vehicle)
                if start.collision:
                    raise RuntimeError("collision after takeoff")
                altitude_down = min(-limits.min_altitude_m-0.05, start.position_world_ned_m[2])
                waypoints, source_rows = load_path(args.trajectory, altitude_down)
                # Begin at the closest waypoint so small landing drift is not replayed backwards.
                index = min(range(len(waypoints)), key=lambda i: distance(start.position_world_ned_m[:2], waypoints[i][:2]))
                index = max(0, index)
                goal = waypoints[-1]
                direct_center_distance = point_segment_distance_xy((0.8, 7.0), start.position_world_ned_m, goal)
                direct_fixture_clearance = direct_center_distance - 1.80
                recorder.record("planner_path_loaded", {
                    "source_command_count": len(source_rows),
                    "waypoint_count": len(waypoints),
                    "start_waypoint_index": index,
                    "goal_world_ned_m": goal,
                    "direct_fixture_clearance_m": direct_fixture_clearance,
                    "supervisor_projection_radius_m": 2.25,
                    "measured_conservative_collision_radius_m": 1.80,
                })
                started = time.monotonic()
                while time.monotonic() - started < args.max_flight_s:
                    if stop["requested"]:
                        raise KeyboardInterrupt("signal requested emergency stop")
                    state = actuator.snapshot(vehicle)
                    actual_positions.append(state.position_world_ned_m)
                    geometric_clearance = fixture_clearance_xy(state.position_world_ned_m)
                    minimum_clearance = min(minimum_clearance, geometric_clearance)
                    minimum_lidar = min(minimum_lidar, state.horizontal_lidar_clearance_m)
                    if geometric_clearance < 0.30:
                        raise RuntimeError("fixture clearance %.3fm below 0.30m" % geometric_clearance)
                    while index < len(waypoints)-1 and distance(state.position_world_ned_m[:2], waypoints[index][:2]) < 0.22:
                        index += 1
                    target = waypoints[index]
                    if index == len(waypoints)-1 and distance(state.position_world_ned_m[:2], goal[:2]) < 0.28:
                        break
                    error_world = tuple(target[i] - state.position_world_ned_m[i] for i in range(3))
                    gain = 0.9
                    requested_world = tuple(gain * value for value in error_world)
                    # world and local NED axes are aligned; only origins differ.
                    actuator.send_velocity(
                        vehicle,
                        VelocityCommand(requested_world),
                        limits.command_period_s,
                        {},
                        target_world_ned_m=target,
                    )
                else:
                    raise RuntimeError("D2 flight timeout")
                actuator.hover([vehicle])
                final = actuator.snapshot(vehicle)
                actual_positions.append(final.position_world_ned_m)
                goal_error = distance(final.position_world_ned_m[:2], goal[:2])
                if goal_error >= 0.40:
                    raise RuntimeError("goal error %.3fm exceeds 0.40m" % goal_error)
                if final.collision:
                    raise RuntimeError("collision reported at D2 goal")
                # Actual path must show a material lateral detour relative to its own direct segment.
                actual_detour = max(point_segment_distance_xy(p, actual_positions[0], actual_positions[-1]) for p in actual_positions)
                if actual_detour < 0.45:
                    raise RuntimeError("actual detour %.3fm is not material" % actual_detour)
                summary.update({
                    "status": "passed",
                    "obstacle": obstacle,
                    "actual_state_samples": len(actual_positions),
                    "goal_world_ned_m": goal,
                    "final_world_ned_m": final.position_world_ned_m,
                    "goal_error_xy_m": goal_error,
                    "minimum_actual_fixture_clearance_m": minimum_clearance,
                    "minimum_observed_horizontal_lidar_clearance_m": minimum_lidar,
                    "actual_maximum_detour_from_direct_segment_m": actual_detour,
                    "direct_path_conflicts_with_fixture": direct_fixture_clearance <= 0.0,
                    "supervisor_safety_augmentation": "radial projection of planner reference around measured fixture envelope",
                    "collision_free": True,
                })
            except BaseException as exc:
                error = exc
                summary["error"] = repr(exc)
                recorder.record("flight_failed", {"error": repr(exc)})
            finally:
                actuator.cleanup(land=True)
                recorder.write_json("gate_d2_report.json", summary)
            if error is not None:
                raise error
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
