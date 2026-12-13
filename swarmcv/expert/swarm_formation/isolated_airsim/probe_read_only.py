#!/usr/bin/env python3
"""Probe only metadata/state/LiDAR/collision from the isolated AirSim RPC."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

EXPECTED_VEHICLES = ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")
EXPECTED_LIDAR = "ShadowLidar"


def vector(value: Any) -> List[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val)]


def quaternion(value: Any) -> List[float]:
    return [float(value.x_val), float(value.y_val), float(value.z_val), float(value.w_val)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=41471)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import cosysairsim

    client = cosysairsim.MultirotorClient(ip=args.ip, port=args.port, timeout_value=10)
    client.confirmConnection()
    settings = json.loads(client.getSettingsString())
    vehicles = sorted(client.listVehicles())
    configured_vehicles: Dict[str, Any] = settings.get("Vehicles", {})
    observations = {}
    errors = []

    if vehicles != sorted(EXPECTED_VEHICLES):
        errors.append("vehicle names do not match isolated settings")
    if int(settings.get("ApiServerPort", -1)) != args.port:
        errors.append("RPC port does not match isolated port")
    if settings.get("LocalHostIp") != "127.0.0.1":
        errors.append("isolated RPC is not configured for loopback")

    for name in EXPECTED_VEHICLES:
        vehicle_settings = configured_vehicles.get(name, {})
        sensor_settings = vehicle_settings.get("Sensors", {}).get(EXPECTED_LIDAR)
        if not sensor_settings or not sensor_settings.get("Enabled"):
            errors.append("missing enabled %s on %s" % (EXPECTED_LIDAR, name))
            continue
        state = client.getMultirotorState(vehicle_name=name)
        lidar = client.getLidarData(lidar_name=EXPECTED_LIDAR, vehicle_name=name)
        collision = client.simGetCollisionInfo(vehicle_name=name)
        point_count = len(lidar.point_cloud) // 3
        if len(lidar.point_cloud) % 3:
            errors.append("LiDAR point array is not XYZ-aligned for %s" % name)
        if point_count <= 0:
            errors.append("LiDAR returned no points for %s" % name)
        if int(getattr(state, "timestamp", 0)) <= 0 or int(getattr(lidar, "time_stamp", 0)) <= 0:
            errors.append("non-positive state/LiDAR timestamp for %s" % name)
        pose_position = vector(lidar.pose.position)
        pose_orientation = quaternion(lidar.pose.orientation)
        expected_pose = [
            float(sensor_settings.get("X", 0.0)),
            float(sensor_settings.get("Y", 0.0)),
            float(sensor_settings.get("Z", 0.0)),
        ]
        if any(abs(actual - expected) > 1e-4 for actual, expected in zip(pose_position, expected_pose)):
            errors.append("LiDAR pose mismatch for %s" % name)
        if not math.isclose(sum(value * value for value in pose_orientation), 1.0, rel_tol=1e-5, abs_tol=1e-5):
            errors.append("LiDAR pose quaternion is not normalized for %s" % name)
        position = state.kinematics_estimated.position
        gps = state.gps_location
        observations[name] = {
            "vehicle_local_ned_m": vector(position),
            "configured_common_world_origin_ned_m": [
                float(vehicle_settings.get("X", 0.0)),
                float(vehicle_settings.get("Y", 0.0)),
                float(vehicle_settings.get("Z", 0.0)),
            ],
            "state_timestamp_ns": int(getattr(state, "timestamp", 0)),
            "lidar_name": EXPECTED_LIDAR,
            "lidar_timestamp_ns": int(getattr(lidar, "time_stamp", 0)),
            "lidar_point_count": point_count,
            "lidar_pose_in_vehicle_ned": {
                "position_m": pose_position,
                "orientation_xyzw": pose_orientation,
            },
            "collision": {
                "has_collided": bool(collision.has_collided),
                "object_name": str(getattr(collision, "object_name", "")),
            },
            "gps": {
                "latitude": float(gps.latitude),
                "longitude": float(gps.longitude),
                "altitude": float(gps.altitude),
            },
        }

    result = {
        "status": "passed" if not errors else "failed",
        "read_only": True,
        "rpc_endpoint": "%s:%d" % (args.ip, args.port),
        "read_only_api_calls": [
            "confirmConnection",
            "getSettingsString",
            "listVehicles",
            "getMultirotorState",
            "getLidarData",
            "simGetCollisionInfo",
        ],
        "vehicle_names": vehicles,
        "lidar_name": EXPECTED_LIDAR,
        "coordinate_contract": {
            "airsim_global_geodetic_origin": settings.get("OriginGeopoint"),
            "planning_common_world_ned_origin": "Blocks PlayerStart / ShadowDrone2 configured spawn",
            "vehicle_state_from_rpc": "vehicle-local NED; host_reader adds configured per-vehicle X/Y/Z spawn offset",
            "lidar_points_from_rpc": "sensor-local NED (x forward, y right, z down)",
            "lidar_pose_from_rpc": "sensor pose in vehicle-local NED",
            "ros_output": "world ENU (x=east, y=north, z=up)",
        },
        "observations": observations,
        "errors": errors,
        "forwarded_to_airsim": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
