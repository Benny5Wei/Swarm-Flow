#!/usr/bin/env python3
"""Receive read-only shadow observations and publish planner ROS inputs.

This process has no AirSim dependency and no command output socket.  Its only
network primitive is a client connection to the configured Unix domain socket.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Dict, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from protocol import ProtocolError, SOURCE_AIRSIM, ShadowFrame, iter_socket_frames


def parse_vehicle_map(values) -> Dict[str, int]:
    result = {}
    indexes = set()
    for value in values:
        try:
            vehicle_id, index_text = value.rsplit(":", 1)
            index = int(index_text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("vehicle map must use NAME:INDEX") from exc
        vehicle_id = vehicle_id.strip()
        if not vehicle_id or index < 0 or vehicle_id in result or index in indexes:
            raise argparse.ArgumentTypeError("vehicle map IDs and indexes must be unique and non-negative")
        result[vehicle_id] = index
        indexes.add(index)
    return result


def append_audit(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()


def connect_with_retry(path: str, timeout_s: float) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while True:
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.connect(path)
            return connection
        except (FileNotFoundError, ConnectionRefusedError):
            connection.close()
            if time.monotonic() >= deadline:
                raise RuntimeError("timed out waiting for Unix socket: %s" % path)
            time.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--vehicle-map", nargs="+", required=True, metavar="NAME:INDEX")
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--connect-timeout", type=float, default=15.0)
    parser.add_argument("--max-live-age", type=float, default=0.5, help="wall-clock age limit for live AirSim frames")
    args = parser.parse_args()
    vehicle_map = parse_vehicle_map(args.vehicle_map)

    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs import point_cloud2
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header

    rospy.init_node("airsim_shadow_receiver")
    odom_publishers = {
        vehicle_id: rospy.Publisher("/swarmcv/drone_%d/odom" % index, Odometry, queue_size=10)
        for vehicle_id, index in vehicle_map.items()
    }
    cloud_publishers = {
        vehicle_id: rospy.Publisher("/swarmcv/drone_%d/cloud" % index, PointCloud2, queue_size=2)
        for vehicle_id, index in vehicle_map.items()
    }

    previous_sequence = -1
    connection = connect_with_retry(args.socket, args.connect_timeout)
    try:
        for frame in iter_socket_frames(connection):
            if rospy.is_shutdown():
                break
            if frame.sequence <= previous_sequence:
                raise ProtocolError("non-monotonic sequence")
            previous_sequence = frame.sequence
            unknown = sorted(set(vehicle.vehicle_id for vehicle in frame.vehicles) - set(vehicle_map))
            missing = sorted(set(vehicle_map) - set(vehicle.vehicle_id for vehicle in frame.vehicles))
            if unknown or missing:
                raise ProtocolError("vehicle mapping mismatch unknown=%r missing=%r" % (unknown, missing))
            wall_age_s = (time.time_ns() - frame.host_timestamp_ns) / 1e9
            if frame.source == SOURCE_AIRSIM and (wall_age_s < -0.1 or wall_age_s > args.max_live_age):
                raise ProtocolError("live frame age outside bounds: %.6f s" % wall_age_s)

            stamp = rospy.Time.now()
            point_counts = {}
            collision_state = {}
            for vehicle in frame.vehicles:
                odom = Odometry()
                odom.header.stamp = stamp
                odom.header.frame_id = "world_enu"
                odom.child_frame_id = "%s/base_link" % vehicle.vehicle_id
                odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = vehicle.position_enu_m
                half_yaw = vehicle.yaw_enu_rad * 0.5
                odom.pose.pose.orientation.z = math.sin(half_yaw)
                odom.pose.pose.orientation.w = math.cos(half_yaw)
                odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = vehicle.velocity_enu_mps
                odom_publishers[vehicle.vehicle_id].publish(odom)

                header = Header(stamp=stamp, frame_id="world_enu")
                cloud = point_cloud2.create_cloud_xyz32(header, vehicle.point_cloud_enu_m)
                cloud_publishers[vehicle.vehicle_id].publish(cloud)
                point_counts[vehicle.vehicle_id] = len(vehicle.point_cloud_enu_m)
                collision_state[vehicle.vehicle_id] = vehicle.collision.has_collided

            append_audit(args.audit, {
                "record_type": "shadow_bridge_ros_publish",
                "schema_version": frame.schema_version,
                "sequence": frame.sequence,
                "source": frame.source,
                "received_wall_time_ns": time.time_ns(),
                "vehicle_ids": sorted(vehicle_map),
                "point_count_by_vehicle": point_counts,
                "airsim_timestamp_ns_by_vehicle": {vehicle.vehicle_id: vehicle.airsim_timestamp_ns for vehicle in frame.vehicles},
                "lidar_timestamp_ns_by_vehicle": {vehicle.vehicle_id: vehicle.lidar_timestamp_ns for vehicle in frame.vehicles},
                "sensor_timestamp_skew_ns_by_vehicle": {
                    vehicle.vehicle_id: vehicle.lidar_timestamp_ns - vehicle.airsim_timestamp_ns
                    for vehicle in frame.vehicles
                },
                "collision_by_vehicle": collision_state,
                "published_topics": {
                    vehicle_id: ["/swarmcv/drone_%d/odom" % index, "/swarmcv/drone_%d/cloud" % index]
                    for vehicle_id, index in vehicle_map.items()
                },
                "forwarded_to_airsim": False,
            })
    finally:
        connection.close()


if __name__ == "__main__":
    main()
