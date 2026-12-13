#!/usr/bin/env python3
"""Wait until all real shadow ROS inputs and planner occupancy maps are live.

This probe subscribes only.  It has no AirSim dependency, creates no command
publisher, and is used before Gate-C goals are released to the planners.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time


def write_result(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--min-odom", type=int, default=3)
    parser.add_argument("--min-cloud", type=int, default=3)
    parser.add_argument("--min-map", type=int, default=1)
    args = parser.parse_args()
    if args.timeout <= 0 or min(args.min_odom, args.min_cloud, args.min_map) <= 0:
        raise SystemExit("timeout and minimum message counts must be positive")

    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2

    rospy.init_node("live_shadow_readiness_probe", anonymous=True)
    counts = {
        str(index): {"odom": 0, "cloud": 0, "occupancy_inflate": 0}
        for index in range(3)
    }
    last_points = {
        str(index): {"cloud": 0, "occupancy_inflate": 0}
        for index in range(3)
    }
    frame_ids = {
        str(index): {"odom": "", "cloud": "", "occupancy_inflate": ""}
        for index in range(3)
    }
    invalid_odom = {str(index): 0 for index in range(3)}

    def odom_callback(message, index):
        key = str(index)
        values = (
            message.pose.pose.position.x,
            message.pose.pose.position.y,
            message.pose.pose.position.z,
            message.twist.twist.linear.x,
            message.twist.twist.linear.y,
            message.twist.twist.linear.z,
        )
        if all(math.isfinite(value) for value in values):
            counts[key]["odom"] += 1
        else:
            invalid_odom[key] += 1
        frame_ids[key]["odom"] = message.header.frame_id

    def cloud_callback(message, callback_data):
        index, kind = callback_data
        key = str(index)
        points = int(message.width) * int(message.height)
        if points > 0:
            counts[key][kind] += 1
        last_points[key][kind] = points
        frame_ids[key][kind] = message.header.frame_id

    subscribers = []
    for index in range(3):
        subscribers.append(rospy.Subscriber(
            "/swarmcv/drone_%d/odom" % index,
            Odometry,
            odom_callback,
            callback_args=index,
            queue_size=10,
        ))
        subscribers.append(rospy.Subscriber(
            "/swarmcv/drone_%d/cloud" % index,
            PointCloud2,
            cloud_callback,
            callback_args=(index, "cloud"),
            queue_size=5,
        ))
        subscribers.append(rospy.Subscriber(
            "/drone_%d_ego_planner_node/grid_map/occupancy_inflate" % index,
            PointCloud2,
            cloud_callback,
            callback_args=(index, "occupancy_inflate"),
            queue_size=5,
        ))

    started = time.monotonic()
    rate = rospy.Rate(50)
    status = "timeout"
    while not rospy.is_shutdown() and time.monotonic() - started < args.timeout:
        ready = all(
            counts[str(index)]["odom"] >= args.min_odom
            and counts[str(index)]["cloud"] >= args.min_cloud
            and counts[str(index)]["occupancy_inflate"] >= args.min_map
            and invalid_odom[str(index)] == 0
            for index in range(3)
        )
        if ready:
            status = "passed"
            break
        rate.sleep()

    result = {
        "status": status,
        "elapsed_s": time.monotonic() - started,
        "requirements": {
            "minimum_odom_messages_per_drone": args.min_odom,
            "minimum_cloud_messages_per_drone": args.min_cloud,
            "minimum_nonempty_occupancy_messages_per_drone": args.min_map,
        },
        "counts_by_drone": counts,
        "last_point_count_by_drone": last_points,
        "frame_ids_by_drone": frame_ids,
        "invalid_odom_count_by_drone": invalid_odom,
        "read_only": True,
        "airsim_dependency": False,
        "command_publishers": False,
    }
    write_result(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
