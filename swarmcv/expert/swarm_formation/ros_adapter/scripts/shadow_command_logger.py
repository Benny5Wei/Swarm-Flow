#!/usr/bin/env python3
"""Append raw PositionCommand messages for read-only SwarmCV shadow evidence."""
import argparse
import json
import math
from pathlib import Path

import rospy
from quadrotor_msgs.msg import PositionCommand


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vehicle-id", required=True)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(rospy.myargv()[1:])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def callback(msg: PositionCommand) -> None:
        payload = {
            "record_type": "raw_ros_position_command_enu",
            "vehicle_id": args.vehicle_id,
            "received_ros_time_s": rospy.Time.now().to_sec(),
            "header_stamp_s": msg.header.stamp.to_sec(),
            "frame_id": msg.header.frame_id,
            "position_enu_m": [msg.position.x, msg.position.y, msg.position.z],
            "velocity_enu_mps": [msg.velocity.x, msg.velocity.y, msg.velocity.z],
            "acceleration_enu_mps2": [msg.acceleration.x, msg.acceleration.y, msg.acceleration.z],
            "yaw_enu_rad": msg.yaw,
            "trajectory_id": msg.trajectory_id,
            "trajectory_flag": msg.trajectory_flag,
        }
        values = payload["position_enu_m"] + payload["velocity_enu_mps"] + payload["acceleration_enu_mps2"] + [payload["yaw_enu_rad"]]
        payload["finite"] = all(math.isfinite(float(value)) for value in values)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            handle.flush()

    rospy.init_node("shadow_command_logger")
    rospy.Subscriber(args.topic, PositionCommand, callback, queue_size=100, tcp_nodelay=True)
    rospy.loginfo("Recording shadow-only %s to %s; no command forwarding is implemented", args.topic, output)
    rospy.spin()


if __name__ == "__main__":
    main()
