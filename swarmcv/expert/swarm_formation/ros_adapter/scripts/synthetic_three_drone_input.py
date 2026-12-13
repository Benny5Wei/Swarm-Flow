#!/usr/bin/env python3
"""Synthetic, in-container Gate-B input for planner-only validation.

Publishes ENU odometry plus an explicit world-frame point cloud, then sends one
formation goal.  ``--obstacle-mode none`` is the command-output baseline: it
publishes an *empty* cloud (rather than no cloud) so GridMap input freshness is
still exercised.  It never imports AirSim and never reaches the host network.
"""
import argparse
import json
import math
from pathlib import Path

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs import point_cloud2
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from quadrotor_msgs.msg import PositionCommand


SLOTS = {
    0: (-1.25, -0.7216878365, 0.5),
    1: (1.25, -0.7216878365, 0.5),
    2: (0.0, 1.4433756730, 0.5),
}


def make_cloud(stamp: rospy.Time, obstacle_mode: str, pillar_x: float, pillar_y: float) -> PointCloud2:
    # ``none`` deliberately remains an empty PointCloud2: no obstacle is
    # injected, but the planner still receives a fresh world-frame cloud.
    if obstacle_mode == "none":
        points = []
    elif obstacle_mode == "pillar":
        # A compact vertical post on the shared straight-line path of slots 0
        # and 1.  Its occupied footprint is intentionally only one map cell;
        # the planner's configured 0.5 m obstacle clearance must create the
        # lateral avoidance, while leaving generous space around the post.
        points = [(pillar_x, pillar_y, z) for z in [(0.20 + 0.10 * i) for i in range(7)]]
    elif obstacle_mode == "wall":
        # Deliberately difficult negative-control wall, retained for diagnosis.
        points = [(0.0, y, 0.5) for y in [(-4.0 + 0.25 * i) for i in range(33)]]
    else:  # argparse constrains the value; retain a defensive failure here.
        raise ValueError(f"unsupported obstacle mode: {obstacle_mode}")
    header = Header(stamp=stamp, frame_id="world")
    fields = [
        PointField("x", 0, PointField.FLOAT32, 1),
        PointField("y", 4, PointField.FLOAT32, 1),
        PointField("z", 8, PointField.FLOAT32, 1),
    ]
    return point_cloud2.create_cloud(header, fields, points)


def make_odom(drone_id: int, stamp: rospy.Time) -> Odometry:
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = "world"
    msg.child_frame_id = f"drone_{drone_id}"
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = SLOTS[drone_id]
    msg.pose.pose.orientation.w = 1.0
    return msg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/shadow/synthetic_position_commands.jsonl")
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--pillar-x", type=float, default=4.0, help="ENU x coordinate for pillar mode")
    parser.add_argument("--pillar-y", type=float, default=-0.7216878365, help="ENU y coordinate for pillar mode")
    parser.add_argument(
        "--obstacle-start-delay", type=float, default=0.0,
        help="seconds to publish empty clouds before enabling the requested obstacle",
    )
    parser.add_argument(
        "--obstacle-mode",
        choices=("none", "pillar", "wall"),
        default="wall",
        help="point-cloud scenario; use none for the required command-output baseline",
    )
    args = parser.parse_args(rospy.myargv()[1:])

    rospy.init_node("synthetic_three_drone_input")
    odom_pubs = [rospy.Publisher(f"/swarmcv/drone_{i}/odom", Odometry, queue_size=10) for i in range(3)]
    cloud_pubs = [rospy.Publisher(f"/swarmcv/drone_{i}/cloud", PointCloud2, queue_size=10) for i in range(3)]
    goal_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1, latch=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def command_callback(msg: PositionCommand, vehicle_id: int) -> None:
        payload = {
            "vehicle_id": vehicle_id,
            "received_time_s": rospy.Time.now().to_sec(),
            "header_stamp_s": msg.header.stamp.to_sec(),
            "frame_id": msg.header.frame_id,
            "position_enu_m": [msg.position.x, msg.position.y, msg.position.z],
            "velocity_enu_mps": [msg.velocity.x, msg.velocity.y, msg.velocity.z],
            "acceleration_enu_mps2": [msg.acceleration.x, msg.acceleration.y, msg.acceleration.z],
            "yaw_enu_rad": msg.yaw,
            "trajectory_id": msg.trajectory_id,
            "trajectory_flag": msg.trajectory_flag,
        }
        payload["finite"] = all(math.isfinite(float(v)) for v in payload["position_enu_m"] + payload["velocity_enu_mps"] + payload["acceleration_enu_mps2"] + [payload["yaw_enu_rad"]])
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    for i in range(3):
        rospy.Subscriber(f"/drone_{i}_planning/pos_cmd", PositionCommand, command_callback, callback_args=i, queue_size=100)

    rate = rospy.Rate(20.0)
    scenario_path = output.parent / "synthetic_scenario.json"
    scenario_path.write_text(json.dumps({
        "mode": args.obstacle_mode,
        "pillar_center_enu_m": [args.pillar_x, args.pillar_y, 0.5],
        "goal_center_enu_m": [12.0, 0.0, 0.5],
        "vehicle_start_enu_m": {str(i): list(SLOTS[i]) for i in range(3)},
        "obstacle_start_delay_s": args.obstacle_start_delay,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    start = rospy.Time.now()
    goal_sent = False
    while not rospy.is_shutdown() and (rospy.Time.now() - start).to_sec() < args.duration:
        now = rospy.Time.now()
        elapsed_s = (now - start).to_sec()
        effective_mode = args.obstacle_mode if elapsed_s >= args.obstacle_start_delay else "none"
        cloud = make_cloud(now, effective_mode, args.pillar_x, args.pillar_y)
        for i in range(3):
            odom_pubs[i].publish(make_odom(i, now))
            cloud_pubs[i].publish(cloud)
        if not goal_sent and (now - start).to_sec() > 2.0:
            goal = PoseStamped()
            goal.header.stamp = now
            goal.header.frame_id = "world"
            goal.pose.position.x = 12.0
            goal.pose.position.y = 0.0
            goal.pose.position.z = 0.5
            goal.pose.orientation.w = 1.0
            goal_pub.publish(goal)
            goal_sent = True
            rospy.loginfo("Published triangle formation central goal at ENU (12, 0, 0.5)")
        rate.sleep()
    rospy.loginfo(
        "Synthetic planner-only input finished; obstacle_mode=%s output=%s",
        args.obstacle_mode,
        output,
    )


if __name__ == "__main__":
    main()
