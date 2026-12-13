#!/usr/bin/env python3
"""In-container PolyTraj fan-out for the isolated three-drone shadow test.

There is deliberately no AirSim import or network connection in this node.
"""
import rospy
from traj_utils.msg import PolyTraj


def main() -> None:
    rospy.init_node("local_trajectory_relay")
    publisher = rospy.Publisher("/broadcast_traj_to_planner", PolyTraj, queue_size=100)
    rospy.Subscriber("/broadcast_traj_from_planner", PolyTraj, publisher.publish, queue_size=100, tcp_nodelay=True)
    rospy.loginfo("SwarmCV local trajectory relay started (planner-only; no AirSim command path)")
    rospy.spin()


if __name__ == "__main__":
    main()
