cmake_minimum_required(VERSION 3.0.2)
project(swarmcv_swarm_formation_adapter)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  quadrotor_msgs
  rospy
  sensor_msgs
  std_msgs
  traj_utils
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/live_shadow_readiness_probe.py
  scripts/local_trajectory_relay.py
  scripts/shadow_command_logger.py
  scripts/staged_formation_goal_publisher.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config docs
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
