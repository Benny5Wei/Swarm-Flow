# Three-drone external-input ROS adapter (Gate B)

This Catkin package belongs to SwarmCV. It is not copied into or committed to
`downloads/Swarm-Formation`.

`three_drone_external.launch` launches exactly three planner/traj-server pairs:

- consumes `/swarmcv/drone_{0,1,2}/odom` (`nav_msgs/Odometry`, ENU);
- consumes `/swarmcv/drone_{0,1,2}/cloud` (`sensor_msgs/PointCloud2`, ENU);
- consumes a central formation goal on `/move_base_simple/goal`;
- relays planner trajectories locally within the ROS container;
- records `/drone_{0,1,2}_planning/pos_cmd` to JSONL only.

It deliberately has **no** fake simulator include, AirSim RPC dependency,
AirSim command publisher, host networking flag, or automatic connection to the
existing collection service. The host-side NED/ENU conversion and fuller audit
contract are in `swarmcv.expert.swarm_formation`.

The launch requires the project-owned triangle patch and integration image. It
must not be run against the currently active CitySample collection process.
