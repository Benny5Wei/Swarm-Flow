# Third-party source lock

These repositories are external baselines/references. SwarmCV owns only the adapters, evaluator, dataset contract and learning code under this repository.

| Role | Path | Commit |
|---|---|---|
| GCOPTER / MINCO Expert v1 kernel | `$SWARM_FLOW_ROOT/downloads/GCOPTER` | `e0444f6d47b84f972ced91746b05feb36ce1fd4f` |
| EGO-Swarm safety-navigation baseline | `$SWARM_FLOW_ROOT/downloads/ego-planner-swarm` | `92fe9f7227b2da819133eb8e0e8c7fc000f6ae20` |
| Swarm-Formation Expert v0 / robust v1.1 reference | `$SWARM_FLOW_ROOT/downloads/Swarm-Formation` | `967a4bdfae949e994691f8ffc87dbb0147cbebb7` |
| EGO-Planner-v2 system reference | `$SWARM_FLOW_ROOT/downloads/EGO-Planner-v2` | `9d85475ea7b9bf5c112cf7c3c3d0d3f9e96d9010` |
| Learning by Cheating reference | `$SWARM_FLOW_ROOT/downloads/LearningByCheating` | `4145d33f74c9a8f27061a0f94840f3e458ecc60e` |

## Compatibility decision

The host is Ubuntu 24.04 and currently has no native ROS installation. The ROS1/Catkin planners should first be run unchanged in an Ubuntu 20.04 + ROS Noetic container. UE5/Cosys-AirSim remains on the host; the bridge connects to its AirSim RPC server on port `41451`. Do not try to establish scientific results before reproducing each upstream baseline unchanged.
