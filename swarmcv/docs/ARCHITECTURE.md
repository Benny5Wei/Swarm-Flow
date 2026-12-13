# 系统架构与信息边界

## 当前实现：Phase 0–1

```text
Blocks / SoulCity (UE5 + Cosys-AirSim)
          │ AirSim RPC: state, image, IMU, collision
          ▼
  SwarmCV AirSim runner
          ├── static four-vehicle preflight
          ├── snapshot-consistent logger
          ├── reference waypoint smoke controller
          └── episode manifest writer
          ▼
 independent evaluator
          ├── collision and obstacle clearance
          ├── pairwise separation
          ├── formation RMSE
          ├── speed / acceleration / jerk
          └── hard-gated success result
```

`reference_waypoint_smoke` 的作用仅是验证 AirSim、执行器、日志和 evaluator。论文中不得将它报告为 Swarm-Formation、EGO-Swarm 或 Proposed 方法。

## 后续 Expert 接入

```text
UE5 / Cosys-AirSim on host (Ubuntu 24.04)
      │ 127.0.0.1:41451
      ▼
AirSim bridge
      │ NED <-> ENU conversion, timestamps, namespaces
      ▼
ROS Noetic container (Ubuntu 20.04)
      ├── Swarm-Formation Expert v0
      ├── EGO-Swarm baseline
      └── GCOPTER/MINCO Expert v1 experiments
```

所有第三方 planner 应先在其原始模拟器中复现，随后才写 adapter。adapter 的输入/输出不能改变 planner 的参数、模型和信息假设而不记录。

## Frame contract

AirSim world frame 是 NED：

```text
x = north, y = east, z = down
```

传统 ROS planner 通常使用 ENU：

```text
x = east, y = north, z = up
```

因此：

```text
p_enu = [p_ned.y, p_ned.x, -p_ned.z]
yaw_enu = pi/2 - yaw_ned
```

所有转换集中在 `swarmcv/core/frames.py`，并由 `tests/test_frames.py` 覆盖。任何新 bridge 都必须复用该模块。

## Expert—Student 边界

|字段|Expert / 训练标签可见|Student 部署输入可见|
|---|---:|---:|
|全局障碍地图 / SDF|是|否|
|全机真值状态|是|否|
|自身状态|是|是|
|本机 RGB / IMU|可选|是|
|邻机有限通信消息|是|是|
|未来 Expert 轨迹|监督标签|否|
|真值深度 / segmentation|辅助监督|否（RGB-only 设定）|

数据读取器必须将 `privileged` 和 `deployable` 字段物理隔离；不能仅依赖训练代码中的约定。
