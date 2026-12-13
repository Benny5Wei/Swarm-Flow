# Expert 集成计划

## Phase 2：先复现，再桥接

### Swarm-Formation（Expert v0）

1. 在 Ubuntu 20.04 + ROS Noetic 容器中按上游 README 复现原始 demo；
2. 记录 docker image digest、commit、所有 apt 包和编译选项；
3. 不修改优化器的前提下，为其输入/输出增加 adapter；
4. 使用 SwarmCV evaluator 在相同场景、相同动力学限制下评测；
5. 输出未来短时域参考轨迹，而不是只输出单步速度。

### EGO-Swarm（安全导航对照）

EGO-Swarm 是“无显式编队保持”的对照组。它与 Swarm-Formation 必须使用完全相同的：

- 初始状态；
- 目标定义；
- 地图；
- 速度、加速度、jerk 限制；
- 评测时限；
- 随机 seed；
- evaluator。

### GCOPTER / MINCO（Expert v1）

只有在 v0 的日志、指标和数据契约稳定后，才将 GCOPTER/MINCO 作为可控内核引入。需要自行实现并消融：

- inter-UAV constraint；
- formation cost；
- scale / rotation；
- remap；
- failure recovery。

## Adapter 合约

```text
Input to planner:
  - current state per vehicle
  - current map or local observation according to method assumption
  - target slots / formation mode
  - explicit timestamp and frame_id

Output from planner:
  - reference p/v/a/yaw over horizon H
  - planner latency
  - predicted clearance / failure code when available
```

Bridge 必须记录：输入状态时间戳、规划输出时间戳、命令执行时间戳以及 frame_id。任何延迟都应成为评估变量，而不能静默忽略。
