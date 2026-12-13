# Swarm-Formation 接入门禁

当前状态（2026-10-18）：**Gate A/B/C/D0 已完成；在用户明确授权后，Gate D1 单机低速闭环、Gate D2 单机柱体避障、Gate D3 三机编队静态障碍与机间避障均已在隔离 Blocks `127.0.0.1:41471` 通过。成功 D3 的实际最小机间距为 `2.198885 m`，三机最小实测障碍净空为 `0.336326 m`，活动飞行阶段无碰撞。结果已导入独立 expert telemetry 样本，不触碰 CitySample、历史样本或标准视频审批链。**

本项目把外部规划器和正在运行的数据采集服务隔离。下面条件未全部满足前，禁止向 `datasets/multidrone_language/service/runtime.py` 写入 Swarm-Formation 控制逻辑，也禁止向 AirSim 下发来自 ROS 的命令。

## Gate A：原生复现 — 已通过

- 使用 `expert/swarm_formation/reproduction/build_image.sh` 构建隔离 ROS Noetic image；
- 上游目录的锁定 commit 是 `967a4bdfae949e994691f8ffc87dbb0147cbebb7`，并且工作树干净；
- `verify_normal_hexagon.sh` 通过；
- 已保存 image provenance、ROS 节点清单、topic 清单和一条 `PositionCommand`：`runs/reproduction-967a4bdfae94-20261015T113311Z/`。

## Gate B：三机配置和只读桥接 — 部分完成

已完成：

- 不把上游七机六边形 demo 误称为三机支持；发现并记录其仅有“无编队 / 七机六边形”的限制；
- 新增项目自有 `patches/0001-add-triangle-formation.patch`，只在新的集成 Docker image 内增加显式三机等边三角模式；从未改写 `downloads/Swarm-Formation`；
- 新增项目自有 ROS launch/config：三个 `ego_planner` + 三个 `traj_server`，不包含上游 fake simulator；
- 新集成镜像已编译，且在 Docker **internal** 网络上启动验证三个 planner 的 `optimization/formation_type` 均为 `2`；
- 节点只等待 `/swarmcv/drone_{0,1,2}/odom` 和 `/swarmcv/drone_{0,1,2}/cloud`；没有 AirSim client、host networking、端口发布或任何命令转发路径；
- 新增 Python 数据契约、NED↔ENU 审计转换、JSONL 记录器、时效/动力学/边界/机间距离 shadow 安全检查，且有单元测试；
- 早期“障碍从首轨前即存在”的柱状障碍实验出现过首轨重试（最多 23 次），该历史结果保留在 `runs/triangle-shadow-planning-pillar-20261016T091622Z/`，不能作为干净的避障验证；
- 随后将 Gate-B 合成输入改为可记录的“延迟障碍注入”：三机先以空点云完成串行首轨，再于 4 秒后向相同 ENU 世界坐标系注入柱体；该机制只存在于 Docker internal 测试输入，不涉及 AirSim；
- 2026-10-17 匹配无障碍基线：三机共记录 3,894 条有限 `PositionCommand`，首轨失败为 0，三个 planner 均从 `SEQUENTIAL_START` 进入 `EXEC_TRAJ`；`runs/triangle-shadow-planning-none-20261017T071439Z/`；
- 2026-10-17 延迟柱状障碍：三机共记录 3,898 条有限命令，首轨失败为 0，柱体为 ENU `(5.0, -0.7216878365, 0.5)`，test-only `optimization/obstacle_clearance=0.5` m；`runs/triangle-shadow-planning-pillar-20261017T071347Z/`；
- 与匹配基线的离线比较显示两架路线受影响机的最小参考距离均增加（drone 0: +0.257 m，drone 1: +0.045 m）；证据为 `runs/triangle-shadow-planning-pillar-20261017T071347Z/avoidance_evidence.json`。其状态仍为 `partial_planner_response_only`，绝不等同于飞行安全或真实有效避障。

Gate B 只证明 Docker 内部合成点云能驱动规划器响应；真实 AirSim 的只读证据记录在
Gate C。两者都不允许启动闭环真实采集。

此阶段仍然不发送任何 Planner 命令给 AirSim。

## Gate C：影子模式 — 原子交接后统一轨迹安全 3/3 通过

> 本节按时间顺序保留原子交接前的失败批次；当前结论以本节末尾“Gate C 最新收敛结果”为准。

已完成：

- 新增 `expert/swarm_formation/airsim_shadow_bridge/`，不修改现有采集服务；
- 协议固定为 `swarmcv.airsim_shadow_observation.v1`，保存 NED/ENU 双坐标、点云、碰撞、AirSim/host 时间戳和严格序号；
- 协议强制 `forwarded_to_airsim=false`，且不存在 actuator message；
- 主机端只读 source 的代码只调用 `confirmConnection`、`getMultirotorState`、`getLidarData` 和 `simGetCollisionInfo`；
- 容器端 receiver 没有 AirSim 依赖，只发布 `/swarmcv/drone_{0,1,2}/{odom,cloud}`；
- `runs/airsim-shadow-fixture-20261017T085250Z/` 在 Docker `--network none` 下通过：80 帧、三机各 7 个点、序号连续、全部审计记录均为 `forwarded_to_airsim=false`；
- 派生镜像中确认无 `cosysairsim`；加入 receiver 后原有三机启动和无障碍规划回归仍通过：`runs/triangle-shadow-launch-20261017T085306Z/`、`runs/triangle-shadow-planning-none-20261017T084808Z/`。
- 已新建独立 Blocks AirSim 进程；正式样本完成后的监听关系为 PID `19610` → `127.0.0.1:41471`。既有 CitySample 采集实例仍为 PID `1882822` → `127.0.0.1:41461`，未停止、未重启、未改配置；隔离实例使用 `-nullrhi`，未增加 GPU 渲染负载；
- 隔离配置位于 `expert/swarm_formation/isolated_airsim/settings.json`：车辆为 `ShadowDrone1`、`ShadowDrone2`、`ShadowDrone3`，共同 LiDAR 名为 `ShadowLidar`；
- 已确认 Cosys-AirSim 的 multirotor state 是以各自出生点为原点的 vehicle-local NED；`host_reader.py` 现要求多机显式提供出生点偏移，并转换到共同 map NED。当前三机偏移分别为 `(0,-3,0)`、`(0,0,0)`、`(0,3,0)` m；
- 已确认 CPU LiDAR 点为 sensor-local NED，LiDAR API pose 为 sensor-in-vehicle NED；当前传感器 pose 为 `(0,0,-0.3)` m、单位四元数。转换链为 sensor-local NED → vehicle-local NED → common map NED → ROS ENU；
- AirSim `OriginGeopoint` 已显式固定为 `(47.641468, -122.140165, 122.0)`；规划共同 NED 原点定义为 Blocks PlayerStart / `ShadowDrone2` 配置出生点；
- `runs/airsim-shadow-live-20261017T095235Z/` 已通过：20 帧、严格递增序号、三机末帧分别有 3,880 / 3,904 / 3,904 个有效点，位置在共同 NED 中为 `(0,-3,0.6977)`、`(0,0,0.6977)`、`(0,3,0.6977)`，全部记录 `forwarded_to_airsim=false`；
- 新增可选虚拟地板和 z 向障碍膨胀 overlay；默认值分别为关闭和 `0.1 m`，不改变 Gate-B/上游行为。Gate-C 正式样本使用 x/y 膨胀 `0.3 m`、z 膨胀 `0.9 m`、优化净空 `0.7 m`、虚拟地板 `-1.10 m` 和 x 向局部地图范围 `12.0 m`；
- `runs/airsim-shadow-full-20261017T121002Z/` 已保存 200/200 个真实观测帧、三机有限 `PositionCommand`、容器审计、安全前后快照和障碍元数据。Docker 网络模式为 `none`，Unix socket 是唯一输入通道，所有规划命令均未回传 AirSim；
- 该目录的 `avoidance_analysis.json` 为 `passed`。直接路径受影响的 drone 2：直接净空 `0.0408 m`，规划净空 `0.3881 m`，净空增加 `0.3472 m`，最大绕行偏转 `1.5732 m`；三机规划障碍净空和虚拟地板净空均达到 `0.30 m`；
- 历史 200 帧样本中出现的 73 次首轨失败已定位为 drone 2 在障碍和前序轨迹启动瞬态下，以约 100 Hz 重试 `SEQUENTIAL_START`；该历史结果保持不变；
- 新增真实输入/地图 readiness probe：发布目标前，每机至少收到 3 条有限 Odometry、3 条非空真实 LiDAR 和 1 条非空 `occupancy_inflate`；
- 新增 Gate-C 私有目标 topic 分阶段发布：等待 drone 0 首轨、等待 drone 1 首轨、再稳定 2.0 秒后发布 drone 2 目标；Gate-B 默认仍使用公共 `/move_base_simple/goal`；
- `runs/airsim-shadow-full-20261017T132318Z/` 已保存 120/120 帧；传输、readiness、分阶段目标均通过，三机首轨等待约 `5.9 / 8.7 / 14.1 ms`，首轨失败为 0，最终 `status: passed`；
- 新样本的 `avoidance_analysis.json` 仍为 `passed`。drone 2 直接净空 `0.0408 m`、规划净空 `0.4486 m`、净空增加 `0.4077 m`、最大绕行偏转 `1.6012 m`，三机障碍和虚拟地板净空仍满足 `0.30 m`；
- `runs/airsim-shadow-repeatability-20261017T134042Z/` 完成了三次新的 120 帧运行：三次传输/readiness/分阶段目标均通过，首轨失败均为 0，三次 drone 2 障碍净空分别为 `0.5753 / 0.4057 / 0.4842 m`，均高于 `0.30 m`；
- 该批次的 `repeatability.json` 为 `failed`，完整门禁只通过 2/3。episode 2 的 drone 2 最低 ENU z 为 `-0.8918 m`，相对 `-1.10 m` 虚拟地板净空仅 `0.2082 m`，低于 `0.30 m` 审计阈值；失败样本保留，未降低阈值、未以挑选重跑结果代替；
- 为处理该垂向净空波动，项目自有 `0002` 补丁新增默认关闭的 `grid_map/virtual_floor_clearance`；占据安全平面改为 `virtual_floor_height + virtual_floor_clearance`，默认 `0.0 m` 完整保留上游/Gate-B 行为；
- Gate-C 正式复验使用 `virtual_floor_clearance=0.10 m` 作为规划器内部 ESDF 安全平面偏移；外部分析仍相对原始 `virtual_floor_height=-1.10 m` 计算，审计阈值仍为 `0.30 m`，不是降低门槛；
- `runs/airsim-shadow-repeatability-floor-clearance-20261017T141100Z/` 完成三次正式 120 帧复验，`repeatability.json` 为 `passed`（3/3）；三次首轨失败均为 0，drone 2 障碍净空分别为 `0.8611 / 0.5597 / 0.4436 m`，相对原始虚拟地板净空分别为 `0.3221 / 0.3595 / 0.4027 m`，全部达到现有 `0.30 m` 门槛；
- 三次均通过传输、ROS readiness、分阶段目标、有限命令、障碍/虚拟地板净空、120/120 帧、PID 不变、Docker `NetworkMode=none` 和禁止命令回传检查；原 `2/3` 失败批次和两个参数 commissioning 样本均保留；
- 新增 `trajectory_safety.py` 和 `analyze_shadow_trajectory_safety.py`，对记录轨迹统一检查时间戳、命令间隔、接收延迟、速度、加速度、位置/速度跳变、边界、终点编队和按绝对时间插值的机间距离；源 episode 只读并通过 SHA-256 关联；
- `runs/trajectory-safety-audit-20261017T142031Z/` 对上述三次正式样本复核为 `failed`（0/3）。除机间距离外的时间、动力学、边界和终点编队检查均通过；Drone2–Drone3 最小距离分别为 `0.7202 / 0.7755 / 0.8194 m`，低于现有 `1.5 m` 阈值，估计违规约 `1.32 / 1.27 / 1.24 s`；
- 该冲突发生在分阶段启动时间轴：Drone2 到达 Drone3 初始位置附近时 Drone3 刚开始离开。此前 `repeatability.json: passed` 的 3/3 结论仍作为障碍/地板门禁证据保留，但不能再称为统一轨迹安全通过；
- 传输门禁现允许相邻桥接帧复用同一次仍新鲜的 LiDAR 更新，但要求时间戳不倒退且每机至少 3 个不同真实时间戳；Unix socket 默认使用短 `/tmp/swarmcv-air-<uid>-<pid>` 路径，避免 `AF_UNIX path too long`；
- 当前共 38 项单元测试通过，包括 Gate-B 默认目标 topic 兼容性、readiness/staged publisher 的 Python 3.8 和无 AirSim 控制依赖、Gate-C 参数审计、重复性汇总与禁止回传。

## Gate C 最新收敛结果（2026-10-17）

上述 `0/3` 机间距结果属于原子交接实现前保留的历史失败证据。随后项目实现：

1. 使用真实 bridge odom 创建静止 `PolyTraj` reservation；
2. 发布 private goal 时不提前撤销该机 reservation；
3. 收到第一条真实 private `PolyTraj` 后，在同一锁内停止 reservation 并重新广播完全相同的真实轨迹；
4. relay 确认交接后的真实轨迹后，才释放下一架机。

最终批次：

```text
runs/airsim-shadow-observed-reservations-atomic-handoff-floor03-repeatability-20261017T152200Z/
runs/trajectory-safety-observed-reservations-atomic-handoff-floor03-repeatability-20261017T152400Z/
```

结果为 3/3 通过：首轨失败为 0，全批次最小机间距 `2.4423 m`，Drone3 障碍规划
净空 `0.3996–0.5207 m`，虚拟地板净空约 `0.4027 m`。失败批次未删除，阈值未降低。

该结果仍然只是 **planner-only shadow evidence，不是真实飞行避障成功**。

## Gate D0：离线安全执行层 — 已完成首轮

新增：

```text
swarmcv/expert/swarm_formation/airsim_control_bridge/
expert/swarm_formation/integration/replay_gate_d0.py
tests/test_swarm_formation_gate_d0.py
```

Gate D0 只完成：

- ENU `PositionCommand` 到 NED audit intent 的可审计转换；
- 命令/观测时效、碰撞、飞行边界、速度、加速度、命令步长和机间距检查；
- `AuditOnlySink` 强制拒绝任何 `forwarded_to_airsim=true` 记录；
- 对最新 3/3 Gate-C 样本的离线回放；
- 对地板、机间距、首轨超时失败样本的负对照。

证据：

```text
runs/gate-d0-audit-only-20261018T025923Z/
runs/gate-d0-negative-controls-20261018T025943Z/
```

第一次 CLI 启动因模块搜索路径错误失败，证据保留在：

```text
runs/gate-d0-audit-only-20261018T025908Z/
```

该错误已修复并增加测试。Gate D0 代码没有 AirSim/ROS 客户端，也没有 socket/RPC 或
actuator sink。通过报告固定包含 `gate_d_closed_loop_authorized=false`。

## Gate D1：单机低速闭环 — 已通过

用户明确授权后，新增 host-side live actuator，并仅连接隔离 Blocks `127.0.0.1:41471`。
实现包括独占 control lease、API control ownership、速度/加速度/yaw 限幅、NED geofence、
高度门限、碰撞与 LiDAR fail-closed、实际状态跟踪误差、急停悬停以及 land/disarm/release
清理。成功证据：

```text
runs/gate-d1-live-20261018T031741Z/
```

`ShadowDrone1` 完成真实起飞、低速闭环位移、悬停、降落和控制权释放；位移 `0.222929 m`，
最小水平 LiDAR 净空 `0.541437 m`。四个调试失败 episode 全部保留，没有删除。

## Gate D2：单机真实柱体避障 — 已通过

第一次 D2 实际撞上 `SwarmCV_Test_Pillar`，失败证据保留在：

```text
runs/gate-d2-live-20261018T031928Z/
```

该失败确认 `simGetObjectScale()` 不能直接当作米制碰撞半径。根据真实接触测得保守碰撞
包络半径 `1.80 m`，supervisor 对靠近障碍的 planner reference 进行可审计 radial
projection，要求执行参考离障碍中心至少 `2.25 m`。没有降低碰撞、净空或机间距阈值。

最终成功证据：

```text
runs/gate-d2-live-20261018T032159Z/
```

结果：无碰撞，目标误差 `0.119947 m`，最小实测障碍净空 `0.390027 m`，实际轨迹相对
直接线段最大绕行 `2.413982 m`。必须明确：这是“原始 Swarm-Formation reference +
host supervisor 安全增强”的成功，不是原 planner reference 原样执行成功。

## Gate D3：三机编队、静态障碍与机间避障 — 已通过

成功证据：

```text
runs/gate-d3-live-20261018T032441Z/
```

三机命令在同一周期接受实际状态、当前/短期预测机间距、LiDAR、碰撞、geofence 和 tracking
error 检查后下发；任一异常会触发全组悬停。最终实际结果：

- 活动飞行阶段无碰撞；
- 实际最小机间距：`2.198884552 m`，高于 `1.65 m` 门限；
- 三机最小障碍净空分别为 `0.363997 / 0.336344 / 0.397317 m`；
- 三机目标误差分别为 `0.153049 / 0.172482 / 0.100773 m`；
- 3,036 条活动飞行 actual-state 记录、337 组 supervisor decision、337 组实际发送命令；
- 最后全部 land/disarm，且 `enableApiControl(false)` 已执行。

## Gate D3 数据接入

通过独立 importer 将成功 D3 导入为不可覆盖历史数据的 expert telemetry episode：

```text
$SWARM_FLOW_ROOT/datasets/multidrone_language/
├── importers/import_swarmcv_episode.py
├── schema/swarmcv_expert_episode.schema.json
└── expert_episodes/EXPERT_SWARM_D3_20261018T032441Z/
```

样本分离保存原始 planner reference、supervisor decision、实际 AirSim 命令、actual state、
轨迹、碰撞、机间距、障碍净空、LiDAR 摘要、质量报告和 SHA-256。该实例使用 `-nullrhi`，
只读 `simGetImages` 探测全部超时，因此没有伪造 RGB/overview 视频；它通过
`swarmcv_expert_telemetry_v1` 质量门禁，可用于 expert imitation、轨迹学习、安全评测和
重放，但明确标记 `eligible_for_standard_video_approve=false`，不会冒充现有四路视频样本。
