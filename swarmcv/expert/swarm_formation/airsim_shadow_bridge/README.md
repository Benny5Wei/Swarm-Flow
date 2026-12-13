# AirSim read-only shadow bridge

这是 Swarm-Formation Gate C 的**只读观测桥**。它把主机侧 AirSim
状态/点云转换为容器内 ROS 输入，但没有任何从规划器返回 AirSim 的命令路径。

当前状态（2026-10-17）：

- 版本化、带边界检查的协议已实现；
- fixture replay → Unix domain socket → ROS receiver 已在 `--network none`
  容器中通过；
- 已新建独立 Blocks AirSim 并让主机 reader 在 `127.0.0.1:41471` 完成 20 帧
  真实状态/LiDAR 只读验证；
- 真实 AirSim → host reader → Unix socket → ROS receiver → Swarm-Formation 的
  200 帧完整只读 shadow 样本已通过离线绕障证据门槛；
- Swarm-Formation 的 `PositionCommand` 仍然只记录，未向 AirSim 回传。本结果不是
  闭环飞行避障，也没有赋予现有采集系统任何新的控制权限。

## 数据流与权限边界

```text
隔离 AirSim（Blocks，127.0.0.1:41471）
       │ 只读：state / lidar / collision
       ▼
host_reader.py
       │ versioned NDJSON，AF_UNIX
       ▼
bind-mounted Unix domain socket
       │
       ▼
ros_receiver.py（规划容器内）
       ├── /swarmcv/drone_0/odom
       ├── /swarmcv/drone_0/cloud
       ├── /swarmcv/drone_1/odom
       ├── /swarmcv/drone_1/cloud
       ├── /swarmcv/drone_2/odom
       └── /swarmcv/drone_2/cloud
                    │
                    ▼
             Swarm-Formation
                    │
                    ▼
          PositionCommand 只记录
          不存在返回 AirSim 的连接
```

容器内没有 `cosysairsim`。receiver 只创建 Unix socket client 和 ROS
publishers；它既不能获得通用 AirSim RPC，也没有 TCP 回传通道。

## 协议

`protocol.py` 使用 newline-delimited JSON，每帧包含：

- 固定 schema：`swarmcv.airsim_shadow_observation.v1`；
- 严格递增 `sequence`；
- host、AirSim state 和 LiDAR 各自的时间戳；
- vehicle ID；
- AirSim world-NED 的位置、速度、加速度和 yaw；
- ROS world-ENU 审计副本；
- world-NED 和 world-ENU 点云审计副本；
- 碰撞状态；
- 强制为 `false` 的 `forwarded_to_airsim`。

协议拒绝：

- NaN/Inf；
- NED/ENU 副本不一致；
- 重复车辆；
- 未知 schema/message/source；
- `forwarded_to_airsim=true`；
- 单机超过 100,000 点；
- 单帧超过 16 MiB；
- socket 中未完成或超限的消息。

Cosys-AirSim CPU LiDAR 的原始点是 sensor-local NED，返回 pose 是
sensor-in-vehicle NED；multirotor state 的位置则是以每架机出生点为原点的
vehicle-local NED。LiDAR 原始点先依据传感器 pose 转到机体系，再依据飞行器
pose 和显式出生点偏移转到共同 map-NED，最后生成 world-ENU 副本。多机调用
`host_reader.py` 时必须提供与车辆名完全匹配的 `--vehicle-origin-ned`，不能把
三套 vehicle-local 坐标直接误标成同一个世界坐标。

## 文件

```text
airsim_shadow_bridge/
├── protocol.py                 # 协议、NED→ENU 校验、bounded stream parser
├── socket_server.py            # 权限为 0600 的 AF_UNIX server
├── fixture_replay.py           # 不依赖 AirSim 的回放端
├── host_reader.py              # 只读 AirSim source；支持显式多机共同 NED 原点
├── ros_receiver.py             # 容器侧 Odometry / PointCloud2 publisher
├── config.yaml                 # 示例映射；不是当前运行配置
└── fixtures/
    └── three_drone_pillar.jsonl
```

## 已通过的 fixture 验证

构建派生镜像：

```bash
cd $SWARM_FLOW_ROOT/swarmcv
sg docker -c './expert/swarm_formation/integration/build_integration_image.sh'
```

运行断网验证：

```bash
sg docker -c './expert/swarm_formation/integration/verify_fixture_shadow_bridge.sh'
```

验证容器使用 `--network none`。fixture 在主机上通过 bind-mounted Unix socket
发送 80 帧；receiver 发布 ROS topic 并写 append-only 审计记录。

2026-10-17 的通过证据：

```text
runs/airsim-shadow-fixture-20261017T085250Z/
```

`result.json` 的关键结果：

- `status: passed`；
- `frames_received: 80`；
- 三机每帧各 7 个障碍点；
- sequence 0..79 连续；
- `docker_network_mode: none`；
- `airsim_connection: false`；
- `planner_commands_forwarded_to_airsim: false`。

镜像 provenance：

```text
runs/integration-image-967a4bdfae94-20261017T085048Z/
```

加入 bridge 后的既有功能回归：

```text
runs/triangle-shadow-launch-20261017T085306Z/
runs/triangle-shadow-planning-none-20261017T084808Z/
```

后者三机共输出 5,397 条有限 `PositionCommand`，首轨失败为 0。

## 测试

```bash
cd $SWARM_FLOW_ROOT/swarmcv
python3 -m unittest discover -s tests -v
```

当前共 32 个测试通过，其中 bridge/integration 测试覆盖：

- fixture/schema round trip；
- 禁止控制方向标志；
- NED/ENU 双坐标一致性；
- 分片 socket stream；
- Unix socket transport；
- LiDAR sensor→vehicle→world 变换；
- AirSim reader AST 中不存在控制 API 调用；
- Python 3.8/ROS Noetic 语法兼容性。

## 主机 reader 的只读 API

`ReadOnlyAirSimSource.observe()` 只调用：

```text
confirmConnection
getMultirotorState
getLidarData
simGetCollisionInfo
```

它不调用 API control、arm、takeoff、land、move、pause 或 set 类 API。

## 已通过的隔离 AirSim host reader 验证

隔离实例配置和脚本：

```text
expert/swarm_formation/isolated_airsim/
```

已确认：

- RPC：`127.0.0.1:41471`；现有采集实例继续独立使用 `41461`；
- 车辆：`ShadowDrone1`、`ShadowDrone2`、`ShadowDrone3`；
- LiDAR：`ShadowLidar`；
- 传感器 pose：vehicle NED `(0,0,-0.3)` m，单位四元数；
- AirSim global geodetic origin：`(47.641468, -122.140165, 122.0)`；
- planning common NED origin：Blocks PlayerStart / `ShadowDrone2` 出生点；
- 三机出生点 NED 偏移：`(0,-3,0)`、`(0,0,0)`、`(0,3,0)` m。

证据：

```text
runs/isolated-airsim-20261017T094947Z/
runs/airsim-shadow-live-20261017T095235Z/
```

第二个目录的 `result.json` 为 `passed`：20 帧、序号连续，末帧三机分别有
3,880 / 3,904 / 3,904 个点，且没有规划命令返回 AirSim。

## 已通过的完整真实 AirSim shadow 样本

正式证据目录：

```text
runs/airsim-shadow-full-20261017T121002Z/
```

该样本包含 200 个真实观测帧和三机完整 `PositionCommand` JSONL。规划容器使用
Docker `--network none`，只能通过 bind-mounted Unix socket 接收主机 reader
发送的数据。关键配置为：

```text
local_update_range_x = 12.0 m
obstacles_inflation_xy = 0.3 m
obstacles_inflation_z = 0.9 m
optimization/obstacle_clearance = 0.7 m
virtual_floor_height = -1.10 m ENU
```

`avoidance_analysis.json` 的状态为 `passed`：直接路径受到柱体影响的 drone 2，
直接路径到真实 LiDAR 推断表面的最小距离为 `0.0408 m`，规划参考路径为
`0.3881 m`，净空增加 `0.3472 m`，最大绕行偏转 `1.5732 m`。三架机规划参考
路径净空均不低于 `0.3 m`，虚拟地板净空均不低于 `0.3 m`，并且都输出了有限
命令。完整目录还保存 `observation_frames.jsonl`、`safety-before.txt`、
`safety-after.txt`、`container-inspect.json`、`result.json`、`episode.json`、
`obstacle.json` 和三机命令日志。

采样后再次确认：现有 CitySample 仍由 PID `1882822` 监听 `127.0.0.1:41461`，
隔离 Blocks 由 PID `19610` 监听 `127.0.0.1:41471`，两者没有混用。

**仍禁止让 `host_reader.py` 指向现有数据采集使用的 AirSim。** 本样本中的 AirSim
无人机保持静止，分析对象是未执行的规划参考轨迹；因此只能表述为“真实 AirSim
LiDAR 驱动的 planner-only shadow 绕障证据”，不能表述为“真实飞行避障成功”。


## 真实输入/地图预热门禁与分阶段目标复验

为处理历史 200 帧样本的 73 次首轨失败，Gate-C 现在在目标发布前执行：

- 连续真实 bridge 帧检查（来源、序号、非空点云、LiDAR 时间戳、时效和
  `forwarded_to_airsim=false`）；
- 每机有限 Odometry、非空 LiDAR 和非空 `occupancy_inflate` readiness 检查；
- 三条私有目标 topic 的 drone 0 → 1 → 2 分阶段发布，drone 2 前默认稳定 2.0 秒。

最终复验：

```text
runs/airsim-shadow-full-20261017T132318Z/
```

120/120 帧通过，首轨失败为 0，三机首轨响应约为 `5.9 / 8.7 / 14.1 ms`，
`avoidance_analysis.json` 仍为 `passed`。审计文件包括
`transport-readiness.json`、`shadow/live-readiness.json` 和
`shadow/staged-goal.json`。容器仍为 `--network none`，规划命令仍未返回 AirSim；
因此该结果仍仅限 planner-only shadow 证据。

## 三次重复性结果（2026-10-17）

批次目录：

```text
runs/airsim-shadow-repeatability-20261017T134042Z/
```

三条 episode 都收到 120/120 帧，三机真实 LiDAR/地图 readiness、分阶段目标和零首轨
失败均为 3/3；Docker 保持 `--network none`，两个 AirSim PID 前后不变，命令未回传。
传输预热允许相邻读取命中同一个 LiDAR 时间戳，但要求时间戳不倒退且至少有 3 个不同
时间戳；详细重复/倒退计数记录在各 episode 的 `transport-readiness.json`。

完整 `repeatability.json` 仍为 `failed`（2/3）：episode 2 的 drone 2 虚拟地板净空
只有 `0.2082 m`，未达到 `0.30 m`，虽然其障碍净空 `0.4057 m` 和绕障响应通过。
因此 bridge/启动链路的重复性证据改善了，但规划轨迹的垂向安全重复性尚未通过；不得
把该批次描述为真实飞行避障成功，也不得据此开启控制回传。

## 虚拟地板安全平面与正式 3/3 复验（2026-10-17）

上面的 `2/3` 批次是保留的失败证据。为避免软障碍代价在原始地板附近产生偶发低轨迹，
项目自有规划补丁新增 `grid_map/virtual_floor_clearance`，默认 `0.0 m`，不会改变
上游和 Gate-B。非零时只把规划器内部 ESDF 占据平面提高到：

```text
virtual_floor_height + virtual_floor_clearance
```

正式复验使用 `virtual_floor_height=-1.10 m`、内部
`virtual_floor_clearance=0.10 m`。离线门禁仍相对 `-1.10 m` 原始地板计算，要求净空
`>=0.30 m`；审计阈值没有降低。

正式批次：

```text
runs/airsim-shadow-repeatability-floor-clearance-20261017T141100Z/
```

结果为 `passed`（3/3）。三次各收到 120/120 帧，首轨失败均为 0；drone 2 的障碍
净空为 `0.8611 / 0.5597 / 0.4436 m`，原始地板净空为
`0.3221 / 0.3595 / 0.4027 m`。三机障碍和地板门禁全部通过，容器网络仍为 `none`，
两个 AirSim PID 未改变，且 `planner_commands_forwarded_to_airsim=false`。

该结果只证明只读真实 AirSim LiDAR 输入下，单一静态障碍的规划参考具有当前门禁定义的
重复性。AirSim 无人机没有执行轨迹，因此仍是 **planner-only shadow evidence**，
不是“真实飞行避障成功”，不得据此启用控制回传。

## 后处理统一轨迹安全审计（2026-10-17）

Bridge 本身仍满足只读、`--network none`、真实 LiDAR 和禁止回传门禁。新审计器在不修改
源样本的前提下，对正式三次 `PositionCommand` 进行了绝对时间对齐、线性插值和端点
保持的机间距离检查：

```text
runs/trajectory-safety-audit-20261017T142031Z/
```

三次时间、速度、加速度、连续性、边界和终点编队均通过，但 Drone2–Drone3 最小距离
分别为 `0.7202 / 0.7755 / 0.8194 m`，低于 `1.5 m`，所以统一报告是 `failed`
（0/3）。这不会改变 bridge 的只读传输结论，也不表示静止的 AirSim 无人机真的发生了
碰撞；它表示如果按记录时间轴执行这些参考，分阶段启动存在不可接受的潜在冲突。因此
必须先修复规划启动策略，仍不得开启命令回传。

