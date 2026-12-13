# Triangle shadow integration image

This is a **second** image, separate from the successfully reproduced upstream
image. It uses the upstream image as a build base, applies a reviewable patch to
that container's copy of source, and adds the project-owned ROS adapter.

It does not change any file in:

- `downloads/Swarm-Formation`;
- `datasets/multidrone_language`;
- the running UE5/AirSim/data-collection processes.

The project-owned patches add the missing three-slot equilateral-triangle
objective plus optional Gate-C virtual-floor and vertical-obstacle-inflation
parameters. Their defaults preserve upstream/Gate-B behavior. Upstream supports
only no formation and a seven-vehicle hexagon; merely launching three copies of
the unmodified upstream planner would not be a valid three-drone formation
experiment.

Build (uses Docker, no host networking):

```bash
cd $SWARM_FLOW_ROOT
sg docker -c './swarmcv/expert/swarm_formation/integration/build_integration_image.sh'
```

After building, run `sg docker -c './swarmcv/expert/swarm_formation/integration/verify_three_drone_launch.sh'` to verify its three planner nodes and triangle parameters on a Docker internal network.

The derived image has now consumed real odometry and LiDAR from a separate
Blocks AirSim instance through the read-only Unix-socket bridge. It remains
shadow-only. The existing collection server is neither a dependency nor a
target of this image.

## Synthetic planner-only evidence

After the launch-only check, run the project-owned synthetic command-output
smoke test. It creates a temporary Docker `--internal` network, uses no host
ports and cannot connect to AirSim:

```bash
# Matched, no-obstacle baseline (same goal, horizon and test clearance)
sg docker -c 'SWARM_FORMATION_OBSTACLE_MODE=none \
  SWARM_FORMATION_PILLAR_X=5.0 SWARM_FORMATION_PILLAR_Y=-0.7216878365 \
  SWARM_FORMATION_OBSTACLE_CLEARANCE=0.5 SWARM_FORMATION_OBSTACLE_START_DELAY=4 \
  ./swarmcv/expert/swarm_formation/integration/verify_synthetic_planning.sh'

# A finite post appears only after the three planners have established their
# initial trajectories. This tests re-planning separately from sequential
# first-trajectory startup; it remains planner-only evidence.
sg docker -c 'SWARM_FORMATION_OBSTACLE_MODE=pillar \
  SWARM_FORMATION_PILLAR_X=5.0 SWARM_FORMATION_PILLAR_Y=-0.7216878365 \
  SWARM_FORMATION_OBSTACLE_CLEARANCE=0.5 SWARM_FORMATION_OBSTACLE_START_DELAY=4 \
  ./swarmcv/expert/swarm_formation/integration/verify_synthetic_planning.sh'
```

`result.json` records per-drone finite-command counts, the configured test
clearance and obstacle delay, first-trajectory retries, and planner execution
transitions. `shadow/synthetic_scenario.json` preserves the injected geometry.
A `passed_with_transient_retries` result means that all three planners ultimately
emitted commands but initial planning was not clean; it must not be treated as a
flight-ready avoidance result. Compare two completed runs with:

```bash
python3 expert/swarm_formation/integration/analyze_synthetic_avoidance.py \
  --baseline runs/<baseline-run> --obstacle runs/<pillar-run> \
  --output runs/<pillar-run>/avoidance_evidence.json
```

The comparison only reports planner-reference response to an artificial point
cloud. It is not an AirSim episode, collision validation, or authority to send
any command to an AirSim vehicle.


### Latest clean Gate-B example (2026-10-17)

A matched baseline and a delayed-post run both completed with zero first-trajectory
failures and finite output from all three planners. The post was at ENU
`(5.0, -0.7216878365, 0.5)`, used a **test-only** 0.5 m optimizer clearance,
and was injected after 4 seconds. Evidence:

- baseline: `runs/triangle-shadow-planning-none-20261017T071439Z/`;
- delayed post: `runs/triangle-shadow-planning-pillar-20261017T071347Z/`;
- comparison: `runs/triangle-shadow-planning-pillar-20261017T071347Z/avoidance_evidence.json`.

The comparison measured increased minimum reference distance for both route-affected
vehicles (+0.257 m for drone 0 and +0.045 m for drone 1). This proves only a
Docker-internal planner response to a synthetic point cloud. It does **not**
prove physical clearance, AirSim collision avoidance, or authorise closed-loop
collection.

## Gate-C read-only fixture transport (2026-10-17)

A project-owned, versioned read-only bridge now exists at:

```text
expert/swarm_formation/airsim_shadow_bridge/
```

It transports dual-frame NED/ENU vehicle observations, world-frame point
clouds, collision state, timestamps and sequence numbers over a bind-mounted
Unix domain socket. The protocol requires `forwarded_to_airsim=false`; there is
no actuator message type. The ROS receiver publishes only the existing
`/swarmcv/drone_{0,1,2}/{odom,cloud}` inputs and has no AirSim dependency.

Run the fixture-only check with:

```bash
sg docker -c './expert/swarm_formation/integration/verify_fixture_shadow_bridge.sh'
```

The check uses Docker `--network none` and never creates an AirSim client. The
passing run is `runs/airsim-shadow-fixture-20261017T085250Z/`: 80 strictly
ordered frames were published for three vehicles, each with seven pillar
points, and every audit record says `forwarded_to_airsim=false`.

The derived image was rebuilt at
`runs/integration-image-967a4bdfae94-20261017T085048Z/`. Existing Gate-B behavior
was then rechecked successfully at
`runs/triangle-shadow-launch-20261017T085306Z/` and
`runs/triangle-shadow-planning-none-20261017T084808Z/` (5,397 finite commands,
zero first-trajectory failures).

This run completes the **fixture transport slice** of Gate C. The following
section records the separate real-AirSim validation; neither result authorises
closed-loop work.

## Gate-C real isolated-AirSim shadow evidence (2026-10-17)

The integration image was rebuilt with all three project-owned patches at:

```text
runs/integration-image-967a4bdfae94-20261017T115944Z/
```

The formal 200-frame sample is:

```text
runs/airsim-shadow-full-20261017T121002Z/
```

It was generated with this shadow-only configuration:

```bash
sg docker -c 'SWARMCV_LIVE_SHADOW_FRAMES=200 \
  SWARMCV_LIVE_SHADOW_MIN_POINT_ENU_Z=-0.5 \
  SWARMCV_LIVE_SHADOW_GROUND_HEIGHT=-1.4 \
  SWARMCV_LIVE_SHADOW_VIRTUAL_FLOOR_HEIGHT=-1.10 \
  SWARMCV_LIVE_SHADOW_OBSTACLES_INFLATION=0.3 \
  SWARMCV_LIVE_SHADOW_OBSTACLES_INFLATION_Z=0.9 \
  SWARMCV_LIVE_SHADOW_OBSTACLE_CLEARANCE=0.7 \
  SWARMCV_LIVE_SHADOW_LOCAL_UPDATE_RANGE_X=12.0 \
  SWARMCV_LIVE_SHADOW_OBSTACLE_METADATA=$SWARM_FLOW_ROOT/swarmcv/runs/airsim-shadow-obstacle-setup-forward-20261017T111619Z/obstacle.json \
  ./expert/swarm_formation/integration/verify_live_airsim_shadow.sh'
```

The run recorded 200/200 real observation frames, strictly monotonic sequence
numbers, finite output from all three planners, and no command path back to
AirSim. The container inspection records `NetworkMode=none`. It did observe 73
first-trajectory failures before successful execution/replanning, so it is
reported as `passed_with_transient_retries`, not as flight-ready behavior.

`avoidance_analysis.json` is `passed`. Drone 2's direct reference segment came
within 0.0408 m of the surface inferred from persistent real LiDAR returns; its
planned reference remained 0.3881 m away, a 0.3472 m increase, with a 1.5732 m
maximum detour. All three planned reference paths met the 0.30 m obstacle and
virtual-floor thresholds. The complete sample is 33 MiB and includes full
observations, per-drone commands, obstacle metadata, container inspection, and
before/after safety snapshots.

After collection, `127.0.0.1:41461` still belonged to the existing CitySample
process (PID 1882822) and `127.0.0.1:41471` to the isolated Blocks process (PID
19610). This is **planner-only shadow evidence**: AirSim vehicles remained
stationary and the recorded `PositionCommand` messages were never executed.


### Gate-C 启动门禁复验：首轨失败 73 → 0（2026-10-17）

针对上述 200 帧样本中的 73 次首轨失败，新增了两层只读/规划侧门禁：

1. `live_shadow_readiness_probe.py` 在发布目标前确认每架机至少收到 3 条有限
   Odometry、3 条非空真实 LiDAR 点云和 1 条非空 `occupancy_inflate` 地图；
2. Gate-C 将同一个编队中心目标分别映射到三条私有 topic，按 drone 0 → 1 → 2
   依次释放，并在 drone 2 前等待前序轨迹稳定 2.0 秒。

Gate-B 的三条目标 topic 默认值仍全部是 `/move_base_simple/goal`，所以既有 Gate-B
行为未改变。新的 Gate-C 验证脚本还保存 `transport-readiness.json`、
`shadow/live-readiness.json` 和 `shadow/staged-goal.json`。

传输门禁要求三机 LiDAR 时间戳不倒退，并且 warmup 窗口内每机至少出现 3 个不同的
真实传感器时间戳。允许相邻桥接帧偶尔复用同一次 LiDAR 更新：桥接读取（默认 5 Hz）
和 AirSim 传感器更新并非同一时钟相位，把每一对相邻时间戳都强制为严格递增会把
“重复读取同一条仍然新鲜的传感器帧”误判成数据停滞。完整的不同时间戳数量、重复数
和倒退数都保存在 `transport-readiness.json`，真正的时间倒退或不足 3 次更新仍会失败。
用于 Unix socket 的临时目录默认位于 `/tmp/swarmcv-air-<uid>-<pid>`，避免较长的样本
目录触发 Linux `AF_UNIX path too long`；采集证据仍全部保存到对应的 `runs/` 目录。

最终 120 帧复验目录：

```text
runs/airsim-shadow-full-20261017T132318Z/
```

结果为 `status: passed`：120/120 帧、三机门禁全部通过、三机首轨等待分别约
`5.9 / 8.7 / 14.1 ms`，`planner_first_trajectory_failure_count: 0`。与原正式样本的
73 次相比已降为 0。`avoidance_analysis.json` 仍为 `passed`：直接受柱体影响的
 drone 2 直接净空为 `0.0408 m`，规划净空为 `0.4486 m`，净空增加 `0.4077 m`，
最大绕行偏转 `1.6012 m`；三机障碍净空和虚拟地板净空仍满足 `0.30 m` 门槛。

安全边界没有变化：容器仍为 `--network none`，AirSim 输入仍只经过 Unix socket，
CitySample/Blocks PID 在采样前后不变，所有 `PositionCommand` 仅记录、未执行。这仍是
**planner-only shadow 证据**，不是“真实飞行避障成功”。

### Gate-C 三次重复性检查：启动稳定，但完整安全门禁 2/3（2026-10-17）

重复批次保存在：

```text
runs/airsim-shadow-repeatability-20261017T134042Z/
```

三次均完成 120/120 帧，传输、ROS readiness 和分阶段目标发布均通过，且
`planner_first_trajectory_failure_count` 三次都为 0；因此 2.0 秒启动门禁把“首轨失败
73 → 0”的结果重复到了 3/3。drone 2 的规划障碍净空为 `0.5753 / 0.4057 /
0.4842 m`，三次均高于 `0.30 m`，也都对真实 LiDAR 推断障碍产生了明显绕行。

但完整重复性报告 `repeatability.json` 的状态是 `failed`，只通过 2/3。episode 2 的
drone 2 轨迹最低 ENU z 为 `-0.8918 m`，相对 `-1.10 m` 虚拟地板仅有
`0.2082 m` 净空，低于现有 `0.30 m` 审计阈值；其余障碍净空、有限命令、PID、
Docker `NetworkMode=none` 和禁止命令回传检查均通过。该失败样本被保留，没有通过
降低阈值或只挑成功重跑来隐藏。因此当前结论是：**启动可靠性已达到 3/3，但完整的
避障/垂向安全重复性尚未通过**，暂不进入多障碍泛化或闭环控制。

### Gate-C 垂向净空修复与正式三次复验：障碍/地板门禁 3/3（2026-10-17）

上述 `2/3` 失败批次及其 `0.2082 m` 失败样本保持原样。根因分析表明，规划器的
障碍距离是软代价；此前虚拟地板只在 `virtual_floor_height` 对应高度写入一层占据
平面，因此不能保证多项式轨迹始终满足外部 `0.30 m` 审计净空。

项目自有补丁 `patches/0002-add-optional-virtual-floor.patch` 新增了默认关闭的参数：

```text
grid_map/virtual_floor_clearance = 0.0 m  # 默认值，保持上游和 Gate-B 行为
```

启用后，规划器内部 ESDF 占据安全平面位于
`virtual_floor_height + virtual_floor_clearance`。正式复验使用 `0.10 m` 内部偏移，
但离线审计仍相对原始 `virtual_floor_height=-1.10 m` 计算净空，外部通过阈值仍为
`0.30 m`。因此这不是降低审计阈值，也没有删除失败样本或只挑成功运行。较激进的
`0.30 m` 和 `0.20 m` commissioning 结果也分别保存在
`runs/airsim-shadow-floor-clearance-single-20261017T135900Z/` 和
`runs/airsim-shadow-floor-clearance-single-20261017T140200Z/`。

正式三次批次为：

```text
runs/airsim-shadow-repeatability-floor-clearance-20261017T141100Z/
```

`repeatability.json` 为 `passed`，三次均满足：120/120 帧、传输/readiness/分阶段
目标通过、首轨失败为 0、三机有限命令、三机障碍净空和虚拟地板净空均不低于
`0.30 m`、Docker `NetworkMode=none`、CitySample/Blocks PID 不变、命令未回传
AirSim。直接受障碍影响的 drone 2 数据为：

| episode | 障碍净空 | 相对原始虚拟地板净空 | 最大绕行偏转 |
|---|---:|---:|---:|
| 1 | `0.8611 m` | `0.3221 m` | `1.9345 m` |
| 2 | `0.5597 m` | `0.3595 m` | `1.9747 m` |
| 3 | `0.4436 m` | `0.4027 m` | `1.5678 m` |

这只通过了**单一静态障碍条件下的 planner-only shadow 重复性门禁**。三架 AirSim
无人机仍然静止，记录的 `PositionCommand` 从未执行；结果不是“真实飞行避障成功”，
也不授权进入闭环控制或正式避障数据采集。

### 统一离线轨迹安全审计：机间距门禁 0/3（2026-10-17）

新增只读审计器：

```text
swarmcv/expert/swarm_formation/trajectory_safety.py
expert/swarm_formation/integration/analyze_shadow_trajectory_safety.py
```

它不会导入 ROS/AirSim，也没有命令发送代码。审计内容包括有限值、时间戳单调性、
命令间隔、接收延迟、速度、加速度、相邻位置/速度跳变、ENU 边界、终点编队误差，
以及按绝对 `PositionCommand.header.stamp` 对齐和线性插值后的机间距离。为避免分阶段
启动隐藏风险，某架机首条命令之前按首个位置保持，末条命令之后按终点保持。默认机间
距离阈值沿用规划配置的 `1.5 m`。

审计命令示例：

```bash
python3 expert/swarm_formation/integration/analyze_shadow_trajectory_safety.py \
  --batch-dir runs/airsim-shadow-repeatability-floor-clearance-20261017T141100Z \
  --output-dir runs/trajectory-safety-audit-<timestamp>/
```

最终审计证据：

```text
runs/trajectory-safety-audit-20261017T142031Z/
```

结果为 `failed`（0/3）。三次的时间、动力学、边界和终点等边三角编队检查全部通过，
最大速度均低于 `3.0 m/s`、最大加速度均低于 `6.0 m/s²`；但 Drone2–Drone3 的最小
规划参考距离分别只有 `0.7202 / 0.7755 / 0.8194 m`，低于 `1.5 m`，估计违规时长
分别约 `1.32 / 1.27 / 1.24 s`。最小距离发生在分阶段启动后约 2.2 秒：Drone2 已沿
+x 方向运行到 Drone3 的初始位置附近，而 Drone3 刚开始离开。这说明之前的 3/3 仅是
障碍/地板/启动等当时已定义门禁的通过，不能视为统一轨迹安全通过。

源 episode 没有被修改；新报告保存在独立目录并记录源文件 SHA-256。下一步必须先调整
启动顺序、路径或初始编队策略，使统一机间距门禁通过，再进行多障碍场景矩阵。该失败
依旧只是对未执行规划参考的保守审计，不代表 AirSim 中已发生碰撞；同时它明确阻止
进入闭环。

