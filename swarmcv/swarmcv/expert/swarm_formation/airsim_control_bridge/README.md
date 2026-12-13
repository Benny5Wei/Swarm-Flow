# Gate D0 audit-only control bridge

本目录是闭环执行层之前的离线安全门禁。它只读取 Gate-C 已记录的
`PositionCommand` 和 AirSim observation JSONL，生成不可发送的 NED
`ActuationIntent`，并由 fail-closed supervisor 逐条判断。

## 安全边界

- 不依赖 `airsim`、`cosysairsim` 或 ROS；
- 不实现 socket/RPC/vehicle client；
- 不包含 `enableApiControl`、`armDisarm`、`takeoff` 或运动 API；
- 唯一 sink 是 JSONL `AuditOnlySink`；
- 所有 intent/decision 强制 `forwarded_to_airsim=false`；
- 即使报告通过，也固定输出 `gate_d_closed_loop_authorized=false`。

## 模块

```text
coordinate_transform.py  # ENU ↔ NED 和 yaw 变换
command_protocol.py      # 记录命令 → audit-only ActuationIntent
audit_sink.py            # 只能写 JSONL，拒绝 forwarded=true
safety_supervisor.py     # 时效、碰撞、边界、动力学、步长、机间距
replay.py                # 对 Gate-C episode 做时间对齐离线回放
```

## 使用

```bash
python3 expert/swarm_formation/integration/replay_gate_d0.py \
  --episode runs/<gate-c-batch>/episode-1 \
  --output-dir runs/<gate-d0-audit>/episode-1
```

输出：

```text
actuation_intents.jsonl  # 每条转换结果和 supervisor 判定
gate_d0_report.json      # 汇总、拒绝原因、观测覆盖率
```

Gate-C 采集的 observation 比 planner command 提前结束时，超出观测新鲜度窗口的命令
必须被 `REJECT`。报告把这类 source-coverage 拒绝与位置越界、机间距等 intrinsic
拒绝分开统计，不能把陈旧观测下的命令误当成可执行命令。

## 当前证据

2026-10-18 正对照：

```text
runs/gate-d0-audit-only-20261018T025923Z/
```

三个 episode 均通过离线 D0 汇总；真实新鲜观测覆盖约 83.4–83.7%，观测结束后的命令
按设计 fail closed，未发现 intrinsic command rejection。

负对照：

```text
runs/gate-d0-negative-controls-20261018T025943Z/
```

- 地板净空失败：114 条 `position_within_bounds` 拒绝；
- 机间距失败：176 条 `inter_uav_separation` 拒绝；
- 首轨超时：源记录不完整、轨迹安全和 prerequisite 均失败。

以上仍只是 **offline audit-only evidence，不是真实飞行避障成功**。
