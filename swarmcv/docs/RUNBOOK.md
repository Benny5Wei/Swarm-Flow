# Phase 0–1 操作手册

## 0. 安全原则

- 当前配置的出生点只是 **Blocks 空旷区域候选点**，第一次运行只能执行 `--preflight`；必须目视确认四架机不与地形、建筑或彼此相交。
- 一个 AirSim RPC 端口只对应一个 active UE/AirSim 进程。不要在已有 41451 实例上再启动一个实例。
- `run_episode` 的非 `--preflight` 模式会 arm、takeoff、发送位置命令，并在退出时尝试 land/disarm。
- 所有碰撞或近失均为失败样本，必须保留，不得删除。

## 1. 静态四机配置

配置文件：

```text
configs/vehicles/four_drone_square.json
```

规则：

1. 所有 `Drone1...Drone4` 必须 `AutoCreate: true`；
2. 正式 benchmark 不使用 `simAddVehicle()`；
3. 每机初始位置必须不同；
4. 初始两两距离必须大于 `inter_uav_safe_distance_m`；
5. 每次地图切换后重新运行 preflight。

## 2. 启动与预检

终端 A：

```bash
cd $SWARM_FLOW_ROOT
./launch-blocks.sh \
  '/Game/FlyingCPP/Maps/FlyingExampleMap?game=/Script/AirSim.AirSimGameMode' \
  -game -windowed -ResX=1280 -ResY=720 \
  -settings=$SWARM_FLOW_ROOT/swarmcv/configs/vehicles/four_drone_square.json
```

终端 B：

```bash
cd $SWARM_FLOW_ROOT/swarmcv
PYTHONPATH=. $SWARM_FLOW_ROOT/.venv-airsim/bin/python \
  -m swarmcv.runner.run_episode \
  --config configs/experiments/blocks_square_smoke.json \
  --output runs/preflight-$(date +%Y%m%d-%H%M%S) \
  --preflight
```

预检必须满足：

- 运行时列出四架期望无人机；
- 配置中的四机均为静态创建；
- runtime collision 列表为空；
- 静态配置的最小两两距离大于阈值。

任何一条不满足，都不能运行 flight episode。

## 3. 参考轨迹 smoke run

```bash
PYTHONPATH=. $SWARM_FLOW_ROOT/.venv-airsim/bin/python \
  -m swarmcv.runner.run_episode \
  --config configs/experiments/blocks_square_smoke.json \
  --output runs/smoke-$(date +%Y%m%d-%H%M%S)
```

成功的 `metrics.json` 必须同时满足：

```json
{
  "success": true,
  "goal_reached": true,
  "collision_events": [],
  "inter_uav_safe": true,
  "obstacle_safe": true,
  "formation_ok": true,
  "dynamics_ok": true
}
```

如果 `goal_reached=true` 但 `success=false`，优先看 `failure_reasons`；这正是为了避免旧脚本中“撞过但 flight_pass=true”的假阳性。

## 4. 传感器采集

如果预检及无图像 smoke run 均通过，可增加：

```bash
--capture-images
```

该开关在物理状态暂停期间同时抓取每机 RGB 场景图像和状态，输出到：

```text
runs/<episode>/frames/Drone{1..4}/000000.png
```

图像是后续 Student 数据的原始层；不要在这个阶段把图像作为飞行控制输入。

## 5. 回归集

当前 smoke run 通过后，建立一个 `configs/regression/` 固定场景集。每次修改以下任意内容必须回归：

- AirSim bridge；
- 坐标转换；
- logger；
- evaluator；
- 机体尺寸或安全阈值；
- planner adapter；
- Student runtime guard。
