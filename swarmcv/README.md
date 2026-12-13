# SwarmCV：面向视觉多无人机编队导航的可复现研究平台

SwarmCV 是一个 **独立于第三方规划器源码** 的实验平台，用于验证四机编队的：

1. AirSim/Cosys-AirSim 多机物理、传感器与数据采集链路；
2. 机间安全、障碍安全、队形质量、动力学可行性与规划时延；
3. Swarm-Formation / EGO-Swarm 等 Expert 的统一闭环评测；
4. 从全局特权 Expert 到局部视觉 Student 的数据生成、训练和测试。

> 当前实现的范围是 **Phase 0–1 基础设施**：四机静态配置、预检、参考轨迹 smoke run、同步遥测记录、独立 evaluator、坐标系单元测试和可复现实验文档。它不是对 Swarm-Formation 的重实现，也不能把 smoke run 当作 Expert 结果。

## 目录与版本边界

- 本项目：`$SWARM_FLOW_ROOT/swarmcv`
- 第三方、只读参考源码：`$SWARM_FLOW_ROOT/downloads`
- AirSim/UE5：`$SWARM_FLOW_ROOT/Cosys-AirSim`、`$SWARM_FLOW_ROOT/UE5`
- Python 客户端：`$SWARM_FLOW_ROOT/.venv-airsim`

第三方版本固定在 [`third_party.lock.md`](third_party.lock.md)。不要把针对本项目的修改直接写入 `downloads/` 下的上游仓库。

## 快速开始

### 1. 运行不连接仿真器的单元测试

```bash
cd $SWARM_FLOW_ROOT/swarmcv
PYTHONPATH=. $SWARM_FLOW_ROOT/.venv-airsim/bin/python -m unittest discover -s tests -v
```

### 2. 启动四机静态 AirSim 场景

先关闭或另行管理占用 `41451` 端口的已有 UE/AirSim 实例。随后启动 Blocks：

```bash
cd $SWARM_FLOW_ROOT
./launch-blocks.sh \
  '/Game/FlyingCPP/Maps/FlyingExampleMap?game=/Script/AirSim.AirSimGameMode' \
  -game -windowed -ResX=1280 -ResY=720 \
  -settings=$SWARM_FLOW_ROOT/swarmcv/configs/vehicles/four_drone_square.json
```

### 3. 仅做预检（不会解锁、起飞或发送控制指令）

```bash
cd $SWARM_FLOW_ROOT/swarmcv
PYTHONPATH=. $SWARM_FLOW_ROOT/.venv-airsim/bin/python \
  -m swarmcv.runner.run_episode \
  --config configs/experiments/blocks_square_smoke.json \
  --output runs/preflight-$(date +%Y%m%d-%H%M%S) \
  --preflight
```

### 4. 运行参考轨迹 smoke episode

这会对四架机启用 API 控制，并发送四个固定槽位目标；它只验证平台、日志和 evaluator，**不是** Swarm-Formation 实验。

```bash
PYTHONPATH=. $SWARM_FLOW_ROOT/.venv-airsim/bin/python \
  -m swarmcv.runner.run_episode \
  --config configs/experiments/blocks_square_smoke.json \
  --output runs/smoke-$(date +%Y%m%d-%H%M%S)
```

结果包括：

```text
runs/<episode>/
├── manifest.json
├── telemetry.jsonl
├── metrics.json
├── preflight.json
└── frames/                    # 仅在 --capture-images 时生成
```

## 强制实验规则

- `success` 必须同时满足目标、无碰撞、机间安全、编队误差和动力学门限；不能只以“飞到目标附近”为准。
- Student 的部署输入不能含全局地图、其他机真值状态、未来 Expert 轨迹或真值障碍距离。
- 训练/验证/测试集必须按 **地图家族与场景布局** 划分，禁止只随机划分同一地图的帧。
- 每个结果必须记录随机种子、参数文件哈希、第三方 commit、地图版本和坐标系。

详见 [`docs/`](docs/)。
