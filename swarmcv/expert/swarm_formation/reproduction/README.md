# Swarm-Formation：隔离复现入口

此目录用于复现锁定版本的 ZJU-FAST-Lab/Swarm-Formation，**不是**对上游算法源码的派生修改。

- 上游源码：`$SWARM_FLOW_ROOT/downloads/Swarm-Formation`
- 固定 commit：`967a4bdfae949e994691f8ffc87dbb0147cbebb7`
- 宿主环境：Ubuntu 24.04；没有本地 ROS 1
- 隔离环境：`osrf/ros:noetic-desktop-full` Docker image
- 现有 UE/Cosys-AirSim 与数据采集服务：不会被这些脚本连接、暂停或控制。

## 为什么有独立 Dockerfile

上游 README 的容器说明使用 ROS Noetic，但上游 `Dockerfile` 有一个 `python3-pip\ ` 的换行/转义问题，可能导致 apt 命令解析错误。为避免篡改上游仓库，本目录使用项目自有的、等价依赖 Dockerfile。构建脚本会先检查上游目录是否干净、commit 是否匹配，再通过 `git archive` 导出精确的只读快照到临时构建上下文。

## 构建

```bash
cd $SWARM_FLOW_ROOT/swarmcv/expert/swarm_formation/reproduction
./build_image.sh
```

构建成功后会输出镜像标签和 `runs/reproduction-.../image-provenance.json`。该文件记录上游 commit、镜像 ID、构建时间与 Dockerfile SHA-256。

## 复现上游 normal-hexagon demo（无 GUI）

```bash
./verify_normal_hexagon.sh
```

该命令与上游 README 的步骤等价：启动 `ego_planner normal_hexagon.launch`，再向 `/move_base_simple/goal` 发布一次目标。区别是它不依赖 RViz/X11，而是在输出目录保存以下可检查证据：

```text
container.log
rosnodes.txt
topics.txt
goal-publish.log
drone_0_position_command.yaml
drone_0_position_command_hz.txt
result.json
```

只有同时出现有效 ROS 节点和 `/drone_0_planning/pos_cmd` 消息，才能把上游复现标记为通过。该 demo 使用上游自身的 fake-drone 与 random-forest map；它不是 AirSim 集成，也不产生正式训练/评测数据。

## 后续门槛

只有此脚本通过后，才允许实现 AirSim ↔ ROS adapter。Adapter 必须位于项目自有代码目录，不能直接改 `downloads/Swarm-Formation`。
