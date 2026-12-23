# 本地场景、代码入口与复现

`$SWARM_FLOW_ROOT` 指向 Swarm-Flow 仓库根目录，下表的路径相对 `datasets/multidrone_language/`。先确认用户给的描述与已有定义是否一致，尤其是角色、视角和时间条件。红车任务使用 City Sample。Soul City 也支持交互选点和保存，自动批次和服务器渲染仅支持 City Sample。[场景与离线复核](../../../frontend/bench/README.md)

| 要做的事 | 从哪里开始读 | 可复用的部分 |
|---|---|---|
| 定义、离线评分与反例 | `benchmarks/red_sedan/task.py` 中的 `make_task`、`evaluate`、`score_run`，以及相邻的 `test_task.py` | 独立的 define / score 入口、联合时间窗口和测试结构 |
| 启动独立的游戏进程、加载区域、发布 | `benchmarks/red_sedan/fly.py` 中的 `owned_scene` 和 `main`，`service/capture_streaming.py` 中的 `wait_ready` | 为本次进程使用独立 loopback 端口和实例标识，检查参与机名与区域加载回执，验证后从同一文件系统发布 |
| 读取状态、特权控制与录制 | `benchmarks/red_sedan/flight.py` 中的 `observations`、`command`、`read_images` 和 `capture` | 状态与命令分字段，暂停时一次采全相机，按仿真时钟推进 |
| 核对身份、遮挡与观测量 | `benchmarks/red_sedan/visibility_ue.py` 和 `service/landmark_framing.py` | 在 UE 中回读 actor 和首个射线命中物。用实际相机位姿、水平 FOV 和宽高比做投影 |
| 多机配置、图像传输与编码 | `service/runtime.py` 中的 `settings_for`、`launch_args_for`、`CameraRig`、`VideoSink`，以及 `service/image_capture.py` 中的 `ImageCapture` | 本地 SimpleFlight 出生姿态、外部相机坐标校准、原生画面和含真实 PTS 的 MP4 |
| 离线重判、解码与可视化 | `benchmarks/red_sedan/verify.py` 中的 `verify_recording` 和 `trajectory_overlay` | 复用视频读取与投影思路，按新任务生成角色标注、事件帧和全景构图检查 |

## 从场景坐标得到可验证证据

1. **身份和坐标。** 红车的候选登记在 `system/two_junction_cars/verified.json`。每次都在游戏中找到唯一的目标实例，再核对位置和外观。红车例子以 UE actor 枢轴为原点，局部坐标依次为前、右、上。若当前游戏确认每米 100 UE 单位，且 UE 世界原点偏移为零，则公共 NED 米坐标为 `((X-X0)/100, (Y-Y0)/100, -(Z-Z0)/100)`。这里的原点来自本次场景回读。对旋转的实体先用其变换将局部点转到世界，再统一单位和轴向。
2. **多机读回。** 本地示例中 AirSim 的机身和机载相机回读位置相对各自出生原点。加该机的世界出生坐标一次，用 UE pawn 的世界位置交叉核对。四元数的记录顺序为 `xyzw`。水平偏航沿北向东增加，用 `wrap` 计算最短角差。外部全景相机另由 `CameraRig` 校准偏移，构图与叠图采用设定后实际回读的相机位姿。
3. **可见性。** 在目标模型上选取与任务语义有关的可见面或锚点。投影判定是否入画，从相机到锚点的第一命中判定遮挡，身份判定使用该实例或相应组件。需要判断颜色时，保存实际投影区域、匹配像素数及分母，把 RGB 与身份关联。命中信息和相机参数随帧保存，评分器可以在关闭 UE 后复核。移动目标或移动全景相机的变换也需逐帧保存。
4. **有时间关系的任务。** 将采样行写作 `frame`、`simulation_timestamp_ns`、`agents`。各机记录实测世界位置、四元数、速度、碰撞、相机位姿和时间戳、任务所需的命中或事件观测。控制参考和命令可写在同一行的独立字段。编码图像时使用同一源时间，按 `(stamp - first_stamp)` 换算显示时间，避免长整型纳秒先转浮点而丢失精度。

## 红车实例的运行命令

以下命令在同一 shell 中执行。`BENCH_RUN` 指向已有红车实例，示例采用 2026 年 12 月 22 日归档后的路径。使用其他录制时，将它替换为实际实例目录。任务定义和单元测试可独立运行，评分与媒体复核需要录制文件。

```bash
cd "$SWARM_FLOW_ROOT"
BENCH_DATA=datasets/multidrone_language
BENCH_PY=.venv-airsim/bin/python
BENCH_CASE="$BENCH_DATA/benchmarks/red_sedan"
BENCH_SKILL="$BENCH_DATA/skills/multidrone-benchmark"
BENCH_RUN="$BENCH_DATA/system/console/retired/2026-12-22/runs/2026-12-06/red_sedan_front_rear_001"

BENCH_TMP=$(mktemp -d)
"$BENCH_PY" "$BENCH_CASE/task.py" define "$BENCH_TMP/task.json"
"$BENCH_PY" -m unittest discover -s "$BENCH_CASE" -p 'test_*.py'
"$BENCH_PY" "$BENCH_CASE/task.py" score "$BENCH_RUN"
"$BENCH_PY" "$BENCH_CASE/verify.py" "$BENCH_RUN"
"$BENCH_PY" "$BENCH_SKILL/scripts/verify_media.py" "$BENCH_RUN" --require-view overview dual_fpv
```

收到生成新红车实例的请求时，运行下面的入口。它创建独立的离屏场景，执行飞行，重判并解码，最后打印新发布的实例目录。需要指定新目录时，可传 `--output`。多 GPU 主机可用 `--graphics-adapter` 指定 Vulkan 设备，冷启动用 `--startup-timeout` 指定超时秒数。新实例含 `video/demo/video.mp4` 三联示范，可用 `verify.py --require-demo` 一并核对。

```bash
"$BENCH_PY" "$BENCH_CASE/fly.py"
```

该参考实例的起点为车身坐标 `(+3, -9, 3.2)`、`(-3, -9, 3.2)` 米，终点为 `(+6.2, 0, 2.5)`、`(-6.2, 0, 2.5)` 米。Drone1 看车头，Drone2 看车尾。判定要求终止时连续共同悬停至少 1.0 仿真秒，终点误差至多 0.50 m，水平朝向误差至多 12°。已发布样本含 164 组联合观测，实测共同悬停约 2.076 s。两路原生 FPV 位于 `video/Drone1/` 和 `video/Drone2/`，同时可对照 `video/dual_fpv/`、`video/overview/` 和 `start_finish.jpg`。该例的阈值、车漆检验和相机分辨率只在复现这份定义时沿用。

检查评分是否依赖特权控制器时，在内存副本中删去所有机体的 `reference_world_ned_m`、`command_velocity_world_ned_mps`、`command_yaw_deg`，应得到与原轨迹完全相同的评分。再仅将 Drone2 首帧的五个 `first_hit_actor` 换成遮挡物，起始可见性应失败。保持位置不变，只把 Drone1 末帧速度设为 1 m/s，共同悬停也应失败。

## 新任务如何迁移

例如，用户只说“三架无人机按 1、2、3 的顺序飞过同一条地面标线，最后在另一侧排成一排”。在游戏中登记标线两端、可通行宽度和飞行方向，给三机选定起始侧与终止排的槽位。在地面投影中用实测相邻位置识别有方向的越线，并检查交点落在指定线段上。记录每机越线时刻和最终队形误差。仅有相同采样时刻、无法分辨先后时，按定义给出证据不足或提高采样率重录。反例可以保持三机末位完全正确，只交换前两机的越线顺序。全景应能同时辨认标线和各机，关键预览取越线时刻与最终编队。此例用来说明怎样从动作推导证据。

实现时从配置读取角色集合，计算所有相关机对距离。红车例中的 `NAMES`、双机距离计算、车模型探针、红色像素、车辆周围的弧线、拼图标签和各路固定尺寸都依赖那份任务。新目录优先导入共享的采集和编码组件，仅替换任务特有的定义、判定、控制与证据。当前 `ImageCapture` 支持 1 到 10 个不同机名且包含 `Drone1`，全景附在 `Drone1`。任务角色可以映射到这些仿真机名。

通用媒体检查器适配本地 `VideoSink` 的“一行联合采样对应每路一帧”格式。从 `task.json.agents` 读取机名，从每机 `camera.size_px` 读取原生分辨率。它检查所有已写出的视角目录，额外承诺的全景、拼图需用 `--require-view` 点名，这样整路缺失也能检出。若用户指定不同采样协议，按实际传感器时间戳修改对齐方式，并保存对应关系供重放。
