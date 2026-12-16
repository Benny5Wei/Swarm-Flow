# M01：三机一字起飞、三角前飞、回一字落地

CitySample Big City 实测平坦开放路面站点 `CITYSAMPLE_PLAZA_XM118_Y1P5`（世界 NED 水平起点 `[-118, +1.5]`，位于 `citysample_landmark_hub_v1` 无障碍平坦沥青通道中心，避开两侧护栏与路缘石）上的三机编队综合任务。三架无人机（`Drone1`、`Drone2`、`Drone3`）在路面以 3.0 m 间距横向一字排开，垂直起飞至 8.0 m AGL，变换为对称三角编队，保持三角编队向前飞行 8.0 m，再恢复为 3.0 m 横向一字编队并垂直降落稳定悬停/停机。任务规范读取自 `task_catalog/m01_line_triangle_forward_line.json`。

| 阶段 | Drone1（左翼，前/右/高 m） | Drone2（中/顶点，前/右/高 m） | Drone3（右翼，前/右/高 m） |
|---|---|---|---|
| `line_ground`（起始） | `(0.0, -3.0, 0.0)` | `(0.0, 0.0, 0.0)` | `(0.0, +3.0, 0.0)` |
| `line_air`（一字起飞） | `(0.0, -3.0, 8.0)` | `(0.0, 0.0, 8.0)` | `(0.0, +3.0, 8.0)` |
| `triangle`（三角编队） | `(0.0, -1.5, 8.0)` | `(+3.0, 0.0, 8.0)` | `(0.0, +1.5, 8.0)` |
| `triangle_forward`（前飞 8m） | `(+8.0, -1.5, 8.0)` | `(+11.0, 0.0, 8.0)` | `(+8.0, +1.5, 8.0)` |
| `line_forward`（恢复一字） | `(+8.0, -3.0, 8.0)` | `(+8.0, 0.0, 8.0)` | `(+8.0, +3.0, 8.0)` |
| `landed_line`（一字落地） | `(+8.0, -3.0, 0.0)` | `(+8.0, 0.0, 0.0)` | `(+8.0, +3.0, 0.0)` |

## 成功判定

`task.py` 的 `evaluate(task, frames)` 仅读取逐帧实测状态（不读取控制器参考/指令），检查以下全部 6 项：

1. `initial_ground_line`：首帧三机位于路面一字编队（水平误差 ≤ 0.40 m、AGL ≤ 0.45 m、速度 ≤ 0.20 m/s）。
2. `ordered_phases_reached`：严格按 `line_air -> triangle -> triangle_forward -> line_forward -> landed_line` 顺序由三机同时到达各阶段槽位（空中三维误差 ≤ 0.50 m、偏航角误差 ≤ 15°；落地水平误差 ≤ 0.50 m、AGL ≤ 0.45 m、速度 ≤ 0.20 m/s）。
3. `joint_terminal_landed_hold`：结尾连续至少 1.0 仿真秒三机共同稳定落地于前移 8.0 m 的横向一字编队。
4. `continuous_synchronized_sampling`：三机状态与相机时间戳严格一致且单调递增，采样间隔 ≤ 0.15 s。
5. `separation`：全程三对机间三维最小距离 ≥ 2.0 m（特权轨迹理论最小间距 ≥ 3.0 m）。
6. `airborne_collision_free`：空中阶段（AGL > 0.50 m）零碰撞。

## 运行与复核

```bash
BENCH=datasets/multidrone_language/benchmarks/m01
.venv-airsim/bin/python "$BENCH/task.py" define /tmp/m01_task.json
.venv-airsim/bin/python -m unittest discover -s "$BENCH" -p test_task.py -v
# 在 CFS 多卡节点执行实机录制：
.venv-airsim/bin/python -u "$BENCH/fly.py" \
  --graphics-adapter 0 --startup-timeout 1800 --streaming-timeout 600 --rpc-timeout 300
```

复核与媒体校验：

```bash
RUN=datasets/multidrone_language/runs/<YYYY-MM-DD>/m01_line_triangle_forward_line_<id>
.venv-airsim/bin/python "$BENCH/task.py" score "$RUN"
.venv-airsim/bin/python "$BENCH/verify.py" "$RUN" --require-demo
.venv-airsim/bin/python datasets/multidrone_language/skills/multidrone-benchmark/scripts/verify_media.py "$RUN" --require-view overview demo
```

输出 5 路同步视频：`video/Drone1/video.mp4`、`video/Drone2/video.mp4`、`video/Drone3/video.mp4`、`video/overview/video.mp4`（斜上方 3/4 全景，完整呈现垂直起降与编队演变）及 `video/demo/video.mp4`（1920×1080 四联特权示范视频：原生 720p 全景 + 三路 480×270 FPV + 五阶段进度条、实时俯视小地图与编队几何 HUD）。
