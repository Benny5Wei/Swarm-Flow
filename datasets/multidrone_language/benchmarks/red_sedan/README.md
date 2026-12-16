# 双机观测红色轿车的车头与车尾

CitySample Big City 十字路口停着一辆 `Junction_RedSedan`。两架无人机在车的左侧空中开始任务，各自的前视相机都能看到它。Drone1 飞到车头前方，Drone2 飞到车尾后方，朝向汽车同时悬停。每个实例的完整任务参数见 `task.json`。

| 角色 | 起点（前、右、上，m） | 终点（前、右、上，m） |
|---|---|---|
| Drone1，车头 | (+3.0, −9.0, 3.2) | (+6.2, 0, 2.5) |
| Drone2，车尾 | (−3.0, −9.0, 3.2) | (−6.2, 0, 2.5) |

局部坐标原点为车辆模型枢轴，+X 指向车头。两机看向枢轴上方 0.85 m。轨迹使用公共世界 NED 米制坐标，四元数按 xyzw 排列。正偏航从北转向东。

## 成功判定

`task.py` 的 `evaluate(task, frames)` 接受逐帧的、带同一仿真时间戳的双机记录，返回整体成功值以及逐机位置、朝向、速度和可见性指标。

- 首帧两机同时可见，三维起点误差各 ≤0.35 m，速度各 ≤0.20 m/s，机头相对车辆方位的水平角误差各 ≤12°。
- 每次判定可见时，五个车身采样点中至少三个须投影到相机内，且对应的 UE 可见性射线首先命中指定轿车。车身包围盒投影范围内的红色像素还须占全图至少 0.2%。红色使用 OpenCV HSV 的 H 0–12 或 168–179、S ≥85、V ≥45。
- 记录结束时两机须连续至少 1.0 仿真秒同时可见、机头朝车且稳定悬停。沿用首帧的朝向和速度阈值，各自的三维终点误差 ≤0.50 m。
- 全程记录两机的碰撞标志和机心距离。发生碰撞、采样间距小于 2.0 m、时间倒退、图像与状态不同步或相邻采样间隔超过 0.15 s，均判失败。

## 生成与复核

从工作区根目录执行以下命令。第一条写出任务，第二条启动独立的离屏游戏并将新实例写入日期型 `runs` 目录。

```bash
BENCH=datasets/multidrone_language/benchmarks/red_sedan
.venv-airsim/bin/python "$BENCH/task.py" define /tmp/red_sedan_task.json
.venv-airsim/bin/python "$BENCH/fly.py"
# On multi-GPU headless hosts (e.g. CFS), pin a free Vulkan GPU and allow cold-cache startup:
# .venv-airsim/bin/python "$BENCH/fly.py" --graphics-adapter 4 --startup-timeout 3600
```

特权控制器在车辆坐标系中选择两条平滑弧线，使用实测机身位置与速度闭环跟踪，以 SimpleFlight 的速度和偏航指令驱动飞行。`trajectory.jsonl` 的每行对应一个联合采样，包含两机实测位姿、速度、控制目标、指令、碰撞与相机证据。`task.py` 评分同时输出每机车身局部坐标 `car_local_pos_m`、距车距离 `distance_to_car_m`、水平偏航角误差 `heading_error_deg` 与朝向点积 `facing_dot`。原生双机前视和固定全景在物理暂停时由同一批请求采集，双视角 MP4 由同一时刻的两幅前视图拼接，并同步生成 1920×1080 三联特权示范视频 `video/demo/video.mp4`。

```bash
RUN=datasets/multidrone_language/runs/2026-12-06/red_sedan_front_rear_001
.venv-airsim/bin/python "$BENCH/task.py" score "$RUN"
.venv-airsim/bin/python "$BENCH/verify.py" "$RUN"
```

`video/demo/video.mp4` 为 1920×1080 特权示范合图（左侧原生 1280×720 全景 + 右侧 Drone1 车头 / Drone2 车尾双路前视 + 实时位姿/朝向/悬停 HUD）。`video/dual_fpv/video.mp4` 左侧为 Drone1、右侧为 Drone2。`video/overview/video.mp4` 显示两架无人机与车的相对位置。`trajectory.jpg` 将实测三维航迹投影到全景首帧。`start_finish.jpg` 展示两个机载相机的首末帧。
