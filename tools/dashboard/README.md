# Swarm-Flow · 无人机构题看板

参照 `eva-sim-newtwon/tools/dashboard/` 的视觉语言与信息架构构建，用于展示 Swarm-Flow 的 UE 场景资产、无人机基准任务目录、任务空间几何/评分标准详情，以及 5 阶段构题进度与实机视频/特权指标归档。

## 启动方式

零第三方 Python 依赖（仅使用 Python 3 标准库），支持系统 `python3` 或 `.venv-airsim/bin/python`：

```bash
# 默认端口 8416 启动实时看板服务
bash tools/dashboard/dashboard.sh

# 指定端口或额外扫描的 runs 目录
bash tools/dashboard/dashboard.sh --port 8416 --runs-dir /path/to/extra_runs

# 导出单文件静态 HTML 快照（离线可直接打开）
bash tools/dashboard/dashboard.sh --export-html /tmp/swarmflow-dashboard.html
```

启动后浏览器访问：
- `http://<host>:8416/progress/` — 构题进度总览（KPI 卡片、分类/负责人/状态筛选、5 阶段进度条）
- `http://<host>:8416/tasks/` — 任务目录画廊（分布统计条形图 + 俯视空间几何 Canvas 缩略图）
- `http://<host>:8416/scenes/` — UE 场景锁定、CFS/ZW 就绪状态、注册采集站点与已验证 Actor
- `http://<host>:8416/runs/` — 自动发现的实机运行记录与视频流
- `http://<host>:8416/task/citysample_red_sedan_front_rear_v1` — 双机红车任务详情（含俯视航迹图、评测阈值、特权位姿/朝向指标与 5 路 MP4 播放器）

## HTTP API

- `GET /api/health` — 健康检查
- `GET /api/overview` — 完整看板数据（场景、站点、Actor、任务、进度统计、实机运行）
- `GET /api/tasks` / `GET /api/tasks/<task_id>` — 任务列表与单任务详情
- `GET /api/scenes` — UE 场景、站点、Actor 与环境就绪度
- `GET /api/runs` — 自动发现的运行记录
- `GET /media/runs/<root_key>/<rel_path>` — 路径受限的媒体文件服务，支持 HTTP `Range` (`206 Partial Content`) MP4 拖拽播放

## 单元测试

```bash
.venv-airsim/bin/python -m unittest discover -s tools/dashboard -p test_dashboard.py -v
```
