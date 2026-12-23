# 三机语言指令数据集

从[协作者交接文档](../../HANDOFF.md)准备工具、恢复 UE 工程并启动控制台。下文用 `$SWARM_FLOW_ROOT` 表示克隆的 Swarm-Flow 仓库根目录。下载时按[场景版本锁](../../scenes.lock.json)选择 HF 版本，受限资源使用获授权的个人账号访问，并遵守各素材的许可条款。

## 看板与场景

[Bench 生成看板](http://127.0.0.1:8765/)可监看本机与已配置 SSH 节点的生成进度，切换中文和英文，并进入 UE 选点。[看板操作与节点配置](frontend/bench/README.md)

[仿真场景页](http://127.0.0.1:8765/#scenes)列出 14 张地图，实时预览、选点和控制均使用 Cosys-AirSim。

- [City Sample](frontend/bench/citysample.jpg) 和 [Soul City](frontend/bench/soulcity.jpg) 支持预览、交互选点和保存。只有 **City Sample** 支持点位自动批次与服务器渲染。[点位组自动采集](SITE_AUTO_COLLECTION.md)
- 9 张 UnrealZoo 来源地图展示历史封面。启用前需接入可编辑的 UE 工程、原始关卡、AirSim 插件和实测 NED 机位。[工程接入步骤](FIELD_SCENES.md#airsim-工程接入) · [六图 24 视角](frontend/bench/zoo_field_views.jpg) · [乡村三图](frontend/bench/three_scenes.jpg)
- 红岩峡谷 `canyon`、海岸风场 `coast`、林间瞭望塔 `forest` 已冻结。仅在用户本次明确点名对应场景时，才可按[场景规则](FIELD_SCENES.md)从命令行启动、重试或复采。

**独立漫游**使用 HF `snapshot/UnrealZoo/` 中的 UE5.7 Linux v3.1.5 ZIP（约 72.49 GB），配合 `snapshot/FieldScenes/` 中的 UnrealZoo 预设包，可打开 9 套预设与 11 个附加漫游入口。看板中的 9 张地图仍需单独接入 AirSim。[下载运行包](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/UnrealZoo) · [预设与三张野外关卡](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/FieldScenes) · [校验与安装](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/README.md)

**基准任务**可从 City Sample [双机红车任务](benchmarks/red_sedan/README.md)开始。已有 UnrealZoo 与 CoFly 实例可用各自的 `fly.py --verify` 离线复核轨迹及视频。[复核命令](frontend/bench/README.md#离线复核)

当前主采集工作台的正式发布格式见 [episode.json + video/](EPISODE_RELEASE.md)。仅对新的人工 Pass 生效；下文的历史目录示例不代表新发布格式。

## 服务器渲染

本地主看板的 `#sites` 页面保存 City Sample 点位组后可点击“提交服务器渲染”。提交只包含当前点位组、冻结任务清单和场景版本锁，记录先写入本地待发队列，再同步到 `bennywei/swarm-flow_temp` 的 `requests/` 和 `status/`。GPU 服务器从 `$SWARM_FLOW_ROOT` 运行 `python tools/remote_worker.py --root datasets/multidrone_language` 自动领取任务，使用无头 UE 渲染并回传 `results/<job_id>/`。完整部署步骤见仓库根目录 [HANDOFF.md](../../HANDOFF.md)。

## 历史采集流程

当前采集器为 v74。旧版 City Sample 三锚点选点流程见[场景内选点说明](MANUAL_SCENE_SELECTION.md)，2026 年 11 月的任务计划见[采集计划链路](COLLECTION_PLAN.md)。下文保留旧三机采集器的任务、目录及帧率约定，便于复核早期样本。

- **环境**：CitySample 5.8（`$SWARM_FLOW_ROOT/datasets/multidrone_language/system/releases/collection-v12-20261020/projects/CitySample`）
- **飞控接口**：Cosys-AirSim / SimpleFlight
- **历史首个组合任务**：旧 `task_catalog/M01`：一字起飞 → 三角编队 → 向前 8 米 → 回一字 → 落地；与新原子任务 M01 Hold 不同。
- **采集内容**：三机第一人称 PNG 帧及 MP4、20 Hz 轨迹、指令语义、阶段事件、以及原生 1280×720、默认 30 FPS 的自适应第三视角 PNG/高质量 MP4 和自动质检报告。

## 目录约定

- `config/`：AirSim 与采集配置
- `task_catalog/`：自然语言任务定义及结构化语义标签
- `schema/`：数据字段定义
- `tools/`：启动和采集程序
- `runs/YYYY-MM-DD/<sample_id>/`：不可变的单样本结果目录
- `episodes.jsonl`：人工 Pass 样本的可重建索引（[字段与重建命令](EPISODE_RELEASE.md#数据集索引-episodesjsonl)），兼容历史目录与当前发布格式
- `system/logs/`：环境启动日志

不将视频、截图、轨迹或临时日志写入仓库根目录或 `test-results/`；历史测试结果保留在其原目录中。


## 自适应第三视角

每个正式样本会额外写入 `video/third_person/`：

- `frames/`：原生 1280×720 场景帧；
- `third_person.mp4`：全程第三视角视频；
- `frame_timestamps.csv`：逐帧相机位置、跟踪目标、实际 FOV 与构图余量；
- `third_person_capture_summary.json`：相机坐标系校准、分辨率与 FOV 策略记录。

三架无人机也均由 AirSim settings 静态创建（而非采集时动态补建），从而确保它们都有可渲染的独立机体；第三视角画面中可以辨认全部三架。

相机**不使用固定的世界坐标机位**。采集开始时会重新校准外部相机坐标系；采集过程中相机持续跟随三机质心，依据真实运动方向更新朝向，保持高空俯视以避开 CitySample 建筑遮挡。它根据实时编队包络自动收紧或放宽 45°–75° FOV：小编队会更清晰，大编队仍保留安全画面边距，因此能覆盖起飞、变队、平飞和一字落地的完整过程。 采集器对三路 FPV 和第三视角均默认请求 **30 FPS**，这是每一路的硬性下限；采集开始时会关闭 Unreal Motion Blur。四路相机均以原生 **1920×1080** 输出，原始 PNG 是权威数据源；MP4 仅为查看便利，使用 H.264 CRF 14 / slow 高质量编码，并按实测原生仿真帧率输出（不低于 30 FPS），以保持与轨迹时间轴同步。为同时满足清晰度与真实帧率，CitySample 以 `ClockSpeed: 0.04` 慢速推进：渲染器产生的每张不同 PNG 对应一个真实仿真时刻，绝不使用补帧、重复帧或 AI 插帧冒充 30 FPS；质量门禁按仿真时间要求每路至少达到目标的 90%（即至少 27 FPS）。每一帧还会记录并校验构图占比和三机最小预计像素间距；三机在 1920 像素画面中若不能保持至少 40 像素的预计中心间距，正式样本会被质检判为不通过。

## 旧三机采集器的执行顺序

1. 启动 CitySample + AirSim：

   ```bash
   datasets/multidrone_language/tools/launch_citysample_airsim.sh \
     > datasets/multidrone_language/system/logs/citysample-airsim-launch-$(date +%F).log 2>&1
   ```

2. 仅确认 RPC 和自动创建的 `Drone1`，不产生样本：

   ```bash
   .venv-airsim/bin/python datasets/multidrone_language/tools/collect_three_drone_dataset.py --smoke
   ```

3. 先实地检查城市中的平坦、无障碍起飞区，将 `config/citysample-collection-site.json` 中的 `home_ned_m`、`ground_z_ned_m`、`site_id` 填为实测值，并将 `validated` 改为 `true`。

4. 采集一个 M01 样本：

   ```bash
   .venv-airsim/bin/python datasets/multidrone_language/tools/collect_three_drone_dataset.py \
     --task M01 --run-id M01_line_triangle_forward_line_0001
   ```

采集程序拒绝覆盖已有样本目录。`--allow-unvalidated-site` 仅供明确的受控干跑测试使用，不能作为正式数据。
