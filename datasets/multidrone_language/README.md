# 三机语言指令数据集

**场景下载**：私有库需先用获授权的账号执行 `hf auth login`，读取权限不代表可转发素材。[Hugging Face 增量包](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/389f863bab8f47e1c24582afe563590d745e5507/snapshot/FieldScenes) · [校验、安装与独立漫游](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md)。3 张 AirSim 关卡和 9 套 UnrealZoo 预设可单独下载；黄铜花园等 11 个附加入口仅供漫游。[安装器](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md)可从 UnrealZoo 官方获取 72.49 GB 原包，支持断点续传和离线校验。锁定的 HF 快照不含该 ZIP。

**UE5 场景**：在[仿真场景页](http://127.0.0.1:8765/#scenes)按类型预览。UnrealZoo 除三张乡村图外，另有夜间货港、管廊厂区、灯光球场、沙海神庙、云岭遗迹和极地冰湾，均支持独立 Bench 三机试飞、轨迹及四路视频复核。AirSim 保留 City Sample、Soul City、红岩峡谷、海岸风场和林间瞭望塔。[六图 24 视角](frontend/bench/zoo_field_views.jpg) · [乡村三图](frontend/bench/three_scenes.jpg) · [选图与试飞记录](FIELD_SCENES.md)。

**Bench 生成看板**是当前控制台首页。可监看本机与已配置 SSH 节点的生成进度，并进入 UE 选择点位组。[使用说明与 SSH 节点配置](frontend/bench/README.md)

**双机 benchmark** 在 CitySample 中分别飞到同一辆红色轿车的车头和车尾并朝车悬停。[任务定义、成功判定和实例复核](benchmarks/red_sedan/README.md)

**按点位全自动仿真试采**：只选整队出生点、朝向和一个静态地标；使用方法与已接通的技能见[点位组自动采集](SITE_AUTO_COLLECTION.md)。

当前主采集工作台的正式发布格式见 [episode.json + video/](EPISODE_RELEASE.md)。仅对新的人工 Pass 生效；下文的历史目录示例不代表新发布格式。

> **2026-11-12 场景内选点首版**：已加入 UE 窗口中移动视角并手动选出生点、地标和接近点的流程。源码采集器版本为 v52；使用方法与尚待实机验收的范围见 [场景内选点说明](MANUAL_SCENE_SELECTION.md)。

> **当前采集计划（2026-11-15）**：见 [采集计划链路](COLLECTION_PLAN.md)，版本 `20261115-airborne5hz4`。collector v56已于11月16日实机短测通过并加载在线服务，按仿真时间5 Hz直接取图和保存，空中编队出生、高频控制与安全检查继续保留。实现和验收边界见 [5 Hz说明](system/capture_5hz_20261115/REPORT.md)。以下为历史三机采集器说明，旧帧率与组合任务不代表当前协议。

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

## 首次执行顺序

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

### 主看板与服务器渲染

本地主看板的 `#sites` 页面保存点位组后可点击“提交服务器渲染”。提交只包含当前点位组、冻结任务清单和场景版本锁，记录先写入本地待发队列，再同步到 `bennywei/swarm-flow_temp` 的 `requests/` 和 `status/`。内网 GPU 服务器运行 `python tools/remote_worker.py --root datasets/multidrone_language` 自动领取任务，使用无头 UE 渲染并回传 `results/<job_id>/`。完整部署步骤见仓库根目录 [HANDOFF.md](../../HANDOFF.md)。
