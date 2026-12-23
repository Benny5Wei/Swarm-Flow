# Bench 生成看板

在 `$SWARM_FLOW_ROOT` 运行 `bash datasets/multidrone_language/tools/start_capture_console.sh`，然后打开[本机看板](http://127.0.0.1:8765/)。使用用户级 `swarm-capture-console.service` 托管时可直接打开网页。[环境准备与工程恢复](../../../../HANDOFF.md)

用右上角的 **中文 / English** 切换生成看板、仿真场景和点位组的显示语言。默认中文，浏览器会记住上次选择。切换时保留已填值。任务搜索同时匹配中文原文和英文显示名。实例 ID、路径和用户填写的地标名称按原文显示。

英文和数字优先使用设备已安装的 **Futura Medium** 和 **Futura Bold**。浏览器可从看板加载随包的 [Futura Renner](fonts/FuturaRenner-Regular.woff2) 作为备用字体。[字体来源](https://github.com/noirblancrouge/Formera/tree/c1a84c9fa27b38bffc55817849646a190b3565fb) · [SIL OFL 1.1](fonts/FuturaRenner-LICENSE.txt)

## 按类型查看仿真场景

[仿真场景](http://127.0.0.1:8765/#scenes)按城市、工业与场馆、地形与遗迹、乡村、已冻结分组。筛选时当前预览继续运行。页顶的[六图对比](zoo_field_views.jpg)和[乡村对比](three_scenes.jpg)可直接查看历史首帧。

14 张卡片中，[City Sample](citysample.jpg) 和 [Soul City](soulcity.jpg) 已支持 AirSim 实时预览。点 **加载场景** 查看一张全景图和三张机载图，切换前点 **关闭场景**。选点时，在卡片点 **新建点位组**，或到 **点位组 → 选点场景** 选择地图。两个城市都能交互选点和保存，只有 **City Sample** 支持点位自动批次和服务器渲染。

9 张 UnrealZoo 来源地图显示「待接入 AirSim」，需配置可编辑工程、原始关卡和实测机位。独立漫游使用 HF `snapshot/UnrealZoo/` 中的 UE5.7 Linux ZIP 和配套预设。[AirSim 工程接入](../../FIELD_SCENES.md#airsim-工程接入) · [漫游 ZIP](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/UnrealZoo) · [安装说明](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/README.md)

红岩峡谷 `canyon`、海岸风场 `coast` 和林间瞭望塔 `forest` 的灰色卡片已冻结。仅当用户本次明确指定对应地图时，才可从命令行启动、重试或复采。[冻结规则和使用范围](../../FIELD_SCENES.md)

## 离线复核

将 `ZOO_RUN` 和 `COFLY_RUN` 分别设为已有 UnrealZoo 和 CoFly 实例目录的绝对路径。按实例类型执行对应命令。复核器读取录制时保存的任务，重算轨迹结果并逐路核对视频和时间戳，全程可离线运行。

```bash
cd "$SWARM_FLOW_ROOT"
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/unrealzoo/fly.py --verify "$ZOO_RUN"
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/cofly_l1/fly.py --verify "$COFLY_RUN"
```

## 查看进度

- **Bench 实例**按相同任务 ID 汇总，各实例保留执行节点、运行阶段、最近更新时间和输出目录。独立生成器的运行记录位于 `system/bench-jobs/`。红色轿车任务使用原来的 `benchmarks/red_sedan/fly.py` 入口即可报告进度。加载、采集、复核或发布出错时保留出错阶段。
- **历史实例**从 `runs/YYYY-MM-DD/<实例>/` 读取。看板以已有的任务、成功判定、轨迹和视频识别已发布实例。支持打开本机实例的首末帧。其他生成器接入前，产物发布后也可被发现。在新生成器中可复用 `service/bench_job.py` 的 `BenchJob`，用 `stage()` 标记阶段，用 `publish()` 移入已验证的实例目录。设置可选的 `BENCH_GPU_LABEL` 可给该进程标记执行卡。
- **采集批次**读取控制台登记的批次。展开可看计划量、已处理量、自动质检通过和未通过数、停止原因；含原子任务 ID 的清单还可按 M01、E03 等搜索和查看分项。**协作评测**显示已有指标的评测记录。顶部实例统计只计入 Bench 实例。
- **点位组**在 `/#sites`。可选择已保存点位组、查看关联采集批次，或进入本机 UE 新选点。按 `P` 锁定中心和朝向，再点静态地标；可用 `F2` 改名，在输入框外按 `Enter` 保存退出。已有选点会话可在页面刷新后重新连接。原账户权限继续适用。

## 增加 SSH 执行节点

在提供网页的机器上，将以下配置写入数据目录下的 `config/bench-nodes.json`。服务用户应能用指定的 SSH 别名和已验证的主机密钥非交互登录。SSH 端口、用户名及密钥沿用该用户的 OpenSSH 配置。远端需要 Python 3 和可读的数据目录；GPU 利用率取自可用的 `nvidia-smi`。

```json
{
  "nodes": [
    {
      "id": "gpu-02",
      "label": "GPU 服务器 02",
      "ssh_host": "bench-gpu-02",
      "data_root": "/srv/datasets/multidrone_language"
    }
  ]
}
```

在控制台空闲时重启服务加载配置。本机默认接入。每个远端独立刷新，只读取元数据，不需要在远端开放网页端口。节点失联时保留最后一次快照，失联节点上次报告的运行中或排队实例转为待确认。生成仍由各机器原有的命令或自动化流程调度。

只读接口为 `GET /api/bench/overview`。返回各节点的 `id`、`transport`、`status`、`updated_at`、`gpus`、`jobs` 和读取告警。联合识别实例时使用节点 ID 和记录 ID。页面按任务 ID 聚合不同节点的实例。
