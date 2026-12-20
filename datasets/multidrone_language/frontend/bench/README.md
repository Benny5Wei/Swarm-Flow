# Bench 生成看板

## 按类型查看仿真场景

[下载与安装场景包（私有时需登录）](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md) · [独立窗口与黄铜花园漫游](../../FIELD_SCENES.md#获取-2026-12-20-场景增量)。漫游入口不占用 Bench 的试飞任务，也不显示为三机卡片。

在[仿真场景](http://127.0.0.1:8765/#scenes)选择 **工业与场馆**、**地形与遗迹**、**乡村** 或 **AirSim 野外**。筛选只改变卡片列表，不会中断当前预览。点击页面顶部的[六图对比](zoo_field_views.jpg)或[乡村对比](three_scenes.jpg)可直接看试飞首帧，无需加载 UE。

操作员点击卡片的预览按钮后，可查看和放大一张全景图及三张独立机载图。只看预览时点击 **关闭预览** 释放本机仿真进程。AirSim 地图的飞行器保持停桨。UnrealZoo 预览可选 **三机试飞并保存**。确认后，各机前进 8 米并共同悬停至少 1 秒，四路视频和轨迹通过复核后显示在生成看板。点位组仍使用 City Sample。详见[地图、机位和试飞范围](../../FIELD_SCENES.md)。

在工作区根目录运行 `./datasets/multidrone_language/tools/start_capture_console.sh`，打开 `http://127.0.0.1:8765/`。已由用户级 `swarm-capture-console.service` 托管时直接打开网页。原版前端封存在数据目录仓库的标签 `frontend-frozen-20261209`，本版分支为 `frontend/bench-dashboard`。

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
