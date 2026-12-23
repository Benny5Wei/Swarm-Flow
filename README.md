# Swarm-Flow

面向多无人机仿真采集、场景选点和评测的工具集。首次使用请从 [协作者交接文档](HANDOFF.md) 开始。

本地主看板支持在 City Sample 和 Soul City 中交互选点、保存点位组。City Sample 还支持自动批次和提交到内网 GPU 服务器渲染。两端通过 ModelScope 同步任务进度与结果。[已有环境升级](HANDOFF.md#已有环境升级) · [主看板与内网 GPU 副看板](HANDOFF.md#主看板与内网-gpu-副看板)

HF 提供两个 UE 基础工程（31 个分包，共 79.88 GB）和独立漫游用的 [UnrealZoo 完整运行包（72.49 GB）](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/UnrealZoo)。恢复脚本按用途下载。请保留素材署名和许可声明。[获取配置和索引](HANDOFF.md#2-获取场景配置和索引) · [独立漫游](HANDOFF.md#场景增量与独立漫游可选)

| 内容 | 入口 |
| --- | --- |
| UE 工程、场景清单和 FLIGHT 配置 | [Hugging Face 场景仓库](https://huggingface.co/datasets/bennywei/Swarm-Flow) · [版本锁](scenes.lock.json) |
| Bench 看板、采集服务和 UE 插件 | [datasets/multidrone_language](datasets/multidrone_language) · [看板操作](datasets/multidrone_language/frontend/bench/README.md) |
| 场景增量（独立下载） | [3 张 AirSim 关卡、9 套 UnrealZoo 预设及 11 个漫游入口](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/FieldScenes) · [安装与校验](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/README.md) |
| 9 张 UnrealZoo 来源地图 | [待接入 AirSim 的工程要求](datasets/multidrone_language/FIELD_SCENES.md#airsim-工程接入) · [历史记录的离线复核](datasets/multidrone_language/FIELD_SCENES.md#历史记录的离线复核) · [场景预览图](datasets/multidrone_language/frontend/bench/zoo_field_views.jpg) |
| 野外关卡（已冻结） | [红岩峡谷、海岸风场、林间瞭望塔](datasets/multidrone_language/FIELD_SCENES.md#airsim野外关卡已冻结) |
| CoFly-S 历史案例 | [任务定义与四路视频复核](datasets/multidrone_language/benchmarks/cofly_l1/README.md) |
| 红色轿车双机基准 | [任务、生成和评分](datasets/multidrone_language/benchmarks/red_sedan/README.md) |
| 编队规划、原生库和适配器 | [swarmcv](swarmcv) |
| 上游版本及部署补丁 | [Cosys-AirSim](patches/cosys-airsim/manifest.json) |

首版从采集仓 `44494587f9e7067de118684774576ef1853d5e0e`、`swarmcv` 工作树和配套工具导出。基线为 Linux UE 5.8.3、Cosys-AirSim 3.5.0 和采集器 v74。`collection-v12-20261020` 是工程目录名。历史文档中的分支、采集记录和旧界面描述仅适用于对应版本。

第三方源码和资源沿用各自条款。AirSim 补丁附有上游声明，编队原生模块各自保留 `COPYING` 和 `UPSTREAM.json`。
