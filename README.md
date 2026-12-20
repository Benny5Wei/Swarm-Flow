# Swarm-Flow

面向多无人机仿真采集、场景选点和评测的工具集。首次使用请从 [协作者交接文档](HANDOFF.md) 开始。

**场景访问与许可**：HF 场景库为私有时，请用获授权的个人账号执行 `hf auth login`，再用 `hf auth whoami` 核对身份。能下载不代表可再分发第三方素材；请保留署名和许可声明，不要转发令牌或未经授权的副本。锁定的 HF 快照不含 72.49 GB 的 UnrealZoo 原包，安装器支持从官方获取或校验已有 ZIP。详见[访问和安装说明](HANDOFF.md#2-获取场景配置和索引)。

| 内容 | 入口 |
| --- | --- |
| UE 工程、场景清单和 FLIGHT 配置 | [Hugging Face 场景仓库](https://huggingface.co/datasets/bennywei/Swarm-Flow) · [版本锁](scenes.lock.json) |
| Bench 看板、采集服务和 UE 插件 | [datasets/multidrone_language](datasets/multidrone_language) · [看板操作](datasets/multidrone_language/frontend/bench/README.md) |
| 场景增量（独立下载） | [3 张 AirSim 关卡、9 套 UnrealZoo 预设及 11 个漫游入口](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/389f863bab8f47e1c24582afe563590d745e5507/snapshot/FieldScenes) · [安装与校验](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md) |
| UnrealZoo 三机试飞 | [运行环境与操作步骤](datasets/multidrone_language/FIELD_SCENES.md#打开和使用) · [命令行试飞与复核](datasets/multidrone_language/FIELD_SCENES.md#三机试飞和复核) · [场景预览图](datasets/multidrone_language/frontend/bench/zoo_field_views.jpg) |
| 本地生成的 UE5 野外场景 | [红岩峡谷、海岸风场、林间瞭望塔](datasets/multidrone_language/FIELD_SCENES.md) · [三机预览](http://127.0.0.1:8765/#scenes) |
| 红色轿车双机基准 | [任务、生成和评分](datasets/multidrone_language/benchmarks/red_sedan/README.md) |
| 编队规划、原生库和适配器 | [swarmcv](swarmcv) |
| 上游版本及部署补丁 | [Cosys-AirSim](patches/cosys-airsim/manifest.json) |

首版从采集仓 `44494587f9e7067de118684774576ef1853d5e0e`、`swarmcv` 工作树和配套工具导出。基线为 Linux UE 5.8.3、Cosys-AirSim 3.5.0 和采集器 v74。`collection-v12-20261020` 是工程目录名。历史文档中的分支、采集记录和旧界面描述仅适用于对应版本。

第三方源码和资源沿用各自条款。AirSim 补丁附有上游声明，编队原生模块各自保留 `COPYING` 和 `UPSTREAM.json`。
