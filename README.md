# Swarm-Flow

面向多无人机仿真采集、场景选点和评测的工具集。首次使用请从 [协作者交接文档](HANDOFF.md) 开始。

| 内容 | 入口 |
| --- | --- |
| UE 工程、场景清单和 FLIGHT 配置 | [Hugging Face 私有数据集](https://huggingface.co/datasets/bennywei/Swarm-Flow) · [版本锁](scenes.lock.json) |
| Bench 看板、采集服务和 UE 插件 | [datasets/multidrone_language](datasets/multidrone_language) · [看板操作](datasets/multidrone_language/frontend/bench/README.md) |
| 本地生成的 UE5 野外场景 | [红岩峡谷、海岸风场、林间瞭望塔](datasets/multidrone_language/FIELD_SCENES.md) · [三机预览](http://127.0.0.1:8765/#scenes) |
| 红色轿车双机基准 | [任务、生成和评分](datasets/multidrone_language/benchmarks/red_sedan/README.md) |
| 编队规划、原生库和适配器 | [swarmcv](swarmcv) |
| 上游版本及部署补丁 | [Cosys-AirSim](patches/cosys-airsim/manifest.json) |

首版从采集仓 `44494587f9e7067de118684774576ef1853d5e0e`、`swarmcv` 工作树和配套工具导出。基线为 Linux UE 5.8.3、Cosys-AirSim 3.5.0 和采集器 v74。`collection-v12-20261020` 是工程目录名。历史文档中的分支、采集记录和旧界面描述仅适用于对应版本。

第三方源码和资源沿用各自条款。AirSim 补丁附有上游声明，编队原生模块各自保留 `COPYING` 和 `UPSTREAM.json`。
