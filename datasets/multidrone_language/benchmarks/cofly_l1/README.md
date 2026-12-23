# CoFly-S L1 历史案例与离线复核

2026 年 12 月 21 日的试采计划已于 12 月 22 日停用。以下五个案例保留了任务定义和离线评分。每个实例有三路机载视频及一路全景。

| 案例 | 任务 | 场景 | 复核内容 |
| --- | --- | --- | --- |
| `stadium` | L1-1 | 灯光球场 | 三机到达指定观测位的时差与共同悬停 |
| `cargo_port` | L1-1 | 夜间货港 | 三机到达指定观测位的时差与共同悬停 |
| `retreat` | L1-2 | 海岸风场 | 后撤距离、队形和间距 |
| `orbit` | L1-3 | 海岸风场 | 顺时针转角、半径误差和反向回摆 |
| `expand` | L1-5 | 红岩峡谷 | 前进中从纵队展开为横队，检查前速、间距和终态 |

## 离线使用

按[交接文档](../../../../HANDOFF.md#1-克隆代码并准备环境)安装依赖，在 `datasets/multidrone_language` 目录执行。`--define` 可使用表中的任一案例名，输出 JSON 任务定义。

```bash
PY=../../.venv-airsim/bin/python
B=benchmarks/cofly_l1
"$PY" -m unittest discover -s "$B" -v
"$PY" "$B/fly.py" --define expand
```

复核时将示例路径替换为已归档的完整实例目录。可在 `--verify` 后依次传入多个目录。

```bash
"$PY" "$B/fly.py" --verify /path/to/cofly_episode
```

复核工具读取 `task.json`、`scene.json`、`trajectory.jsonl` 以及 AirSim 的 `telemetry.jsonl` 或 UnrealZoo 的 `navigation.json`，重新评分并与 `success.json` 比较。随后检查 `start_finish.jpg`、四路 `video/<视角>/video.mp4`、`timestamps.csv` 和仿真时钟。原始实例由采集端保存。

`stadium` 和 `cargo_port` 仅供离线复核。`retreat` 和 `orbit` 依赖 `coast`，`expand` 依赖 `canyon`，对应野外关卡已冻结。实时操作遵循[场景规则](../../FIELD_SCENES.md)。

[任务入口](fly.py) · [野外评分](field_task.py) · [复核合辑](review.py) · [测试用例](test_cofly.py)
