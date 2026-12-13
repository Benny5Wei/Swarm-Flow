# FLIGHT LHF 环境打包

> 2026-11-24 空间清理：本地重复引擎归档 `FLIGHT_env_lhf.tar.gz` 及其校验文件已删除；保留完整的已解压 UE4/UE5 引擎与 7 份场景配置。下文涉及引擎归档的步骤仅适用于另行取得或重新生成归档后的迁移；场景补充包不能替代引擎资源。清理记录见 `cleanup-report-20261124.json`。


依据根目录 `env.md` 的第 1–4 节准备 Linux 环境。范围为 UE4 的
Greek_Island、Venice、SuburbNeighborhood_Day、ModularNeighborhood，以及 UE5
的 Tokyo、MiddleEast、AsianMedivalCity。保留两个官方构建的全部资源，避免在未验证
资源依赖时裁剪 PAK。不包含 `env.md` 第 5 节的 SimpleNav benchmark 开发。

## 当前状态

2026-11-17 三个 Linux 资源包已下载并解压。
实际 UE5 分卷 tar.gz 内部包含 `UnrealZoo_UE5_5_Linux_v1.0.5.zip`；
脚本会继续解压这个 ZIP，再定位引擎可执行文件。
环境归档已生成，打包进程退出码为 0，gzip 完整性和 tar 可读性检查通过，
SHA-256 保存在 `local/data/FLIGHT/FLIGHT_env_lhf.tar.gz.sha256`。
2026-11-18 已确认主机 GPU 可用；执行沙箱内看不到 NVIDIA 设备，仿真需要在
获准的主机执行环境运行。7 个场景的实时扫描结果见
`local/data/FLIGHT/scene-generation-status.json`，最终配置索引为
`local/data/FLIGHT/FLIGHT_env/scenes.json`。
依用户要求，已删除完成解压和归档的 3 个重复下载包，释放 119.66 GB，
保留共享引擎目录和最终引擎归档。删除记录见 `cleanup-report.json`。
实际执行记录保存在 `local/data/FLIGHT/preflight.json` 和
`local/data/FLIGHT/packaging-status.json`。

## 执行

从仓库根目录运行；需要 Python 3.12+、curl、tar、gzip，安装 pigz 时自动使用并行压缩。
脚本不安装软件，也不修改原始采集数据。

```bash
python3 tools/flight_packaging/package_flight.py --check
python3 tools/flight_packaging/package_flight.py
```

默认下载到 `local/data/FLIGHT/downloads/`，支持 curl 断点续传。首次执行要求至少
350 GiB 剩余空间作为初始保护；实际解压体积以官方包为准，归档前再次检查空间。
下载、解压和生成归档会保留多份数据，请预留足够空间。

也可以复用已有下载目录：

```bash
python3 tools/flight_packaging/package_flight.py --downloads /path/to/downloads
```

该目录须包含：

```text
Collection_v4_LinuxNoEditor.zip
UnrealZoo_UE5_5_Linux_v1.0.5.tar.gzaa
UnrealZoo_UE5_5_Linux_v1.0.5.tar.gzab
```

UE5 两个分卷也可以位于 `UnrealZoo_UE5_5_Linux_v1.0.5/` 子目录中。
已有完整文件会复用；下载不完整的文件使用 `.part` 后缀。

## 目录与校验

```text
local/data/FLIGHT/
├── downloads/
├── FLIGHT_env/
│   ├── UE4/                  # 原始 ZIP 完整目录结构
│   ├── UE5/                  # 分卷 tar.gz 内嵌 ZIP 解压后的完整目录结构
│   └── bundle-manifest.json # 实际可执行文件相对路径、来源、验证范围
├── FLIGHT_env_lhf.tar.gz
├── FLIGHT_env_lhf.tar.gz.sha256
├── FLIGHT_env_settings_lhf.tar.gz         # 指定 --settings-dir 后生成
├── FLIGHT_env_settings_lhf.tar.gz.sha256
├── preflight.json
└── packaging-status.json
```

这里增加 `UE4/`、`UE5/` 隔离目录，保留上游可能存在的 `LinuxNoEditor/Engine/`
与项目目录的相对关系。指南中的扁平目录只是示意，不直接据此移动二进制。
接入 SimpleNav 或生成 setting 时，使用 `bundle-manifest.json` 中
`executables` 的相对路径，前缀为解压后的 `FLIGHT_env`。

ZIP 解压过程校验 CRC；UE5 在解压前校验完整分卷 gzip 流。
内嵌 ZIP 解压成功后只清理临时解压目录中的 ZIP 包，downloads 原始分卷保留。
归档后检查 gzip 完整性、tar 可读性并生成 SHA-256。
本地 SHA-256 用于后续传输校验，不代表已对比官方发布的校验值。
脚本不会覆盖已有最终归档；已有环境目录会检查二进制后用于归档。
识别主程序时排除 `.debug`、`.sym`、`.so`，避免将 ELF 调试文件视为游戏程序。
两个引擎完整解压后会保留环境目录，即使后续检查或归档失败也可复用。
源文件首次解压时计算的校验值保存在环境内部 manifest。

```bash
cd local/data/FLIGHT
sha256sum -c FLIGHT_env_lhf.tar.gz.sha256
```

## 场景配置与运行验证

使用本地独立 Python 环境运行：

```bash
local/flight-venv/bin/python tools/flight_packaging/check_scene_generation.py
local/flight-venv/bin/python -u tools/flight_packaging/generate_scenes.py
local/flight-venv/bin/python tools/flight_packaging/organize_scenes.py
```

100G 约束针对**磁盘**。实现采用更保守的 100 GiB 下限，在低于 102 GiB 时停止，
生成期间每 0.5 秒检查一次，并禁止 core dump；单个日志文件限制 1 GiB。
空间检查不能预留磁盘，其他进程的外部写入仍会改变余量。生成器逐场景运行，
单场景上限 900 秒，复用校验通过的配置。配置扫描使用官方
`generate_env_config_batch.py` 的 `process_batch`；包装器只调整 Linux 启动、
连接生命周期、路径可移植性及图像验证。旧版 UnrealCV 服务会在首次 TCP
断开后切换到 UDS，因此扫描和图像检查复用第一次连接。

已通过 ModelScope API 核实 OpenFly_env 的 `env_*`、`LinuxNoEditor/`、
项目目录和 `Engine/` 组织方式，原始目录证据保存在 `validation/openfly-*.json`。
本包提供 `env_<场景名>/` 入口，并通过相对软链接共享已有 UE4/UE5 资源。
不重复复制二进制，也不展开资源链接创建大归档。完整布局见环境目录内的 README。

输出包括 7 份 `FLIGHT_env/settings/Track/*.json`、`scenes.json`、7 个场景入口，
以及小型补充归档 `FLIGHT_env_scenes_lhf.tar.gz` 和
`FLIGHT_env_settings_lhf.tar.gz`。原引擎归档保持不变；迁移时先解压引擎归档，
再解压场景补充包。每个场景的 `validation/<场景>/result.json` 和
`drone-rgb.png` 记录地图名、无人机、相机 ID 和 640×480 图像验证。
这项验证不代表完整 Gym reset 或 FLIGHT 闭环评测通过。

官方实际 CLI 使用 `--target_dir` 和无取值的 `--offscreen`；`env.md` 中
`--target-dir`、`--offscreen 1` 仅为原始推测，不应用于直接运行。

已有官方生成的 Track 配置时，可在首次打包时同时归档：

```bash
python3 tools/flight_packaging/package_flight.py \
  --downloads /path/to/downloads \
  --settings-dir /path/to/unrealzoo-gym/gym_unrealcv/envs/setting/Track
```

仅收录上述 7 个指定 JSON 文件，校验 JSON 语法；不会把整个 Track 目录重复打包。
若只需要在引擎归档完成后补打配置包，可从仓库根目录调用：

```bash
python3 - /path/to/Track <<'PY'
from pathlib import Path
import sys
from tools.flight_packaging.package_flight import package_settings
print(package_settings(Path(sys.argv[1]), Path('local/data/FLIGHT').resolve()))
PY
```

场景 JSON 可能包含生成机器的路径，迁移后需检查并调整到目标机器。
语法校验不代表 Gym reset 成功。应逐场景确认进程启动、drone agent
和 640×480 图像；manifest 的 `simulation_validated` 与 `validation_scope`
共同说明验证范围。实际 Gym ID 为 `UnrealTrack-<场景>-ContinuousColor-v0`，
不能直接 `gym.make("Greek_Island")`。
Linux UE5 v1.0.5 与 Windows 评测 v1.0.4 的地图一致性仍未验证。
