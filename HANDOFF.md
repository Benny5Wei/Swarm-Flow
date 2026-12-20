# Swarm-Flow 协作者交接

从 GitHub 克隆代码，在自己的 Linux x86_64 电脑上执行下文的 Bash 命令。恢复脚本会根据代码里的版本锁，从 Hugging Face（HF）读取配套场景。每个新终端都从 `Swarm-Flow` 根目录开始，运行 `source .venv-airsim/bin/activate` 激活已创建的环境。

[GitHub 代码](https://github.com/Benny5Wei/Swarm-Flow) · [HF 场景首页](https://huggingface.co/datasets/bennywei/Swarm-Flow) · [场景版本锁](scenes.lock.json)

| 目标 | 操作顺序 | 场景数据 |
| --- | --- | --- |
| 只看新增地图或安装野外关卡 | [增量包安装与漫游](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md) · [本地说明](datasets/multidrone_language/FIELD_SCENES.md) | 约 54.60 MB；安装器按需从上游另取 72.49 GB |
| 完整复现 CitySample 和 SoulCity | [准备环境](#1-克隆代码并准备环境) → [获取配置](#2-获取场景配置和索引) → [还原工程](#3-还原两个-ue-工程) → [启动验收](#4-启动和验收) | 31 个分包约 79.88 GB，展开约 88.07 GB |
| 开发看板或离线评测 | 第 1 节 → [第 4 节的服务与评测步骤](#4-启动和验收) | 只需代码和依赖 |
| 查看配置或核对版本 | [创建 Python 环境](#创建-python-环境) → [第 2 节](#2-获取场景配置和索引) | 约 10.53 MB |
| 独立运行 FLIGHT | [创建 Python 环境](#创建-python-环境) → 第 2 节 → [第 5 节](#5-独立运行-flight可选) | 配置及另行下载的 UnrealZoo 运行包 |
| 用自有素材组装工程 | 第 1、2 节 → [编译 AirSim](#准备-ue-并编译-airsim) → [第 6 节](#6-用自有素材组装可选) | 配置、索引和本地授权素材 |

HF 数据集设为私有时，仅限获授权的项目成员访问。无论仓库可见性如何，访问权限都不替代第三方许可；不得向非授权人员提供账号、令牌、签名链接或资产副本。打开链接显示 404 或下载遇到 401、403，请检查当前账号和令牌范围，再联系维护者核对权限。已有上个版本的工程或分包时，可直接查看[旧版复用步骤](#从旧目录升级)。

## 1. 克隆代码并准备环境

### 创建 Python 环境

参考环境为 Ubuntu、Python 3.12、CMake 3.28.6。以下命令使用本机有权限安装软件包的账户。已经具备依赖时跳过 `apt` 命令。

```bash
sudo apt-get install git python3.12-venv build-essential cmake libeigen3-dev rsync wget curl unzip zstd

git clone https://github.com/Benny5Wei/Swarm-Flow.git
cd Swarm-Flow
export SWARM_FLOW_ROOT="$PWD"
python3.12 -m venv .venv-airsim
source .venv-airsim/bin/activate
```

### 安装采集和评测依赖

```bash
git init -q Cosys-AirSim
git -C Cosys-AirSim fetch --depth 1 https://github.com/Cosys-Lab/Cosys-AirSim.git 4a6a8a21f6e16cac5723038f0b36dae5e7e3736b
git -C Cosys-AirSim checkout --detach FETCH_HEAD
python scripts/apply_airsim.py
python -m pip install ./Cosys-AirSim/PythonClient -r datasets/multidrone_language/service/requirements.txt

bash swarmcv/expert/swarm_formation/native_collection/build.sh
bash swarmcv/expert/swarm_formation/native_optimizer/build.sh
python -m unittest discover -s datasets/multidrone_language/benchmarks/red_sedan -p test_task.py
PYTHONPATH=datasets/multidrone_language/service python -m unittest discover -s datasets/multidrone_language/service/tests -p test_bench_dashboard.py
PYTHONPATH=swarmcv python -m unittest discover -s swarmcv/tests -p test_config.py
```

补丁脚本按顺序应用采集端和部署端差异，成功时打印 `Verified 11 patched files`。上面三组检查分别覆盖红轿车评分、看板、编队配置，预期依次通过 5、4、2 项。后续命令假定已执行 `source .venv-airsim/bin/activate`。

## 2. 获取场景配置和索引

在线下载和离线交付使用相同的目录结构。`--metadata-dir` 指向下表中三个目录的上一级。场景资源按相应的 Epic/Fab、UE 和第三方授权使用。

| HF 目录 | 内容 |
| --- | --- |
| [configs/](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/main/configs) | `CitySample/` 的地标、车辆和采集参数，`Blocks/` 的 SoulCity 设置，`FLIGHT_env/` 的七套配置和启动入口，`FieldScenes/` 的地图、验证和增量包校验值 |
| [metadata/](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/main/metadata) | 版本和地图 `scenes.json`、发布清单 `manifest.json`、逐文件索引 `files.jsonl.gz`、自有素材改动清单 `project_changes.json` |
| [snapshot/](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/main/snapshot) | `CitySample/base/` 的 28 包，以及 `CitySample/custom/`、`Blocks/`、`shared/` 各 1 包；另有 `FieldScenes/` 下的两份可选增量，单独安装 |

### 方式 A · 从 HF 下载

需要登录时请使用自己的 HF 账号，令牌仅需具备该库读取权限。已有凭据时跳过 `hf auth login`，无需登录时可跳过两条 `hf auth` 命令。请保留原作者署名和许可声明；商业使用、训练或再次分发前需核对各项资产的适用许可。

```bash
unset SCENE_COPY
python -m pip install 'huggingface_hub==2.4.0'
hf auth login
hf auth whoami
python scripts/restore_scenes.py --download
```

`--download` 仅下载锁定版本的配置、索引和说明，保存在 `.scenes/<HF 提交号>/`。脚本先用 `scenes.lock.json` 中的 SHA-256 校验 `metadata/manifest.json`，再逐一校验清单中的 41 个文件。成功时显示 `Verified 42 HF files`。第 3 节的 `--download --full` 会下载全部分包，只自动解开 31 个基础包；`optional_archives` 中的场景增量需按下文单独安装。

### 方式 B · 使用授权离线副本

把 `scenes.lock.json` 的 `revision` 发给维护者，索取对应版本的 `README.md`、`configs/` 和 `metadata/`。完整还原还需 `snapshot/` 下的 31 个分包。维护者可从 `.scenes/<HF 提交号>/` 复制这些文件，跳过 `.cache/`。收到后将下面的路径换成含 `README.md` 的场景副本根目录。

```bash
export SCENE_COPY=/absolute/path/to/scene-copy
python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY"
```

看到 `Verified 42 HF files` 后即可继续。第 3、5 节的命令会读取 `SCENE_COPY`，换终端时重新导出这个变量。离线副本替代 HF 下载，AirSim 依赖和 FLIGHT 运行包仍需单独准备。

### 从旧目录升级

本地版本锁指向 HF 提交 [`389f863`](https://huggingface.co/datasets/bennywei/Swarm-Flow/commit/389f863bab8f47e1c24582afe563590d745e5507)，复用了 `8681505` 和 `9b03a78` 的全部 31 个基础分包。使用新锁时先用方式 A 或 B 获取 42 个配套文件。只需新增地图时可直接下载 `FieldScenes/`，不必更改旧锁或重下基础快照。

**已经装好两个工程**时，直接执行下面的校验。通过后可进入第 4 节。

```bash
python scripts/restore_scenes.py --verify-projects --exact ${SCENE_COPY:+--metadata-dir "$SCENE_COPY"}
```

**已下载旧版分包，准备首次解压**时，把下方 `old_snapshot` 改成旧版 `snapshot/` 的绝对路径。在新版副本根目录下建立链接，然后在同一终端按第 3 节操作。请保留链接指向的旧目录。

```bash
old_snapshot="$PWD/.scenes/9b03a78cca42466bb81002e1ba3585dafe630061/snapshot"
revision=$(python -c 'import json; print(json.load(open("scenes.lock.json"))["revision"])')
export SCENE_COPY="${SCENE_COPY:-$PWD/.scenes/$revision}"
if [[ -d "$old_snapshot" && ! -e "$SCENE_COPY/snapshot" ]]; then
    ln -sT "$old_snapshot" "$SCENE_COPY/snapshot"
fi
```

## 3. 还原两个 UE 工程

### 准备 UE 并编译 AirSim

在本机安装带 Linux 编译工具链的 UE 5.8.3，准备能运行 Vulkan 的显卡和驱动。分包和解压后的工程共需约 168 GB，另需预留引擎、编译和着色器缓存空间。将下方路径改成直接包含 `Engine/` 的 UE 安装根目录。

```bash
ln -s /path/to/UnrealEngine-5.8.3 UE5
test -x UE5/Engine/Binaries/Linux/UnrealEditor
bash Cosys-AirSim/setup.sh
bash build-airsim.sh
```

上游 `setup.sh` 联网下载 rpclib、Eigen 和车辆资源。`build-airsim.sh` 使用 UE 自带的 Clang 编译 AirLib 和上游 Blocks。使用自有素材的协作者可从这里转到第 6 节。

### 恢复、校验并构建工程

```bash
if [[ -n "${SCENE_COPY:-}" ]]; then
    python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY" --full
    python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY" --verify-projects --exact
else
    python scripts/restore_scenes.py --download --full
    python scripts/restore_scenes.py --verify-projects --exact
fi
bash scripts/build_projects.sh
```

`--full` 读取 `metadata/manifest.json` 的 `archives` 列表，逐包核验 SHA-256 并按 `metadata/files.jsonl.gz` 解压。成功时打印 `Verified 151538 project files`。中断后可重新执行同一命令。已有文件会先校验，遇到内容冲突时先备份本地改动，再移走提示中有差异的文件重试。

工程安装在 `datasets/multidrone_language/system/releases/collection-v12-20261020/projects/`。`Blocks/Plugins/AirSim` 提供两套工程共享的插件，`ManualSceneSelection` 指向仓库中的自研源码。构建脚本依次编译两个 Editor 目标和选点插件，日志在 `logs/`。移动目录或更换 UE 安装后需要重新构建。

| 工程 | 预期地图 | 验收内容 |
| --- | --- | --- |
| CitySample | `/Game/Map/Big_City_LVL` | 红轿车、白卡车、街角立钟、广场遮阳伞、施工箭头牌 |
| Blocks | `/Game/SoulCity/Maps/LV_Soul_Slum` | Soul City 街区和 AirSim 游戏模式 |

完整快照已包含车辆和地标实例。可用 `./launch-citysample-editor.sh` 和 `./launch-soulcity.sh --editor` 分别查看地图，关闭前一个窗口再切换。`./launch-blocks.sh` 打开上游 Blocks 示例。首次启动会编译着色器。

### 场景增量与独立漫游（可选）

[下载和解压指南](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md) · [机位与关卡索引](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/scenes.json)。以下命令只取两个可选包和九个配套文件；不要将它们写入指向旧快照的软链接。

```bash
hf download bennywei/Swarm-Flow --repo-type dataset --revision 389f863bab8f47e1c24582afe563590d745e5507 \
  --include '*/FieldScenes/*' --local-dir field-pack
(cd field-pack && sha256sum -c configs/FieldScenes/SHA256SUMS)
```

`airsim-field.tar.zst` 提供三张已生成关卡；`unrealzoo-presets.tar.zst` 提供 9 套三机预设与漫游工具（含黄铜花园等 11 个附加入口）。UnrealZoo 共用 UE5.7 Linux v3.1.5 运行包，上游 ZIP 约 72.49 GB，不在本次锁定的快照中，且不能与第 5 节的 FLIGHT 版本混用。独立漫游无需 UE 编辑器或控制台。

上面下载后，在工作区根运行 `python3 field-pack/configs/FieldScenes/install_unrealzoo.py --download`。先读[许可和来源](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/UnrealZoo-NOTICE.md)，首次安装建议留 150 GB。安装器只在缺包时从原作者处下载，支持续传，解压时校验 138 个运行文件。离线用 `--archive /path/to/UnrealZoo_UE5_7_Linux_v3.1.5.zip` 替代 `--download`。

要在 Bench 中加载 UnrealZoo 三机预览或试飞，请先完成第 1 节的 Python 环境和依赖安装。首次使用时，在仓库根目录获取固定版本的 Gym 源码（已有该版本请跳过前三条命令），再安装独立运行依赖：

```bash
git init -q atom_skill/local/third_party/unrealzoo-gym
git -C atom_skill/local/third_party/unrealzoo-gym fetch --depth 1 https://github.com/UnrealZoo/unrealzoo-gym.git 01f56d4180c8dba2f5ca65430a61cb59e76b2ba0
git -C atom_skill/local/third_party/unrealzoo-gym checkout --detach FETCH_HEAD
datasets/multidrone_language/tools/install_unrealzoo_runtime.sh
```

按第 4 节启动控制台，在 **仿真场景** 中选择地图。只看画面时点击 **关闭预览**；要保存轨迹和四路视频时，点击 **三机试飞并保存** 并确认。[命令行操作与复核](datasets/multidrone_language/FIELD_SCENES.md#三机试飞和复核)。

### 从源生成 AirSim 野外关卡（可选）

完成 Blocks 工程构建后，可在本地生成红岩峡谷、海岸风场和林间瞭望塔。这三张图由仓库内的生成脚本提供，现有 HF 快照只需照常还原一次。首次构建按场景获取并校验 Poly Haven 纹理，森林需 UE 5.8 ArchVis 模板。只构建单图时把 `all` 换成 `canyon`、`coast` 或 `forest`。

```bash
datasets/multidrone_language/tools/field_scenes/build.sh all
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/check.py all --geometry-only
```

服务启动后打开 [仿真场景页](http://127.0.0.1:8765/#scenes)。离线缓存、窗口模式、三机试飞和适用范围见[野外场景说明](datasets/multidrone_language/FIELD_SCENES.md)。

## 4. 启动和验收

新装 CitySample 首次加载要构建 Nanite 网格和着色器，可能超过默认的 600 秒。首次启动用下方命令将等待上限调到 1 小时。缓存生成后可直接执行启动脚本。

```bash
SWARM_FLOW_UE_STARTUP_TIMEOUT_SECONDS=3600 ./datasets/multidrone_language/tools/start_capture_console.sh
```

浏览器打开 `http://127.0.0.1:8765/` 查看 Bench 生成看板。新工作区的历史任务列表可以为空。在另一个终端检查服务和可用场景。

```bash
curl -fsS http://127.0.0.1:8765/api/health
curl -fsS http://127.0.0.1:8765/api/scenes
curl -fsS http://127.0.0.1:8765/api/bench/overview
```

核对采集器版本 `74` 及 `citysample`、`soulcity` 两个入口。HTTP 检查只确认服务可用。完成 UE 构建后，打开 `http://127.0.0.1:8765/#sites`，进入本机 UE 选点，等地图加载后用 `P` 锁定中心和朝向，点选地标，按 `Enter` 保存。采集服务使用本地 RPC `41461`，独立 SoulCity 启动脚本使用 `41451`。UE 启动异常时查看 `datasets/multidrone_language/system/console/runtime/<时间>/ue.log` 和 `launcher.log`。停止控制台用 `Ctrl+C`。

双机基准可先离线生成任务，再按 [红轿车基准说明](datasets/multidrone_language/benchmarks/red_sedan/README.md) 运行仿真、评分和复核。

```bash
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/red_sedan/task.py define /tmp/red_sedan_task.json
```

## 5. 独立运行 FLIGHT（可选）

使用第 1 节的 Python 3.12 环境、`curl` 和第 2 节的配置即可单独准备 FLIGHT。HF 的 `configs/FLIGHT_env/` 提供 7 个入口和运行包清单。UE4、UE5 的 UnrealZoo Linux 运行包解压共约 122.48 GB，下载和解压时还需临时空间。

### 首次获取运行包

已有运行包时，把 `UE4/` 和 `UE5/` 放在代码仓库的 `FLIGHT_env/` 下，跳到下一步。首次安装时，下面的命令按清单校验三个上游文件，解开 UE4 ZIP、UE5 分卷和内嵌 ZIP，并创建 `FLIGHT_env/`。如果该目录已存在，解压工具会停止，请先核对目录内容。

```bash
python - <<'PY'
import json
import os
from pathlib import Path
from atom_skill.tools.flight_packaging import package_flight as pkg

rev = json.loads(Path('scenes.lock.json').read_text())['revision']
scene_dir = Path(os.environ.get('SCENE_COPY') or Path('.scenes') / rev)
manifest = json.loads((scene_dir / 'configs/FLIGHT_env/bundle-manifest.json').read_text())
cache = Path('downloads/UnrealZoo')
if pkg.SOURCES != manifest['sources']:
    raise SystemExit('上游地址与版本清单不一致')
pkg.download_sources(cache)
for item in manifest['sources']:
    if pkg.sha256(pkg.locate_download(cache, item)) != manifest['source_checksums'][item['file']]:
        raise SystemExit(item['file'] + ' 校验失败')
pkg.extract_engines(cache, Path('FLIGHT_env'))
print(pkg.inspect_engines(Path('FLIGHT_env')))
PY
```

### 安装配置并启动 Tokyo

```bash
python scripts/restore_scenes.py --flight ${SCENE_COPY:+--metadata-dir "$SCENE_COPY"}
bash FLIGHT_env/env_Tokyo/start.sh
```

`--flight` 将配置安装到本机 `FLIGHT_env/`。确认 `UE4 ready`、`UE5 ready` 和 `Prepared 14 FLIGHT links`。其他场景可在 `FLIGHT_env/scenes.json` 查看，使用对应的 `FLIGHT_env/env_*/start.sh` 启动。

## 6. 用自有素材组装（可选）

已使用 `--full` 的协作者可以跳过本节。若本地已有匹配版本的 City Sample 5.8 和 Soul City，先完成第 2 节及 AirSim 构建。脚本按 `metadata/project_changes.json` 应用工程改动。第一个参数指向包含 `CitySample.uproject` 的目录，第二个参数指向包含 `Maps/LV_Soul_Slum.umap` 的目录。

```bash
python scripts/restore_scenes.py --citysample /path/to/CitySample --soulcity /path/to/Content/SoulCity ${SCENE_COPY:+--metadata-dir "$SCENE_COPY"}
python scripts/restore_scenes.py --verify-projects ${SCENE_COPY:+--metadata-dir "$SCENE_COPY"}
bash scripts/build_projects.sh
./launch-citysample-editor.sh
```

该路径校验 151,525 个基础文件。剩余 13 个资源由 UE 生成。在 CitySample 编辑器中依次执行下列 Python 文件，路径均相对 `datasets/multidrone_language/system/`。每步确认成功后再继续。

1. `two_junction_cars/visibility/build_body.py` 构建轿车车身。
2. `two_junction_cars/place_ue.py` 首次放置两辆车。已有车辆时跳过此步。
3. `two_junction_cars/cargo/fit.py` 安装白卡车货厢。
4. `two_junction_cars/verify_ue.py` 重新加载并核验两车，确认输出 `PAIR_VERIFIED`。
5. `open_landmarks_20261202/place_ue.py` 放置三个地标，确认输出 `OPEN_SURVEY_PLACED`。

关闭编辑器后执行 `bash datasets/multidrone_language/system/open_landmarks_20261202/run_game.sh check`，再运行 `python datasets/multidrone_language/system/open_landmarks_20261202/check_published.py` 检查实景视线、截图与插件坐标。重新生成的实例会分配新 GUID，按标签、位置与几何特征核对。`--exact` 仅用于原始完整快照。

## 7. 协作更新

用 `git rev-parse HEAD` 和 `scenes.lock.json` 的 `revision` 记录一对可复现版本。代码改动走 GitHub 分支。运行记录、账号、个人点位库、UE 安装和编译输出留在本机。

场景维护者在 HF 的 `configs/` 更新配置，在 `snapshot/` 更新有变动的分包。工程内容有改动时，同步更新 `metadata/files.jsonl.gz` 和 `metadata/scenes.json`。清单内路径均相对 HF 仓库根目录。

HF 首页 `README.md` 也参与校验。每次发布前更新 `metadata/manifest.json` 中对应文件的大小和 SHA-256，连同变更一起提交到 HF。然后将 `revision`、`manifest_path` 和 `manifest_sha256` 写入 GitHub 的 `scenes.lock.json`，按第 2、3 节验证。回滚时在新目录检出目标 GitHub 提交，按对应版本锁重新恢复。

## 主看板与内网 GPU 副看板

主看板仍运行在 `http://127.0.0.1:8765/`，入口 `#sites` 用 UE 选点，保存点位组后在点位详情中点击“提交服务器渲染”。主看板只会提交当前选中的点位组，已有历史点位不会后台自动外传。

提交记录会先写入 `datasets/multidrone_language/system/console/remote/jobs/JOB_<id>.json`，再由本机后台同步到 ModelScope 数据集 `bennywei/swarm-flow_temp`。请求路径是 `requests/JOB_<id>.json`，状态路径是 `status/JOB_<id>.json`，结果路径是 `results/JOB_<id>/`。请求包含完整点位快照、冻结任务清单和 `scenes.lock.json`，每份请求都有 SHA-256 摘要。ModelScope 登录使用官方 SDK 的本机凭据，不把 token 写入仓库。

主看板所在机器首次启用同步时执行以下命令。登录写入当前用户的 ModelScope 凭据，服务会继续上传已有待发任务。

```bash
cd /path/to/Swarm-Flow
source .venv-airsim/bin/activate
modelscope login
systemctl --user restart swarm-capture-console.service
```

### 内网 GPU 服务器

在与 GitHub 代码版本一致的 Linux x86_64 工作区执行以下命令。工作区需要 UE、Cosys-AirSim、`.venv-airsim`、目标场景资产和 ModelScope 写入权限。

```bash
cd /path/to/Swarm-Flow
git pull --ff-only origin main
source .venv-airsim/bin/activate
python -m pip install -r datasets/multidrone_language/service/requirements.txt
modelscope login
python tools/remote_worker.py --root datasets/multidrone_language
```

首次登录时，`modelscope login` 会隐藏提示输入凭据，并保存在当前用户的本机配置中。更新已安装的 worker 服务后，执行 `systemctl --user daemon-reload && systemctl --user restart swarmflow-remote-worker.service`。

长期运行可以安装仓库附带的用户级 systemd 模板。

```bash
mkdir -p ~/.config/systemd/user
cp tools/swarmflow-remote-worker.service.example ~/.config/systemd/user/swarmflow-remote-worker.service
systemctl --user daemon-reload
systemctl --user enable --now swarmflow-remote-worker.service
systemctl --user status swarmflow-remote-worker.service
```

也可以只领取一次任务进行检查。

```bash
python tools/remote_worker.py --root datasets/multidrone_language --once
```

worker 会自动校验点位快照，复用现有 `SiteCampaigns` 和批次采集器，使用 `-RenderOffscreen -nosound` 启动 UE，并把批次摘要、逐条 episode 目录、视频、轨迹、配置和 SHA-256 清单上传到同一 ModelScope 数据集。它以 `system/console/service.lock` 保证单实例运行。副看板可用以下命令启动，显示本地 worker 镜像及任务阶段。

```bash
bash tools/dashboard/dashboard.sh --root "$PWD" --host 0.0.0.0 --port 8416
```

不要把企业内网地址、服务器路径或 ModelScope token 写入 `config/bench-nodes.json`、任务请求或仓库。副看板展示的状态包括排队、领取、GPU 渲染、完成和失败。完成后主看板会在自动刷新时显示结果清单。

主看板和副看板当前的 ModelScope 目标固定为公开数据集 `bennywei/swarm-flow_temp`。如果改用私有仓库，在两端设置 `SWARMFLOW_MODELSCOPE_REPO`，并分别用官方 SDK 登录。
