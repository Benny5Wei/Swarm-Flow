# Swarm-Flow 协作者交接

| 你拿到的链接 | 用途 |
| --- | --- |
| [GitHub · Benny5Wei/Swarm-Flow](https://github.com/Benny5Wei/Swarm-Flow) | 克隆代码、安装工具、编译、启动看板和采集服务。 |
| [Hugging Face · bennywei/Swarm-Flow](https://huggingface.co/datasets/bennywei/Swarm-Flow) | 提供两个 UE 工程的完整快照和 FLIGHT 配置。当前数据集属于个人私有仓库，打开链接显示 404 时，请向维护者索取第 2 节所述的授权离线副本。 |

只开发看板或离线评测，完成第 1 节后可直接到第 4 节。复现 CitySample、SoulCity 和五个定制实例，按第 1 至 4 节顺序操作。独立运行 FLIGHT 请看第 5 节。下文使用 Linux x86_64 和 Bash，每个新终端都要先进入 `Swarm-Flow` 根目录。

## 1. 克隆并做离线检查

参考环境为 Ubuntu、Python 3.12、CMake 3.28.6。以下命令使用本机有权限安装软件包的账户。已经具备依赖时跳过 `apt` 命令。

```bash
sudo apt-get install git python3.12-venv build-essential cmake libeigen3-dev rsync wget curl unzip zstd

git clone https://github.com/Benny5Wei/Swarm-Flow.git
cd Swarm-Flow
export SWARM_FLOW_ROOT="$PWD"
python3.12 -m venv .venv-airsim
source .venv-airsim/bin/activate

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

## 2. 准备 UE 和私有数据集

在本机安装带 Linux 编译工具链的 UE 5.8.3，准备能运行 Vulkan 的显卡和驱动。把下方路径改为 UE 安装根目录，里面应直接包含 `Engine/`。项目成员按相应的 Epic/Fab、UE 和第三方授权使用场景。完整场景分包约 79.88 GB，解压后约 88.07 GB，两者共需约 168 GB，另需预留引擎、编译和着色器缓存空间。

```bash
ln -s /path/to/UnrealEngine-5.8.3 UE5
test -x UE5/Engine/Binaries/Linux/UnrealEditor
```

### 直接读取 HF

能在个人账号下打开数据集文件列表时，在本机使用自己的只读凭据登录。

```bash
python -m pip install 'huggingface_hub==2.4.0'
hf auth login
hf auth whoami
python scripts/restore_scenes.py --download
```

脚本根据 [scenes.lock.json](scenes.lock.json) 下载固定提交的配置和索引到 `.scenes/<提交号>/`，先校验 `manifest.json`，再逐一校验 32 个元数据文件。

### 使用授权离线副本

[HF 个人私有仓库默认仅所有者可读](https://huggingface.co/docs/hub/repositories-settings)。出现 401、403 或 404 时，把 `scenes.lock.json` 的 `revision` 发给维护者，索取该版本的场景目录。维护者从 `.scenes/<提交号>/` 交付 33 个配置和索引文件及 `snapshot/` 下的 31 个分包，排除 `.cache/`。

```bash
export SCENE_COPY=/absolute/path/to/scene-copy
python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY"
```

将 `/absolute/path/to/scene-copy` 改成包含 `manifest.json` 和 `snapshot/` 的绝对路径。离线方式跳过 HF 登录。第 3 节会自动读取 `SCENE_COPY`。使用新终端时需重新设置这个变量。

## 3. 还原两个 UE 工程

先构建 AirSim。上游 `setup.sh` 需要网络，下载 rpclib、Eigen 和车辆资源。场景离线副本仅替代 HF 下载。`build-airsim.sh` 使用 UE 自带的 Clang 编译 AirLib 和上游 Blocks。

```bash
bash Cosys-AirSim/setup.sh
bash build-airsim.sh

if [[ -n "${SCENE_COPY:-}" ]]; then
    python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY" --full
    python scripts/restore_scenes.py --metadata-dir "$SCENE_COPY" --verify-projects --exact
else
    python scripts/restore_scenes.py --download --full
    python scripts/restore_scenes.py --verify-projects --exact
fi
bash scripts/build_projects.sh
```

`--download` 从 HF 获取锁定版本。`--full` 读取 `manifest.json` 中的 `archives` 列表，逐包核验 31 个分包的 SHA-256 并按索引解压。成功时打印 `Verified 151538 project files`。中断后可重新执行同一命令。已有文件会先校验，遇到内容冲突时先备份本地改动，再移走提示中有差异的文件重试。缺少 `archives` 时请取得包含完整场景版本锁的 GitHub 提交，或使用第 6 节的授权底包方案。

工程安装在 `datasets/multidrone_language/system/releases/collection-v12-20261020/projects/`。`Blocks/Plugins/AirSim` 提供两套工程共享的插件，`ManualSceneSelection` 指向仓库中的自研源码。构建脚本依次编译两个 Editor 目标和选点插件，日志在 `logs/`。移动目录或更换 UE 安装后需要重新构建。

| 工程 | 预期地图 | 验收内容 |
| --- | --- | --- |
| CitySample | `/Game/Map/Big_City_LVL` | 红轿车、白卡车、街角立钟、广场遮阳伞、施工箭头牌 |
| Blocks | `/Game/SoulCity/Maps/LV_Soul_Slum` | Soul City 街区和 AirSim 游戏模式 |

完整快照已包含车辆和地标实例。可用 `./launch-citysample-editor.sh` 和 `./launch-soulcity.sh --editor` 分别查看地图，关闭前一个窗口再切换。`./launch-blocks.sh` 打开上游 Blocks 示例。首次启动会编译着色器。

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

需要 Python 3.12、`curl`、第 2 节获取的配置和 UnrealZoo 对应运行包。场景仓库包含七套入口、配置、上游地址和校验值。两套运行包解压约 122.48 GB，下载和解压时还需临时空间。下面命令复用仓内工具校验三个上游文件，依次解开 UE4 ZIP、UE5 分卷和内嵌 ZIP。首次安装在仓库根目录执行。

```bash
if [[ -z "${SCENE_COPY:-}" ]]; then
    python scripts/restore_scenes.py --download
fi
python - <<'PY'
import json
import os
from pathlib import Path
from atom_skill.tools.flight_packaging import package_flight as pkg

rev = json.loads(Path('scenes.lock.json').read_text())['revision']
scene_dir = Path(os.environ.get('SCENE_COPY') or Path('.scenes') / rev)
manifest = json.loads((scene_dir / 'FLIGHT_env/bundle-manifest.json').read_text())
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
python scripts/restore_scenes.py --flight ${SCENE_COPY:+--metadata-dir "$SCENE_COPY"}
bash FLIGHT_env/env_Tokyo/start.sh
```

已有运行包时，把 `UE4/` 和 `UE5/` 放到 `FLIGHT_env/`，直接执行最后两行。确认两个运行包显示 `ready`、14 个相对链接已建立。其他场景用相应 `env_*/start.sh` 入口。

## 6. 用自有素材组装（可选）

已使用 `--full` 的协作者可以跳过本节。若本地已有匹配版本的 City Sample 5.8 和 Soul City，先完成第 2 节及 AirSim 构建。第一个参数指向包含 `CitySample.uproject` 的目录，第二个参数指向包含 `Maps/LV_Soul_Slum.umap` 的目录。使用离线配置时，两条 `restore_scenes.py` 命令均加上 `--metadata-dir "$SCENE_COPY"`。

```bash
python scripts/restore_scenes.py --citysample /path/to/CitySample --soulcity /path/to/Content/SoulCity
python scripts/restore_scenes.py --verify-projects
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

用 `git rev-parse HEAD` 和 `scenes.lock.json` 的 `revision` 记录一对可复现版本。代码改动走 GitHub 分支。更新场景时，在私有 HF 数据集发布变更的分包、逐文件索引和清单，再将 HF 提交号及清单 SHA-256 一起更新到 GitHub。运行记录、账号、个人点位库、UE 安装和编译输出留在本机。回滚时在新目录检出目标 GitHub 提交，按该版本锁重新恢复。
