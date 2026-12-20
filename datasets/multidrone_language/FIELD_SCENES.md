# Swarm-Flow 仿真场景：UnrealZoo 与 AirSim 野外关卡

[打开本机仿真场景页](http://127.0.0.1:8765/#scenes) · [生成源](tools/field_scenes/) · [场景注册表](service/scene_catalog.py) · [纹理作者与 SHA-256 清单](tools/field_scenes/textures.json)

City Sample 和 Soul City 继续使用原关卡。场景页另有 12 张可预览地图：UnrealZoo 的 9 张三机试飞图，以及 AirSim 的 3 张野外图。两套后端的坐标、起飞方式和任务入口不同。

## 获取 2026-12-20 场景增量

[HF 发布版本 `389f863`](https://huggingface.co/datasets/bennywei/Swarm-Flow/commit/389f863bab8f47e1c24582afe563590d745e5507) · [两个分包](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/389f863bab8f47e1c24582afe563590d745e5507/snapshot/FieldScenes) · [场景名、机位和坐标系](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/scenes.json) · [安装与漫游说明](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/README.md)

- **AirSim**：`airsim-field.tar.zst`（53.76 MB）含红岩峡谷、海岸风场、林间瞭望塔的地图、材质、网格、纹理和三机设置。用已有 Blocks 工程即可安装；森林需另用本机 UE 5.8 ArchVis 树木模板。已有手工编辑的关卡不要直接覆盖。
- **UnrealZoo**：`unrealzoo-presets.tar.zst`（约 19 KB）含 9 套三机预设、全景与任务定义、独立漫游脚本。黄铜花园等 11 个入口仅供看图，不计入 9 张试飞图。共享运行包是 UE5.7 Linux v3.1.5。HF 存放[九图预览](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/unrealzoo.jpg)、预设、安装器和校验清单；72.49 GB 原包来自 UnrealZoo 官方 ModelScope，不是 HF 镜像。先读[来源与授权说明](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/389f863bab8f47e1c24582afe563590d745e5507/configs/FieldScenes/UnrealZoo-NOTICE.md)。

若 HF 场景库设为私有，首次下载前请用获授权的个人账号执行 `hf auth login`，再通过 `hf auth whoami` 确认身份。请保留素材署名及许可，未经授权不得再次分发。

在工作区根目录执行下面的命令（Linux、Python 3.9+、`hf`、GNU tar、`zstd` 和 `curl`）。首次安装建议预留 150 GB。已有目录则校验 138 个原始文件，不重下、不覆盖；续传只需重跑安装器。离线时把 `--download` 替换为 `--archive /path/to/UnrealZoo_UE5_7_Linux_v3.1.5.zip`。只安装 UnrealZoo 不需要 UE 编辑器、CitySample 或 AirSim。

```bash
hf download bennywei/Swarm-Flow --repo-type dataset --revision 389f863bab8f47e1c24582afe563590d745e5507 --local-dir field-pack \
  --include 'configs/FieldScenes/*' --include 'snapshot/FieldScenes/unrealzoo-presets.tar.zst'
python3 field-pack/configs/FieldScenes/install_unrealzoo.py --download
```

在带 GPU 的 Linux 图形桌面打开一张图（仅检查时在最后添加 `--check`）：

```bash
ZOO="$PWD/downloads/unrealzoo"
python3 "$ZOO/UnrealZooPresets/visit.py" --list
python3 "$ZOO/UnrealZooPresets/visit.py" Brass_Gardens --runtime "$ZOO/UnrealZoo_UE5_7_Linux_v3.1.5"
```

使用 Linux 图形会话和 `systemd-run --user`。点击窗口后用 **W/A/S/D** 移动，鼠标转向，**E/Q** 升降。若镜头朝地面，按 Tab 上方反引号键输入 `BugItGo -4300 2300 1500 -14 0 0` 到黄铜花园中庭。输入 `open ContainerYard_Night` 可看夜间货港，**Alt+F4** 退出。独立窗口不提供 UnrealCV 控制端口。要做三机试飞，请按[交接文档](../../HANDOFF.md#场景增量与独立漫游可选)准备 Gym 依赖，使用本仓库的 Bench 或命令行入口。

## UnrealZoo：工业、场馆、地形与遗迹

2026 年 12 月 20 日，从本机 101 份 `Track` 配置中挑选 18 个非城市、非村落候选，逐一尝试加载；17 个回读关卡名一致。下表六图经过单独选点和三机仿真试飞复核。点击图片可放大查看本机视频首帧。地标是各机开场视野的人工描述，不是自动语义判定。

| 场景 / ID | 实际 UE 关卡 | Drone1 | Drone2 | Drone3 | 适合继续设计的任务（尚未验收） |
| --- | --- | --- | --- | --- | --- |
| 夜间货港 `cargo_port` | `ContainerYard_Night` | 红色岸桥 | 集装箱垛 | 蓝色货轮 | 按岸桥和船体区分重复箱列，多机从两侧复核同一货位 |
| 管廊厂区 `industrial_plant` | `Map_ChemicalPlant_1` | 03 号厂房 | 屋顶风扇阵列 | 跨路管廊 | 按楼号分工，互补观察不同高度的交叠结构 |
| 灯光球场 `stadium` | `Stadium` | 球门 | 中圈 | 角球区 | 用中线和场角检查编队转向、左右半场消歧 |
| 沙海神庙 `pyramid` | `Pyramid` | 神庙入口 | 方尖碑 | 棕榈树与石墙 | 以石门为参照，跨视角区分成对碑柱和长投影 |
| 云岭遗迹 `ridge_ruins` | `AncientRuins` | 山顶石拱门 | 山脊残墙 | 断柱与石道 | 从山脊两侧互补观察，沿高差复巡石道 |
| 极地冰湾 `arctic` | `Arctic` | 浮冰带 | 积雪山脊 | 临海岩岸 | 测试低光、逆光和缺少人工标志物时的地形参照 |

[![六图仿真试飞：每行依次为场景全景和 Drone1、Drone2、Drone3](frontend/bench/zoo_field_views.jpg)](frontend/bench/zoo_field_views.jpg)

**候选取舍。** 按[官方场景目录](https://unrealzoo.site/doc/scene-gallery/)和 [Gym 关卡清单](https://github.com/UnrealZoo/unrealzoo-gym/blob/01f56d4180c8dba2f5ca65430a61cb59e76b2ba0/doc/EnvLists.md)初筛，以本机打包版 `vget /level/name`、实拍和试飞为准。只对本轮机位作结论，不把当前视角的问题当作整图不可用。

- `ContainerYard_Day` 的亮区细节不如夜间版；`IndustrialArea`、`Hangar` 和 `TemplePlaza` 的初勘视角能看到场景边缘或大片空白。`Brass_Gardens` 同时有高光和前景遮挡。
- `Desert_ruins` 逆光下残柱对比度偏低，`Colosseum_Desert` 近处高墙挡住中央视线。`AsianTemple` 屋檐与树冠密集，`TemplesOfCambodia_01_01_Exterior` 在初勘高度几乎全黑。
- `racing_track` 可再沿赛道内侧取景，测试连续弯道；`PlanetOutDoor` 可作为非写实外观迁移测试。两者暂未注册。`KoreanPalace` 回读为 `SuburbNeighborhood_Day`，已拒绝，绝不把默认关卡作为成功样例。

**适用范围。** 官方目录为 `World Football Stadium` 标有渲染兼容性提醒，`Egyptian Pyramid` 的智能体栏只列人类。这里仅确认本机 Linux UE5.7 v3.1.5 + `BP_Drone_customized` 的指定镜头与短航段；不能推断其他版本、天气或任务均可用。目录的基础资产 GenAI 标记中，夜间货港为 Yes，其余五图为 No；这些标记不是数据使用或再分发许可。本次 HF 增量提供 UnrealZoo 预设和检查摘要，未镜像第三方地图二进制或发布原始视频。训练、发布或迁移前须另核对应条款。

## AirSim：野外关卡

| 红岩峡谷 `canyon` | 海岸风场 `coast` | 林间瞭望塔 `forest` |
| --- | --- | --- |
| [![石拱和干涸河道](frontend/bench/canyon.jpg)](frontend/bench/canyon.jpg) | [![灯塔、岸线和静态风机](frontend/bench/coast.jpg)](frontend/bench/coast.jpg) | [![林道、栅栏和木塔](frontend/bench/forest.jpg)](frontend/bench/forest.jpg) |
| 石拱、红岩峭壁、河床和碎石。适合设计受限通道内的队形保持任务。 | 灯塔、12 座风机、岸线和起伏草甸。适合设计重复地物下的视角匹配任务。 | 1,149 棵橡树、木栅栏、弯曲小径和瞭望塔。适合设计遮挡下的多机观测任务。 |
| `Canyon.umap` · 石拱中心附近 `(48, 2)` | `Coast.umap` · 灯塔 `(54, -7)` | `Forest.umap` · 瞭望塔 `(46, 14)` |

表内 `(X, Y)` 为相对出生区的水平位置，单位米。这些点在模型内部或附近，不能直接当作航点。任务举例说明各图适合考察的条件，目前已验证的航段见文末。

## UnrealZoo：乡村场景

| 场景 | UE 关卡 | Drone1 | Drone2 | Drone3 |
| --- | --- | --- | --- | --- |
| 河湾农舍 `farmstead` | `StonePineForest` | 红顶农舍 | 河湾 | 对岸农舍 |
| 冰湖雪村 `snow_village` | `PostSoviet_Village` | 冰湖木桥 | 路旁谷仓 | 烟囱木屋 |
| 水上渔村 `fishing_village` | `Cabin_Lake` | 高脚屋 | 栈桥入口 | 停船处 |

[![三张图的全景和各机试飞首帧，点击放大](frontend/bench/three_scenes.jpg)](frontend/bench/three_scenes.jpg)

**河湾农舍**有较大的草甸和分散的住宅，适合比较河道两侧的观测。**冰湖雪村**的木桥、沿湖村道、木屋和水塔相距较近，方便安排多机分区。**水上渔村**用栈桥和船只区分相似木屋。上图取自本机四路视频的首帧。各机名下的地标是人工核对的初始视野。试飞评分检查航迹与悬停，不自动判断语义目标是否可见。

独立打包的 UE5.7 使用 Gym-UnrealCV。每次启动先校验 `vget /level/name`，在本次 Gym 配置副本中选用有原生相机和导航接口的 `BP_Drone_customized`。三个机位和一个独立的全景机位按地图设置，位置采用 UE 世界厘米坐标，Z 向上。`stations` 每行依次为地标名、X、Y、Z、俯仰角、偏航角和水平视场角，角度单位为度。位置表示机体出生点。原始 Gym 文件不改动。切换场景后恢复包内的 `unrealcv.ini`。

## 打开和使用

1. 本机服务运行时，打开 **Bench → 仿真场景**。选择 **工业与场馆**、**地形与遗迹**、**乡村** 或 **AirSim 野外**，点击地图卡片上的预览按钮，等待后端就绪，可放大一张场景全景图和三张机载图。AirSim 地图的无人机保持停桨；UnrealZoo 由 Gym 初始化三机并暂停。只查看时点 **关闭预览** 释放显存。点击 **三机试飞并保存** 并确认后开始固定航段，结束时自动关闭场景，可查看试飞首末帧。
2. 未运行控制台时，在工作区根目录执行 `./datasets/multidrone_language/tools/start_capture_console.sh`。AirSim 地图显示“未安装地图”时按下节生成所需关卡；UnrealZoo 卡片只有在运行包和 Gym 运行时均可用时才会启用。
3. UnrealZoo 首次使用时，先按[场景安装说明](#获取-2026-12-20-场景增量)安装并核对共享运行包。确认 `atom_skill/local/third_party/unrealzoo-gym/` 已有 [Gym 源码](https://github.com/UnrealZoo/unrealzoo-gym/tree/01f56d4180c8dba2f5ca65430a61cb59e76b2ba0)（版本 `01f56d4`），再执行 `datasets/multidrone_language/tools/install_unrealzoo_runtime.sh`。运行包约 72.5 GB；安装脚本把依赖放在独立的 `runtime-packages/` 目录，使用 `.venv-airsim` 解释器，不向其中安装包。
4. 要进入 AirSim 野外关卡的实际 UE 窗口，执行以下命令。每次选一条，场景名可替换为 `canyon`、`coast` 或 `forest`。关闭窗口后结束该实例。

```bash
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py forest
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py canyon --editor
```

第一条使用 `AirSimGameMode` 和三架 SimpleFlight 飞行器，默认 RPC 为 `127.0.0.1:41592`，可用 `--port` 改为空闲端口。第二条仅打开关卡编辑器。控制台预览共用本机采集服务，独立窗口和校验脚本各自启动进程。首次打开可能需要等待 UE 编译着色器。

### 通用飞行和预览接口

- `GET /api/scenes` 返回登记地图。AirSim `available` 检查工程和非空关卡文件；UnrealZoo `available` 检查 Linux 运行文件、Gym 配置和隔离 Python 环境。
- `POST /api/scene/start` 接收 `{"preview_scene":"forest"}` 或 `{"preview_scene":"farmstead"}`。仅启动预览，不生成样本。AirSim 地图推进 2 秒仿真使机体接地，然后暂停，预热 12 批四路相机；UnrealZoo 通过 Gym 初始化三架 `drone` agent，执行三机与相机的一对一匹配，再读回三路机载 RGB 和场景全景。
- `GET /api/health` 的 `field_preview_id` 有值后，通过 `GET /api/field-preview/<id>/overview` 获取全景。将 `overview` 替换为 `Drone1`、`Drone2`、`Drone3` 获取各机画面。`POST /api/scene/stop` 发送 `{"preview_id":"<id>"}` 结束这一预览。控制台操作员共享预览，过期编号不能关闭其他进程。
- AirSim 野外地图的编队飞行沿用 `POST /api/plan` 通用 F 类请求，坐标为世界 NED 米制，Z 向下。三机默认位置为 `(0,-3,0)`、`(0,0,0)`、`(0,3,0)`，朝 +X。UnrealZoo 仅开放下述独立 Bench 任务。AirSim 的通用规划、点位组和 `POST /api/collections` 不接受这些地图。
- 野外地图未登记 City Sample 专属选点、语义地标或原子任务。现有地标库仅包含 City Sample 坐标，解析器会拒绝跨图套用，包括在 Soul City 中使用这些坐标。原子模板维持原有城市范围及点位校验。

### 三机试飞和复核

操作员从当前预览提交 `POST /api/scene/trial`，正文为 `{"preview_id":"<id>","safety_confirmed":true}`。该操作只接受当前空闲的 UnrealZoo 预览，沿用已加载的三架无人机。试飞过程中看板显示 BenchJob 状态。通过复核的结果发布到 `runs/YYYY-MM-DD/unrealzoo_<场景 ID>_approach_v1_<时间>/`，不进入 AirSim 审核库。若只使用命令行，在工作区根目录运行以下入口。场景参数可替换为上表任一 ID。

```bash
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/unrealzoo/fly.py --scene cargo_port
# 将最后一项替换为上条命令打印的实例目录
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/unrealzoo/fly.py --verify <实例目录>
```

[试飞任务与判定](service/unrealzoo_task.py)让三架无人机从不同空中观察位沿各自航向前进 8 米。蓝图通过 `nav_to_goal` 驱动飞行，每推进 6 个引擎帧暂停采集一次。每一组使用同一架无人机的 `GetGameTimeSinceCreation` 仿真时钟，读取机群和相机实际位姿，记录三路机载 RGB 和固定全景。时间戳间隔超过 250 毫秒、重叠查询非空或采样点机间距小于 3 米都会终止复核。重叠和间距仅覆盖采样时刻，不能证明整个航段无碰撞。三架机需同时报告 `Succeeded`，位置误差不超过 0.5 米、航向误差不超过 10°、速度不超过 0.25 米/秒，并在结束前连续满足至少 1 秒。

[记录与复核](service/unrealzoo_bench.py)会重读 `task.json`、`trajectory.jsonl` 和 `success.json`，逐路解码 `video/<机名或 overview>/video.mp4`，核对 `timestamps.csv` 与轨迹。`scene.json` 保存首帧位姿和相机配置。`start_finish.jpg` 的第一排为起点，第二排为终点。2026 年 12 月 18 日本机三图试飞均通过，四路分辨率各为 960×540，每路 30 帧，实测约 5 Hz，末帧最大位置误差约 5.94 厘米。

**2026 年 12 月 20 日复测**：新增六图各发布一个独立 Bench 实例。共 24 路 960×540 视频，每路 30 帧，均通过轨迹与时间戳复核。每次共同悬停 1.00 秒，18 架次末帧最大位置误差 5.94 厘米。下表是本机 `runs/2026-12-20/` 下的实例名，最小间距取该次全部联合采样、全部机对。`runs/` 和 `system/` 不随 Git 分发。

| 场景 | 已复核实例 | 最小采样机间距 |
| --- | --- | ---: |
| 夜间货港 | `unrealzoo_cargo_port_approach_v1_223711_804275` | 49.10 m |
| 管廊厂区 | `unrealzoo_industrial_plant_approach_v1_224040_460047` | 19.30 m |
| 灯光球场 | `unrealzoo_stadium_approach_v1_223830_897223` | 50.94 m |
| 沙海神庙 | `unrealzoo_pyramid_approach_v1_223558_009123` | 37.98 m |
| 云岭遗迹 | `unrealzoo_ridge_ruins_approach_v1_223934_506543` | 26.71 m |
| 极地冰湾 | `unrealzoo_arctic_approach_v1_223455_326275` | 43.08 m |

本机初勘截图、配置与错误日志在 `system/field_scenes/zoo_20261220/<关卡名>/`。工作区的 `reports/swarm-flow/unrealzoo-2026-12-20/` 保存未选候选拼图、正式实例复核结果及六图四视角合辑。合辑每图约 6 秒；原始时间轴从第 0 帧到第 29 帧约 5.8 秒。

## 生成与迁移

命令从含 `UE5/`、`.venv-airsim/` 和 `datasets/` 的工作区根目录执行。先还原并编译现有 Blocks 工程。实测环境为 Linux、UE 5.8.3、Cosys-AirSim 3.5.0、采集器 v74。构建需要 UE 的 PythonScriptPlugin、Geometry Scripting 和可写的本地派生数据缓存。关闭正在编辑同一关卡的 UE 窗口后再重建。重建会更新生成目录内的同名关卡、材质和网格，请先另存手工编辑版本。

```bash
# 全部生成。只需一张时将 all 换成场景名
datasets/multidrone_language/tools/field_scenes/build.sh all

# 只读检查游戏内地面、地标和路径碰撞，三机停桨
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/check.py all --geometry-only

# 启动隔离的 UE 试飞并执行四路视频质检
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/check.py all
```

- 构建脚本在 `datasets/multidrone_language/system/releases/collection-v12-20261020/projects/Blocks/Content/SwarmFlow/Field/` 生成约 49 MiB 的三图及依赖。游戏内路径以 `/Game/SwarmFlow/Field/` 开头。生成器使用固定种子和静态网格，无需在运行时重新布景。构建日志为 `system/field_scenes/build.log`。
- 首次运行按图下载缺失的 [Poly Haven](https://polyhaven.com/license) CC0 纹理并验证 SHA-256。三图共 9 组 1K 漫反射与 DirectX 法线纹理，缓存约 15 MiB。离线机器可预放校验过的文件到 `datasets/multidrone_language/system/field_scenes/textures/`。单独生成峡谷或海岸无需树木模板。
- 森林复用本机 `UE5/Templates/TemplateResources/Standard/ArchVis/Content/SampleScene/Tree` 下的橡树资产，约 29 MiB。目标路径是 Blocks 的 `Content/ArchVis/SampleScene/Tree`，已有目录不会被覆盖。该资产适用 Epic 原有条款。生成源与本地试飞记录保留在工作区。HF 另提供可直接安装的关卡增量和纹理源图，不含 UE 模板；31 个基础分包不变。

## 选型调研

| 考察方案 | 与当前环境的关系 | 采用情况 |
| --- | --- | --- |
| [Epic Electric Dreams](https://dev.epicgames.com/documentation/en-us/unreal-engine/electric-dreams-environment-in-unreal-engine) | PCG 植被和自然地貌值得参考。官方说明通过 Fab 获取，列出 DirectX 12 要求。本机使用 Linux/Vulkan。 | 作为植被布置参考，未下载安装到采集机，未验证其 Linux 兼容性。 |
| [Epic Valley of the Ancient](https://dev.epicgames.com/documentation/en-us/unreal-engine/valley-of-the-ancient-sample-game-for-unreal-engine) | 旱地、岩层与大范围地形适合观察纵深。独立示例工程带有游戏逻辑，接入需另行获取和适配。 | 作为地貌参考，石拱与岩壁由本地程序生成。 |
| [UE Python 命令行](https://dev.epicgames.com/documentation/en-us/unreal-engine/scripting-the-unreal-editor-using-python) 与 [Cosys-AirSim 自定义工程](https://cosys-lab.github.io/Cosys-AirSim/unreal_custenv/) | 可复用现有 AirSim 插件、相机和采集器，关卡可在另一份 Blocks 工程从源生成。 | 已采用。生成、启动、实机取图、碰撞与短航段采集均在本机验证。 |

## 验证记录和限制

2026 年 12 月 15 日，三图均使用半径 0.8 米的 UE Visibility 球体扫掠检查地形局部坐标中 `Y = -3, 0, 3 m`、`X = 0…8 m`、向上 5 米的三条通道。向下探针还须命中正确的地面和指定地标，森林另查树干。峡谷石拱下 `X = 38…58 m`、向上 6 米的三条通道通过静态扫掠，未实际飞越石拱。

完整试飞使用三机横队，机间距 3 米。起飞目标 5 米，向前飞行 8 米，悬停 1 秒后落地。每次采集均含三路机载和一路跟拍，原生 1280×720，按仿真时间 5 Hz 采样。墙钟速度受渲染负载影响。

| 场景和本机检查目录 | 指定地标 | 每路帧数 | 采集器检查 | 停桨后再推进 2 秒 |
| --- | --- | ---: | --- | --- |
| `canyon/20261215-213915` | 石拱 `StoneArch` | 122 | 10/10 | 3 机 Landed，速度为零 |
| `coast/20261215-214044` | 灯塔尖 `Finial` | 121 | 10/10 | 3 机 Landed，速度为零 |
| `forest/20261215-214215` | 木塔顶 `Roof` | 122 | 10/10 | 3 机 Landed，速度为零 |

原始记录在 `system/field_scenes/checks/<场景>/<时间>/`。查 `geometry.json` 看碰撞，查 `result.json` 看全流程及停桨复查，查 `flight/quality_report.json` 看原始质检。几何模式只看 `geometry_passed`，此时 `flight_qa` 为空。完整模式使用独立 RPC 41591，脚本仅为内置的固定短航线设置安全确认，无正式发布。两份工程均已完成三图碰撞验证，表中飞行来自采集工程。

- 早期峡谷试飞 `canyon/20261215-211312` 的三机原生 `landed_state` 与接地证据不一致。原采集器按新鲜接地碰撞、低速、停桨确认和停桨后稳定判定通过。表中复测未复现，仍保留原报告与原有判据。
- 短测关闭了自动避障和 SafeLanding。新航段需要单独验证障碍、地面和落点。草丛与矮灌木无碰撞，海面与风机叶片为静态固体，未模拟风力、水动力或叶片运动。
- 野外图使用各关卡日照，曝光补偿为 −0.45，关闭光追。城市图原有曝光和日照设置保持不变。比较跨场景图像时需考虑这些差异。
