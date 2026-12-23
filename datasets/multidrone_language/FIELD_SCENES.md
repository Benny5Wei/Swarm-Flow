# Swarm-Flow 仿真场景

[打开本机仿真场景页](http://127.0.0.1:8765/#scenes) · [生成源](tools/field_scenes/) · [场景注册表](service/scene_catalog.py) · [纹理作者与 SHA-256 清单](tools/field_scenes/textures.json)

看板有 14 张卡片，实时预览、选点和控制只使用 **Cosys-AirSim**。11 张非冻结地图共用[点位组](http://127.0.0.1:8765/#sites)入口。[City Sample](frontend/bench/citysample.jpg) 和 [Soul City](frontend/bench/soulcity.jpg) 可在 UE 窗口选点并保存。其余 9 张 UnrealZoo 来源地图缺可编辑关卡与 AirSim 机位，显示 **待接入 AirSim**，不能加载、选点或采集。旧封面和试飞记录只用于参考，不代表已迁移。

**冻结规则**：红岩峡谷 `canyon`、海岸风场（海风农场）`coast`、林间瞭望塔 `forest` 保留灰色卡片及历史实例，不允许从看板启动。河湾农舍 `farmstead` 没有冻结，仍需接入 AirSim。自动选图、批次、重试、复采和旧任务均不得默认启用冻结场景。只有用户本次明确点名具体场景，才可在单次请求中传同名 `user_requested_scene`，或在对应命令中加 `--user-requested-scene <ID>`。不要从任务预设、历史请求或 `scene_id` 自动填入该值；没有全局解冻开关。安全确认和原有任务约束仍然适用。离线复核不受影响。

## 下载场景增量和独立漫游包

[HF 发布版本 `8b5adff`](https://huggingface.co/datasets/bennywei/Swarm-Flow/commit/8b5adff79fd88c630d44c199ee14e5a87fe17fe3) · [两个分包](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/FieldScenes) · [场景名、机位和坐标系](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/scenes.json) · [安装与漫游说明](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/README.md)

- **AirSim**：`airsim-field.tar.zst`（53.76 MB）含红岩峡谷、海岸风场、林间瞭望塔的地图、材质、网格、纹理和三机设置。用已有 Blocks 工程即可安装；森林需另用本机 UE 5.8 ArchVis 树木模板。已有手工编辑的关卡不要直接覆盖。
- **UnrealZoo** 的 `unrealzoo-presets.tar.zst`（约 19 KB）提供 9 套历史三机预设、全景、任务定义和独立漫游脚本，另有黄铜花园等 11 个附加入口。HF 的 `snapshot/UnrealZoo/` 存放 UE5.7 Linux v3.1.5 原版 ZIP（72.49 GB）和随包声明。已有原包可直接校验。[九图预览](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/unrealzoo.jpg) · [运行包](https://huggingface.co/datasets/bennywei/Swarm-Flow/tree/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/snapshot/UnrealZoo) · [来源与许可](https://huggingface.co/datasets/bennywei/Swarm-Flow/blob/8b5adff79fd88c630d44c199ee14e5a87fe17fe3/configs/FieldScenes/UnrealZoo-NOTICE.md)

独立漫游按[交接文档](../../HANDOFF.md#场景增量与独立漫游可选)下载和安装。看板实时控制依赖下节的可编辑 AirSim 工程。请保留素材署名和许可声明。

## AirSim 工程接入

1. 准备获授权、能用本机 UE 编辑器打开的 `.uproject`、原始 `.umap` 和完整依赖。关卡须保留原名，置于项目的 `Content` 下。可将关卡及依赖迁入已有 Blocks 工程，或使用独立的兼容工程。不要用默认图代替缺失关卡。
2. 在该 `.uproject` 的 `Plugins` 中启用 `AirSim`（Cosys-AirSim）、`ManualSceneSelection` 和 `PythonScriptPlugin`。项目的 `Plugins` 下须有与本机编辑器匹配的 AirSim 和本仓库选点插件。现有工程在仓库根目录执行 `bash datasets/multidrone_language/tools/build_manual_scene_selection.sh` 构建选点插件。其他工程也要使用同版插件、二进制和 `build/build-manifest.json`。检查起点、碰撞和静态地标能被本机 UE 识别。
3. 在仓库根目录下创建 `datasets/multidrone_language/system/console/airsim-scenes/<场景 ID>.json`，每张图一个文件。ID 和原始关卡名见下表及 [注册表](service/scene_catalog.py) 中的 `UNREALZOO_SCENES`。以下为字段说明，不要套用其他图的数值。

   | 字段 | 要求 |
   | --- | --- |
   | `project` | `.uproject` 绝对路径；省略时使用现有 Blocks 工程。 |
   | `map` | 完整资源路径，例如 `stadium` 的关卡若在 `Content/Maps/Stadium.umap`，则填 `/Game/Maps/Stadium`。 |
   | `preview_spawn` | 实测停机中心 `[x,y,z]`，AirSim 世界 NED 米，Z 向下。中心及 Y±3 米须能接地；选点使用中心参考机，观察相机从其上方 4 米开始。 |
   | `preview_view` | 全景相机 `[x,y,z,pitch,yaw]`，同一坐标系，俯仰角和偏航角单位为度。 |

4. 确认控制台、队列和导出均空闲后，重启用户服务 `systemctl --user restart swarm-capture-console.service` 并刷新看板。检查 `GET /api/scenes`，再分别验证四路预览、接地、实际关卡和选点保存。配置检查通过不等于实景验收通过。预设中的旧 UE 世界厘米、Z 向上坐标不可直接当作 AirSim NED 机位。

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

**适用范围。** 官方目录为 `World Football Stadium` 标有渲染兼容性提醒，`Egyptian Pyramid` 的智能体栏只列人类。这里仅确认本机 Linux UE5.7 v3.1.5 + `BP_Drone_customized` 的指定镜头与短航段；不能推断其他版本、天气或任务均可用。目录的基础资产 GenAI 标记中，夜间货港为 Yes，其余五图为 No；这些标记不是数据使用或再分发许可。HF 提供 UnrealZoo 预设、检查摘要和独立运行包，原始视频由采集者保存。训练、发布或迁移前须另核对应条款。

## AirSim：野外关卡（已冻结）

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

## 打开和使用

1. 未运行服务时，在工作区根目录执行 `./datasets/multidrone_language/tools/start_capture_console.sh`。在 **Bench → 仿真场景** 点 **加载场景**，查看全景和三路机载画面。预览时停桨接地、仿真暂停，不起飞、不采集。点 **关闭场景** 释放显存后再选点或切图。看板不再提供试飞操作。
   - **City Sample**：`Big_City_LVL` 路口，世界 NED 米 `(-76, 25.5/28.5/31.5, 4.5)`、航向 90°。
   - **Soul City**：`LV_Soul_Slum` 屋顶，世界 NED 米 `(65, -12/-9/-6, -2.1)`，保留关卡夜景。预览停机位不替换采集默认出生点。
2. 在卡片点 **新建点位组**，或到 **点位组 → 选点场景** 选择已接入的地图，点 **进入 UE 选点**。按 `P` 锁定中心及朝向，点击静态地标，可按 `F2` 命名；在名称框外按 `Enter` 仅保存并退出。已保存点位组显示所属场景，不跨图复用。
3. 点位组的[自动批次](SITE_AUTO_COLLECTION.md)及服务器渲染仍限 City Sample；其他地图只保存，不显示启动批次选项。旧三锚点模式和现有语义地标库也仅用于 City Sample。
4. 仅在用户明确要求打开某个已冻结关卡时才使用独立窗口。下面以用户指定 `forest` 为例，每次选一条，关闭窗口后结束该实例。

```bash
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py forest --user-requested-scene forest
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py forest --user-requested-scene forest --editor
```

第一条使用 `AirSimGameMode` 和三架 SimpleFlight 飞行器，默认 RPC 为 `127.0.0.1:41592`，可用 `--port` 改为空闲端口。第二条仅打开关卡编辑器。控制台预览共用本机采集服务，独立窗口和校验脚本各自启动进程。首次打开可能需要等待 UE 编译着色器。

### 场景与点位组接口

- `GET /api/scenes`：`backend=airsim`。按 `installed` 检查工程和地图，按 `available` 判断是否可调度，按 `site_selection_available` 决定能否新建点位组。`site_selection_supported` 是接入能力，不是安装状态；`site_batch_supported` 单独表示点位组自动批次能力。冻结图和缺少工程的图不能直接启动。配置文件缺失或无效时返回 `binding_error`。
- `POST /api/scene/start`：例如 `{"preview_scene":"soulcity"}`。`GET /api/health` 返回 `field_preview_id` 后，从 `GET /api/field-preview/<id>/<视角>` 读取 `overview`、`Drone1`、`Drone2` 或 `Drone3`。`POST /api/scene/stop` 发送 `{"preview_id":"<id>"}` 关闭当前预览。过期编号不能关闭其他进程。
- `POST /api/selection-sessions`：例如 `{"scene_id":"soulcity","mode":"site_auto"}`。等待 UE 实际关卡核验后交互选点；服务复核出生支撑面和地标身份。`GET /api/sites` 查看已保存点位组。非 City Sample 点位不生成城市停车库存，不允许启动自动批次。
- `POST /api/scene/start`、`/api/plan` 和 `/api/collections` 的冻结例外均要求本次明确指定的 `user_requested_scene` 与目标场景 ID 完全相同。该例外不开放看板选点。

### 历史记录的离线复核

在工作区根目录用已有的 UnrealZoo 实例目录替换 `/path/to/unrealzoo_episode`，即可离线复核轨迹与视频。[任务判定](service/unrealzoo_task.py) · [媒体复核](service/unrealzoo_bench.py) · [CoFly-S 案例](benchmarks/cofly_l1/README.md)

```bash
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/unrealzoo/fly.py --verify /path/to/unrealzoo_episode
```

历史 `stations` 为地标名、UE 世界 XYZ 厘米、俯仰角、偏航角和水平视场角，各角度单位为度。复核读取 `task.json`、`trajectory.jsonl` 和 `success.json`，解码四路视频并核对时间戳。2026 年 12 月 18 日本机三图试飞均通过，四路分辨率各为 960×540，每路 30 帧，实测约 5 Hz，末帧最大位置误差约 5.94 厘米。

**2026 年 12 月 20 日复测**：新增六图各发布一个独立 Bench 实例。共 24 路 960×540 视频，每路 30 帧，均通过轨迹与时间戳复核。每次共同悬停 1.00 秒，18 架次末帧最大位置误差 5.94 厘米。下表最小间距取该次全部联合采样、全部机对。原始实例保存在采集端。

| 场景 | 已复核实例 | 最小采样机间距 |
| --- | --- | ---: |
| 夜间货港 | `unrealzoo_cargo_port_approach_v1_223711_804275` | 49.10 m |
| 管廊厂区 | `unrealzoo_industrial_plant_approach_v1_224040_460047` | 19.30 m |
| 灯光球场 | `unrealzoo_stadium_approach_v1_223830_897223` | 50.94 m |
| 沙海神庙 | `unrealzoo_pyramid_approach_v1_223558_009123` | 37.98 m |
| 云岭遗迹 | `unrealzoo_ridge_ruins_approach_v1_223934_506543` | 26.71 m |
| 极地冰湾 | `unrealzoo_arctic_approach_v1_223455_326275` | 43.08 m |

每张图的原始时间轴从第 0 帧到第 29 帧约 5.8 秒。

## 生成与迁移

本节及下方碰撞和飞行记录针对三张冻结的野外关卡，不是 9 张 UnrealZoo 地图的工程来源。

命令从含 `UE5/`、`.venv-airsim/` 和 `datasets/` 的工作区根目录执行。先还原并编译现有 Blocks 工程。实测环境为 Linux、UE 5.8.3、Cosys-AirSim 3.5.0、采集器 v74。构建需要 UE 的 PythonScriptPlugin、Geometry Scripting 和可写的本地派生数据缓存。关闭正在编辑同一关卡的 UE 窗口后再重建。重建会更新生成目录内的同名关卡、材质和网格，请先另存手工编辑版本。

```bash
# 全部生成。只需一张时将 all 换成场景名
datasets/multidrone_language/tools/field_scenes/build.sh all

# 不进行全图轮测。仅当用户本次指定 forest 时才检查该图，三机停桨；
# 另获明确试飞要求后才能去掉 --geometry-only，执行固定短航段和四路视频质检。
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/check.py forest --user-requested-scene forest --geometry-only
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
