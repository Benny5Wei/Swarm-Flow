# Swarm-Flow 野外仿真场景

[打开本机仿真场景页](http://127.0.0.1:8765/#scenes) · [生成源](tools/field_scenes/) · [场景注册表](service/scene_catalog.py) · [纹理作者与 SHA-256 清单](tools/field_scenes/textures.json)

City Sample 和 Soul City 继续使用原关卡。新增三张独立 UE5 关卡，分别提供狭窄通道、开阔岸线和近距离植被遮挡。下图来自本机 UE 渲染。点击缩略图可查看大图。

| 红岩峡谷 `canyon` | 海岸风场 `coast` | 林间瞭望塔 `forest` |
| --- | --- | --- |
| [![石拱和干涸河道](frontend/bench/canyon.jpg)](frontend/bench/canyon.jpg) | [![灯塔、岸线和静态风机](frontend/bench/coast.jpg)](frontend/bench/coast.jpg) | [![林道、栅栏和木塔](frontend/bench/forest.jpg)](frontend/bench/forest.jpg) |
| 石拱、红岩峭壁、河床和碎石。适合设计受限通道内的队形保持任务。 | 灯塔、12 座风机、岸线和起伏草甸。适合设计重复地物下的视角匹配任务。 | 1,149 棵橡树、木栅栏、弯曲小径和瞭望塔。适合设计遮挡下的多机观测任务。 |
| `Canyon.umap` · 石拱中心附近 `(48, 2)` | `Coast.umap` · 灯塔 `(54, -7)` | `Forest.umap` · 瞭望塔 `(46, 14)` |

表内 `(X, Y)` 为相对出生区的水平位置，单位米。这些点在模型内部或附近，不能直接当作航点。任务举例说明各图适合考察的条件，目前已验证的航段见文末。

## 打开和使用

1. 本机服务运行时，打开 **Bench → 仿真场景**。点击 **加载三机预览**，等待 UE 就绪，可放大一张全景图和三张机载图。无人机保持停桨。切换地图前点 **关闭预览**，离开网页不会自动释放显存。
2. 未运行控制台时，在工作区根目录执行 `./datasets/multidrone_language/tools/start_capture_console.sh`。显示“未安装地图”时按下节生成所需关卡。
3. 要进入实际 UE 窗口，执行以下命令。每次选一条，场景名可替换为 `canyon`、`coast` 或 `forest`。关闭窗口后结束该实例。

```bash
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py forest
.venv-airsim/bin/python datasets/multidrone_language/tools/field_scenes/launch.py canyon --editor
```

第一条使用 `AirSimGameMode` 和三架 SimpleFlight 飞行器，默认 RPC 为 `127.0.0.1:41592`，可用 `--port` 改为空闲端口。第二条仅打开关卡编辑器。控制台预览共用本机采集服务，独立窗口和校验脚本各自启动进程。首次打开可能需要等待 UE 编译着色器。

### 通用飞行和预览接口

- `GET /api/scenes` 返回登记地图。`available` 检查工程和非空关卡文件。预览启动后还会核对实际加载的 UE world，检查地面与相机。
- `POST /api/scene/start` 接收 `{"preview_scene":"forest"}`。仅启动预览，无飞行步骤，不生成样本。预览推进 2 秒仿真使机体接地，然后暂停，预热 12 批四路相机，只保留最后一批。全景使用按图设置的外部机位，四路亮度标准差均须大于 5。
- `GET /api/health` 的 `field_preview_id` 有值后，通过 `GET /api/field-preview/<id>/overview` 获取全景。将 `overview` 替换为 `Drone1`、`Drone2`、`Drone3` 获取各机画面。`POST /api/scene/stop` 发送 `{"preview_id":"<id>"}` 结束这一预览。控制台操作员共享预览，过期编号不能关闭其他进程。
- 编队飞行沿用 `POST /api/plan` 的通用 F 类请求，指定 `scene_id` 和每架飞机的 `spawn_positions_ned_m`。使用世界 NED 米制坐标，Z 向下。三机默认位置为 `(0,-3,0)`、`(0,0,0)`、`(0,3,0)`，朝 +X。省略起飞高度时采用离接地面 5 米。飞行计划仍要求人工检查路线并确认安全。
- 野外地图未登记 City Sample 专属选点、语义地标或原子任务。现有地标库仅包含 City Sample 坐标，解析器会拒绝跨图套用，包括在 Soul City 中使用这些坐标。原子模板维持原有城市范围及点位校验。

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
- 森林复用本机 `UE5/Templates/TemplateResources/Standard/ArchVis/Content/SampleScene/Tree` 下的橡树资产，约 29 MiB。目标路径是 Blocks 的 `Content/ArchVis/SampleScene/Tree`，已有目录不会被覆盖。该资产适用 Epic 原有条款。生成地图、UE 模板、纹理缓存和试飞输出均保存在本机，Git 交付生成源和预览图。已有 HF 场景锁与快照未变更。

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
