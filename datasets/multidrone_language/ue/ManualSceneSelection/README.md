# ManualSceneSelection

运行时 UE 选点插件，供采集控制台的手动选择会话使用。正式采集前，操作者在暂停的场景中移动观察相机，点击整队出生中心、地标表面和接近位置；检查通过后写入会话结果，网页确认后由服务重载到正式采集初态。

## 构建

在 `$SWARM_FLOW_ROOT` 执行：

```bash
datasets/multidrone_language/tools/build_manual_scene_selection.sh
```

脚本使用当前 UE 安装及 Blocks 项目的现有共享 PCH。先通过 UBT `-SkipBuild` 生成本机编译参数，再只编译响应文件中属于本插件的对象并链接本插件，避免 `-Module` 触发 AirSim 依赖重建。现有 Engine、Blocks AirSim、CitySample AirSim 的 BuildId 必须一致。插件额外写入当前安装的 Engine/AirSim 实际 RPATH，解决项目插件符号链接导致的相对库路径错误；移动安装目录后应重新构建。

产物为 `Binaries/Linux/libUnrealEditor-ManualSceneSelection.so` 及 `UnrealEditor.modules`。Blocks 和 CitySample 的 `Plugins/ManualSceneSelection` 都指向本目录，两项目描述文件均已启用插件。AirSim 在 `PreDefault` 加载，本插件在 `PostEngineInit` 加载；未传入选点请求时本插件不创建相机或输入处理器。

构建还生成 `build/build-manifest.json`（源文件与二进制 SHA-256）。主服务进入选点前必须验证该清单；源码改过但未构建时直接报告插件过期，不能继续运行旧检查规则。已打开的 UE 必须关闭并重新进入才能加载新二进制。

## 会话契约

服务以 `-ManualSelectionRequest=/absolute/request.json` 启动 UE。请求格式：

```json
{
  "schema": "manual-selection-ue-request-v1",
  "session_id": "SEL_example",
  "scene_id": "citysample",
  "output_path": "/absolute/session/result.json",
  "ready_path": "/absolute/session/backend-ready.json",
  "formation": "triangle",
  "drone_count": 3,
  "height_m": 3,
  "heading_degrees": 90
}
```

`output_path` 所在目录须提前建立。`ready_path` 是当前会话独占的就绪文件：服务完成暂停、稳定和环境归一化后才创建它。插件同时等待该文件、游戏世界及 AirSim API 就绪。选择过程中保持物理暂停，由 Core ticker 更新观察相机及 WorldPartition 流送；场景加载未完成时拒绝点选和保存。

输出为 `manual-selection-ue-result-v1`，包含 `editing/ready/cancelled` 状态、单调递增的 `revision`、实际坐标标定、三个选点的射线命中身份、地标表面采样及逐机槽位净空证据。任何数据修改都会立即撤回 `ready`。写入使用同目录临时文件替换。显式取消会写入 `cancelled`；模块正常关闭只清理 UI/相机，不覆盖已保存的状态。

## 操作

- 右键拖动转向；W/A/S/D 前后左右，Q/E 下降/上升，Shift 加速。
- 按 1 或点击工具选择出生支撑面；点击决定中心 XY，高度决定离支撑面的米数，界面可调整朝向、队形和机数。
- 把相机移动到希望出生的空中位置，按 P 或点击“以当前相机位置设为出生中心”，记录当前相机 XYZ 和水平朝向；这是整队中心，后续移动观察视角不会改变已记录位置。名称输入框获焦时快捷键不生效。记录时沿世界竖直方向向下最多 50 m 查找静态近水平支撑面，实测离面高度须为 2–30 m；失败保留原选点，不自动限幅或按界面步长取整。高度/朝向按钮可主动修改已记录配置。
- 按 2 选择地标表面。为观察区域输入 1–60 字名称，含“区域”“局部”或“表面”，无空白或 `，,。；;、`，不以“前方”“附近”结尾。
- 按 3 点击接近位置的支撑面。该点指定任务结束时整队中心停留的 XY，地标点则指定观察目标。最终飞行高度仍由地标和实际净空策略解析。
- Enter（名称输入框未获焦时）或“保存当前配置并退出”检查并提交正常保存请求；后端保存成功后关闭窗口，失败则保留窗口显示原因。“检查当前配置（不退出）”仅检查。Escape 或“取消本次选点”取消会话。

三角固定 3 机；V 形和圆形支持 3–5 机。出生高度为 2–30 米。蓝色球与箭头显示出生槽位及朝向，黄色标记地标，绿色标记接近点。

## 证据含义与当前边界

新地标的几何由命中处周围 0.4 × 0.6 米区域、0.05 米间隔的实际射线采样得到；至少 9 个间距不小于 0.03 米且同组件/实例的样本，垂直跨度不小于 0.06 米。记录的顶部和底部只描述选中局部区域，不是完整物体尺寸。水平面等无法提供有效垂直区域的命中会被拒绝。

静态预检使用每机 0.6 米球形包络、下方近水平支撑面和至少 2 米净空；接近点须距地标 XY 至少 2 米、距出生中心至少 0.2 米。只接受已加载、具有静态碰撞的命中。坐标通过当前 AirSim 的共享 NED 变换生成，保留 UE 原点与单位标定。

`route_checked` 和 `flight_verified` 固定为 `false`。正式采集仍执行现有初态、可见性和完整飞行检查。本轮仅完成编译与静态依赖核验，未启动 UE、操作真实选点界面或执行飞行。构建检查记录见 `build/BUILD_VERIFICATION.md`。

### 2026-11-18 选点审查修复

- 配置预检使用 `manual-selection-preflight-v2`：出生槽位必须通过；固定初始朝向、临时高度下的到达槽位只提供真实失败提示，不替代完整路线判定。保存配置不等于路线/采集通过。
- `preflight.identity_checks` 分别记录出生支撑面、地标、到达支撑面的原始命中和本次射线复测。地标组件、实例、位置仍严格一致。对于仅作为位置约束的 FastGeo 支撑面，只有重放原射线仍命中同一组件、位置误差不超过 0.05m、前后近水平且法向差不超过 0.01，才允许更新变化的实例编号；不能更换地标或移动出生/终点，也不跳过槽位净空检查。
- 检查失败会明确指出哪个点位、哪架飞机、是否碰撞、离面高度等，不再只给笼统的“重新选点”。
- 维护验证可向会话目录写入 `validation-trigger.json`，包含 schema=`manual-selection-validation-trigger-v1`、session_id、当前 revision 和唯一 nonce。仅在当前活动会话/版本匹配时调用与 Enter 完全相同的 `Validate()`；不启动飞行。
- 服务端 `SelectionStore.checkpoint_draft()` 可保存不可变的未通过草稿；新会话通过 `source_draft_ref` 恢复原点位，旧 preflight 不作为当前证据，必须在新场景重新检查。草稿不进入已保存选点库。
- 最新实际验证证据见 `system/selection_repair_20261118/`，不要用上面的历史构建说明或单元测试代替该目录的真实 UE 结果。

### 保存退出快捷键（2026-11-19）

- 名称输入框未获焦时，Enter 检查当前配置，通过后由正常后端保存到选点库再退出；不启动采集。面板有同名按钮。
- 单独检查和轨迹预览仍保留，不退出。校验或保存失败则保留窗口并显示原因；旧请求或重复按键不能误关闭其他会话。
- 后端独立消费原生窗口请求，不依赖浏览器轮询。保存过程中禁止编辑，保存落盘先于退出。
- 多地标仍需逐组保存；Enter 保存最后一组并退出，不会补回先前未保存就替换的目标。
