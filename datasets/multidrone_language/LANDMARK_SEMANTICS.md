## 当前原生试点的高度修正

SFE旧西侧点已因实飞失败停用。新“**SFE高楼开阔观察点**”位于`[-75,100]`，默认原始指令明确写**起飞16米**，往返名义250米。前端新增显式基础高度选择；原在线临时升高/避障和采集审核不变。详见`system/automation/native_route_repair_20261101/README.md`。新任务完成前仍未验证、未验收。

# 当前入口：语义指令直接进入原采集服务

> 更新于 2026-11-01。本文件下方的离线转换工具说明是早期流程，不再代表当前控制台的输入约定。

**现在：用户语义原句 → 服务端地标坐标解析 → 原数值计划/避障/录制/QA → 人工复核。**

- `request.instruction` 保留原始语义指令，作为数据标签；不在执行后把数值指令伪改成语义标签。
- `service/map_landmark_instruction.py` 在原解析链路中生成数值拆解及坐标来源；前端只展示服务端结果。
- 解析与提交携带预览指纹，地标/任务/出生点变化时必须重新解析。
- 原生地图地标要求逐机匹配已登记出生点，原有避障和落地检查保持开启；不引入图像识别。
- 当前新增 SFE 高楼西侧观察点的3机三角编队、105米单程试点。坐标/几何证据和实时任务结果见 `system/automation/native_route_check_20261101/README.md`。
- 目标方向的几何投影、原生几何射线、实际图像可见性是不同证据，不能相互冒充。大拱门门洞未确认，旧街钟观察点已停用。
- 前端和当前支持范围见 `frontend/LANDMARK_HUB.md`；未完成或未通过QA不得验收。

---

## 历史工具说明（不替代当前语义输入入口）

# 地标坐标 → 普通指令 → 原采集流程

只在原采集前增加一个离线转换步骤：

**地标位置 + 原出生点 → 普通数值指令 + 地标语义标签 → 原控制台采集。**

不做视觉识别、图像处理、入口识别或额外仿真预检。原服务、解析器、避障、录像、质检和审核流程不改。
首版仅支持单机 A 类。转换工具不连接模拟器、不提交采集、不修改历史样本。

## 1. 地标只需位置，不再要求三维停靠点

地标目录的最小记录如下（数值仅为合成示例，不是实测拱门坐标）：

```json
{
  "landmarks": [{
    "landmark_id": "synthetic.example_arch",
    "scene_id": "citysample",
    "semantic_destination_zh": "大拱门",
    "teacher_metadata": {
      "target_world_ned_m": [10, -5, 0],
      "goal_coordinate_frame": "airsim_world_ned_m",
      "goal_registration_source": "合成示例；实际使用时填写已有地图坐标来源"
    }
  }]
}
```

- 取 `target_world_ned_m` 的 **X、Y**，分别减去原请求出生点的 X、Y。
- Z 只保留为地标位置记录，**不拿建筑 Actor 的 Z 当飞行高度**。
- 起飞高度默认沿用原请求；可用 `--takeoff-height-m 4` 明确指定普通起飞高度。
- 不要求 `safe_standoff_world_ned_m`、现场地面测量、视觉可见性或几何验证标志。
- 坐标必须与出生点处于同一个 AirSim 场景/world-local NED 米坐标系；不能混用 UE 厘米或车辆 local 坐标。

## 2. 转换后直接走原采集

从工作区根目录运行：

```bash
python3 datasets/multidrone_language/tools/landmark_semantics.py prepare \
  --catalog <地标目录JSON> \
  --landmark-id <地标ID> \
  --base-request <原采集请求JSON> \
  --output <新的输出目录>
```

输出：
- `request.json`：原采集请求格式；只替换普通指令，保留出生点及采集配置，`safety_confirmed=false`。
- `semantic.json`：普通指令与“飞到某地标”的配对标签、坐标来源及去程阶段；不是视觉识别结果，也不是已经到达的证明。
- `package.json`：完整配对及离线预览。XY 模式的 Z 只是预览值，实际高度由原采集器照常测地面后解析。

把 `request.json` 中的普通指令交给原控制台，沿用原来的规划、确认、采集、审核操作即可。
`semantic_instruction` 是配套数据标签，**不是现有普通解析器的输入**。
不要用语义文字覆盖原 `manifest.request.instruction` 的执行事实。

例如，出生点为 `[0,0,0]`、原请求起飞 4 米、地标为 `[10,-5,0]`：

- 普通指令：`1架无人机起飞4米，向前飞行10米，向左飞行5米，悬停3秒，向右飞行5米，向后飞行10米，然后落地。`
- 语义标签：`1架无人机起飞4米，飞到大拱门，悬停3秒，返回出生点，然后落地。`

原解析器的方向是**固定场景轴**：前=+X，后=-X，右=+Y，左=-Y，不按飞机/镜头朝向旋转。
双轴位移按 `--axis-order xy`（默认）或 `yx` 分段，不把折线路径称为对角直飞。
每段遵守原解析器 0.2–100 米限制；长位移均分；小于最小位移的非零差值不静默忽略。
任务模板仍为起飞→去程→悬停→反向航点返航→落地；避障由原采集器处理，不保证实际严格沿原轨迹返回。

## 3. 当前坐标转换示例

`system/landmark_pilots/arch_coordinate_instruction_preview_v1/` 保存了从既有查询记录提取的候选建筑锚点和转换输出。
它使用原出生点 `[-118,-6,4.5]`、原起飞高度 4 米；目标 XY 为 `[-68.77734375,-30.034217834472656]`。
得到去程：前 `49.22265625` 米、左 `24.034217834473` 米。

该位置来源是**候选建筑 Actor 原点，不是已确认的拱门门洞坐标**。
因此示例明确标为候选位置，不改写正式拱门记录、不冒充实采，也不自动提交飞行。
这是坐标来源说明，不是要求另建识别或几何验证流程；使用已有确定地标坐标时直接替换输入即可。

## 4. 旧格式与可选的采集后绑定

兼容旧记录：只填 `safe_standoff_world_ned_m` 时仍按绝对三维航点工作，需要 `--ground-z`。
有 `target_world_ned_m` 时优先使用简化 XY 模式；`--ground-z` 仅影响离线高度预览，不改变普通起飞指令。
`--arrival-tolerance-m` 默认 0.5 米，仅供可选的采集后绑定，不是采集前额外检查。

原来的 `bind` 工具仍可选用；**不是正常采集的必需步骤**：

```bash
python3 datasets/multidrone_language/tools/landmark_semantics.py bind \
  --package <配对目录>/package.json \
  --episode <原采集完成的episode目录> \
  --current-annotation <从原标注接口取得的最新标注JSON> \
  --reviewer <复核人> --output <新的绑定输出目录>
```

它只读核对请求、原 QA 和轨迹后，输出 `semantic.bound.json`、`annotation-request.json`；不提交标注、不改变审核结果。
XY 模式以原采集器的实际解析高度核对到达，不因预览地面 Z 不同而要求重新标定；旧绝对三维模式保留原核对逻辑。
结构化语义目前保存在配套 JSON 中，未改造原导出器/训练加载器。

## 测试

```bash
python3 -m unittest discover -s datasets/multidrone_language/service/tests -p 'test_landmark_semantics.py' -v
```

测试只用临时合成数据，覆盖简化 XY 转换、原解析器兼容性、旧三维模式与可选绑定；不代表实采完成。
