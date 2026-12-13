# 冻结 F/A 测评审核层

新增独立入口 `/evaluation`（与现有控制台同一端口）。**原 frontend/index.html、app.js、styles.css 不修改**；原采集、人工 Pass 保存、Fail 删除训练暂存样本的行为保持不变。测评目录完全独立，没有删除或“只计成功”接口。

## 实现范围与真实运行前提

- 新增冻结用例、三策略闭环编排、四阶段轨迹记录、纯函数独立评分、回放审核页面及测试。
- **默认没有真实三策略适配器，也没有预填测试用例或伪结果。** 原 Collector / SwarmExpert 不自动视作同信息教师，更不能将特权全图教师直接加入公平排名。学习策略也不能凭空补造。
- 未安装完整适配器时，页面显示“未接入”、禁用运行；可以导入冻结用例和审核已存在结果。不自动启动或重启现有服务，不自动实飞，不改正式样本。
- 第一版独立任务评分器只支持**质心到达冻结三维目标区域**的任务完成判据，加目标 ID 识别、F 指令槽位和安全判据。不是任意自然语言覆盖／搜寻／观察／完整起降任务的通用评分器；这些任务应先扩展独立评分器并升级版本，不能用到达目标替代真正任务完成。
- F 槽位窗口由审核人员从指令独立标注，带固定机名／角色。不能拿某个模型的计划作为真值。A 禁止设置任何 formation_windows；其 shape 只画实际相对偏移，不设模板分数。

## 启动

现有启动方式不变；部署代码后由操作员在安全空闲时重启服务，直接打开 `/evaluation`。需要真实执行时，由操作员提供可信的本地模块工厂：

```sh
tools/start_capture_console.sh --evaluation-adapter my_evaluation_adapter:create_adapter
```

模块必须已经位于 Python import path。HTTP 不接受模块名、Python 代码、模型路径或回调配置。不默认加载测试适配器。普通采集、专家采集与测评共用互斥检查；服务关闭时同时请求测评停止。

## 冻结用例 JSON

顶层严格包含 `name`, `protocol`, `cases`，必须同时包含 F/A 两类，2–200 个用例。页面导入大小上限 900 KB，服务接口 1 MiB。

`protocol` 严格包含：

| 字段 | 含义 |
|---|---|
| observation_spec | `{rgb: [width,height] 或 null, depth: [width,height] 或 null, lidar: boolean}`；至少启用一种机载传感器 |
| dt_s | 所有策略相同的控制周期（0.01–2 秒） |
| horizon_steps | 相同预测时域（1–100） |
| pipeline_id | 共同能量修正／安全层／执行栈的版本标识，建议内容哈希 |

每个 case 严格包含：

- `id`：唯一字母数字／下划线／短横线标识；`class`：F 或 A。
- `instruction`、`scene_id`、uint32 `seed`。
- `vehicles`：1–10 个唯一 Drone 名称。
- `initial_conditions`：环境适配器可理解的冻结场景重置配置，仅环境侧可见。
- `max_steps`：1–10000。
- `audit`：仅审核和独立评分侧可见，严格包含：
  - `task_type`：必须显式为 `centroid_goal`；不支持的任务类型拒绝冻结，不能隐式把复杂任务降为到达目标。
  - `target_id`：目标真值 ID；`goal_ned_m`：三维到达目标；`goal_radius_m`：三维质心到达容差。
  - `min_separation_m`、`min_clearance_m`：安全阈值。
  - `global_map`：null，或 `{obstacles: [{min_ned_m: [x,y,z], max_ned_m: [x,y,z]}, ...]}`。这里只用于水平审核投影，不传策略／修正／安全层。
  - `formation_windows`：A 必须 `[]`；F 至少一个窗口，字段是 `start_s`, `end_s`, `slots`, `tolerance_m`。窗口为 `[start_s,end_s)`，不得重叠、不得超出预算。
  - `slots`：`{Drone1: [dx,dy,dz], ...}`，包含全部节点，偏移均值必须为零，坐标轴与 NED 一致。仅在冻结窗口内检查，固定角色不能交换。

完整 JSON 与评分器版本一起计算 SHA-256；相同内容幂等冻结，变更产生新批次，读取时校验内容。不提供覆盖操作。修改评分定义必须升级 `VERSION`，旧版本批次不能在新版本上重跑或重算（应保留原版本服务审核旧结果）。

## 可信适配器协议（Python 对象，不是浏览器 API）

`create_adapter()` 返回：

- `metadata()` → **仅** `{pipeline_id, observation_spec, policies: {teacher: "version/hash", learned: "version/hash", baseline: "version/hash"}}`。不返回权重、能量函数值或模型对象。
- `environment()`、`policy(role)`、`pipeline()` → 每次尝试创建全新实例，禁止跨用例／跨策略保留状态。

### 环境

1. `reset(case, protocol, directory)`：恢复同一冻结场景／种子／初始条件并启动独立审核记录。返回 `{scenario_sha256}`；哈希计算为 `evaluation.digest({k: case[k] for k in ('scene_id','seed','vehicles','initial_conditions')})`，只有确认应用后才能回执。
2. `observe()` → `{timestamp_s, vehicles: {name: {...}}}`。时间为真实仿真时钟；机内字段仅允许：
   - `position_ned_m`, `velocity_ned_mps`, `orientation_xyzw`，均为自身机载估计，不得偷偷用全局真值替换。
   - 开启的 `rgb` / `depth`：`{width,height,data_base64}`，尺寸须匹配冻结规格，不接受回放 URL。编码由适配器与策略约定并纳入 pipeline_id。
   - 开启的 `lidar`：机载局部三维点列表。
   - runner 重建白名单并深拷贝，不透传额外顶层或嵌套字段，视频／目标真值／地图不会进入策略。相同信息预算≠强制不同策略飞到不同位置后获得相同像素。
3. `execute(safe_trajectory, dt_s)`：仅执行下一周期，再读取新观测；不能开环播放整条轨迹。必须采用冻结 pipeline_id 对应的执行栈。所有 RPC 必须有有限超时。
4. `audit_sample()` → `{t_s, positions, collision, obstacle_clearance_m, min_inter_vehicle_distance_m}`：
   - `t_s` 为自 reset 起的**真实仿真经过时间**，初始为 0，随后须与控制格点一致；不能给采样结果重新标时。
   - `positions` 是与策略输出同坐标系的独立实际三维位置。
   - `collision` 是自上一采样以来任何碰撞的汇总（初始是当前状态）。
   - `obstacle_clearance_m`、`min_inter_vehicle_distance_m` 必须是该控制区间内的独立物理／真值审计最小净距和机间距，不是预测值或仅端点估计。缺少证据用 null，不能用大常数假装无障碍。
   - 物理和机载估计可不同，审核记录与策略输入必须分离。多机区间最小距离缺失则安全为未知。
5. `terminated()` → bool，只表示环境结束，不作为任务成功的依据；独立评分器判断是否完成目标。达到预算但未终止为 timeout，仍入分母。
6. `close()`：在任何失败/取消路径都须冻结／安全停机、释放仿真资源并完成视频封装；必须有限时、幂等。关闭异常会将该尝试标为失败并取消余下尝试，不继续下一飞行。

审核录像按 `video/overview/video.mp4`, `video/Drone1/video.mp4`, ... 写入本次 `directory`，各路视频 PTS 的零点必须与 reset 的仿真时间零点一致，不许重标伪装同步。runner 仅结束后枚举 MP4；缺失录像明确展示，不伪造。当前不支持自动校准不同视频时间原点。

### 策略与共同 pipeline

- `policy.reset(context)` / `pipeline.reset(context)` 只收到 `id`, `class`, `instruction`, `vehicles`, `protocol`，不收到 audit、seed、initial_conditions、槽位真值、全局地图。
- `policy.act(onboard)` → `{target_id: 预测的目标标识或 null, trajectory: [...]}`。目标选择是策略输出，不是喂入的目标真值。
- `pipeline.energy(raw, onboard)` → 修正轨迹。
- `pipeline.safety(energy, onboard)` → 安全层处理轨迹。
- 各阶段轨迹恰好 `horizon_steps` 个点，每点为 `{t_s: (i+1)*dt_s, positions: {DroneN: [x,y,z]}}`，时间相对本次重规划；没有阶段时必须显式返回原轨迹，不能省略或用零替代。
- energy/safety 也仅收到与策略同规格的机载观测。审核地图不会为安全层提供额外能力。

**隔离边界**：这是可信本地适配器的数据接口隔离，**不是恶意 Python 插件的 OS 沙箱**。同进程适配器可自行访问磁盘/网络，因此不可安装不可信模块。真实部署如需对不可信模型强制隔离，应使策略工作进程仅拥有白名单观测 RPC、无审核目录权限、无环境 RPC、无互联共享状态；此页面/API 不能代替进程权限隔离。独立评分器自身只接收纯数据，从不调用策略或检查参数。

## 独立指标与轨迹语义

- 目标认对：最后一个非空目标选择与审核 target_id 比较；没有选择为未知。
- 任务完成：环境正常结束且实际机群质心在三维目标半径内；超时／失败／取消／中断不判成功。此指标不取代完整复杂任务语义。
- F 合规：指定窗口内按机名检查实际位置减实际质心与指令槽位的三维误差；窗口未完整覆盖为未知，任何超差为失败。
- A 模板约束：明确不要求，F 队形指标不适用；实际 shape 可任意合法布局，不做模板贴合评分。
- 安全：实际碰撞、区间净距／机间距阈值；证据不完整为未知，未知不是通过。
- 成功：目标正确 AND 任务完成 AND 安全 AND（F 合规，或 A 无模板条件）。失败、超时、取消、服务中断与证据不足均进入终态分母；待运行／运行中另列。复跑创建新 suite_id，不覆盖历史。
- `trace.jsonl` 每步持久化 raw / energy / safe 完整时域及实际下一步 executed；中途失败会保留已经生成的阶段。
- 四阶段差异按**每次重规划的下一控制时刻**、同一机名配对，报告 raw→energy、energy→safe、safe→executed、raw→executed 的 RMSE／max／计数。不是把未来预测的最后点与当前实际位置错误对齐；缺阶段不补零。
- 画面：实线为实际轨迹，虚线为该时刻的计划时域；质心时间连线是 root，质心到机体的相对向量是 shape。F 指令槽位画菱形并标机名，A 不画任何预设队形。选看审核目标和全局地图只影响页面投影。

## 存储、接口和测试

`<data-root>/evaluation/<batch-id>/batch.json`；每个尝试独立 `attempts/<id>/result.json`, `initial.json`, `trace.jsonl`, `video/...`。完整批次在第一次 reset 之前登记全部 case × 3 role 尝试。服务重启将遗留 queued/running 标为 interrupted，保留证据和分母。没有批准／丢弃接口。

API 均复用原 localhost Host／Origin 检查：
- GET `/api/evaluation/capabilities`, `/api/evaluation/batches`
- POST `/api/evaluation/batches` 冻结 JSON
- POST `/api/evaluation/start`，body `{batch_id, safety_confirmed: true}`
- POST `/api/evaluation/stop`
- GET `/api/evaluation/attempts/<batch-id>/<attempt-id>`：纯评分器重算及只读回放证据
- GET `/api/evaluation/artifacts/<batch-id>/<attempt-id>/video/.../video.mp4`

只读审核接口不是供策略调用的观测接口。全局地图和真值不应暴露给策略进程网络权限。

```sh
../../.venv-airsim/bin/python -m unittest discover -s service/tests -p 'test_*.py'
node service/tests/evaluation_view_test.mjs
../../.venv-airsim/bin/python service/tests/evaluation_browser_smoke.py
```

离线测试只使用明确标记的 synthetic fixture / TemporaryDirectory，不连接 UE，不导入正式用例，不作为真实策略测评成绩。浏览器证据写 `system/validation/evaluation-20261022/`。


## 2026-10-24：工作台与报告扩展

- `/evaluation/` 增加可视用例草稿编辑：协议、F/A、车辆、初态 JSON、目标、阈值、F 时间窗口/槽位、审核地图 JSON。A 不允许预设槽位。所有新建草稿均未验证，结构校验和冻结都不构成场地安全证明。
- `/api/evaluation/validate` 仅校验，不冻结、不执行；原冻结指纹和独立评分器不变。
- 导出 JSON/CSV 保留全部尝试，包括失败、超时、取消、中断及未完成状态。CSV 使用实际评分字段，不把缺失值填成零。
- 跨批次比较校验协议、完整用例和评分器是否相同；不一致时仅作并列描述。按 F/A/策略展示全量终态成功率、缺失数、分位数与直方图；不是显著性检验或独立试验声明。
- 空间投影和高度曲线仅在审核层显示，不进入策略输入。高度为 `-NED z`，不是 AGL。
- `/workspace/#diagnostics` 可由管理员选择服务启动时指定的**本地受信任注册表**内的适配器 ID；HTTP 不接受 Python 导入路径、代码或权重上传。
- `configured=false` 时保持禁止启动。没有真实环境、teacher/learned/baseline 策略或权重，就没有真实闭环评测；测试 `FakeAdapter` 永远只用于临时目录测试。
- 账户、API 和部署详见 [CONSOLE_WORKSPACE.md](CONSOLE_WORKSPACE.md)。

本次扩展的隔离浏览器结果使用 `EVALUATION_BROWSER_OUTPUT` 环境变量写入 `system/validation/console-workspace-20261024/evaluation/`，不会覆盖 2026-10-22 的历史报告。完整实施与验证矩阵见 `../frontend/IMPLEMENTATION_2026-10-24.md`。
