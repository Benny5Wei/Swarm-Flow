# A/F 指令自动采集程序交接文档

交接日期：**2026-10-23**。程序版本：`serial-collection-v1`；适配现有 `collector_version=15`。

> **2026-10-23 历史交付状态：自动采集编排程序已实现，10 条隔离 HTTP 模拟测试通过；当时真实批量采集尚未执行。**
> 本次测试使用真实服务路由、编译器、Store 和工作线程，但替换飞行执行器，且禁止启动 UE、创建子进程和连接 AirSim。
> 所以 **10/10 只能表示编排链路通过，不能表示飞行安全、真实 QA、1080p/4K 视频或训练样本通过**。
> 真实采集仍需完成指定批次的场地审核；已生成的 `safety_review.json` 保持 `confirmed=false`，未代填人工确认。

> **2026-10-24 更新：当前运行统一见 `../system/automation/F200_CURRENT.md`。** 原S00及(-10,+8)尝试已停止，失败证据保留；后续候选必须重新未解锁预检。102项回归及最新10条隔离HTTP测试通过，mock不等于实飞。下文最初人工审核与85项测试为历史交付记录。

## 1. 文件与证据

以下路径均相对仓库根目录 `$SWARM_FLOW_ROOT`：

|文件/目录|用途|
|---|---|
|`datasets/multidrone_language/tools/auto_collect.py`|主程序：离线准备、离线检查、串行真实仿真采集、断点续跑|
|`datasets/multidrone_language/tools/auto_collect_smoke.py`|固定 A/F 各 5 条的隔离 HTTP 测试；没有连接生产控制台的参数|
|`datasets/multidrone_language/tools/tests/test_auto_collect.py`|25 项新增回归测试|
|`datasets/multidrone_language/handoffs/AF_200_spawn_20261023/`|原始 A/F 各 200 条语义、出生位移、源码快照与目录验证器|
|`datasets/multidrone_language/system/automation/prepared_AF10_20261023/`|本次十条真实执行候选清单及**未确认**审核模板；准备清单不会提交采集|
|`datasets/multidrone_language/system/validation/auto-collection-20261023/test_results.json`|本次回归汇总：85 项单元/回归测试全部通过，另有目录检查和清单检查|
|`datasets/multidrone_language/system/validation/auto-collection-20261023/mock_http_10/smoke_report.json`|十条 HTTP 模拟测试明细、15 项验收检查、逐 case 绑定、代码哈希|
|`datasets/multidrone_language/system/validation/auto-collection-20261023/mock_http_10/http_calls.jsonl`|隔离服务的 HTTP 调用审计|
|`datasets/multidrone_language/system/validation/auto-collection-20261023/mock_http_10/batch/`|批次状态、提交事件、请求与 episode 快照|
|`datasets/multidrone_language/system/validation/auto-collection-20261023/mock_http_10/mock_service_data/`|隔离服务测试数据，逐样本有 `MOCK_ONLY.json`；**禁止迁入正式数据集**|

入口文档：[A/F 目录交接](../handoffs/AF_200_spawn_20261023/README.md)。本文件补充自动化操作，不改变原目录的语义定义和安全边界。

本次没有修改既有 `server.py`、`runtime.py`、`planner.py`、前端、飞控或正式样本；新增客户端通过现有 API 工作。

## 2. 程序做什么、不做什么

### 2.1 已实现的流程

```text
prepare：从已冻结的 400 条语义与位移配置生成候选清单
  → 每项离线编译、记录完整计划 SHA-256
  → 导出 safety_confirmed=false 的请求及未确认审核模板
inspect：重新生成每个 case，检查内容/坐标/目录哈希/源码快照
run：检查 --execute + 批次审核文件
  → 输出目录锁 + 同用户/同服务端口锁
  → 检查服务版本/数据目录/场景可用性
  → 全批 /api/plan 与离线完整计划哈希对齐
  → 逐条确认控制台空闲
  → 持久化提交意图 → 单次 POST /api/collections → 保存 episode ID
  → 轮询 starting/collecting/encoding/stopping
  → 等待 pending_review/saved，并等工作线程释放
  → 严格检查质量报告 → 成功后下一条，失败立即停止整批
  → completed_pending_review，等待人工回放审核
```

- 客户端只允许本机 HTTP：`127.0.0.1` / `localhost`。不使用代理，不跟随重定向，不接受远程飞控地址。
- 主程序自身不管理 UE 进程；**真实模式提交到现有采集服务后，服务会按原有流程加载场景并执行仿真**。
- 不并行飞行，不抢占其他采集/编队/评估任务，不调用人工审批或删除接口。
- 不自动重试提交 POST。响应丢失不能证明服务未受理，必须停下核查。
- 每条绑定 `case_id → semantic_id / pair_id / scene / spawn → UI episode ID`。服务规范化会丢弃目录元信息，因此以客户端 sidecar 保存这层绑定。
- `split=unassigned`；不会擅自划分训练/验证/测试集。
- 真实与 mock 模式独立计数；mock 客户端必须先收到隔离服务标识，不能误连普通控制台后继续提交。

### 2.2 不包含的能力

- 不自动勘察整个场地，不将离线几何平移检查当作避障/落地安全验证。
- 不修改 A/F 指令、不自动调整出生点、不降低采集画质、不放宽质量门。
- 不自动 Pass，不把 `pending_review` 当作成功，不把 HTTP 202 当作采集完成。
- 没有服务端幂等键，因此不宣称网络故障下“恰好一次”；策略是**宁可暂停，也不猜测并重采**。
- 断点续跑只自动跟踪已确认 ID 的活动任务，或跳过已通过的条目；已失败/超时/中断条目不会自动重采。
- 当前清单上限 400 项，默认执行上限 10 项。完整 7,200 候选矩阵需要分场景、位移和批次准备/审核，不会默认全部启动。

## 3. 十条测试的内容与结果

测试场景字段为 `citysample`，位移 `S00`，每条三机。**隔离测试的场景可用性是桩数据，不证明 CitySample 此刻能真实启动。**

|顺序|语义 ID|指令全文|编译阶段数|结果|
|---:|---|---|---:|---|
|1|A001|3架无人机起飞3米，向前飞行2米，悬停1秒，最后落地。|4|mock 通过|
|2|F001|3架无人机一字起飞3米，向前飞行2米，悬停1秒，最后落地。|5|mock 通过|
|3|A011|3架无人机起飞3米，向后飞行2米，悬停1秒，最后落地。|4|mock 通过|
|4|F011|3架无人机三角起飞3米，向后飞行2米，悬停1秒，最后落地。|5|mock 通过|
|5|A021|3架无人机起飞3米，向左飞行2米，悬停1秒，最后落地。|4|mock 通过|
|6|F021|3架无人机V字起飞3米，向左飞行2米，悬停1秒，最后落地。|5|mock 通过|
|7|A031|3架无人机起飞3米，向右飞行2米，悬停1秒，最后落地。|4|mock 通过|
|8|F031|3架无人机纵队起飞3米，向右飞行2米，悬停1秒，最后落地。|5|mock 通过|
|9|A041|3架无人机起飞3米，向前飞行2米，向后飞行2米，悬停1秒，最后落地。|5|mock 通过|
|10|F041|3架无人机圆形起飞3米，向前飞行2米，向后飞行2米，悬停1秒，最后落地。|6|mock 通过|

确认的结果：

- 恰好 10 次模拟采集提交，A5/F5，10 个不同 episode ID；每条请求与对应 case 哈希一致。
- 最大同时运行执行器数 **1**；全部结束为 `pending_review`，没有自动审批/删除。
- 特意让 `pending_review` 先于线程退出，验证程序会等控制台释放，不抢跑下一条。
- 完成后 `resume` 不新增 HTTP 请求、不重复提交。
- UE 启动、AirSim RPC、子进程启动均 **0 次**；真实采集、真实飞行、真实视频均 **0**。
- `mock_auto_qa_passes=10`、`real_auto_qa_passes=0`。模拟质量报告中的检查位是测试信号，不是实测指标。

回归结果：新增自动化 **25/25**；原目录 **15/15**；原服务与接地 **45/45**，合计 **85/85**。原 7,200 候选目录验证、十条清单 `inspect` 也通过。

新增回归覆盖了请求/坐标篡改、批次上限、审核缺失/批次不符/未来时间、非本机 URL、禁止审批删除、误连生产控制台、线上计划变化、其他任务占用、QA 失败即停、提交响应丢失、409 拒绝、已知 ID 续跑、意图落盘后崩溃、超时只停本批、外部任务不误停、线程退出竞态、续跑篡改、假完成标记、畸形质量报告、目录锁和非空目录保护。

## 4. 出生点与位移的使用

统一使用当前编译器的本地 NED 米制坐标，+X 对应“向前”、+Y 对应“向右”、+Z 向下；不是 GPS 经纬度。

```text
spawn(scene, profile, drone) = scene_base_center + shared_delta + drone_offset
```

- 三机相对偏移：`(0,-3,0)`、`(0,0,0)`、`(0,3,0)`。
- CitySample 中心：`(-102,-6,4.5)`；SoulCity 中心：`(0,0,-0.3)`。
- `S00` 在 CitySample 中的三机坐标：`Drone1=(-102,-9,4.5)`，`Drone2=(-102,-6,4.5)`，`Drone3=(-102,-3,4.5)`。

|位移档|共同位移 ΔNED（米）|
|---|---|
|S00|(0,0,0)|
|S01|(2,0,0)|
|S02|(-2,0,0)|
|S03|(0,2,0)|
|S04|(0,-2,0)|
|S05|(2,2,0)|
|S06|(2,-2,0)|
|S07|(-2,2,0)|
|S08|(-2,-2,0)|

`--spawn S03` 将整批各机出生点共同向 +Y 移 2 米；`--spawn primary` 则使用目录为每条语义记录的 `primary_spawn_profile_id`。配对比较时保持场景、位移与数值参数一致。

**不要手改 manifest 坐标**：`inspect/run` 会从目录重建 case 并拒绝变更。要换位移/场景/指令选择，应新建候选清单和对应审核文件。新场地锚点不在本版客户端的配置范围，应先更新原目录及兼容性证据。

位移只证明规划的共同平移，不保证平移后没有建筑、台阶、树木或不平地面。默认 3 米起飞也不意味着路线安全。须覆盖出生、编队展开、整段移动、悬停和最终落地空间。

## 5. 准备和离线检查：不访问采集服务

在仓库根目录执行。主客户端只需当前环境的 Python 标准库及本地纯规划代码；完整 HTTP 模拟测试使用已有 `.venv-airsim` 环境导入真实服务依赖。

### 5.1 检查本次已准备的十条

```bash
cd $SWARM_FLOW_ROOT
python3 datasets/multidrone_language/tools/auto_collect.py inspect \
  --manifest datasets/multidrone_language/system/automation/prepared_AF10_20261023/manifest.json
```

期望：`offline_validated=10`、`real_collection_submissions=0`。
本批清单 SHA-256：`a391460bf82565fb915cd87f4c49a825b6a8d950499d07e253a574e8395eb46b`。

### 5.2 新建另一档位移的十条

以下目录必须尚不存在；程序不会覆盖旧文件：

```bash
python3 datasets/multidrone_language/tools/auto_collect.py prepare \
  --scene citysample --spawn S03 \
  --output datasets/multidrone_language/system/automation/prepared_AF10_city_S03_v1
```

默认 ID 顺序就是第 3 节十条。可用 `--ids A001,F001` 明确准备两条；可选场景为 `citysample` / `soulcity`。

生成：

```text
manifest.json       # 批次 ID、目录来源、case、原始请求、编译计划哈希
safety_review.json  # 与清单哈希及有序 case 列表绑定，confirmed=false
```

要选择整套 400 条，可离线生成 ID 列表后传入同一参数；不会因此启动任何采集：

```bash
IDS="$(python3 -c 'print(",".join(f"{c}{i:03d}" for i in range(1,201) for c in ("A","F")))')"
python3 datasets/multidrone_language/tools/auto_collect.py prepare \
  --ids "$IDS" --scene citysample --spawn S00 \
  --output datasets/multidrone_language/system/automation/prepared_AF400_city_S00_v1
# 400 项 inspect 也需显式放宽上限；真实执行建议仍分成小批，不盲目全开。
python3 datasets/multidrone_language/tools/auto_collect.py inspect \
  --manifest datasets/multidrone_language/system/automation/prepared_AF400_city_S00_v1/manifest.json \
  --max-items 400
```

## 6. 真实仿真执行前的审核

本次没有完成这一步，因此没有实际提交十条飞行任务。

1. 确认控制台的数据目录、场景工程、端口和采集版本正确，且没有其他任务占用。不要关闭或重启他人正在使用的 UE/隔离编队环境。
2. 对候选清单的**每个** case 检查出生点地面、三机间隔、编队展开范围、路线障碍与落地点；保留勘察截图/记录路径。优先小批、单条真实验证后再扩展。
3. 核对真实采集仍为三路 1920×1080 FPV + 一路 3840×2160 overview，避障开启；不要为了测试速度改小分辨率。
4. 由实际审核者编辑该候选目录的 `safety_review.json`：
   - 保留 `manifest_sha256` 和完整有序 `case_ids`，不可用其他批次审核代替。
   - 审核完成后才把 `confirmed` 设为 `true`。
   - `reviewer`：实际审核者标识；`evidence`：实际勘察证据位置和范围说明。
   - `reviewed_at`：实际审核时间，ISO-8601，必须含时区且不能在未来。
5. 模板本身不是安全证据。程序只验证确认字段、时间格式及批次绑定，**不验证审核者身份/数字签名/证据真实性，也不能替代现场判断**。
6. 场景或环境变化后重新审核；程序不自动判定旧审核是否仍适用于已经变化的场景。

可只读查看已有服务：

```bash
curl --fail --silent http://127.0.0.1:8765/api/health
curl --fail --silent http://127.0.0.1:8765/api/scenes
```

这是检查，不是启动命令。缺少服务或服务忙时先由维护者处理，不要并开使用同一仿真端口的采集服务。

## 7. 真实采集与断点续跑

**以下命令会通过真实服务执行仿真。只有第 6 节审核完成后才运行。** 本次交付未执行以下命令；保留原未确认审核模板时会在任何 HTTP 请求前拒绝。

```bash
cd $SWARM_FLOW_ROOT
python3 datasets/multidrone_language/tools/auto_collect.py run \
  --manifest datasets/multidrone_language/system/automation/prepared_AF10_20261023/manifest.json \
  --safety-review datasets/multidrone_language/system/automation/prepared_AF10_20261023/safety_review.json \
  --output datasets/multidrone_language/system/automation/run_AF10_city_S00_v1 \
  --server http://127.0.0.1:8765 \
  --execute --max-items 10 --poll-seconds 2 \
  --episode-timeout 10800 --batch-timeout 21600
```

参数默认值与边界：

|参数|默认/范围|含义|
|---|---|---|
|`--execute`|默认关闭|明确允许本批真实仿真采集|
|`--max-items`|10，最大 400|整个清单的数量上限，超出直接拒绝，不截断、不抽样|
|`--poll-seconds`|2，范围 0.01–60 秒|轮询间隔|
|`--episode-timeout`|10,800 秒，最大 86,400 秒|从持久化提交时间起计算的单条墙钟预算|
|`--batch-timeout`|21,600 秒，最大 172,800 秒|从批次状态创建时刻起计算的整批墙钟预算|
|HTTP 超时|单请求默认 15 秒|固定在客户端，不是仿真时长；达到任务预算时可能仍需等当前 HTTP 返回|
|`--resume`|默认关闭|从相同输出目录接续，不允许换 manifest、服务 URL 或 mock/real 模式|

UE 采集可能远慢于指令中的仿真秒数。续跑预算包含停机时间，不因重新启动客户端而重置。

续跑时复用**完全相同**的命令和输出目录，额外加 `--resume`。已完成整批只读取本地结果并返回，不访问服务；已提交且 ID 已落盘的任务继续查询；失败/超时条目保留失败并停止。

不带 `--resume` 时已有输出会被拒绝。不存在 `state.json` 的非空目录也不会被覆盖。

正常完成返回码 **0**，批次中止/质检失败为 **1**，输入/授权/状态校验错误为 **2**，用户中断为 **130**。即使返回 0，也仅代表自动 QA 已通过并等待人工复核，不等于人工 Pass。

## 8. 状态、质量门与落盘结构

### 8.1 客户端状态解释

|状态|含义与下一步|
|---|---|
|`not_started`|尚未提交；只有前面全部通过且服务空闲才会执行|
|`submitting`|提交意图已落盘；恢复时按未知提交处理，不猜测是否已发出|
|`submitted`|收到并持久化了有效 ID 与匹配的计划；允许恢复轮询|
|`submission_rejected`|收到明确 4xx 拒绝；不自动重试|
|`submission_unknown`|传输异常、5xx 或响应无法确认；仅列可能的 ID，禁止自动认领/重试|
|`auto_qa_pass_pending_review`|客户端自动检查通过，仍须人工回放复核|
|`auto_qa_failed`|自动 QA 未过，后续条目不执行|
|`timeout` / `interrupted`|超时或已知任务中断；需要人工检查，不自动重采|
|批次 `completed_pending_review`|所有条目自动检查通过；自动化结束，等待人工审批|
|批次 `halted` / `interrupted`|查看 `stop_reason`、逐项错误与事件日志|

服务端 `pending_review` 既可能成功，也可能失败。程序要求 `quality.pass is true`、无 `error`，并要求以下检查严格为 true：

- 执行完成、全部通道存在、落地且撤防；
- 源仿真帧率 ≥30、最大采样间隔符合 30 FPS、所有帧完成编码、没有原始逐帧图片；
- 本目录请求避障开启，因此还要求安全落地、避障健康、全部路线完成；
- 真实模式拒绝显式 mock/synthetic 质量报告；检查三机 + overview 共四通道的源帧数与编码帧数一致且至少两帧。

这些是服务质量报告的自动复核，**不是客户端重新解码/测量视频的独立认证**。最终人工审批仍走原控制台；该服务会验证视频尺寸、实际文件、帧数与必要轨迹/动作/执行报告，不能跳过。

### 8.2 自动化 sidecar 与真实数据分开

```text
<run-output>/
  .lock
  manifest.json
  state.json             # 批次/各项状态、审核副本、请求哈希、UI ID、超时/停止记录
  summary.json           # 真实/mock 分开计数、停止原因、逐项概览
  events.jsonl           # 提交意图、ID、状态变化、结束、停止等审计事件
  requests/<case_id>.json # 服务规范化请求；安全确认仅在授权执行/隔离测试阶段设为 true
  episodes/<case_id>.json # 终态服务 manifest 快照，不是视频副本
```

JSON 状态用临时文件 + `fsync` + 原子替换，事件按行追加并 `fsync`；提交意图和返回 ID 分别尽早持久化。

真实视频、轨迹等由原服务存入 `<server-data-root>/staging/UI_.../`，客户端不搬移它们。人工 Pass 后按原服务流程归档到 `runs/<日期>/UI_.../`。

`summary.real_collection_submissions` 表示真实模式的**提交尝试数**；成功取得 ID 的数量看 `submitted`，实际通过数量看 `real_auto_qa_passes`。响应未知时提交尝试数可能大于已知 ID 数，不能拿它当成功采集数。

`manual_approvals=0` 表示本自动化未发起审批，不统计其他人在控制台上的审批；如果外部审核已将样本标成 `saved`，客户端也不会反向撤销。后续人工移动样本时，sidecar 中的历史路径不会自动刷新，应按 episode ID 查询最新位置。

### 8.3 数据分组约束

保持原目录的 `semantic_id`、`pair_id`、`semantic_sha256`、`base_scene_family_id`、位移档和场景字段。相同路线/参数的 A/F 配对，以及同一场地的平移派生，不能随意跨训练/验证/测试集造成泄漏。

当前 `base_scene_family_id` 含 `default_site_unverified_v1`，表示默认场地来源标签，不是安全认证；当前所有 `split` 都是 `unassigned`，后续划分需专门审核。

## 9. 异常处理

- **计划/源码哈希变化**：先审查源码差异、运行原目录验证，再重新建立兼容目录；不要仅修改摘要来绕过检查。
- **服务被占用**：客户端不停止对方任务，直接中止本批。等占用结束后按状态决定是否 `--resume`。
- **提交响应丢失**：查 `state.json` 的 `possible_episode_ids` 与服务清单。即使只匹配到一个候选，也不自动证明归属。人工确认是否存在活跃任务、是否发生重复意图，再决定后续操作；不要手改状态强行跳过保护。
- **超时 / Ctrl+C / SIGTERM**：只有已知 ID、请求哈希匹配、且服务当前活跃 ID 正好是本批任务时，才尝试一次停止。停止请求本身也不盲目重试。
- **停止的物理含义**：现有服务停止是取消并冻结仿真、收尾视频，**不是保证飞行器自动落地/撤防**。有 `requires_manual_scene_check` 或停止结果不明确时先人工检查场景。
- **进程被 SIGKILL/机器掉电**：客户端没有机会发停止；已知 ID 重启后可续查，只有提交意图但没有返回 ID 时保守视为未知。不要同时重新提交同一条。
- **QA 失败**：保留 episode 与日志，分析接地、碰撞、路线可达性、帧率和编码证据；不要批准为成功训练数据。确需重采时，明确记录新的采集尝试并使用新输出目录，而不是抹掉旧失败记录。
- **磁盘空间不足**：服务沿用原有启动门槛（不足 10 GiB 拒绝）；本客户端不自动清理旧数据。高分辨率采集需另外预留足够空间。
- **服务清单过大**：客户端响应读取上限 16 MiB；没有分页 API 时超过上限会停止，不能靠删除历史数据绕过，后续应扩展服务分页。

## 10. 复现测试

### 10.1 重跑十条隔离 HTTP 测试

输出用一个新的目录名；程序有覆盖保护：

```bash
cd $SWARM_FLOW_ROOT
PYTHONDONTWRITEBYTECODE=1 .venv-airsim/bin/python \
  datasets/multidrone_language/tools/auto_collect_smoke.py \
  --manifest datasets/multidrone_language/system/automation/prepared_AF10_20261023/manifest.json \
  --output datasets/multidrone_language/system/validation/auto-collection-20261023/mock_http_10_repeat1
```

无须生产控制台运行，也不使用生产 `8765` / AirSim `41461` / 编队 `41471` 端口。程序只创建系统分配的临时回环 HTTP 端口、隔离数据根，最后关闭测试服务。

### 10.2 单元/回归与目录验证

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s datasets/multidrone_language/tools/tests -p test_auto_collect.py -v

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s datasets/multidrone_language/handoffs/AF_200_spawn_20261023 -p test_handoff.py -v

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=datasets/multidrone_language/service/tests:datasets/multidrone_language/service \
.venv-airsim/bin/python -m unittest test_service test_ground_calibration -v

python3 datasets/multidrone_language/handoffs/AF_200_spawn_20261023/build_handoff.py verify
```

## 11. 接手后的验收清单

已完成：

- [x] 自动准备/检查、串行提交、状态轮询、日志、绑定与终态 QA 复核。
- [x] 已知 ID 续跑，未知提交不重试，失败即停，不自动审批/删除。
- [x] A/F 各 5 条隔离 HTTP 测试，10/10 编排通过，85 项回归通过。
- [x] 位移选择与平移一致性离线回归，未擅自修改已有目录、服务或真实样本。

仍需真实环境完成：

- [ ] 每个拟执行 case 的出生点、完整路线/编队范围、落地点审核及证据。
- [ ] 小规模真实仿真试采，再执行所选十条，逐项获得实际视频、轨迹与运行质量报告。
- [ ] 确认真实采集过程中自动失败保护、资源使用与时间预算合理。
- [ ] 人工回放并逐条 Pass/Fail；保留失败记录，按原协议归档成功样本。
- [ ] 按语义配对和场地族完成数据集划分，然后逐批扩展到 A/F 各 200 条及其他位移/场景。


## 12. 自动仿真审核与自定义出生平移（2026-10-24）

仅在用户明确授权 UE 仿真时使用独立 `user_authorized_simulation_preflight_v1` 模式；不把该授权声称为人工勘察。详细运行记录见当前 `RUN_HANDOFF.md`。

- `prepare --spawn-delta DX DY`：相对规范 S00 进行全队同一水平平移，有限数值、0<位移模长≤30米、dz固定0；不能叠加非S00 profile。每次产生独立case/profile，语义、配对、场地族、split保持不变，输出请求仍 `safety_confirmed=false`。
- `simulation_preflight.py --manifest ... --authorization ... --output <新目录>`：只对已启动且受服务管理的UE做未解锁测量；可等待scene-only startup，忙碌、已有API控制、车辆/配置不匹配时拒绝。失败不生成可用审核，原始证据保留。
- 审核严格绑定清单、配置、测量与安全模块源码。启动/续跑须在6小时内且UE PID一致；启动后的长批次仍执行逐条运行安全门。
- 本轮新增测试文件：`tests/test_simulation_preflight.py`（13项）、`tests/test_spawn_translation.py`（4项）。完整当前汇总见 `../system/validation/simulation-preflight-20261024/test_results.json`。
- 运行中不重选出生点；失败停止、保留证据，需新一轮独立预检与尝试，不自动无限重试。

## 2026-10-25：保留 QA 失败后继续（显式策略）

- CLI `run --qa-failure-policy continue`；控制台启动 API 设置
  `"qa_failure_policy": "continue"`，工作台可在启动前选择“保留失败样本，继续全部未开始条目”。
  未指定仍为 `halt`，兼容原有失败停批行为。
- 仅对**归属和请求哈希一致、已进入 `pending_review`/`saved` 终态、服务已释放任务、
  具有结构完整的负向质检报告**的样本继续。原始报告、错误原因、episode 映射及事件日志全部保留；
  `auto_qa_failed` 永远不计入通过数，也不自动审批、删除或重采。
- 视频缺帧/缺通道可以是正常 QA 失败，但必须在结构有效的报告中如实记录；缺失报告、
  伪造/模拟真实证据、相互矛盾的检查项、未知提交、服务失联、其他任务占用仍停批。
  单条碰撞/避障/降落保护仍由原执行器处理；不降低飞控或 QA 阈值。
- `summary.json` 新增 `qa_failure_policy`、`auto_qa_failed`、`completed_items`、
  `all_items_qa_passed`。`completed_pending_review` 表示全部条目已经尝试完成并待人工筛选，
  **不等于全部通过 QA**。失败样本仍保存在各自 staging 目录与批次 `episodes/` 快照。
- 策略写入 state；续跑必须保持策略一致。continue 批次跳过已有成功和有有效封装证据的失败条目，
  并在访问服务前核对失败快照。不将旧 halt 批次静默切为 continue；应派生未开始条目。
- 整批预算上限提高为 604800 秒（7天），只改变批次墙钟预算，不改变单条飞控超时。
  CLI 默认整批预算仍为21600秒；控制台默认86400秒。长批次需显式指定预算，单条预算和用户停止仍生效。
- 隔离 HTTP 回归（完全不启动 UE、不调用 RPC、不审批、不生成真实训练视频）：
  ```bash
  .venv-airsim/bin/python datasets/multidrone_language/tools/auto_collect_smoke.py \
    --output /tmp/qa-continue-smoke-unique --qa-fail-at 2 5 9
  ```
  预期10次唯一提交、7个模拟通过、3个模拟失败、0个真实通过，完成后恢复不新增请求。
