/* Shared local-only presentation preferences. No requests or task operations. */
(() => {
  'use strict';
  const messages = {
  "按点位自动采集": "Capture from saved sites",
  "已保存点位组": "Saved sites",
  "刷新进度": "Refresh progress",
  "等待读取点位组…": "Waiting for saved sites\u2026",
  "正在读取点位计划…": "Loading site plan\u2026",
  "新建点位组": "Create a site",
  "手动采集配置": "Manual capture setup",
  "计划明细与补采": "Plan details and supplemental capture",
  "预览缺项补采": "Preview supplemental capture",
  "开始所选点位组": "Start selected site",
  "本条结束后暂停": "Pause after current item",
  "已结束（待复核）": "Finished (pending review)",
  "计划 {0} 条": "{0} planned",
  "已提交 {0} / {1}": "Submitted {0} / {1}",
  "自动质检通过 {0}": "Auto QA passed: {0}",
  "尚无已保存点位组": "No saved sites",

  "采集流程": "Capture workflow",
  "type1/type3 · 自动化采集": "type1/type3 · Automated capture",
  "预设配置 · 未绑定研究任务": "Preset · No research task bound",
  "type1 · 基础运动": "type1 · Basic motion",
  "type3 · 队形变化": "type3 · Formation change",
  "未绑定任务类型": "No task type bound",
  "type2 · UE 选点采集": "type2 · UE point selection",
  "type2 · 选点队列": "type2 · Selection queue",
  "type2 · 已载入选点配置": "type2 · Saved selection loaded",
  "开始选点队列采集": "Start selection queue",
  "历史未标记": "Unclassified historical samples",
  "A/F 指令清单批次。旧清单仍需通过版本和场地复核；不会自动恢复。": "A/F instruction batches. Historical manifests still require version and site checks; they do not resume automatically.",
  "先进入环境选点": "Choose points in the scene first",
  "在 UE 窗口移动视角，依次选择出生中心、地标和接近点，再返回此页确认。": "Move the viewpoint in the UE window, choose the formation center, landmark and approach point, then return here to confirm.",
  "新建选点的场景": "Scene for new point selection",
  "已接入选点": "Picker available",
  "候选 · 待接入": "Candidates · Not integrated",
  "选点场景": "Picker scene",
  "待接入": "Not integrated",
  "工程不可用": "Project unavailable",
  "澳洲乡道": "Australian backcountry",
  "散货码头": "Bulk port",
  "滨水古镇": "Riverside village",
  "北欧林区": "Nordic forest",
  "农场": "Farmland",
  "仓储厂房": "Warehouse",
  "遗迹": "Ruins",
  "用于下方两个新建选点入口；已保存的点位和队列仍属于原场景。": "Applies to both new picker sessions below. Saved sites and queues keep their original scene.",
  "当前服务未提供此工程，请检查场景安装后刷新。": "The service does not list this project as available. Check its installation and reload.",
  "候选场景尚未接入。请先导入 UE 工程、登记关卡并验证选点插件；当前不能启动此场景。": "This candidate cannot be launched yet. Import the UE project, register its level, and verify the picker plugin first.",
  "请先切换到这条已保存配置的原场景。": "Switch to the saved configuration’s original scene first.",
  "所选场景未接入选点或工程不可用，不会启动 UE。": "The picker or project is unavailable for this scene. UE will not launch.",
  "选点服务需要重启。": "The picker service requires a restart.",
  "点位模式不可用": "Site mode is unavailable.",
  "选点环境": "Scene for selection",
  "进入 UE 选点": "Open UE point selection",
  "尚未进入选点环境": "Point selection has not started",
  "确认并载入选点": "Confirm and load selection",
  "取消选点": "Cancel selection",
  "清除当前选点配置": "Clear selected configuration",
  "已选配置的机数、队形和位置已锁定。修改这些参数请重新进入 UE 选点；自然语言指令仍可编辑。": "Fleet size, formation and positions are locked to this selection. Reopen UE selection to change them; the language instruction remains editable.",
  "UE 手动选点": "Manual UE selection",
  "本次选择": "Current selection",
  "地标": "Landmark",
  "机数": "Fleet size",
  "队形": "Formation",
  "出生中心（NED / m）": "Spawn center (NED / m)",
  "朝向（度）": "Heading (degrees)",
  "接近点（NED / m）": "Approach point (NED / m)",
  "正在打开 UE 选点窗口": "Opening the UE selection window",
  "请在 UE 窗口完成选点": "Complete point selection in the UE window",
  "选点已准备好，请核对后确认": "Selection is ready. Review and confirm it.",
  "正在检查选点": "Checking the selection",
  "正在保存选点配置": "Saving the selected configuration",
  "正在关闭选点环境": "Closing the selection environment",
  "选点配置已保存": "Selected configuration saved",
  "已取消选点": "Selection cancelled",
  "选点未完成": "Selection was not completed",
  "正在恢复选点会话": "Restoring the selection session",
  "选点状态读取失败：{0}": "Could not read selection status: {0}",
  "选点配置已载入，请核对指令、检查安全条件并解析计划": "Selection loaded. Review the instruction and safety conditions, then preview the plan.",
  "UE 选点窗口正在打开，请在该窗口选择位置": "The UE selection window is opening. Choose points in that window.",
  "已清除当前表单的选点配置，保存记录仍可重新载入": "Selection cleared from the form. The saved configuration can still be reloaded.",
  "控制台正在使用中，请等待当前任务结束": "The console is busy. Wait for the current task to finish.",
  "请先在 UE 中完成出生点、地标和接近点选择": "Choose the spawn, landmark and approach point in UE first.",
  "选点配置引用无效": "Invalid selection reference",
  "已选配置与服务器记录不一致，请重新载入": "The selected configuration does not match the server record. Reload it.",
  "请先从服务器载入已选配置": "Load the saved selection from the server first",
  "已选配置的几何参数已变化，请重新进入 UE 选点": "The selection geometry has changed. Reopen UE selection.",
  "服务器尚未提供已确认的选点配置": "The server has not provided a confirmed selection yet",
  "选点会话响应无效": "Invalid selection session response",
  "出生点3（三机）：新十字路口红色立柱、新十字路口广场街钟、新十字路口台阶树池、新十字路口暖光拱窗。各目标按对应任务的初始航向通过三机可见检查，非同一固定朝向同时可见；路径尚未试飞。": "Spawn point 3 (3 drones): red post, plaza street clock, stepped tree planter, and warm-lit arched window. Each target passed initial visibility checks for all three drones using its task-specific initial heading; they are not simultaneously visible from one fixed heading. Flight routes remain untested.",
  "出生位置": "Spawn location",
  "出生点1": "Spawn point 1",
  "出生点2": "Spawn point 2",
  "出生点3": "Spawn point 3",
  "出生点3目前仅登记3架无人机；请选择3架。": "Spawn point 3 is registered for exactly 3 drones. Select 3 drones.",
  "City Sample：出生点1为原空地（已登记1–6架），出生点2为新路口，出生点3为远处十字路口（已验证3架、间距3米）。Soul City 使用该场景出生点1。坐标按所选出生点及无人机数量自动排列，不支持手动修改。": "City Sample: Spawn point 1 is the original clearing (registered for 1–6 drones); Spawn point 2 is the new junction; Spawn point 3 is the distant crossroads (3 drones verified, 3 m spacing). Soul City uses its own Spawn point 1. Coordinates are generated from the preset and fleet size; manual editing is disabled.",
  "请选择当前场景的出生点": "Select a spawn point for this scene",
  "出生点1仅登记1–6架无人机；请减少数量或选择出生点2。": "Spawn point 1 is registered for 1–6 drones. Reduce the count or select Spawn point 2.",
  "配置中的出生位置不匹配已登记出生点；未载入，请选择已登记出生点。": "The configuration does not match a registered spawn preset and was not loaded. Select a registered spawn point.",
  "出生点已切换，请重新检查": "Spawn point changed; please recheck safety",
  "出生点配置已更新，旧草稿未自动载入。请重新选择出生点并核对指令。": "Spawn configuration changed. The old draft was not restored; select a spawn point and check the instruction.",
  "长椅": "Bench",
  "语义指令就是采集标签；后端按已知坐标拆解，不启用视觉识别。": "The semantic instruction is the sample label. The server resolves known coordinates; no visual recognition.",
  "服务端数值拆解（解析计划后显示）": "Server numerical resolution (after plan preview)",
  "导出原始指令与服务端解析": "Export original instruction and server resolution",
  "原始语义指令已解析；数值仅用于执行，到达仍待轨迹验证": "Semantic input resolved; numbers are execution-only. Arrival still requires trajectory verification.",
  "语义指令已填入；请解析计划获取数值航迹": "Semantic instruction filled; preview the plan to obtain numerical flight phases.",
  "尚未解析；数值预览不构成可执行计划": "Not parsed; an unverified preview is not an executable plan.",
  "已填入语义指令；请核验路径并解析计划": "Semantic instruction filled; check the route and preview the plan.",
  "解析记录未能保存到浏览器；请手动导出": "Could not save the resolution locally; export it manually.",
  "服务端拆解：{0}": "Server resolution: {0}",
  "已知坐标地标导航": "Known-coordinate landmark navigation",
  "坐标转普通指令；不启用视觉识别。": "Coordinates become ordinary instructions; visual recognition stays off.",
  "目标地标": "Destination landmark",
  "独立灰色长椅": "Standalone gray bench",
  "圆顶报刊亭": "Domed newsstand",
  "邮箱": "Mailbox",
  "公交候车亭": "Bus shelter",
  "应用地标出生点与指令": "Apply landmark spawn and instruction",
  "语义标签（不发送给飞行解析器）": "Semantic label (not sent to flight parser)",
  "前后左右沿固定场景轴；目标为地标前方航点，不是模型中心。": "Directions use fixed scene axes; the goal is an approach waypoint, not the mesh center.",
  "环境状态待确认": "Environment status not confirmed",
  "导出指令与语义包": "Export instruction and semantic package",
  "选择预设不会起飞，也不会勾选安全确认；仍需解析计划、核验路径并启动采集。": "Selecting a preset neither launches nor confirms safety. Parse the plan, check the path, then start collection.",
  "尚未应用；当前表单保持不变": "Not applied; current form unchanged",
  "普通指令与地标包一致；语义标签待轨迹验证": "Ordinary instruction matches; semantic label awaits trajectory validation",
  "表单已变更；地标标签不再匹配，请重新应用预设": "Form changed; landmark label no longer matches. Reapply the preset.",
  "4 个地标坐标已匹配；不代表航路已通过安全验证": "4 landmark coordinates match; this does not certify route safety",
  "地标环境未就绪或坐标不匹配": "Landmark environment not ready or coordinates do not match",
  "已应用地标预设；请核验路径并重新解析计划": "Landmark preset applied; check the path and parse again",
  "语义包未能保存到浏览器；请手动导出": "Semantic package could not be saved locally; export it manually",

  "场景 ID": "Scene ID",
  "审核真值": "Audit ground truth",
  "待解析计划": "Plan not parsed",
  "{0} · 等待画面": "{0} · Waiting for image",
  "采集服务已连接": "Capture service connected",
  "采集完成，待人工复核": "Capture complete; pending review",
  "{0} 占用控制台{1}": "Console in use by {0}{1}",
  "连接失败：{0}": "Connection failed: {0}",
  "暂无待复核样本": "No samples pending review",
  "自动质检通过": "Automatic QA passed",
  "接地证据待核查": "Landing evidence needs review",
  "AirSim landed_state 与接地证据不一致。原值已保留，请结合轨迹、碰撞、上锁和持续静止情况复核。": "AirSim landed_state disagrees with landing evidence. Review the preserved value alongside trajectory, collision, disarm and stationary evidence.",
  "暂无可播放视频": "No playable video",
  "复核备注（可留空）": "Review notes (optional)",
  "Fail 原因（可留空）": "Failure reason (optional)",
  "采集服务未连接": "Capture service disconnected",
  "采集任务已创建": "Capture task created",
  "出生点已重排，请重新检查": "Spawn positions rearranged; please check",
  "草稿已保存": "Draft saved",
  "配置已载入，请重新核验安全条件": "Configuration loaded; recheck safety",
  "配置已保存": "Configuration saved",
  "本地草稿已清除": "Local draft cleared",
  "浏览器草稿": "Browser draft",
  "草稿仅保存在本浏览器，不保存安全确认。": "Drafts stay in this browser. Safety confirmation is not saved.",
  "F/A 指令目录": "F/A instruction catalog",
  "当前任务参数": "Current task parameters",
  "显示已提交的执行参数，与左侧草稿独立。": "Shows submitted execution parameters, independently of the draft.",
  "暂无冻结批次": "No frozen batches",
  "三策略使用相同冻结条件独立闭环执行。": "The three policies execute independently under the same frozen conditions.",
  "适配器已配置 · {0} · {1}": "Adapter configured · {0} · {1}",
  "未配置评测适配器": "Evaluation adapter not configured",
  "执行中快照": "Execution snapshot",
  "任务结束后重新打开回放，可读取完整执行记录。": "Reopen the replay after execution to load the complete record.",
  "暂无可用录像": "No recording available",
  "录像无法解码": "Recording cannot be decoded",
  "暂无轨迹证据": "No trajectory evidence",
  "水平投影 · NED X / Y（m）": "Horizontal projection · NED X / Y (m)",
  "误差与安全距离分布": "Error and safety distance distributions",
  "仅统计有数值的终态证据，失败、中断和缺失单列。分位数采用线性插值；重复尝试不视为独立实验。": "Uses numeric terminal evidence; failures, interruptions and missing values are listed separately. Quantiles use linear interpolation. Repeated attempts are not independent experiments.",
  "停止评测": "Stop evaluation",
  "读取评测配置…": "Loading evaluation settings…",
  "导入 F/A 用例": "Import F/A cases",
  "暂无评测结果": "No evaluation results",
  "目标真值／全局地图": "Ground truth / global map",
  "三策略使用相同冻结条件独立闭环执行。目标真值、地图及录像仅用于审核。": "The three policies run independently under the same frozen conditions. Ground truth, maps and recordings are for audit only.",
  "用例、协议与阈值冻结后不可覆盖。F 与 A 需分别确认任务定义。": "Frozen cases, protocols and thresholds cannot be overwritten. Confirm F and A task definitions separately.",
  "保留全部尝试，包括失败、超时、取消及中断。": "All attempts are retained, including failures, timeouts, cancellations and interruptions.",
  "实线为实际执行，虚线为预测；root 为质心轨迹，shape 为各机相对偏移。": "Solid lines show execution; dashed lines show predictions. Root is the centroid path; shape is each vehicle’s relative offset.",
  "评分依据为冻结真值、目标选择和执行证据；当前任务判据为质心到达目标区域。": "Scores use frozen ground truth, target selection and execution evidence. The current task criterion is centroid arrival in the goal region.",
  "按同一步、同一无人机配对，单位 m；缺失证据显示未知。": "Pairs the same vehicle at the same step, in meters. Missing evidence is shown as unknown.",
  "请选择或新增用例": "Select or add a case",
  "F 槽位规则": "F slot rules",
  "每个窗口覆盖全部机名；偏移相对质心、均值为 0。A 类不设槽位。": "Each window covers all vehicles. Offsets are relative to the centroid and average to zero. A cases have no preset slots.",
  "用例已存入草稿": "Case saved to draft",
  "协议、用例与评分器一致": "Matching protocol, cases and scorer",
  "条件不一致 · 仅并列展示": "Different conditions · side-by-side display only",
  "按同一协议和用例比较；其他条件不同的批次仅并列展示。": "Compare matching protocols and cases. Batches with different conditions are displayed side by side only.",
  "适配器配置": "Adapter settings",
  "编辑未冻结用例；任务判据为 centroid_goal，F 需定义指令槽位，A 不预设队形。": "Edit unfrozen cases using centroid_goal. F requires instruction slots; A has no preset formation.",
  "草稿 JSON 已更新": "Draft JSON updated",
  "校验草稿": "Validate draft",
  "用例结构校验通过": "Case structure validated",
  "选择批次导出 / 比较": "Select batches to export / compare",
  "3D / 侧视与高度曲线": "3D / side view and altitude",
  "Swarm Capture · 采集": "Swarm Capture · Capture",
  "已核验出生点与路径": "Spawn positions and route checked",
  "解析计划": "Parse plan",
  "开始采集": "Start capture",
  "等待连接…": "Connecting…",
  "切换场景或节点配置会重新加载 UE 地图。": "Changing the scene or vehicle configuration reloads the UE map.",
  "显式指定编队": "Explicit formation",
  "不预设编队": "No preset formation",
  "启用避障后仍须检查出生点、起飞区域和执行路径。": "Check spawn positions, takeoff areas and routes even when avoidance is enabled.",
  "雷达协同绕障，最多升高 30 m，随后恢复高度和终点；降落点可在终点附近 4 m 内调整。无安全通道时停止采集。": "Coordinated lidar avoidance may climb up to 30 m before returning to the requested altitude and destination. Landing may shift within 4 m of the endpoint. Capture stops if no safe route exists.",
  "修改参数后需重新解析计划并确认安全条件。": "After changing parameters, parse the plan again and reconfirm safety.",
  "停止后冻结仿真并封装视频，中断任务标为不完整。": "Stopping freezes the simulation and packages video. Interrupted tasks are marked incomplete.",
  "FPV 为 1080p，第三视角默认 4K。RGB 按仿真时间5 Hz采集和保存；控制保持原频率。预览与墙钟帧率另计，点击画面查看原尺寸。": "FPV is 1080p; overview defaults to 4K. RGB is captured and saved at 5 Hz of simulation time. Control keeps its original rate. Preview and wall-clock rates are measured separately. Click to view native pixels.",
  "FPV 为 1080p，第三视角默认 4K。采样、预览和墙钟帧率分别统计；点击画面可查看原尺寸。": "FPV is 1080p; the third-person view defaults to 4K. Sampling, preview and wall-clock rates are measured separately. Click an image to view its native size.",
  "回放视频后进行 Pass / Fail 复核。归档包含视频、轨迹、控制动作、指令和质检报告。": "Review the video before Pass / Fail. Archives include video, trajectories, control actions, instructions and QA reports.",
  "显示点击时的原尺寸画面，可滚动查看。": "Shows the native-size frame captured when clicked. Scroll to inspect it.",
  "可在账户设置中创建首个管理员并启用登录保护。": "Create the first administrator in Account settings to enable login protection.",
  "本机模式": "Local mode",
  "请在服务器本机使用 --bootstrap-admin 用户名 创建管理员。": "Create an administrator on the server using --bootstrap-admin USERNAME.",
  "待初始化管理员": "Administrator setup required",
  "机间距离来自完整时间戳的离散 CSV；障碍距离不是机体净距。缺失值不补零，也不代表安全。": "Vehicle separation uses complete timestamps from discrete CSV samples. Obstacle distance is not body clearance. Missing values remain missing and do not prove safety.",
  "X/Y 为水平轴，Z 向下；点云仅包含已观测障碍。虚线为计划、实线为执行，位置取当前时刻之前的最近采样点。": "X/Y are horizontal and Z points down. The cloud contains observed obstacles only. Dashed paths are planned and solid paths executed; positions use the latest sample at or before the current time.",
  "高度为 −z，相对 NED 原点，并非离地高度。": "Altitude is −z relative to the NED origin, not height above ground.",
  "NED 高度 / m · 仿真秒": "NED altitude / m · Simulation seconds",
  "暂无符合条件的样本": "No matching samples",
  "确认 Pass 并归档视频及审计数据？": "Confirm Pass and archive the video and audit data?",
  "工作台批次": "Workspace batch",
  "历史批次 · 只读": "Historical batch · Read only",
  "所有样本仍需逐一人工复核。": "Every sample still requires individual human review.",
  "可派生剩余条目；此页不控制历史 CLI 进程。": "You can derive remaining items. This page does not control historical CLI processes.",
  "批次执行计划": "Batch execution plans",
  "编译预览不会启动飞行，也不代表安全审核通过。": "Plan preview does not start a flight or constitute safety approval.",
  "确认前须核查全部出生点、航线与落地点；编译成功不代表场地安全。": "Check all spawn positions, routes and landing sites before confirming. Successful compilation does not prove site safety.",
  "已逐项核验清单并确认安全": "All manifest items checked and safety confirmed",
  "整批墙钟预算 / 秒": "Batch wall-clock budget / s",
  "开始批量采集？自动 QA 失败时整批停止，所有结果仍需人工复核。": "Start batch capture? An automatic QA failure stops the batch. All results still require human review.",
  "目录指纹验证不代表实飞成功或场地安全。": "Catalog fingerprint verification does not prove flight success or site safety.",
  "{0} 项 · 目录已验证": "{0} items · Catalog verified",
  "创建首个账户后启用登录保护，并将其设为管理员。远程访问使用 SSH 隧道或 HTTPS 反向代理。": "The first account becomes an administrator and enables login protection. Use an SSH tunnel or HTTPS reverse proxy for remote access.",
  "需要管理员权限": "Administrator access required",
  "归档下载": "Archive downloads",
  "每个样本为 episode.json 和视频，不含内部复核记录。选择 1–10 个已人工 Pass 的样本，单包不超过 4 GiB；ZIP 保留一小时。": "Each sample contains episode.json and videos, without internal review records. Select 1–10 approved samples, up to 4 GiB per ZIP. Downloads expire after one hour.",
  "选择 1–10 个已人工 Pass 的样本，单包不超过 4 GiB。ZIP 保留一小时；任务运行期间不可新建。": "Select 1–10 human-approved samples, up to 4 GiB per archive. ZIP files last one hour. New archives cannot be created while a task is running.",
  "包含 MP4": "Include MP4",
  "下载 ZIP": "Download ZIP",
  "丢弃": "Discard",
  "丢弃所选": "Discard selected",
  "丢弃待复核样本": "Discard samples pending review",
  "将永久删除以下样本的暂存视频、轨迹等文件，无法恢复。Fail 审核记录、批注和 QA 证据会保留。": "Staged files for the samples below, including videos and trajectories, will be permanently deleted. Fail decisions, annotations and QA evidence are retained.",
  "待丢弃 {0} 项；跳过非待复核样本 {1} 项。": "To discard: {0}. Skipping {1} samples not pending review.",
  "我已回放并核验上述样本，确认全部判定为 Fail": "I have reviewed the replays and verified that all listed samples should be marked Fail.",
  "确认永久丢弃": "Permanently discard",
  "取消": "Cancel",
  "正在丢弃 {0} / {1}": "Discarding {0} of {1}",
  "已确认丢弃 {0} 项，处理已停止。请刷新核对：{1}": "Confirmed discarded: {0}. Processing stopped. Refresh and verify: {1}",
  "已丢弃 {0} 项，Fail 审核记录已保留。": "Discarded {0} samples. Fail audit records retained.",
  "审核历史": "Review history",
  "保留已提交的 Pass / Fail 决策；删除媒体或修改批注不会改变历史记录。": "Submitted Pass / Fail decisions are retained. Deleting media or editing annotations does not change the history.",
  "数据与批量处理工作台": "Data & Batch Processing Workspace",
  "目录语义 ID": "Catalog semantic IDs",
  "S00 水平平移": "S00 horizontal shift",
  "准备清单": "Prepare manifest",
  "请选择批次": "Select a batch",
  "已核验专家采集环境": "Expert capture environment checked",
  "启动专家采集": "Start expert capture",
  "停止专家采集": "Stop expert capture",
  "评测适配器": "Evaluation adapter",
  "启用适配器": "Enable adapter",
  "新密码": "New password",
  "判定原因": "Decision reason",
    "判定原因（可留空）": "Decision reason (optional)",
  "保存批注": "Save annotation",
  "已回放视频并核验轨迹与指令": "Videos reviewed; trajectories and instruction checked",
  "批次使用已验证的 A/F 目录；失败时停止，结果仍需人工复核。": "Batches use a verified A/F catalog and stop on failure. Results require human review.",
  "使用隔离 Blocks 实例及固定 three_uav_pillar_avoidance_v1 预置，仅输出遥测，不含 RGB / FPV。": "Uses an isolated Blocks instance and the fixed three_uav_pillar_avoidance_v1 preset. Telemetry only; no RGB / FPV.",
  "显示当前执行参数；浏览器草稿不会改变已提交任务。": "Shows current execution parameters. Browser drafts do not change submitted tasks.",
  "仅能启用本机注册的适配器；未配置策略和权重时无法开始评测。": "Only locally registered adapters can be enabled. Evaluation requires configured policies and weights.",
  "远程访问请使用 SSH 隧道或受信任 HTTPS 反向代理。": "Use an SSH tunnel or trusted HTTPS reverse proxy for remote access.",
  "admin：管理；operator：采集和评测；reviewer：批注和复核；viewer：只读和导出。": "admin: management; operator: capture and evaluation; reviewer: annotation and review; viewer: read and export.",
  "已有用户留空可保留原密码；新密码至少 12 个字符。": "Leave blank to keep an existing user’s password. New passwords require at least 12 characters.",
  "多个标签以逗号分隔。": "Separate tags with commas.",
  "Fail 永久删除暂存媒体，保留审核与 QA 记录。": "Fail permanently deletes staged media while retaining review and QA records.",
  "全局导航": "Global navigation",
  "输入 1–400 项，以逗号、空格或换行分隔。": "Enter 1–400 items, separated by commas, spaces or newlines.",
  "水平平移不超过 30 m，Z 不变；需重新勘察。": "Horizontal shift is limited to 30 m; Z stays unchanged. Survey the site again.",
  "核验隔离实例及预置环境；此入口无 RGB 输出，停止后仍需人工检查。": "Check the isolated instance and preset environment. This capture produces no RGB. Inspect the environment after stopping.",
  "正在加载场景": "Loading scene",
  "正在采集": "Collecting",
  "视频封装与质检": "Encoding video and checking quality",
  "待人工复核": "Pending human review",
  "已保存": "Saved",
  "登录已失效": "Your session has expired",
  "数量必须为 1–10 的整数": "The drone count must be an integer from 1 to 10",
  "请补齐参数并确认安全条件": "Complete the parameters and confirm the safety conditions",
  "出生点必须填写有效数字": "Spawn coordinates must be valid numbers",
  "参数变更后请重新解析执行计划，并重新核验安全条件。": "Parameters changed. Preview the execution plan again and recheck safety conditions.",
  "正在解析计划，请稍候。": "Parsing the plan. Please wait.",
  "正在解析执行计划…": "Parsing execution plan…",
  "解析期间参数已变化，请重新预览。": "Parameters changed while parsing. Preview again.",
  "计划未生成：{0}": "Plan unavailable: {0}",
  "{0}架": "{0} drones",
  "{0} · 等待真实帧": "{0} · Waiting for real frames",
  "查看 {0} 原尺寸图像": "View {0} at native resolution",
  "等待采集画面": "Waiting for camera frames",
  "没有接收相机数据时不显示示意图": "No placeholder imagery is shown without camera data",
  "第三视角 · 全机群自适应跟随": "Third-person · Adaptive swarm tracking",
  "Drone{0} · 第一视角": "Drone{0} · First-person view",
  "{0}×{1} · 预览 {2} · 墙钟采集 {3} FPS · 仿真采样 {4} FPS · 帧龄 {5}s": "{0}×{1} · Preview {2} · Wall-clock capture {3} FPS · Simulation sampling {4} FPS · Frame age {5}s",
  "测量中": "Measuring",
  "真实采集服务已连接": "Connected to the real capture service",
  "可用 {0} GB": "{0} GB available",
  "取消场景加载": "Cancel scene loading",
  "停止采集": "Stop capture",
  "草稿": "Draft",
  "{0} 帧/路 · {1} 仿真秒": "{0} frames/channel · {1} simulation seconds",
  "逐步离线采集：仿真采样率不等于实时刷新率": "Stepped offline capture: simulation sampling rate is not the live refresh rate",
  "真实采集已完成封装，请到人工复核页查看视频": "Real capture has finished encoding. Review the videos in Human review.",
  "{0} 占用控制台{1}。可在工作台查看，左侧为未提交草稿。": "{0} owns the console{1}. See the workspace; the form on the left is an unsubmitted draft.",
  "服务连接失败": "Service connection failed",
  "无法连接实际后端：{0}。请运行 tools/start_capture_console.sh，而不是 python http.server。": "Cannot connect to the backend: {0}. Run tools/start_capture_console.sh, not python http.server.",
  "尚无真实暂存样本。采集完成后会自动出现在这里。": "No real staged samples yet. Completed captures will appear here.",
  "{0} / {1} 架 / {2} 类": "{0} / {1} drones / Class {2}",
  "打开同步轨迹复核 · 标签 · 备注与时间标记": "Open synchronized trajectory review · Tags · Notes and time markers",
  "自动质检通过；仍需人工核查动作和画面。": "Automatic QA passed; human review of actions and video is still required.",
  "自动质检失败：{0}": "Automatic QA failed: {0}",
  "提示：AirSim 原始 landed_state 与接地证据不一致；原值已保留。自动落地判据使用本次接地碰撞、上锁成功及持续静止，请结合轨迹和视频复核。": "Note: raw AirSim landed_state disagrees with contact evidence and has been preserved. Automatic landing checks use contact collisions, successful disarming and sustained rest. Review the trajectory and videos.",
  "第三视角": "Third-person",
  "{0}×{1} / {2} 仿真 FPS": "{0}×{1} / {2} simulation FPS",
  "{0} 复核视频": "{0} review video",
  "本通道未生成可播放视频（启动失败或已损坏）": "No playable video for this channel (startup failed or file is damaged)",
  "载入本样本回放": "Load this sample for replay",
  "质检报告": "Quality report",
  "指令参数": "Instruction parameters",
  "轨迹 CSV": "Trajectory CSV",
  "预览计划": "Preview plan",
  "实际执行计划": "Executed plan",
  "控制动作": "Control actions",
  "实际目录：{0}": "Actual directory: {0}",
  "Fail 并丢弃": "Fail and discard",
  "Pass 并保存": "Pass and save",
  "我已回放视频，核对指令、轨迹和画质": "I replayed the videos and checked the instruction, trajectory and image quality",
  "填写本次复核备注（可留空）；更多时间标记请使用同步复核工作台。": "Review note (optional); use the synchronized workspace for more time markers.",
  "填写 Fail 原因（可留空，随审计保留）。": "Enter an optional reason for Fail (retained in the audit).",
  "确认保存视频、轨迹和指令？不会保存逐帧图片。": "Save the videos, trajectories and instruction? Individual image frames will not be saved.",
  "确认 Fail 并删除此暂存样本的视频和轨迹？失败审计记录会保留，正式样本不受影响。": "Fail and delete this staged sample's videos and trajectories? The failure audit is retained; archived samples are unaffected.",
  "数据已实际归档到 runs/": "Data has been archived to runs/",
  "暂存数据已实际删除，审计记录保留": "Staged data deleted; the audit record is retained",
  "未连接真实服务": "Not connected to the real service",
  "计划已生成。请核对后再次点击启动。": "Plan generated. Check it, then click Start again.",
  "正在启动所选 UE 场景": "Starting the selected UE scene",
  "真实采集任务已创建，等待 UE 加载": "Real capture task created; waiting for UE to load",
  "停止任务并冻结仿真？中断样本将不能 Pass 为成功任务。": "Stop the task and freeze simulation? An interrupted sample cannot Pass as a successful task.",
  "取消当前场景加载？": "Cancel the current scene load?",
  "节点数已改变，出生点已按当前场景重新居中排列，请重新检查。": "Drone count changed. Spawn points were re-centered for this scene. Check them again.",
  "请通过实际采集服务打开页面": "Open this page through the real capture service",
  "草稿已保存在此浏览器；安全确认不会保存。": "Draft saved in this browser; safety confirmation is never saved.",
  "草稿保存失败：{0}": "Could not save draft: {0}",
  "草稿保存失败：": "Could not save draft:",
  "配置不完整或场景不可识别": "Configuration is incomplete or the scene is unrecognized",
  "配置已载入草稿，未启动任务。请重新核验出生点、路线与安全条件。": "Configuration loaded as a draft, not started. Recheck spawn points, route and safety conditions.",
  "模板 · 配置 · 浏览器草稿": "Templates · Configuration · Browser draft",
  "选择已保存配置": "Select saved configuration",
  "新配置名称": "New configuration name",
  "配置名称": "Configuration name",
  "导入任务配置 JSON": "Import task configuration JSON",
  "保存到服务配置库": "Save to configuration library",
  "请填写配置名称": "Enter a configuration name",
  "配置已保存；不包含安全批准。": "Configuration saved without safety approval.",
  "载入所选模板": "Load selected template",
  "导出当前配置": "Export current configuration",
  "任务配置": "Task configuration",
  "导入所选 JSON": "Import selected JSON",
  "清除本地草稿": "Clear local draft",
  "只清除本浏览器保存的草稿，不删除任何服务端样本，继续？": "Clear only this browser's saved draft? No server samples will be deleted.",
  "本地草稿已清除；当前表单保留。": "Local draft cleared; the current form is unchanged.",
  "草稿保存在本浏览器，不与其他用户共享。": "Drafts stay in this browser and are not shared with other users.",
  "浏览 400 项 F/A 指令目录 →": "Browse the 400-entry F/A instruction catalog →",
  "后端当前任务来源与实际提交参数（独立于左侧草稿）": "Current backend task source and submitted parameters (independent of the draft)",
  "出生点与任务路径（非安全认证）": "Spawn points and task route (not a safety certification)",
  "A 类不能带显式队形；已保留自定义指令，请手动修改。": "Class A cannot contain an explicit formation. Your custom instruction was kept; edit it manually.",
  "配置／草稿未自动载入：{0}": "Configuration/draft was not loaded automatically: {0}",
  "配置／草稿未自动载入：": "Configuration/draft was not loaded automatically:",
  "教师": "Teacher",
  "学习策略": "Learned policy",
  "传统基线": "Traditional baseline",
  "待运行": "Queued",
  "闭环运行中": "Closed-loop execution",
  "已结束": "Finished",
  "失败": "Failed",
  "超时": "Timed out",
  "已取消": "Cancelled",
  "服务中断": "Service interrupted",
  "原始生成": "Raw generation",
  "能量修正": "Energy correction",
  "安全层处理": "Safety processing",
  "实际执行": "Actual execution",
  "请先登录": "Please sign in first",
  "不适用": "Not applicable",
  "通过": "Pass",
  "未通过": "Fail",
  "未知／证据不足": "Unknown / insufficient evidence",
  "未知": "Unknown",
  "播放轨迹": "Play trajectory",
  "冻结 SHA-256 {0} · {1} · {2} 个用例 · 评分器 {3}": "Frozen SHA-256 {0} · {1} · {2} cases · Scorer {3}",
  "没有冻结批次。先导入已确认的 F/A 测试用例。": "No frozen batches. Import confirmed F/A test cases first.",
  "全部 F / A 用例": "All F / A cases",
  "全部轮次（所有尝试）": "All suites (every attempt)",
  "尚无终态结果": "No terminal results yet",
  "{0}% 全量成功率": "{0}% overall success rate",
  "成功 {0} / 终态 {1} · 失败或证据不足 {2} · 待完成 {3}": "Success {0} / Terminal {1} · Failed or insufficient evidence {2} · Pending {3}",
  "查看回放": "View replay",
  "真实适配器已配置 · {0} · {1}；界面不读取模型参数。": "Real adapter configured · {0} · {1}; the UI does not read model parameters.",
  "运行中": "Running",
  "空闲": "Idle",
  "测评服务不可用：{0}": "Evaluation service unavailable: {0}",
  "目标是否认对": "Target identified correctly",
  "任务是否完成": "Task completed",
  "F 指令队形是否合规": "F instruction formation compliant",
  "A 不要求贴近模板": "A does not require template matching",
  "是否安全": "Safe",
  "RMSE {0} · 最大 {1} m · {2} 个机／时刻对": "RMSE {0} · Maximum {1} m · {2} drone/time pairs",
  "目标误差 {0} m · shape 最大误差 {1} m · 最小机间距 {2} m · 障碍净距 {3} m": "Target error {0} m · Maximum shape error {1} m · Minimum separation {2} m · Obstacle clearance {3} m",
  "终态：{0} · {1} 条独立执行证据 · {2}": "Terminal status: {0} · {1} independent execution records · {2}",
  "本次是执行中快照，结束后重新点击“查看回放”；运行中不会重建正在播放的视频。": "This is an in-progress snapshot. Click View replay again when finished; running updates do not rebuild playing videos.",
  "{0} · 仅回放": "{0} · Replay only",
  "本次没有可用录像（未生成、仍在封装或失败）；结果仍保留。": "No video available (not generated, still encoding or failed); the result is retained.",
  "{0} 测评回放": "{0} evaluation replay",
  "录像无法解码，不能作为成功证据；轨迹与失败记录仍可审核。": "Video cannot be decoded and cannot prove success. Trajectories and failure records remain available for review.",
  "暂停": "Pause",
  "没有轨迹证据；启动失败也保留在结果中。": "No trajectory evidence. Startup failures remain in the results.",
  "水平投影 · NED X / Y（m） · Z 仍参与独立评分": "Horizontal projection · NED X / Y (m) · Z still contributes to independent scoring",
  "水平跨度 {0} m · X →": "Horizontal span {0} m · X →",
  "审核目标：{0}": "Audit target: {0}",
  "{0} 指令槽位": "{0} instruction slots",
  "实线为已执行轨迹；虚线为 {0} s 重规划时保存的完整预测。root 是质心的时间连线，shape 是各机相对质心的偏移。{1}": "Solid lines are executed trajectories; dashed lines show the full prediction recorded at the {0} s replan. Root connects centroids over time; shape is each drone's offset from the centroid. {1}",
  "A 类不画预设队形、不计算模板贴合度。": "Class A shows no preset formation and has no template-matching score.",
  "F 类按冻结的时间窗口显示带机名的指令槽位；窗口外不施加槽位约束。": "Class F shows named instruction slots within frozen time windows; no slot constraint applies outside them.",
  "冻结用例、观测协议及评分阈值？冻结后不可覆盖，只能另建批次。": "Freeze the cases, observation protocol and thresholds? Frozen content cannot be overwritten; changes require a new batch.",
  "批次已冻结；未执行任何飞行。": "Batch frozen; no flight was executed.",
  "用例文件不得超过 900 KB": "Case files must not exceed 900 KB",
  "确认场景和机载传感器适配器已检查，可在相同冻结条件下依次运行全部三种策略？所有失败也会计入结果。": "Have the scene and onboard-sensor adapter been checked? Run all three policies under identical frozen conditions? All failures count in the results.",
  "完整测评轮次已建立；所有尝试已先行登记。": "A full evaluation suite was created; every attempt was registered in advance.",
  "安全停止测评？本次未完成及待运行尝试仍将保留为取消结果。": "Safely stop evaluation? Unfinished and queued attempts will remain as cancelled results.",
  "误差与安全距离分布（描述性，不推断策略优劣）": "Error and safety-distance distributions (descriptive, not a policy ranking)",
  "只对有实际数值的终态证据统计；失败、中断及缺失数仍单列。A 不要求预设形状指标。分位数采用线性插值，不将重复尝试视为独立统计实验。": "Only numeric terminal evidence is summarized; failed, interrupted and missing counts stay separate. A requires no preset shape metrics. Quantiles use linear interpolation; repeated attempts are not treated as independent experiments.",
  "分组": "Group",
  "全部": "All",
  "F 类": "Class F",
  "A 类": "Class A",
  "策略 / 指标": "Policy / Metric",
  "有值 / 缺失": "Observed / Missing",
  "最小": "Minimum",
  "最大": "Maximum",
  "均值": "Mean",
  "分布区间": "Distribution bins",
  "{0} 分布，共 {1} 个数值": "{0} distribution, {1} observed values",
  "区间计数": "Bin counts",
  "选择或新增一个用例。所有新建内容都是未验证草稿，不代表真实测试任务。": "Select or add a case. New content is an unverified draft, not a real test task.",
  "未命名用例": "Untitled case",
  "先从 JSON 载入或新建草稿": "Load JSON or create a draft first",
  "先保存正在编辑的用例到草稿，避免漏掉改动": "Save the case being edited to the draft first so changes are not omitted",
  "请填写完整、有限的坐标": "Enter complete, finite coordinates",
  "开始秒": "Start (seconds)",
  "结束秒": "End (seconds)",
  "容差米": "Tolerance (meters)",
  "槽位 {0}": "Slot {0}",
  "槽位 ": "Slot",
  "移除此窗口": "Remove this window",
  "当前用例编辑尚未写入草稿，确定切换并丢弃这些编辑？": "Case edits have not been saved to the draft. Switch and discard them?",
  "用例 ID": "Case ID",
  "真实场景 ID": "Real scene ID",
  "随机种子 uint32": "Random seed (uint32)",
  "最大步数": "Maximum steps",
  "类别": "Class",
  "车辆名（逗号分隔）": "Vehicle names (comma-separated)",
  "真实任务指令（不可将删词后的 F 当作 A 教师任务）": "Real task instruction (removing formation words from F does not make an A teacher task)",
  "initial_conditions（适配器专用重置参数 JSON）": "initial_conditions (adapter-specific reset parameters as JSON)",
  "审核真值 · 仅审核层可见": "Audit ground truth · Audit layer only",
  "目标 NED 坐标": "Target NED coordinates",
  "目标半径 m": "Target radius (m)",
  "最小机间距 m": "Minimum separation (m)",
  "最小障碍净距 m": "Minimum obstacle clearance (m)",
  "F 指令槽位时间窗口": "F instruction-slot time windows",
  "每个窗口需覆盖全部机名；槽位是相对质心的偏移，均值必须为 0。A 类禁用且不会写入预设槽位。": "Each window must cover every vehicle; slots are offsets from the centroid and must average to zero. Class A disables and omits preset slots.",
  "新增 F 窗口": "Add F window",
  "审核地图 global_map（null 或 obstacles 包围盒 JSON）": "Audit global_map (null or obstacle bounding-box JSON)",
  "保存用例到草稿": "Save case to draft",
  "删除此草稿用例": "Delete this draft case",
  "只从未冻结草稿删除此用例，已冻结批次不变，继续？": "Delete this case from the unfrozen draft only? Frozen batches are unchanged.",
  "A 类不允许任何预设槽位。切换时从草稿移除 F 窗口，继续？": "Class A does not allow preset slots. Remove F windows from the draft when switching?",
  "车辆名单已变化，F 槽位窗口已清空，请重新逐机定义。": "Vehicle names changed. F slot windows were cleared; define them again for each vehicle.",
  "请补齐用例字段：{0}": "Complete the case fields: {0}",
  "请补齐用例字段：": "Complete the case fields:",
  "用例已写入未冻结草稿；需服务端完整校验后才能冻结。": "Case saved to the unfrozen draft. Full server validation is required before freezing.",
  "请先保存当前用例编辑": "Save the current case edits first",
  "请选择至少一个冻结批次": "Select at least one frozen batch",
  "选中批次使用相同协议、用例和评分器。仍需结合轮次与策略来源判断。": "Selected batches share a protocol, cases and scorer. Consider suite and policy provenance as well.",
  "用例、协议或评分器不一致：仅并列描述，不能直接得出策略优劣结论。": "Cases, protocols or scorers differ: this is a descriptive side-by-side comparison, not evidence of policy superiority.",
  "批次": "Batch",
  "策略": "Policy",
  "成功 / 终态": "Success / Terminal",
  "失败 / 证据不足": "Failed / Insufficient evidence",
  "未完成": "Incomplete",
  "全量成功率": "Overall success rate",
  "用例编辑 · 全量报告 · 跨批次比较": "Case editor · Full reports · Cross-batch comparison",
  "查看真实适配器配置与依赖 →": "View real adapter configuration and dependencies →",
  "可视编辑未冻结用例": "Visually edit unfrozen cases",
  "可编辑导入 JSON，也可从空白开始。这里不提供伪造真实场景、目标或策略的示例。任务判据仍为 centroid_goal；F 必须定义真实指令槽位，A 不预设队形。": "Edit imported JSON or start blank. No fabricated scenes, targets or policies are supplied. The task criterion remains centroid_goal; F requires real instruction slots and A has no preset formation.",
  "从上方 JSON 载入编辑器": "Load the JSON above into the editor",
  "放弃当前未保存编辑？": "Discard unsaved edits?",
  "JSON 需要包含 cases 列表": "JSON must contain a cases list",
  "新建空白草稿": "New blank draft",
  "新建未验证草稿？不会替换任何冻结批次。": "Create an unverified draft? No frozen batches will be replaced.",
  "批次名称": "Batch name",
  "共同执行栈 pipeline_id": "Shared execution pipeline_id",
  "控制周期秒": "Control period (seconds)",
  "预测步长": "Prediction horizon",
  "RGB [宽,高] 或 null": "RGB [width,height] or null",
  "Depth [宽,高] 或 null": "Depth [width,height] or null",
  "机载 lidar": "Onboard lidar",
  "选择草稿用例": "Select draft case",
  "编辑所选": "Edit selected",
  "新增 F": "Add F",
  "新增 A": "Add A",
  "同步草稿到上方 JSON": "Copy draft to JSON above",
  "草稿 JSON 已更新，未冻结也未执行。": "Draft JSON updated; nothing was frozen or executed.",
  "服务端校验（不冻结）": "Validate on server (do not freeze)",
  "用例结构校验通过；这不是实飞、安全或模型能力证明。": "Case structure is valid. This does not prove flight performance, safety or model capability.",
  "导出草稿 JSON": "Export draft JSON",
  "选择批次导出 / 比较（包括全部失败与中断）": "Select batches to export / compare (including all failures and interruptions)",
  "并列比较全部结果": "Compare all results side by side",
  "导出 JSON 报告": "Export JSON report",
  "导出 CSV 报告": "Export CSV report",
  "实测 3D / 侧视与高度曲线（仅审核）": "Measured 3D / side view and altitude (audit only)",
  "评测执行轨迹的 NED 高度曲线": "NED altitude of the evaluation execution trajectory",
  "没有冻结批次；没有可导出的真实评测结果。": "No frozen batches; no real evaluation results to export.",
  "独立执行证据 · NED": "Independent execution evidence · NED",
  "当前为本机免登录模式；可返回工作台的账户页显式创建首个管理员。": "Local mode does not require login. Return to Accounts in the workspace to explicitly create the first administrator.",
  "尚未创建管理员。请在服务器本机使用 --bootstrap-admin 用户名 交互式创建；此页面不能匿名注册。": "No administrator exists. On the server, interactively run --bootstrap-admin USERNAME; anonymous registration is not available here.",
  "会话已过期，请重新登录": "Session expired. Please sign in again.",
  "请先选择文件": "Select a file first",
  "文件不能超过 {0} MiB": "Files must not exceed {0} MiB",
  "任务执行": "Task execution",
  "已完成": "Completed",
  "未完整执行": "Not fully executed",
  "缺少证据": "Missing evidence",
  "碰撞事件": "Collision events",
  "已记录碰撞": "Collision recorded",
  "已记录范围内未报告碰撞": "No collisions reported in the recorded scope",
  "缺少完整碰撞证据": "Complete collision evidence is missing",
  "最小机间距离（离散 CSV）": "Minimum separation (discrete CSV)",
  "最近观测障碍距离": "Nearest observed obstacle distance",
  "落地并解除武装": "Landed and disarmed",
  "已验证": "Verified",
  "完整原始轨迹时刻": "Complete raw trajectory timestamps",
  "质量证据摘要": "Quality evidence summary",
  "机间距离来自原始 CSV 的完整同时间戳组，并非绘图抽样；只反映离散采样。最近障碍距离不等于机体净距。缺失值保持“—”，不补零，也不作为安全证明。": "Separation uses complete same-timestamp groups from the original CSV, not plotted subsamples; it represents discrete samples only. Nearest obstacle distance is not body clearance. Missing values stay “—”, not zero, and do not prove safety.",
  "通道": "Channel",
  "源帧数": "Source frames",
  "编码帧数": "Encoded frames",
  "仿真采样 FPS": "Simulation sampling FPS",
  "最大源间隔 / s": "Maximum source interval / s",
  "没有通道采样证据": "No channel sampling evidence",
  "轨迹 {0} 行 · 展示 {1} 行{2} · 无效行 {3} · 时钟为原始仿真时间；MP4 保留变帧率 PTS。": "Trajectory: {0} rows · Displayed: {1}{2} · Invalid: {3} · Original simulation clock; MP4 retains variable-rate PTS.",
  "（抽样，完整 CSV 可下载）": " (subsampled; full CSV available for download)",
  "同步播放": "Play in sync",
  "样本仿真时间": "Sample simulation time",
  "载入全部视频": "Load all videos",
  "未知阶段": "Unknown phase",
  "实测轨迹与执行计划": "Measured trajectory and execution plan",
  "所有无人机的 NED 高度随仿真时间变化图": "All drones' NED altitude over simulation time",
  "此通道无成品 MP4；不可用于完整审核": "No finished MP4 for this channel; not sufficient for a complete review",
  "{0} 同步视频": "{0} synchronized video",
  "尚未载入": "Not loaded",
  "视频时长 {0}s": "Video duration {0}s",
  "浏览器未允许播放，请再次点击同步播放": "The browser blocked playback. Click Play in sync again.",
  "视频无法解码或文件不完整；其他通道仍可回放": "Video cannot be decoded or is incomplete; other channels can still play",
  "原尺寸／全屏": "Native size / Fullscreen",
  "单独下载 MP4": "Download this MP4",
  "质检细项与落地／标定证据": "Detailed QA and landing / calibration evidence",
  "自动 QA 通过，仍须人工审核": "Automatic QA passed; human review is still required",
  "自动 QA 未通过；不能 Pass 归档": "Automatic QA failed; Pass and archive is prohibited",
  "视频未就绪或浏览器拒绝自动播放；轨迹仍可查看": "Video is not ready or autoplay was blocked; trajectories remain available",
  "全局工作区": "Global workspace",
  "场景采集": "Scene capture",
  "数据与批量工作台": "Data & batch workspace",
  "冻结 F/A 评测": "Frozen F/A evaluation",
  "本机模式 · 未启用账户": "Local mode · Accounts disabled",
  "退出": "Sign out",
  "账户设置": "Account settings",
  "NED 空间视图 · 仅审核": "NED spatial view · Audit only",
  "空间投影视角": "Spatial projection view",
  "可旋转 3D 投影": "Rotatable 3D projection",
  "俯视 X / Y": "Top view X / Y",
  "侧视 X / Z": "Side view X / Z",
  " 障碍点云 ({0})": " Obstacle point cloud ({0})",
  "↶ 旋转": "↶ Rotate",
  "↷ 旋转": "↷ Rotate",
  "放大": "Zoom in",
  "缩小": "Zoom out",
  "重置": "Reset",
  "三维路径投影；虚线为计划、实线为实际、圆点为当前机位。左右方向键旋转，加减号缩放。": "3D trajectory projection: dashed plans, solid actual paths and current-position dots. Arrow keys rotate; plus/minus zoom.",
  "无可用坐标证据": "No coordinate evidence available",
  "没有轨迹或计划；不生成示意路径。": "No trajectory or plan; no illustrative path is generated.",
  "{0} · NED m · 虚线计划 / 实线实测": "{0} · NED m · Dashed: planned / Solid: measured",
  "{0}。X/Y 为世界局部水平轴、Z 向下；点云是已观测障碍，不代表完整安全地图。{1}": "{0}. X/Y are local world horizontal axes; Z points down. The point cloud contains observed obstacles, not a complete safety map. {1}",
  "位置取不晚于当前时刻的最近保留采样点。": "Position uses the latest retained sample no later than the current time.",
  "高度 = −z（相对 NED 原点，非离地高度）· 仿真秒": "Altitude = −z (relative to NED origin, not ground clearance) · Simulation seconds",
  "加载中": "Loading",
  "采集中": "Collecting",
  "封装质检": "Encoding and QA",
  "停止中": "Stopping",
  "已归档": "Archived",
  "待审核启动": "Prepared; safety review required",
  "批次运行中": "Batch running",
  "已停止／失败": "Stopped / Failed",
  "已暂停／中断": "Paused / Interrupted",
  "批次完成，待人工复核": "Batch complete; human review pending",
  "未开始": "Not started",
  "自动 QA 失败": "Automatic QA failed",
  "自动 QA 通过，待人工复核": "Automatic QA passed; human review pending",
  "已提交": "Submitted",
  "已选择 {0} 项（跨页且不受当前筛选影响）": "{0} selected (across pages, independent of the current filter)",
  "未选择；导出当前筛选的全部元数据": "None selected; export all metadata matching the current filter",
  "全部样本": "All samples",
  "已正式归档": "Formally archived",
  "自动 QA 通过（非人工 Pass）": "Automatic QA passed (not human Pass)",
  "失败／证据不足": "Failed / Insufficient evidence",
  "选择 {0}": "Select {0}",
  "{0} · {1} · {2} 架": "{0} · {1} · {2} drones",
  "QA 未完成": "QA incomplete",
  "自动 QA 通过": "Automatic QA passed",
  "自动 QA 未通过": "Automatic QA failed",
  "同步复核": "Synchronized review",
  "克隆任务": "Clone task",
  "没有符合条件的样本；可调整筛选。": "No matching samples. Try changing the filters.",
  "第 {0} / {1} 页 · {2} 项": "Page {0} / {1} · {2} items",
  "正在提交批注或审核，请等待完成后再切换": "Submitting annotations or review. Wait before switching.",
  "当前批注尚未保存，确定切换？": "Annotations are unsaved. Switch anyway?",
  "正在读取真实轨迹与证据…": "Loading real trajectories and evidence…",
  "加载失败：{0}": "Load failed: {0}",
  "加载失败：": "Load failed:",
  "移除": "Remove",
  "尚未选择样本": "No sample selected",
  "批注保存中，请稍候": "Saving annotations. Please wait.",
  "请填写复核人": "Enter a reviewer name",
  "批注已保存，未改变审批状态。": "Annotations saved; approval status is unchanged.",
  "只有待复核样本可作人工审批": "Only samples pending review can receive human approval",
  "请先回放、核查并勾选人工确认": "Replay, verify and check the human confirmation first",
  "确认 Pass 并将真实视频及审计数据正式归档？": "Confirm Pass and formally archive the real videos and audit data?",
  "确认 Fail 并永久删除此暂存样本的视频和轨迹？身份、备注及 QA 审计将保留。": "Confirm Fail and permanently delete this staged sample's videos and trajectories? Identity, notes and QA audit are retained.",
  "样本已正式归档；未保存逐帧图像。": "Sample formally archived; individual image frames were not saved.",
  "暂存媒体已删除，Fail 审计记录保留。": "Staged media deleted; the Fail audit is retained.",
  "正在提交批注或审核，请等待完成后再关闭。": "Submitting annotations or review. Wait before closing.",
  "批注尚未保存，确定关闭？": "Annotations are unsaved. Close anyway?",
  "{0} · {1}/{2} 已提交": "{0} · {1}/{2} submitted",
  "工作台管理": "Workspace managed",
  "外部 CLI · 只读": "External CLI · Read only",
  "尚无批次。准备新清单不会执行飞行。": "No batches yet. Preparing a manifest does not fly any drones.",
  "{0} · 已提交 {1}/{2} · 未开始 {3} · 自动 QA 通过 {4} · 当前已人工归档 {5}": "{0} · Submitted {1}/{2} · Not started {3} · Automatic QA passed {4} · Currently human-archived {5}",
  "停止原因：{0}": "Stop reason: {0}",
  "批次错误：{0}": "Batch error: {0}",
  "已请求在当前任务完成后暂停": "Pause requested after the current task finishes",
  "已请求停止并封装当前样本": "Stop and encode the current sample requested",
  "无停止原因": "No stop reason",
  "经重新确认后续跑": "Resume after renewed confirmation",
  "审核后开始批次": "Start batch after review",
  "尚无运行事件。": "No execution events yet.",
  "工作台托管批次；所有样本仍需逐一人工复核。": "Workspace-managed batch; each sample still needs human review.",
  "历史 CLI 批次只读；不会从网页向外部进程发信号。可显式派生剩余条目。": "Historical CLI batches are read only. The webpage will not signal external processes. You can explicitly derive remaining entries.",
  "导出清单": "Export manifest",
  "导出摘要": "Export summary",
  "导出安全审核模板": "Export safety-review template",
  "派生未开始条目": "Derive unstarted entries",
  "显式重试失败条目": "Explicitly retry failed entries",
  "失败记录不会被覆盖；另建新批次后必须重新勘察并审核，是否继续？": "Failure records will not be overwritten. A new batch requires fresh site inspection and review. Continue?",
  "逐项查看完整请求与空间执行计划": "Inspect each full request and spatial execution plan",
  "选择批次计划条目": "Select batch plan entry",
  "编译预览（不等于安全审核）": "Compiled preview (not a safety review)",
  "编译并查看所选计划（不飞行）": "Compile and view selected plan (no flight)",
  "人工安全审核与受控执行": "Human safety review and controlled execution",
  "清单 SHA-256：{0}。需实际核查全部出生点、航线与落地点后再勾选；不得将编译成功视为场地安全证据。": "Manifest SHA-256: {0}. Check all spawn points, routes and landing points before confirming. Successful compilation is not site-safety evidence.",
  "不可用": "Unavailable",
  "审核人": "Reviewer",
  "安全勘察记录 / 证据说明": "Site-safety inspection / Evidence notes",
  " 已逐项核验完整有序清单并确认安全；所有结果待人工复核": " I checked the entire ordered manifest and confirmed safety; all results remain pending human review",
  "单条墙钟预算 / 秒": "Per-episode wall-clock budget / seconds",
  "整批墙钟预算 / 秒（从最初创建状态起计）": "Whole-batch wall-clock budget / seconds (since initial state creation)",
  "需填写审核人、完整证据说明并明确勾选安全确认": "Enter the reviewer and complete evidence notes, and explicitly confirm safety",
  "现在开始真实仿真批量采集？若某条自动 QA 失败将立即停止整批，且不会自动人工 Pass。": "Start real simulation batch capture now? Any automatic QA failure stops the batch immediately; no automatic human Pass is granted.",
  "本条完成后暂停": "Pause after this episode",
  "立即停止批次": "Stop batch now",
  "停止当前批次会将正在采集的样本标记为不完整；未开始任务不提交。确定？": "Stopping marks the current capture incomplete; unstarted tasks will not be submitted. Continue?",
  "状态": "Status",
  "错误": "Error",
  "完整任务映射与最近事件": "Full task mapping and recent events",
  "批次已准备；尚未启动任何采集。": "Batch prepared; no capture has started.",
  "专家指标与来源": "Expert metrics and provenance",
  "尚无专家遥测样本。": "No expert telemetry samples yet.",
  "载入采集草稿": "Load capture draft",
  "导出配置": "Export configuration",
  "删除配置": "Delete configuration",
  "只删除此已保存配置，不会删除任何样本，继续？": "Delete only this saved configuration? No samples will be deleted.",
  "{0} 项；目录与兼容版本指纹已核验。目录不是实飞成功或场地安全证明。": "{0} entries; catalog and compatible-release fingerprints verified. The catalog does not prove flight success or site safety.",
  "目录校验失败，禁止准备新批次：{0}": "Catalog verification failed; new batches are prohibited: {0}",
  "选择目录 {0}": "Select catalog entry {0}",
  "载入单条草稿": "Load single-task draft",
  "暂无日志": "No logs",
  "已启用账号 · 当前 {0} / {1}": "Accounts enabled · Current user: {0} / {1}",
  "当前仅本机免登录；创建首个账户会立即启用登录保护并将其设为管理员。": "Currently local without login. Creating the first account enables login protection immediately and makes it an administrator.",
  "只有管理员可以查看和修改账户。": "Only administrators can view and edit accounts.",
  "停用": "Disabled",
  "启用": "Enabled",
  "编辑": "Edit",
  "任务运行中": "Task running",
  "服务空闲": "Service idle",
  "{0} · 可用 {1} GB{2}": "{0} · {1} GB available{2}",
  "无活动所有者": "No active owner",
  "连接失败": "Connection failed",
  "丢弃当前未保存批注并重新加载？": "Discard unsaved annotations and reload?",
  "请输入有效时间及标记说明": "Enter a valid time and marker note",
  "最多 100 个标记": "At most 100 markers are allowed",
  "导入批次": "Imported batch",
  "请确认专家采集边界": "Confirm the expert-capture boundaries",
  "启动固定的隔离专家遥测采集？不会产出 RGB。": "Start the fixed isolated expert telemetry capture? It will not produce RGB.",
  "请求安全停止隔离专家采集？停止后仍须人工检查环境。": "Request a safe stop of isolated expert capture? A human environment check is still required afterward.",
  "请勾选目录条目": "Select catalog entries first",
  "切换已注册的受信任适配器？此操作不启动测评。": "Switch to the registered trusted adapter? This does not start evaluation.",
  "确认更新账户？修改此用户会使其已有会话失效。首次创建管理员会立即启用登录。": "Update this account? Its existing sessions will be invalidated. Creating the first administrator enables login immediately.",
  "账户已更新。": "Account updated.",
  "正式归档打包下载": "Download archived samples as ZIP",
  "显式选择 1–10 个已人工 Pass 的归档样本。单包原文件总量最多 4 GiB；排除逐帧图像。ZIP 在后台生成并保留一小时，不修改原始样本。运行任务期间不新建 ZIP。": "Explicitly select 1–10 human-Pass archived samples. At most 4 GiB of original files per ZIP; individual image frames are excluded. ZIPs are created in the background and retained for one hour without modifying the samples. No new ZIP is created while a task is running.",
  " 包含成品 MP4（取消则仅打包轨迹、QA 和元数据）": " Include finished MP4 files (otherwise only trajectories, QA and metadata)",
  "归档打包进度": "Archive packaging progress",
  "{0} · {1} · {2}/{3} 文件": "{0} · {1} · {2}/{3} files",
  "下载 ZIP 归档（含 SHA-256 清单）": "Download ZIP archive (including SHA-256 manifest)",
  "打包所选已归档样本": "Package selected archived samples",
  "请先勾选要打包的已归档样本": "Select archived samples to package first",
  "人工 Pass / Fail 审核历史（含已删除媒体的 Fail 审计）": "Human Pass / Fail history (including Fail audits with deleted media)",
  "这里是只读决策记录；删除媒体不会删除 Fail 原因、审核身份、时间标记与 QA。更改后续批注不会改写已提交的决策。": "Read-only decision records. Deleting media retains the Fail reason, reviewer identity, markers and QA. Later annotation edits do not rewrite submitted decisions.",
  "检索": "Search",
  "判定": "Decision",
  "应用筛选": "Apply filters",
  "旧版未记录身份": "Identity not recorded by the legacy version",
  "未提供判定原因": "No decision reason provided",
  "完整决策与 QA 证据": "Full decision and QA evidence",
  "打开已归档样本回放": "Open archived sample replay",
  "媒体已按人工 Fail 删除；不能恢复或回放。": "Media was deleted by human Fail and cannot be recovered or replayed.",
  "没有符合筛选的人工决策。": "No human decisions match these filters.",
  "第 {0} 页 · 共 {1} 条": "Page {0} · {1} records",
  "上一页": "Previous page",
  "下一页": "Next page",
  "导出本页审核日志": "Export this page's audit log",
  "Swarm Capture · 实际采集服务": "Swarm Capture · Real capture service",
  "跳到主内容": "Skip to main content",
  "连接本机采集服务…": "Connecting to the local capture service…",
  "工作区": "Workspace",
  "场景与采集": "Scene & capture",
  "人工复核": "Human review",
  "正在读取复核队列…": "Loading the review queue…",
  "复核队列读取失败，等待重试": "Could not load the review queue. Waiting to retry.",
  "UE 场景": "UE scene",
  "City Sample · 城市道路": "City Sample · City roads",
  "Soul City · 街区": "Soul City · City blocks",
  "服务会启动真实 UE；切换场景或节点配置需要重新加载地图。": "The service starts real UE. Switching scene or vehicle configuration requires reloading the map.",
  "指令类别": "Instruction class",
  "指令 F": "Instruction F",
  "显式强编队信息": "Explicit formation constraints",
  "指令 A": "Instruction A",
  "不显式指定编队": "No explicit formation",
  "自然语言指令": "Natural-language instruction",
  "指令只描述动作、编队和目标，不填写无人机数量；架数由“无人机数量”单独设置。": "Describe only actions, formation and targets. Set the fleet size separately in Drone count; do not include it in the instruction.",
  "支持：起飞[高度米]、一字/纵队/三角/V字/圆形/六边形、前后左右飞行N米、悬停N秒、落地。不支持的语义会明确拒绝。": "Supported Chinese commands: takeoff [height in meters], line / column / triangle / V / circle / hexagon, forward / backward / left / right N meters, hover N seconds, and land. Unsupported semantics are explicitly rejected. UI language does not change the instruction parser.",
  "无人机数量（1–10）": "Drone count (1–10)",
  "第三视角分辨率": "Third-person resolution",
  "采集画质（全部视角）": "Capture quality (all views)",
  "360p · 低负载": "360p · Low load",
  "720p · 默认": "720p · Default",
  "1080p · 高清": "1080p · Full HD",
  "每次仅按所选画质采集和保存全部视角，不同时生成多档视频；默认 720p，可选 360p 进一步减轻负载。": "All views are captured and saved only at the selected quality, not multiple quality variants. Defaults to 720p; choose 360p to further reduce load.",
  "全部视角按所选画质原生采集并保存，默认 720p。RGB 按仿真时间5 Hz采集；控制保持原频率。点击画面查看原尺寸。": "All views are captured and saved at the selected native resolution, defaulting to 720p. RGB uses 5 Hz of simulation time; control keeps its original rate. Click to view native pixels.",
  "配置已载入，原 1440p／4K 画质已改为 720p；请重新核验安全条件": "Configuration loaded; the previous 1440p/4K quality was changed to 720p. Recheck safety conditions.",
  "旧草稿已载入，采集画质已设为默认 720p": "Older draft loaded with the new default 720p capture quality",
  "采集画质配置无效": "Invalid capture quality settings",
  "请选择支持的采集画质": "Select a supported capture quality",
  "已载入配置": "Loaded configuration",
  "1080p · 兼容模式": "1080p · Compatibility mode",
  "出生位置 · 场景 NED / m": "Spawn positions · Scene NED / m",
  "x 前 · y 右 · z 下；至少相隔 2 m。": "x forward · y right · z down; at least 2 m apart.",
  "场景一字预设": "Scene line preset",
  "节点": "Vehicle",
  "已检查出生点及执行路径；即使开启自动避障，也会先核验起飞区域和任务范围。": "I checked the spawn points and execution path; automatic avoidance does not replace checking the takeoff area and mission bounds.",
  "启用自动避障": "Enable automatic obstacle avoidance",
  "采集时建立雷达障碍地图，遇障碍时协同规划三维绕行，必要时临时升高（最多 30 米），绕过后恢复原高度并到达原终点；降落前检查机体通道，必要时在终点附近 4 米内调整落点，先横移再下降。适用于当前设置的无人机数量；没有安全通道时停止采集。": "Capture builds a lidar obstacle map and coordinates 3D detours. It may temporarily climb up to 30 m, then return to the original altitude and destination. Before landing, it checks body clearance and may move within 4 m of the endpoint before descending. Applies to the configured drone count; capture stops if no safe route exists.",
  "解析并预览执行计划": "Parse and preview execution plan",
  "请先核对指令、节点数和出生点。": "Check the instruction, drone count and spawn points first.",
  "只启动场景": "Start scene only",
  "开始真实采集": "Start real capture",
  "停止采集并冻结仿真": "Stop capture and freeze simulation",
  "任务自动执行至落地后进入复核。手动停止会标为不完整；不会把中断任务保存为合格样本。": "The task runs through landing, then enters review. Manual stops are marked incomplete; interrupted tasks cannot be saved as qualified samples.",
  "实时图像": "Live images",
  "原生多视角": "Native multi-view feeds",
  "UE 未启动": "UE not started",
  "启动本服务后可实际采集；不存在离线演示或伪造样本。": "This service performs real capture; there is no offline demo or fabricated sample mode.",
  "全部无人机第一视角": "First-person view for every drone",
  "暂存与人工复核": "Staging & human review",
  "先回放真实视频，再 Pass 保存或 Fail 丢弃。保存 MP4、轨迹、控制动作、指令和质检报告；": "Replay the real videos before Pass/save or Fail/discard. MP4, trajectories, control actions, instructions and quality reports are retained;",
  "不保存逐帧图像": " individual image frames are not saved",
  "。服务重启后仍能读取队列。": ". The queue persists across service restarts.",
  "刷新队列": "Refresh queue",
  "原尺寸相机画面": "Native-resolution camera image",
  "关闭": "Close",
  "原生像素显示；超出屏幕可滚动。此窗口显示点击时的真实帧。": "Native pixels; scroll if the image exceeds the screen. This window shows the real frame captured when clicked.",
  "原尺寸采集画面": "Native-resolution capture frame",
  "冻结 F/A 测评 · 人工审核": "Frozen F/A evaluation · Human audit",
  "F / A 闭环测评": "F / A closed-loop evaluation",
  "返回原采集控制台 ↗": "Back to capture console ↗",
  "目标真值、全局地图、第三视角与各机第一人称录像仅在本审核层展示。教师／学习策略／传统基线使用同一观测规格、初始条件、种子、控制周期与执行栈，各自闭环飞行；不同动作后的观测不强行相同。": "Target ground truth, global maps, third-person and all FPV recordings appear only in this audit layer. Teacher, learned policy and traditional baseline use the same observation specification, initial conditions, seed, control period and execution stack, each flying closed loop. Observations after different actions are not forced to be identical.",
  "冻结测评配置": "Frozen evaluation configuration",
  "冻结批次": "Frozen batch",
  "尚无冻结批次": "No frozen batches",
  "刷新": "Refresh",
  "运行三策略完整批次": "Run full three-policy suite",
  "安全停止并保留全部尝试": "Stop safely and retain every attempt",
  "正在读取真实测评配置…": "Reading real evaluation configuration…",
  "导入并冻结 F/A 用例 JSON（不可覆盖）": "Import and freeze F/A case JSON (no overwrites)",
  "只导入真实、已确认的用例；不把 F 演示删去队形词后当作 A 用例。字段规范见 service/EVALUATION.md。冻结后内容与评分阈值均纳入 SHA-256。": "Import only real, confirmed cases. Removing formation words from an F demonstration does not create an A case. See service/EVALUATION.md for the schema. Frozen content and scoring thresholds are covered by SHA-256.",
  "选择用例文件": "Select case file",
  "用例 JSON": "Case JSON",
  "粘贴包含 name、protocol、cases 的批次对象；此处不生成示例任务或虚假结果": "Paste a batch object containing name, protocol and cases; no example tasks or fabricated results are generated here",
  "校验并冻结": "Validate and freeze",
  "全量结果": "All results",
  "超时、碰撞、取消、中断和启动失败均保留；不设“仅成功”筛选": "Timeouts, collisions, cancellations, interruptions and startup failures are retained; there is no success-only filter",
  "用例": "Case",
  "执行轮次": "Execution suite",
  "目标认对": "Target correct",
  "任务完成": "Task complete",
  "F 队形": "F formation",
  "A 无模板约束": "A: no template constraint",
  "安全": "Safety",
  "审核": "Review",
  "没有执行结果。未接入真实适配器时不能启动，也不会生成伪测评数据。": "No execution results. A real adapter is required to start; no fabricated evaluation data is generated.",
  "轨迹审核": "Trajectory audit",
  "仅回放 · 非策略输入": "Replay only · Not policy input",
  "仿真时间": "Simulation time",
  "水平投影：实线为实际轨迹、虚线为计划轨迹、质心连线为 root、相对偏移为 shape": "Horizontal projection: solid actual paths, dashed plans, centroid connections as root, relative offsets as shape",
  "━ 实际执行": "━ Actual execution",
  "┄ 原始生成": "┄ Raw generation",
  "┄ 能量修正": "┄ Energy correction",
  "┄ 安全层处理": "┄ Safety processing",
  "━ 质心连线 root": "━ Centroid path: root",
  "─ 质心→各机 shape": "─ Centroid → drone: shape",
  "◇ F 指令槽位": "◇ F instruction slots",
  "目标真值／全局地图（仅审核）": "Target truth / global map (audit only)",
  "第三视角与全部 FPV": "Third-person and all FPV",
  "录像仅回放；按仿真时间同步": "Recordings for replay only; synchronized by simulation time",
  "独立评分器": "Independent scorer",
  "仅读取冻结审核真值、策略目标选择和实际执行证据。不读取权重、模型参数、自报成功或能量分数。": "Reads only frozen audit truth, policy target selections and actual execution evidence. Does not read weights, model parameters, self-reported success or energy scores.",
  "当前支持的任务判据：质心到达冻结目标区域；不将其冒充完整起降、搜寻或覆盖任务。": "Supported task criterion: centroid reaches the frozen target region. This is not presented as a full takeoff/landing, search or coverage task.",
  "四阶段轨迹差异": "Four-stage trajectory differences",
  "同一步下一控制时刻、同一无人机配对；单位 m。缺失证据显示“未知”，不补零。": "Same next-control time and same vehicle, in meters. Missing evidence is unknown, not zero.",
  "冻结审核真值（仅审核层）": "Frozen ground truth (audit layer only)",
  "工作台 · Colab UAVs": "Workspace · Colab UAVs",
  "正在连接…": "Connecting…",
  "工作台模块": "Workspace modules",
  "样本数据与复核": "Samples & review",
  "批量采集": "Batch capture",
  "专家遥测采集": "Expert telemetry capture",
  "模板与指令目录": "Templates & instruction catalog",
  "诊断与任务溯源": "Diagnostics & task provenance",
  "账户与权限": "Accounts & permissions",
  "所有启动操作均需显式确认。自动 QA 不等于人工 Pass。": "All start operations require explicit confirmation. Automatic QA is not human Pass.",
  "服务端检索与分页 · 保留失败证据 · 元数据导出 / 正式归档 ZIP / 单文件下载": "Server-side search and paging · Failure evidence retained · Metadata export / Archived ZIP / Individual downloads",
  "关键词": "Keyword",
  "样本 ID、指令、标签或备注": "Sample ID, instruction, tag or note",
  "全部状态": "All statuses",
  "封装中": "Encoding",
  "场景": "Scene",
  "全部场景": "All scenes",
  "自动质检": "Automatic QA",
  "标签": "Tags",
  "起始日期": "Start date",
  "截止日期": "End date",
  "排序": "Sort order",
  "最新优先": "Newest first",
  "最早优先": "Oldest first",
  "每页条数": "Items per page",
  "未选择样本": "No samples selected",
  "清空选择": "Clear selection",
  "导出 JSON": "Export JSON",
  "导出 CSV": "Export CSV",
  "选择本页全部样本": "Select every sample on this page",
  "样本 / 日期": "Sample / Date",
  "任务指令": "Task instruction",
  "状态 / QA": "Status / QA",
  "操作": "Actions",
  "只使用经过指纹验证的 A/F 目录。准备清单不会启动 UE；失败立即停批，不自动 Pass。": "Only fingerprint-verified A/F catalogs are used. Preparing a manifest does not start UE. Failures stop the batch immediately; no automatic Pass.",
  "准备新批次 / 导入已验证清单": "Prepare a batch / Import a verified manifest",
  "出生点预设": "Spawn preset",
  "目录主预设": "Primary catalog preset",
  "目录语义 ID（逗号、空格或换行分隔，1–400 项）": "Catalog semantic IDs (comma, space or newline separated; 1–400 entries)",
  "填写全部 F001–F200": "Fill all F001–F200",
  "填写全部 A001–A200": "Fill all A001–A200",
  "使用 S00 有界水平平移（≤30m，Z 恒为 0；需重新勘察）": "Use bounded S00 horizontal translation (≤30 m, Z stays 0; re-inspection required)",
  "验证目录并准备清单（不飞行）": "Verify catalog and prepare manifest (no flight)",
  "导入批次 manifest JSON": "Import batch manifest JSON",
  "验证并导入": "Validate and import",
  "批次记录": "Batch records",
  "选择批次查看进度、审核清单和停止原因。": "Select a batch to inspect progress, safety checklist and stop reason.",
  "专家编队避障 · 遥测采集": "Expert formation avoidance · Telemetry capture",
  "固定预置": "Fixed preset",
  "，运行在隔离 Blocks 实例，RPC 41471；不会使用普通采集 RPC 41461。": ", running in an isolated Blocks instance on RPC 41471; not the regular capture RPC 41461.",
  "此入口仅生成 expert telemetry，": "This entry produces expert telemetry only,",
  "没有 RGB / FPV 视频": " without RGB / FPV video",
  "，不能当作普通视觉训练样本或三策略评测结果。": "; it is not an ordinary visual-training sample or a three-policy evaluation result.",
  "正在读取…": "Reading…",
  "已确认隔离实例、预置环境、无 RGB 输出及停止后的人工检查要求": "I confirmed the isolated instance, preset environment, lack of RGB output and required post-stop human inspection",
  "启动固定专家采集": "Start fixed expert capture",
  "安全停止专家任务": "Safely stop expert task",
  "已有专家样本": "Existing expert samples",
  "模板与已保存配置": "Templates & saved configurations",
  "载入配置只写浏览器草稿；安全确认必定清空。新配置在采集页保存。": "Loading a configuration only changes the browser draft and always clears safety confirmation. Save new configurations on the capture page.",
  "A/F 指令目录": "A/F instruction catalog",
  "语义 ID、指令、路线类型": "Semantic ID, instruction or route type",
  "将勾选目录项填入批次": "Fill batch with selected catalog entries",
  "选择": "Select",
  "ID / 配对": "ID / Pair",
  "指令": "Instruction",
  "类别 / 路线": "Class / Route",
  "仅显示服务允许的日志尾部；不提供任意文件读取、命令执行或自动修复。当前执行参数与浏览器草稿相互独立。": "Only allowed log tails are shown. No arbitrary file access, command execution or automatic repair. Current execution parameters are independent of browser drafts.",
  "下载诊断 JSON": "Download diagnostics JSON",
  "当前服务与任务": "Current service and task",
  "已提交参数与执行计划": "Submitted parameters and execution plan",
  "日志": "Logs",
  "真实评测适配器": "Real evaluation adapter",
  "受信任注册表": "Trusted registry",
  "启用已注册适配器（不执行测评）": "Enable registered adapter (do not evaluate)",
  "Python 工厂路径仅由服务启动参数所指定的本地文件提供；网页不接受代码、导入路径或模型文件。没有真实策略和权重时不能开始闭环评测。": "Python factory paths come only from a local file specified at service startup. The webpage accepts no code, import paths or model files. Real policies and weights are required for closed-loop evaluation.",
  "账户与角色": "Accounts & roles",
  "admin 管理全部功能；operator 负责采集与评测；reviewer 负责样本批注及 Pass/Fail；viewer 只读与导出。启用账户后，CLI 自动化需要管理员规划独立运行方式，不能借免登录绕过权限。": "admin manages everything; operator runs capture and evaluation; reviewer annotates and decides Pass/Fail; viewer reads and exports. Once accounts are enabled, administrators must plan CLI automation separately; unauthenticated access cannot bypass permissions.",
  "服务始终只监听 127.0.0.1。远程使用请配置 SSH 隧道或受信任 HTTPS 反向代理；不应直接公开端口。": "The service listens only on 127.0.0.1. For remote access use an SSH tunnel or trusted HTTPS reverse proxy; never expose the port directly.",
  "用户名": "Username",
  "角色": "Role",
  "新密码（已有用户留空则保留）": "New password (leave blank to keep an existing user's password)",
  "停用此用户": "Disable this user",
  "创建 / 更新用户": "Create / Update user",
  "样本同步复核": "Synchronized sample review",
  "人工批注与时间标记": "Human annotations & time markers",
  "复核人": "Reviewer",
  "标签（逗号分隔）": "Tags (comma-separated)",
  "备注": "Notes",
  "判定原因 / 问题说明": "Decision reason / Issue description",
  "时间 / 仿真秒": "Time / Simulation seconds",
  "标记说明": "Marker note",
  "使用当前回放时刻": "Use current replay time",
  "添加标记": "Add marker",
  "保存批注（不改变 QA / 审批状态）": "Save annotations (do not change QA / approval)",
  "重新加载批注": "Reload annotations",
  "已回放全部必要视频、检查轨迹与指令，确认本次人工判断": "I replayed all required videos, checked the trajectory and instruction, and confirm this human judgment",
  "Pass 并正式归档": "Pass and formally archive",
  "Fail 并删除暂存媒体": "Fail and delete staged media",
  "Fail 保留身份、原因、标记及 QA 审计；删除的视频和轨迹不能恢复。自动 QA 未通过时禁止 Pass。": "Fail retains identity, reason, markers and QA audit; deleted videos and trajectories cannot be recovered. Pass is prohibited when automatic QA has not passed.",
  "登录 · Colab UAVs": "Sign in · Colab UAVs",
  "登录后按账户角色访问采集、复核及管理功能。": "Sign in to access capture, review and administration according to your role.",
  "密码": "Password",
  "登录": "Sign in",
  "返回控制台": "Back to console",
  "界面设置": "Display settings",
  "主题": "Theme",
  "界面语言": "Language",
  "跟随系统": "System",
  "浅色": "Light",
  "深色": "Dark",
  "界面偏好已更新": "Display preferences updated",
  "设置已应用；浏览器存储不可用，本次偏好无法持久保存。": "Settings applied for this page; browser storage is unavailable, so preferences cannot be saved.",
  "尚未启动 UE 场景": "UE scene has not started",
  "UE 已退出：{0}": "UE exited: {0}",
  "服务管理的 UE 已停止": "Service-managed UE has stopped",
  "正在启动 UE、加载地图和着色器": "Starting UE and loading the map and shaders",
  "真实 AirSim RPC 已就绪": "Real AirSim RPC is ready",
  "操作者取消了场景启动": "Scene startup cancelled by the operator",
  "准备场景及相机": "Preparing the scene and cameras",
  "等待场景加载": "Waiting for the scene to load",
  "正在真实采集（逐步仿真，不是墙钟实时）": "Real capture in progress (stepped simulation, not wall-clock real time)",
  "正在完成视频封装和质量检查": "Finishing video encoding and quality checks",
  "采集结束，等待人工复核": "Capture finished; awaiting human review",
  "自动质检不通过；请检查错误后丢弃或重采": "Automatic QA failed; inspect the error before discarding or capturing again",
  "上次服务中断，样本不完整": "The previous service run was interrupted; the sample is incomplete",
  "已恢复人工 Pass 归档记录": "Human-Pass archive record restored",
  "人工 Pass，已保存 MP4、轨迹、指令及审计数据": "Human Pass: MP4, trajectories, instruction and audit data saved",
  "正在取消场景加载": "Cancelling scene loading",
  "请求停止，正在冻结仿真并封装视频": "Stop requested; freezing simulation and encoding video",
  "未接入完整的真实环境和 teacher / learned / baseline 策略；不会用录像或假分数代替闭环测评": "A complete real environment and teacher / learned / baseline policies are not connected. Recordings or fabricated scores will not substitute for closed-loop evaluation.",
  "起飞至 {0} m": "Take off to {0} m",
  "编队：{0}": "Formation: {0}",
  "受控垂直降落": "Controlled vertical landing",
  "向前飞行 {0} m": "Fly forward {0} m",
  "向后飞行 {0} m": "Fly backward {0} m",
  "向左飞行 {0} m": "Fly left {0} m",
  "向右飞行 {0} m": "Fly right {0} m",
  "悬停 {0} s": "Hover {0} s",
  "正在解析计划，请稍候": "Parsing the plan. Please wait"
};

  // Only known UI copy is translated. Data containers opt out with translate="no".
  const KEY = 'colab.console.preferences.v1';
  const defaults = {theme: 'system', language: 'zh-CN'};
  const valid = value => ({
    theme: ['system', 'light', 'dark'].includes(value?.theme) ? value.theme : defaults.theme,
    language: ['zh-CN', 'en'].includes(value?.language) ? value.language : defaults.language,
  });
  const parse = value => {try {return valid(JSON.parse(value));} catch {return {...defaults};}};
  let settings;
  try {settings = parse(localStorage.getItem(KEY));} catch {settings = {...defaults};}
  // Pages with their own navigation can share language, storage and DOM bindings
  // without mounting the legacy toolbar or changing the stored theme.
  const languageOnly = document.currentScript?.hasAttribute('data-language-only');
  const media = !languageOnly && typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: dark)') : null;
  const root = document.documentElement;
  const escape = value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const exact = new Map(), templates = [];
  function register(catalog) {
    for (const [zh, en] of Object.entries(catalog)) {
      exact.set(zh.trim(), en.trim());
      if (!/\{\d+\}/.test(zh)) continue;
      const ids = [];
      const chunks = zh.trim().split(/(\{\d+\})/g);
      const source = chunks.map(chunk => /^\{\d+\}$/.test(chunk)
        ? (ids.push(Number(chunk.slice(1, -1))), '(.*?)') : escape(chunk)).join('');
      templates.push({regex: new RegExp('^' + source + '$', 's'), ids, en: en.trim(), weight: zh.replace(/\{\d+\}/g, '').length});
    }
    templates.sort((a, b) => b.weight - a.weight);
  }
  if (!languageOnly) register(messages);

  function english(source, depth = 0) {
    if (exact.has(source)) return exact.get(source);
    if (!/[\u3400-\u9fff]/.test(source)) return source;
    if (depth > 3 || source.length > 12000) return source;
    // The dashboard joins independent status fields. Translate them separately
    // before a count template can capture its neighbours (or hide a singular).
    if (languageOnly && (source.includes(' · ') || source.includes(' ｜ '))) {
      return source.split(/( · | ｜ )/).map((part, i) =>
        i % 2 ? part.replace('｜', '|') : english(part, depth + 1)).join('');
    }
    for (const template of templates) {
      const match = template.regex.exec(source);
      if (!match) continue;
      const values = new Map(template.ids.map((id, i) => [id, english(match[i + 1], depth + 1)]));
      return template.en.replace(/\{(\d+)\}/g, (_, id) => values.get(Number(id)) ?? '');
    }
    // Composite UI labels use these separators. User data never enters this path.
    const pieces = source.split(/( · | → | \/ )/);
    return pieces.length > 1 ? pieces.map((piece, i) => i % 2 ? piece : english(piece, depth + 1)).join('') : source;
  }
  function translate(value, language = settings.language) {
    const text = String(value ?? '');
    if (language !== 'en') return text;
    const trimmed = text.trim();
    if (!trimmed) return text;
    return text.slice(0, text.indexOf(trimmed)) + english(trimmed) + text.slice(text.indexOf(trimmed) + trimmed.length);
  }
  const skip = 'script,style,textarea,pre,code,[translate="no"],[data-no-i18n]';
  const textBindings = new WeakMap();
  const attributeBindings = new WeakMap();
  const attributes = ['aria-label', 'title', 'placeholder', 'alt', 'data-help'];
  function convert(current, previous) {
    const source = previous && current === previous.rendered ? previous.source : current;
    return {source, rendered: translate(source)};
  }
  function renderText(node) {
    const parent = node.parentElement;
    if (!parent || parent.closest(skip)) return;
    const binding = convert(node.data, textBindings.get(node));
    textBindings.set(node, binding);
    if (node.data !== binding.rendered) {
      // An option without an explicit value derives its value from its text.
      // Freeze the original value so language changes never change form payloads.
      if (parent.tagName === 'OPTION' && !parent.hasAttribute('value')) parent.value = parent.textContent;
      node.data = binding.rendered;
    }
  }
  function renderAttributes(node) {
    if (node.closest('[translate="no"],[data-no-i18n]')) return;
    const bindings = attributeBindings.get(node) || new Map();
    for (const name of attributes) {
      if (!node.hasAttribute(name)) {bindings.delete(name); continue;}
      const binding = convert(node.getAttribute(name), bindings.get(name));
      bindings.set(name, binding);
      if (node.getAttribute(name) !== binding.rendered) node.setAttribute(name, binding.rendered);
    }
    attributeBindings.set(node, bindings);
    if (node.hasAttribute('data-help') && !node.matches('a,button,input,select,textarea,summary,[tabindex]') && !node.querySelector('a,button,input,select,textarea,summary')) node.tabIndex = 0;
  }
  function render(scope = document) {
    if (scope.nodeType === 3) {renderText(scope); return;}
    if (scope.nodeType === 1) renderAttributes(scope);
    const walker = document.createTreeWalker(scope, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) node.nodeType === 3 ? renderText(node) : renderAttributes(node);
  }
  let controls, observer, helpOwner, helpTarget, helpPopup, helpTimer;
  function hideHelp() {
    clearTimeout(helpTimer);
    if (helpTarget) {
      const ids = (helpTarget.getAttribute('aria-describedby') || '').split(/\s+/).filter(id => id && id !== 'consoleHelp');
      if (ids.length) helpTarget.setAttribute('aria-describedby', ids.join(' '));
      else helpTarget.removeAttribute('aria-describedby');
    }
    if (helpPopup) helpPopup.hidden = true;
    helpOwner = helpTarget = null;
  }
  function showHelp(owner, target = owner) {
    clearTimeout(helpTimer);
    if (!owner?.dataset.help) return;
    if (helpTarget !== target) hideHelp();
    helpOwner = owner; helpTarget = target;
    const layer = owner.closest('dialog[open]') || document.body;
    if (helpPopup.parentElement !== layer) layer.append(helpPopup);
    helpPopup.textContent = owner.dataset.help;
    helpPopup.hidden = false;
    const ids = new Set((target.getAttribute('aria-describedby') || '').split(/\s+/).filter(Boolean));
    ids.add('consoleHelp'); target.setAttribute('aria-describedby', [...ids].join(' '));
    const rect = owner.getBoundingClientRect(), box = helpPopup.getBoundingClientRect();
    helpPopup.style.left = Math.max(8, Math.min(rect.left, innerWidth - box.width - 8)) + 'px';
    helpPopup.style.top = Math.max(8, rect.bottom + box.height + 12 <= innerHeight ? rect.bottom + 8 : rect.top - box.height - 8) + 'px';
  }
  function mountHelp() {
    helpPopup = document.createElement('div'); helpPopup.id = 'consoleHelp';
    helpPopup.className = 'console-help'; helpPopup.setAttribute('role', 'tooltip'); helpPopup.hidden = true;
    document.body.append(helpPopup);
    document.addEventListener('pointerover', event => {
      if (helpPopup.contains(event.target)) {clearTimeout(helpTimer); return;}
      const owner = event.target.closest?.('[data-help]');
      if (owner && owner !== helpOwner) showHelp(owner);
    });
    document.addEventListener('pointerout', event => {
      if (!helpOwner || helpOwner.contains(event.relatedTarget) || helpPopup.contains(event.relatedTarget)) return;
      clearTimeout(helpTimer);
      helpTimer = setTimeout(() => {
        if (helpPopup.matches(':hover') || helpOwner?.matches(':hover') || helpOwner?.contains(document.activeElement)) return;
        hideHelp();
      }, 300);
    });
    document.addEventListener('focusin', event => {
      const owner = event.target.closest?.('[data-help]');
      if (owner) showHelp(owner, event.target); else hideHelp();
    });
    document.addEventListener('focusout', event => {
      if (helpOwner && !helpOwner.contains(event.relatedTarget)) hideHelp();
    });
    document.addEventListener('keydown', event => {if (event.key === 'Escape' && helpOwner) {event.preventDefault(); hideHelp();}});
    document.addEventListener('click', event => {if (helpOwner && !helpOwner.contains(event.target) && !helpPopup.contains(event.target)) hideHelp();});
    window.addEventListener('resize', hideHelp);
    document.addEventListener('close', hideHelp, true);
    document.addEventListener('scroll', event => {if (event.target !== helpPopup) hideHelp();}, true);
  }

  function apply(announce = false) {
    const theme = languageOnly ? 'light' : settings.theme === 'system' ? (media?.matches ? 'dark' : 'light') : settings.theme;
    root.dataset.theme = theme;
    root.lang = settings.language;
    root.style.colorScheme = theme;
    document.querySelector('meta[name="color-scheme"]')?.setAttribute('content', theme);
    if (controls) {
      controls.theme.value = settings.theme;
      controls.language.value = settings.language;
    }
    if (observer) render(document);
    if (controls) {
      if (helpOwner) showHelp(helpOwner, helpTarget);
      if (announce) {controls.status.textContent = '界面偏好已更新'; render(controls.status);}
    }
    document.dispatchEvent(new CustomEvent('console-preferences', {detail: {...settings, effectiveTheme: theme}}));
  }
  function update(patch) {
    settings = valid({...settings, ...patch});
    let persisted = true;
    try {localStorage.setItem(KEY, JSON.stringify(settings));} catch {persisted = false;}
    apply(true);
    if (!persisted && controls) {controls.status.textContent = '设置已应用；浏览器存储不可用，本次偏好无法持久保存。'; render(controls.status);}
  }
  // Synchronous head initialization: the selected theme applies before first paint.
  apply();
  globalThis.ConsolePreferences = Object.freeze({
    key: KEY, translate, update, render, get: () => ({...settings, effectiveTheme: root.dataset.theme}),
    mountLanguageOnly(catalog) {
      if (!languageOnly || observer) return;
      register(catalog);
      observe();
    },
    markDataRoot(path) {
      if (!path?.startsWith('/tmp/sfat-readonly-') || document.getElementById('offlinePreviewNotice')) return;
      const banner=document.createElement('p'); banner.id='offlinePreviewNotice'; banner.className='notice';
      banner.textContent='隔离预览 · 临时数据，不显示正式采集和待复核记录。正式服务端口：8765。';
      document.querySelector('header')?.after(banner);
    },
  });
  media?.addEventListener('change', () => {if (settings.theme === 'system') apply();});
  window.addEventListener('storage', event => {
    if (event.key === KEY || event.key === null) {settings = parse(event.newValue); apply();}
  });
  function mount() {
    if (controls) return;
    const bar = document.createElement('nav');
    bar.className = 'global-nav console-preferences no-print';
    bar.setAttribute('aria-label', '全局导航');
    const entries = [
      ['collection', '场景与采集', '/#collection'],
      ['review', '人工复核', '/#review'],
      ['workspace', '数据与批量处理工作台', '/workspace/'],
      ['evaluation', '冻结 F/A 评测', '/evaluation/'],
      ['accounts', '账户设置', '/workspace/#accounts'],
    ];
    for (const [key, text, url] of entries) {
      const a = document.createElement('a'); a.href = url; a.dataset.page = key;
      const label = document.createElement('span'); label.className = 'nav-label'; label.textContent = text; a.append(label);
      if (key === 'collection' || key === 'review') {
        a.id = key + 'Tab';
        if (location.pathname === '/') a.setAttribute('aria-controls', key + 'Panel');
      }
      if (key === 'review' && location.pathname === '/') {
        const count = document.createElement('span'); count.id = 'reviewCount'; count.className = 'count-badge'; count.textContent = '…'; a.append(count);
      }
      bar.append(a);
    }
    const activate = () => {
      const path = location.pathname.replace(/\/+$/, '') || '/', hash = location.hash;
      const page = path === '/' ? (hash === '#review' ? 'review' : 'collection')
        : (path === '/workspace' || path.startsWith('/workspace/')) ? (hash === '#accounts' ? 'accounts' : 'workspace')
        : (path === '/evaluation' || path.startsWith('/evaluation/')) ? 'evaluation' : '';
      for (const a of bar.querySelectorAll('[data-page]')) {
        if (a.dataset.page === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
      }
    };
    window.addEventListener('hashchange', activate); activate();
    const createSelect = (id, label, choices) => {
      const field = document.createElement('label'); field.htmlFor = id;
      const caption = document.createElement('span'); caption.textContent = label;
      const select = document.createElement('select'); select.id = id;
      for (const [value, text] of choices) {
        const option = document.createElement('option'); option.value = value; option.textContent = text; select.append(option);
      }
      field.append(caption, select); bar.append(field); return select;
    };
    const theme = createSelect('consoleTheme', '主题', [['system', '跟随系统'], ['light', '浅色'], ['dark', '深色']]);
    const language = createSelect('consoleLanguage', '界面语言', [['zh-CN', '中文'], ['en', 'English']]);
    language.setAttribute('translate', 'no');
    const status = document.createElement('span'); status.className = 'preferences-status';
    status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite'); bar.append(status);
    const header = document.querySelector('header'); header ? header.after(bar) : document.body.prepend(bar);
    controls = {theme, language, status};
    mountHelp();
    theme.addEventListener('change', () => update({theme: theme.value}));
    language.addEventListener('change', () => update({language: language.value}));
    observe();
  }
  function observe() {
    observer = new MutationObserver(records => {
      const scopes = new Set();
      for (const record of records) {
        if (record.type === 'childList') for (const node of record.addedNodes) scopes.add(node);
        else scopes.add(record.target);
      }
      // No polling, node replacement or form reconstruction; preserve focus and drafts.
      for (const scope of scopes) if (scope.isConnected) render(scope);
      if (helpOwner && !helpOwner.isConnected) hideHelp();
    });
    observer.observe(document.documentElement, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: attributes});
    apply();
  }
  if (languageOnly) return;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, {once: true});
  else mount();
})();
