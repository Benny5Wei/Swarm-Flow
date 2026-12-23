// Bench uses the console's language preference but not the legacy workspace navigation.
// Keys are the original UI text, never API values used to start a scene or a job.
const messages = {
  '界面语言': 'Language', '退出': 'Sign out', '跳到主内容': 'Skip to content', '主导航': 'Main navigation',
  '生成看板': 'Dashboard', 'Bench 生成看板': 'Bench dashboard', 'Swarm-Flow 主看板': 'Swarm-Flow dashboard',
  '仿真场景': 'Simulation scenes', '点位组': 'Sites',
  '正在读取本地和服务器节点…': 'Loading local and remote nodes…', '刷新看板': 'Refresh',
  'Bench 实例概况': 'Bench run summary', 'Bench 任务': 'Bench tasks', '生成中实例': 'Runs in progress',
  '已发布实例': 'Published runs', '需关注实例': 'Needs attention',
  '任务进度': 'Task progress', '记录类型': 'Record type', 'Bench 实例': 'Bench runs',
  '采集批次': 'Capture batches', '协作评测': 'Team evaluations', '任务记录': 'Task records',
  '搜索任务、实例或点位组': 'Search tasks, runs or sites', '筛选执行节点': 'Filter by node',
  '全部节点': 'All nodes', '筛选状态': 'Filter by status', '全部状态': 'All statuses',
  '进行中': 'Running', '待开始': 'Queued', '已结束': 'Finished', '需关注': 'Needs attention',
  '已停止': 'Stopped', '失败': 'Failed', '已中断': 'Interrupted', '产物未齐': 'Missing outputs',
  '待确认': 'Unconfirmed', '已发布': 'Published', '已完成': 'Completed', '已取消': 'Cancelled',
  '执行节点': 'Compute nodes', '在线': 'Online', '离线': 'Offline', '读取中': 'Connecting',
  '本机': 'This computer', '本地': 'Local', '1 个': '1 node', '{0} 个': '{0} nodes',
  '1 个 bench 实例生成中': '1 active run', '{0} 个 bench 实例生成中': '{0} active runs',
  '利用率 {0}%': 'Utilization: {0}%', 'GPU 利用率': 'GPU utilization',
  '上次同步 {0}': 'Last synced {0}', '上次同步记录': 'Last known state',
  '自动刷新': 'Auto-refresh on', '本机上次同步 {0}': 'Local node last synced {0}',
  '正在读取执行节点…': 'Loading compute nodes…', '看板刷新失败': 'Could not refresh the dashboard',
  '同步失败，等待重连': 'Sync failed. Reconnecting…', '本机数据读取失败': 'Could not read local data',
  '1 条记录': '1 record', '{0} 条记录': '{0} records', '没有符合筛选条件的记录': 'No matching records',
  '尚无此类记录': 'No records in this category yet', '暂无可读取的节点快照': 'No node snapshots available',
  '等待节点数据': 'Waiting for node data…', '任务': 'Task', '计划': 'Planned',
  '质检通过': 'QA passed', '质检未通过': 'QA failed',
  '已发布 {0} / {1}': 'Published {0} / {1}', '已处理 {0} / {1}': 'Processed {0} / {1}',
  '已有指标 {0} / {1}': 'Scored {0} / {1}', '{0} 进行中': '{0} running',
  '1 需关注': '1 needs attention', '{0} 需关注': '{0} need attention',
  '已处理 {0} / {1} 项': 'Processed {0} / {1}', '自动质检通过 {0}': 'Auto QA passed: {0}', '未通过 {0}': 'Failed: {0}',
  '1 帧': '1 frame', '{0} 帧': '{0} frames', '{0} 仿真秒': '{0} s simulated',
  '查看首末帧': 'View first and last frames', '{0} 的机载首末帧': 'First and last onboard frames for {0}',

  // Server queue and node reports.
  '服务器渲染队列': 'Remote render queue',
  '提交到 ModelScope 后，由内网 GPU 节点领取并回传结果': 'GPU nodes on the local network pick up jobs from ModelScope and upload the results.',
  '打开数据仓库 →': 'Open dataset →', '暂无服务器任务': 'No remote jobs',
  '本机尚未登录 ModelScope，任务会保留在本地队列': 'Sign in to ModelScope on this computer to sync queued jobs.',
  '排队中': 'Queued', '已领取': 'Claimed', 'GPU 渲染中': 'Rendering on GPU', '待同步': 'Pending sync',
  '已完成 {0} / {1}': 'Completed {0} / {1}', '查看回传清单 →': 'View result manifest →',
  '服务器任务进行中': 'Remote job in progress', '提交服务器渲染': 'Submit for remote rendering',
  '等待同步到 ModelScope': 'Waiting to sync with ModelScope', '任务已进入服务器队列': 'Job added to the remote queue',
  '已提交服务器任务 {0}': 'Remote job submitted: {0}', '服务器任务已提交': 'Remote job submitted',
  '点位组版本不匹配': 'Site version mismatch', '点位组或任务清单无效': 'Invalid site or task manifest',
  '服务器任务不存在': 'Remote job not found', '服务器任务记录损坏': 'Corrupt remote job record',
  '未安装 modelscope-hub，请安装 service/requirements.txt': 'modelscope-hub is missing. Install the packages in service/requirements.txt.',
  'ModelScope 同步失败：{0}': 'ModelScope sync failed: {0}', 'ModelScope 状态读取失败：{0}': 'Could not read ModelScope status: {0}',
  'SSH 节点配置': 'SSH node settings', 'SSH 读取失败': 'SSH read failed',
  'nodes 应为数组': 'nodes must be an array', '节点 ID、SSH 别名或绝对数据路径无效': 'Invalid node ID, SSH alias or absolute data path',
  'JSON 记录应为对象': 'Expected a JSON object', '生成记录版本或 ID 无效': 'Invalid run record version or ID', '任务缺少 ID': 'Missing task ID',
  'SSH 节点返回了无效的快照': 'Invalid snapshot from SSH node', '找不到 bench 数据目录': 'Bench data directory not found',
  '进程已退出': 'Process exited', '无法核实进程': 'Could not verify the process', '等待完整产物': 'Waiting for outputs',
  '任务判定未通过': 'Task evaluation failed', '实例已发布': 'Run published', '清单已准备': 'Manifest ready',
  '采集中': 'Capturing', '批次已停止': 'Batch stopped', '采集中断': 'Capture interrupted', '采集结束': 'Capture finished',
  '待复核': 'Pending review', '清单曾记录运行，当前未确认': 'Previously running, current status unknown',
  '已有评测指标': 'Metrics available', '批次已在任务边界暂停': 'Batch paused between tasks',
  '准备任务': 'Preparing task', '生成器退出时尚未发布实例': 'Generator exited before publishing the run',
  '加载 {0} 分区观测位': 'Loading observation stations in {0}', '加载 {0}': 'Loading {0}',
  '加载 CitySample 场景': 'Loading City Sample', '加载独立 AirSim 野外关卡': 'Loading the outdoor AirSim level',
  '采集轨迹与图像': 'Recording trajectories and images', '复核轨迹与视频': 'Checking trajectories and video',
  '发布实例': 'Publishing run', '三机同步飞行与采集': 'Flying three drones and recording in sync',
  '复核三机轨迹与四路视频': 'Checking three trajectories and four video streams', '三机同步飞抵': 'Coordinating three arrivals',
  '重判实测轨迹与解码四路视频': 'Scoring recorded trajectories and decoding four video streams',
  '核对地标、机体坐标、静态扫掠': 'Checking landmarks, drone positions and static clearance',
  'SimpleFlight 闭环飞行与四路同步采集': 'SimpleFlight closed-loop flight with four synchronized cameras',
  '全景复核未通过': 'Overview check failed', '已隔离': 'Quarantined',

  // Batch diagnostics. Keep the task ID, exception type and measured values.
  '{0} 质检证据异常，不能自动继续：{1}': '{0} has invalid QA evidence. Cannot continue automatically: {1}',
  '点位任务运行异常，暂停整批：{0}': 'Site task error. Batch paused: {0}',
  '点位任务异常（非已核验的几何阻挡）；暂停整批：{0}': 'Site task error (no confirmed geometric obstruction). Batch paused: {0}',
  'AvoidanceError: {0} 原槽位下方无已核准垂直通道，不改降其他位置':
    'AvoidanceError: No approved vertical path below the original slot for {0}. No alternative landing attempted.',
  'AvoidanceError: SwarmFormation 未找到可通行路径：{0}': 'AvoidanceError: SwarmFormation found no viable path. {0}',
  '当前位置没有经连续几何校验的起步连接段；保持暂停，不缩小安全间距。':
    'No initial segment passed continuous geometry checks from the current position. Still paused; safety margins unchanged.',
  '核对原终点位置及编队安全空间；当前网格没有经连续几何校验的终点连接段，未移动终点或清除障碍。':
    'Check the original destination and formation clearance. No final segment on this grid passed continuous geometry checks. The destination and obstacles are unchanged.',
  'RuntimeError: 点位实测复核失败：{0}': 'RuntimeError: Site verification failed: {0}',
  '初始视角射线或渲染证据不足；既不放行也不当作几何负例':
    'Insufficient ray or rendering evidence for the initial view. Neither approved nor classified as a geometric failure.',
  '{0} 自动质检失败：{1}': '{0} failed automatic QA: {1}',
  'RuntimeError: 阶段超时：受控垂直降落; errors={0}': 'RuntimeError: Controlled vertical landing timed out; errors={0}',

  // Display names and camera captions from the scene registry. IDs stay unchanged.
  '点击封面放大实拍图，加载场景后可查看全景和三路机载画面。灰色场景已冻结，默认不参与自动采集。':
    'Click a cover to enlarge it. Load a scene for an overview and three onboard views. Frozen scenes are greyed out and excluded from automatic capture by default.',
  '工业、场馆与地形 · 24 视角 ↗': 'Industry, venues and terrain · 24 views ↗', '乡村 · 12 视角 ↗': 'Rural scenes · 12 views ↗',
  '按场景类型筛选': 'Filter scenes by type', '全部场景': 'All scenes', '城市': 'Urban',
  '工业与场馆': 'Industry & venues', '地形与遗迹': 'Terrain & ruins', '乡村': 'Rural', '已冻结': 'Frozen',
  '场景实拍': 'Scene screenshot', '加载场景': 'Load scene', '运行环境未就绪': 'Runtime unavailable',
  '高楼围绕多车道路口。沿街可见蓝色邮箱、圆柱广告牌和广场树池，适合多机协同观察城市地标。':
    'High-rises surround a wide intersection. Several drones can observe the blue mailboxes, cylindrical billboard and tree planters in the plaza.',
  '雨夜的临海街区，霓虹招牌照亮狭窄的巷道。从屋顶可见交错的管道、电缆和雨水中的倒影。':
    'Neon signs light the narrow lanes of a seaside district at night. From the rooftop, look for pipes, cables and reflections in the rain.',
  '红岩峡谷': 'Red Rock Canyon', '干涸河道、层状峭壁和可穿行的天然石拱': 'A dry riverbed, layered cliffs and a natural arch wide enough to fly through.',
  '海岸风场': 'Coastal Wind Farm', '海风农场位于海陆交界处，设有红白灯塔和静态风机群。': 'A red and white lighthouse overlooks a coastal wind farm with stationary turbines.',
  '林间瞭望塔': 'Forest Lookout', '林冠遮挡、曲折小径和木结构瞭望塔': 'A wooden lookout tower and winding paths partially hidden beneath the canopy.',
  '夜间货港': 'Cargo Port at Night', '红色岸桥': 'Red gantry crane', '集装箱垛': 'Container stacks', '蓝色货轮': 'Blue cargo ship',
  '红色岸桥横跨装卸车道。岸边可见彩色集装箱垛和靠泊的蓝色货轮。':
    'A red crane spans the loading lanes. Colorful container stacks and a blue cargo ship line the dock.',
  '管廊厂区': 'Industrial Plant', '03 号厂房': 'Building 03', '屋顶风扇阵列': 'Rooftop fans', '跨路管廊': 'Pipe bridge',
  '管线在不同高度穿过厂房和塔架。可见编号厂房、屋顶风扇和跨路管廊。':
    'Pipes run between buildings and towers at different heights. Landmarks include a numbered building, rooftop fans and a pipe bridge over the road.',
  '灯光球场': 'Floodlit Stadium', '球门': 'Goal', '中圈': 'Center circle', '角球区': 'Corner arc',
  '红色看台围绕条纹草坪。可通过球门、中圈和角球区的场线区分对称位置。':
    'Red stands surround a striped pitch. Markings near the goal, center circle and corner arc distinguish similar positions.',
  '沙海神庙': 'Desert Temple', '神庙入口': 'Temple entrance', '方尖碑': 'Obelisk', '棕榈树与石墙': 'Palm trees and stone wall',
  '金字塔前的方尖碑在沙地上投下长影。可见神庙入口、方尖碑和棕榈树旁的石墙。':
    'An obelisk casts a long shadow across the sand in front of a pyramid. Landmarks include the temple entrance, obelisk and stone wall by the palms.',
  '云岭遗迹': 'Ridge Ruins', '山顶石拱门': 'Hilltop arch', '山脊残墙': 'Ruined ridge wall', '断柱与石道': 'Broken columns and stone path',
  '石砌遗迹沿狭长山脊延伸。沿途可见石拱门、残墙和断柱间的石道。':
    'Stone ruins line a narrow ridge. A stone path winds past an arch, ruined walls and broken columns.',
  '极地冰湾': 'Arctic Bay', '浮冰带': 'Ice floes', '积雪山脊': 'Snowy ridge', '临海岩岸': 'Rocky shore',
  '雪山、海面和浮冰构成低光环境。可见浮冰带、积雪山脊和临海岩岸。':
    'Snowy peaks rise above an icy bay in low light. The bay is framed by drifting ice, a snow-covered ridge and a rocky shore.',
  '河湾农舍': 'Riverside Farm', '红顶农舍': 'Red-roofed farmhouse', '河湾': 'River bend', '对岸农舍': 'Farmhouse across the river',
  '红顶农舍和木栅栏分布在河湾两岸。可见近岸农舍、河道和对岸坡地。':
    'Red roofs and wooden fences line both banks of a river bend. Landmarks include the nearest farmhouse, the river and the slope across the water.',
  '冰湖雪村': 'Snowy Lake Village', '冰湖木桥': 'Wooden bridge', '路旁谷仓': 'Roadside barn', '烟囱木屋': 'Cabin with a chimney',
  '沿湖村道串联木桥、谷仓和木屋。可见桥面、路旁建筑和烟囱下的院落。':
    'A lakeside road connects a wooden bridge, a barn and cabins. Landmarks include the bridge deck, roadside buildings and a courtyard below a chimney.',
  '水上渔村': 'Fishing Village', '高脚屋': 'Stilt houses', '栈桥入口': 'Pier entrance', '停船处': 'Boat moorings',
  '木栈桥跨过浅水区，连接多组高脚屋。可见临水木屋、栈桥入口和停船处。':
    'Wooden walkways connect clusters of stilt houses in shallow water. Landmarks include a waterfront cabin, the pier entrance and the moorings.',

  // Local AirSim previews.
  '待接入 AirSim': 'AirSim setup required', '选点插件未就绪': 'Picker plugin unavailable', '选点场景': 'Site scene',
  '请检查 AirSim 工程、地图及选点插件': 'Check the AirSim project, level and site picker plugin.',
  '待接入的场景需要 AirSim 工程、原始关卡和 NED 机位配置，详见 FIELD_SCENES.md。':
    'Pending scenes require an AirSim project, original levels and NED camera settings. See FIELD_SCENES.md.',
  '缺少 AirSim 工程与机位配置：{0}': 'Missing AirSim project and camera settings: {0}',
  '可交互选点并保存，暂不支持点位自动批次。': 'Select and save sites. Automatic batches are not available for this scene.',
  'P 记录质心与朝向，点击静态地标后可设置英文名，按 Enter 保存本组':
    'Press P to set the center and heading. Click a static landmark, optionally enter an English name and press Enter to save.',
  '本机场景': 'Local scene', '关闭场景': 'Close scene',
  '正在读取场景…': 'Reading scene status…',
  '加载场景会占用显存。离开页面前请关闭场景以释放显存。': 'Scenes use GPU memory. Close the scene before leaving to free it.',
  '进入点位组 →': 'Go to sites →', '场景全景': 'Scene overview', '机载视角': 'Onboard view',
  '请检查 City Sample 工程和 Big_City_LVL 地图是否已安装。': 'Check that the City Sample project and Big_City_LVL map are installed.',
  '请检查 Blocks 工程和 Soul City 的 LV_Soul_Slum 地图是否已安装。': 'Check that the Blocks project and Soul City map LV_Soul_Slum are installed.',
  '正在加载 {0}，等待相机就绪…': 'Loading {0}. Waiting for cameras…',
  '本机正在执行任务，请稍后再试。': 'This computer is busy. Try again later.',
  '{0} 已加载，仿真已暂停。点击画面查看原图，切换前请关闭当前场景。': '{0} is loaded and paused. Click a view for the full image. Close the scene before switching.',
  '{0} 已由其他任务加载。': 'Another task has loaded {0}.', '本机空闲，请选择要加载的场景。': 'Ready. Choose a scene to load.',
  '当前账户仅可查看场景。': 'Your account has read-only access to scenes.', '场景状态读取失败': 'Could not read scene status',
  '正在关闭当前场景…': 'Closing scene…', '正在加载场景…': 'Loading scene…',
  '已有场景正在运行，请先关闭该场景': 'Close the running scene first.', '已有场景启动/采集作业，请等待或停止当前任务': 'Wait for the current scene or capture job to finish, or stop it first.',
  '请先安装 {0} 的 AirSim 工程和地图': 'Install the AirSim project and map for {0} first.',
  '已取消场景预览': 'Scene preview cancelled', '场景已切换或正在执行任务，无法结束此预览': 'Cannot close this preview: the scene changed or a job is running.',
  '剩余空间不足 10 GiB，拒绝启动': 'Cannot start: less than 10 GiB of disk space available.',
  '会话已过期，请重新登录': 'Session expired. Please sign in again.',

  // Site picker. User-entered landmark names are not UI strings.
  'AirSim · 本机 UE 选点': 'AirSim · Local UE site selection', '已保存点位组': 'Saved sites',
  '选择点位组': 'Select a site', '新建点位组': 'Create a site', '查看关联采集批次 →': 'View related batches →',
  '在 UE 窗口按': 'In UE, press', '锁定出生中心和朝向，再点击静态地标。按': 'to lock the spawn center and heading, then click a static landmark. Press',
  '可编辑名称，在输入框外按': 'to edit the name. With the cursor outside the text box, press', '保存并退出。': 'to save and exit.',
  '采集规模': 'Fleet size', '常规 · 3–6 架': 'Standard · 3–6 drones', '规模测试 · 7–10 架': 'Scale test · 7–10 drones',
  '最多尝试次数': 'Maximum attempts', '（可选）': '(optional)', '留空使用全部可用组合': 'Blank for all combinations',
  '进入 UE 选点': 'Select in UE', '结束选点': 'End selection', '正在连接本机服务…': 'Connecting to the local service…',
  '地标': 'Landmark', '点位组 ID': 'Site ID', '出生中心 · NED': 'Spawn center · NED', '初始朝向': 'Initial heading',
  '规模测试': 'Scale test', '常规': 'Standard', '最多尝试': 'Max attempts', '全部可用组合': 'All combinations',
  '1 组': '1 site', '{0} 组': '{0} sites', '尚无已保存点位组': 'No saved sites yet', '本机可选点': 'Ready for local site selection',
  '当前账户可查看已保存点位组': 'You can view saved sites.', '本机选点服务需要加载匹配版本': 'The local site picker needs a matching service version.',
  '本机控制台已被其他任务占用': 'Another task is using the local console.', '点位组刷新失败': 'Could not refresh sites',
  '选点状态读取失败': 'Could not read site selection status', '尝试次数须为正整数': 'Enter a positive whole number of attempts.',
  '已有场景、选点、采集或测评占用控制台': 'The console is busy with a scene, site selection, capture or evaluation.',
  '请先暂停旧选点队列，再开始点位组': 'Pause the previous selection queue before starting a site.',
  'UE 选点模块尚未构建，请先运行 build_manual_scene_selection.sh': 'Build the UE picker first by running build_manual_scene_selection.sh.',
  '正在打开 UE 选点窗口': 'Opening the UE site picker…', '正在 UE 场景中选点': 'Selecting a site in UE',
  'P 记录质心与朝向，点击静态地标后可设置英文名，再选择仅保存或开始本组': 'Press P to set the center and heading. Click a static landmark, name it in English, then save or start this site.',
  'UE 选点窗口已退出，请重新进入环境': 'The UE picker closed. Reopen the scene.', '选点已完成，可以保存配置': 'Selection complete. You can save the configuration.',
  '正在关闭选点窗口': 'Closing the site picker…', '选点已取消': 'Selection cancelled', '点位组已保存；未启动采集': 'Site saved. Capture has not started.',
  '该选点会话不在运行中': 'This site selection session is not running.', '保存前校验未通过：{0}': 'Pre-save validation failed: {0}',
  '所有已保存配置已保留，选点已结束；未启动采集': 'Site selection ended. All saved configurations were kept. Capture has not started.',
  '当前配置已保存，选点已结束': 'Configuration saved. Site selection ended.', '当前配置已保存，可以继续选点': 'Configuration saved. You can select another site.',
  '配置已保存，但未完成退出：{0}': 'Configuration saved, but could not exit: {0}', '保存失败，选点窗口保留：{0}': 'Save failed. The site picker is still open: {0}',
  '点位组已保存，已启动仿真批次 {0}': 'Site saved. Simulation batch started: {0}',
  '点位已保存，但未能确认启动；请查看点位组/批次状态：{0}': 'Site saved, but the start was not confirmed. Check the batch status: {0}',

  // Standard task titles and stage labels. Keep arbitrary instructions and IDs intact.
  '三机分区接近': 'Three-drone approach by sector', '海岸灯塔': 'Coastal Lighthouse', '横队后撤': 'Line-abreast retreat',
  '整队绕飞': 'Formation orbit', '行进中纵转横': 'Column to line abreast in flight',
  '双机观测红色轿车的车头与车尾': 'Two drones observe the front and rear of a red sedan',
  '两架无人机从能看到同一辆红色轿车的位置出发。Drone1 飞到车头前方，Drone2 飞到车尾后方，两机朝向汽车并同时悬停。':
    'Both drones start with the same red sedan in view. Drone1 flies to the front and Drone2 to the rear. Both face the car and hover together.',
  '点位自动采集 {0}': 'Automatic site capture {0}', '新批次': 'New batch', '原清单未提交项': 'Unsubmitted manifest items',
  'Type 02 失败与预检缺项重采': 'Type 02 retry for failures and missing preflight checks', 'Type 02 补采': 'Type 02 supplemental capture',
  'E03 高度补采': 'E03 supplemental altitude capture', '选定出生点': 'Selected spawn point',
  '{0} 重启': '{0} restart', 'Type1/3 英文常规采集': 'Type 1/3 standard capture in English',
  '{0}月{1}日上午': '{0}/{1} AM', 'type1+type3 全队形 {0} 架': 'Types 1 and 3, all formations, {0} drones',
  '增补{0}项': '{0} additional items', '{0} 续采': '{0} resumed capture', 'CitySample 新出生点 {0}': 'New City Sample spawn point {0}',
  'QA失败保留并继续': 'Keep QA failures and continue', 'type1+type3 全模板首轮': 'Types 1 and 3, first pass with all templates',
  '三机': 'Three drones', '{0} 三机首采': '{0} first three-drone capture', '{0} 三机第二组': '{0} three-drone set 2',
  '{0} 三机第三组': '{0} three-drone set 3', '{0} 多编队联合采集': '{0} joint capture across formations',
  '正方点阵': 'Square grid', '菱形': 'Diamond', 'V 形': 'V formation', '圆环': 'Ring',
  'M02 前移': 'M02 forward', 'M04 上升': 'M04 ascend', 'M05 下降': 'M05 descend',
  'M02 后移': 'M02 backward', '左移': 'Move left', '右移 {0}': 'Move right {0}',
};

export function initLanguage() {
  const buttons = document.querySelectorAll('#consoleLanguage button');
  for (const button of buttons) {
    button.addEventListener('click', () => ConsolePreferences.update({language: button.lang}));
  }
  document.addEventListener('console-preferences', ({detail}) => {
    for (const button of buttons) button.setAttribute('aria-pressed', String(detail.language === button.lang));
  });
  ConsolePreferences.mountLanguageOnly(messages);
}
