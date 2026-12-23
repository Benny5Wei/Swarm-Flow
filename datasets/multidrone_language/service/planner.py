"""Conservative, inspectable Chinese instruction compiler; never substitutes a task."""
from capture_schedule import normalize_sampling
from capture_quality import normalize_resolutions
import math
import re
from scene_catalog import SCENES, require_scene_enabled

class InputError(ValueError):
    pass

FORMATIONS = {"横队": "line", "横向一字": "line", "一字": "line", "纵队": "column", "三角": "triangle", "V字": "v", "V形": "v", "V型": "v", "六边形": "hexagon", "圆形": "circle", "环形": "circle", "正方点阵": "grid", "菱形": "diamond"}
NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

def finite(value, label, low, high):
    if isinstance(value, bool):
        raise InputError(f"{label} 必须是数字")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{label} 必须是数字")
    if not math.isfinite(value) or not low <= value <= high:
        raise InputError(f"{label} 必须在 {low} 到 {high} 之间")
    return value

def normalize_request(raw):
    if not isinstance(raw, dict):
        raise InputError("请求必须为 JSON 对象")
    scene = raw.get("scene_id")
    if not isinstance(scene, str) or scene not in SCENES:
        raise InputError("请选择已登记的仿真场景")
    try:
        require_scene_enabled(scene, raw.get('user_requested_scene'))
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    if SCENES[scene].get('binding_error') or SCENES[scene]['backend'] != 'airsim':
        raise InputError(SCENES[scene].get('binding_error') or '只支持 AirSim 工程')
    category = raw.get("instruction_class")
    if category not in ("F", "A"):
        raise InputError("指令类别必须为 F 或 A")
    text = raw.get("instruction", "")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise InputError("指令长度必须为 1–500 字")
    n = finite(raw.get("drone_count"), "无人机数量", 1, 10)
    if n != int(n):
        raise InputError("无人机数量必须为整数")
    n = int(n)
    initial = raw.get("initial_state", {"mode": "ground_legacy"})
    if not isinstance(initial, dict) or initial.get("mode") not in ("ground_legacy", "airborne_formation"):
        raise InputError("initial_state.mode 必须为 airborne_formation 或 ground_legacy")
    airborne = initial["mode"] == "airborne_formation"
    if airborne:
        from airborne_start import normalize_initial
        initial, generated = normalize_initial(initial, n)
        rows = raw.get("spawn_positions_ned_m", generated)
        if rows != generated:
            # JSON rounding is allowed; slot identities and ordering are not changed.
            if not isinstance(rows, list) or len(rows) != n or any(
                not isinstance(a, dict) or a.get("vehicle_name") != b["vehicle_name"] or any(
                    isinstance(a.get(k), bool) or not isinstance(a.get(k), (int, float))
                    or not math.isfinite(a[k]) or abs(a[k]-b[k]) > 1e-6 for k in ("x", "y", "z"))
                for a,b in zip(rows, generated)):
                raise InputError("空中出生坐标必须匹配初始队形、质心、朝向和固定槽位")
        rows = generated
    else:
        rows = raw.get("spawn_positions_ned_m")
    if not isinstance(rows, list) or len(rows) != n:
        raise InputError("每架飞机必须有独立出生坐标")
    positions = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("vehicle_name") != f"Drone{i+1}":
            raise InputError("节点必须依次为 Drone1…DroneN")
        positions.append({"vehicle_name": f"Drone{i+1}", **{k: finite(row.get(k), f"Drone{i+1}.{k}", -10000, 10000) for k in ("x", "y", "z")}})
    points = [[p[k] for k in ("x", "y", "z")] for p in positions]
    for i, a in enumerate(points):
        for b in points[i+1:]:
            if math.dist(a, b) < 2:
                raise InputError("出生点间距至少为 2 m；拒绝重叠生成")
    if max(p[2] for p in points) - min(p[2] for p in points) > .5:
        raise InputError("当前支持同一平坦起降区域，出生点 Z 高差不能超过 0.5 m")
    capture = raw.get("capture", {})
    if not isinstance(capture, dict):
        raise InputError("capture 必须为对象")
    try:
        sampling = normalize_sampling(capture)
        resolutions = normalize_resolutions(capture)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    obstacle_avoidance = capture.get("obstacle_avoidance_enabled", False)
    if not isinstance(obstacle_avoidance, bool):
        raise InputError("obstacle_avoidance_enabled 必须为布尔值")
    if raw.get("safety_confirmed") is not True:
        raise InputError("请确认已检查出生区域和执行路径；自动避障不能替代出生区域安全检查")
    result = {"scene_id": scene, "instruction_class": category, "instruction": text.strip(), "drone_count": n,
            "spawn_positions_ned_m": positions, "safety_confirmed": True,
            "capture": {**resolutions, **sampling, "retain_raw_frames": False, "review_required": True,
                        "obstacle_avoidance_enabled": obstacle_avoidance}}
    if SCENES[scene]['frozen']:
        result['user_requested_scene'] = raw['user_requested_scene']
    if airborne or "initial_state" in raw:
        result["initial_state"] = initial
    if "spawn_preset_id" in raw:
        if not isinstance(raw["spawn_preset_id"], str) or len(raw["spawn_preset_id"]) > 100:
            raise InputError("spawn_preset_id 无效")
        result["spawn_preset_id"] = raw["spawn_preset_id"]
    if "selection_ref" in raw:
        from selection_contract import normalize_ref
        result["selection_ref"] = normalize_ref(raw["selection_ref"])
    if "collection_context" in raw:
        context = raw["collection_context"]
        keys = {"profile_id", "protocol_version", "task_id", "attempt_id"}
        if not isinstance(context, dict) or set(context) != keys or any(
                not isinstance(v, str) or not v.strip() or len(v) > 100 for v in context.values()):
            raise InputError("collection_context 需要 profile_id/protocol_version/task_id/attempt_id")
        result["collection_context"] = dict(context)
    return result

def offsets(kind, n):
    if kind == 'grid':
        if n not in (4, 9):
            raise InputError('正方点阵使用 4 或 9 架')
        side = math.isqrt(n)
        middle = (side - 1) / 2
        return [[3 * (middle - row), 3 * (col - middle), 0]
                for row in range(side) for col in range(side)]
    if kind == 'diamond':
        if n not in (4, 8):
            raise InputError('菱形使用 4 或 8 架')
        # Front, right, rear, left in the initial group frame. For eight
        # vehicles interleave one midpoint per side, preserving 3 m edges.
        radius = (n // 4) * 3 / math.sqrt(2)
        corners = [[radius, 0, 0], [0, radius, 0], [-radius, 0, 0], [0, -radius, 0]]
        if n == 4:
            return corners
        slots = []
        for corner, following in zip(corners, corners[1:] + corners[:1]):
            slots.extend([corner, [(a + b) / 2 for a, b in zip(corner, following)]])
        return slots
    if kind == "triangle" and n != 3:
        raise InputError("三角编队当前要求恰好 3 架")
    if kind == "hexagon" and n not in (6, 7):
        raise InputError("六边形编队要求 6 架（顶点）或 7 架（含中心）")
    if kind == "v" and n < 3:
        raise InputError("V 字编队至少需要 3 架")
    if kind == "triangle":
        return [[-1, -2, 0], [2, 0, 0], [-1, 2, 0]]
    if kind == "v":
        # Keep both wings symmetric for even and odd fleet sizes. With an
        # even fleet there is no single apex vehicle, so use paired slots at
        # each depth rather than leaving one unmatched arm position.
        vals = ([[0, 0, 0]] if n % 2 else [])
        for row in range(1, n // 2 + 1):
            depth = 3 * row if n % 2 else 3 * (row - 1)
            spread = 3 * row
            vals.extend([[-depth, -spread, 0], [-depth, spread, 0]])
        mean = [sum(p[a] for p in vals)/n for a in range(3)]
        return [[p[a]-mean[a] for a in range(3)] for p in vals]
    if kind in ("circle", "hexagon"):
        m = 6 if kind == "hexagon" else n
        radius = max(3, 3/(2*math.sin(math.pi/m))) if m > 1 else 0
        vals = [[radius*math.cos(2*math.pi*i/m), radius*math.sin(2*math.pi*i/m), 0] for i in range(m)]
        return vals + ([[0,0,0]] if kind == "hexagon" and n == 7 else [])
    return [[0, (i-(n-1)/2)*3, 0] if kind == "line" else [(i-(n-1)/2)*3,0,0] for i in range(n)]

def assign_nearest(old, goals):
    # Exact minimum-cost assignment, at most 2^10 * 10 states. Avoid needless crossing.
    dp = {0: (0., [])}
    for i, p in enumerate(old):
        nxt = {}
        for mask, (cost, route) in dp.items():
            for j, q in enumerate(goals):
                if mask & (1 << j):
                    continue
                new = (cost + math.dist(p, q)**2, route+[j])
                key = mask | (1 << j)
                if key not in nxt or new[0] < nxt[key][0]:
                    nxt[key] = new
        dp = nxt
    return [goals[j] for j in dp[(1 << len(old))-1][1]]

def path_clear(old, new):
    for i in range(len(old)):
        for j in range(i):
            a = [old[i][k]-old[j][k] for k in range(3)]
            d = [(new[i][k]-old[i][k])-(new[j][k]-old[j][k]) for k in range(3)]
            dd = sum(x*x for x in d)
            t = max(0,min(1,-sum(a[k]*d[k] for k in range(3))/dd)) if dd else 0
            if math.sqrt(sum((a[k]+t*d[k])**2 for k in range(3))) < 1.8:
                raise InputError("计划中的编队变换会使无人机过近；请调整出生点或使用不同编队")

def compile_plan(raw, *, _allow_arrival_end=False, _formation_offsets_xy=None, _resolved_auto_height=None,
                 _selection_snapshot=None):
    if isinstance(raw, dict) and any(k in raw for k in ('selection_snapshot', '_selection_snapshot', 'landmark_record', 'surface_survey')):
        raise InputError('选点快照与地标测量只能由服务端加载')
    req = normalize_request(raw)
    if ('selection_ref' in req) != (_selection_snapshot is not None):
        raise InputError('选点任务必须由服务端加载匹配的冻结快照')
    if _selection_snapshot is not None:
        from selection_contract import validate_snapshot
        try:
            _selection_snapshot = validate_snapshot(_selection_snapshot, req)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
    airborne = req.get("initial_state", {}).get("mode") == "airborne_formation"
    # Preserve the semantic instruction as the sample label. Expand only here.
    from map_landmark_instruction import expand, LandmarkInstructionError
    try:
        landmark = expand(req, raw, _resolved_auto_height=_resolved_auto_height,
                          _selection_snapshot=_selection_snapshot)
    except (LandmarkInstructionError, RuntimeError) as exc:
        raise InputError(str(exc)) from exc
    if landmark is not None:
        execution, resolution = landmark
        plan = compile_plan(execution,
            _allow_arrival_end=resolution.get('single_target_contract', {}).get('terminal_mode') == 'arrive_hold')
        plan['request'] = req
        plan['instruction_resolution'] = resolution
        if _selection_snapshot is not None:
            plan['selection_snapshot'] = _selection_snapshot
        if resolution.get('single_target_contract'):
            from single_target_task import finalize_plan
            try:
                finalize_plan(plan, raw)
            except LandmarkInstructionError as exc:
                raise InputError(str(exc)) from exc
        automatic = resolution.get('automatic_altitude')
        if automatic:
            plan['execution_ready'] = automatic['status'] == 'resolved'
            if not plan['execution_ready']:
                from landmark_altitude import selected_route_altitude
                warning = ('到达高度由航线自动选取：优先沿用出生平面，按首次可行的检查结果调整；不使用点击面的高度。'
                           if selected_route_altitude(automatic) else
                           '高度尚未确定：当前数值阶段仅用于预览；必须在解锁前根据真实地面及全机激光观测重新编译，不能按预览高度起飞。')
                plan['warnings'].insert(0, warning)
        climb = resolution.get('continuous_climb', {})
        if climb.get('enabled'):
            plan['warnings'].insert(0, f"连续三维爬升：先离地{climb['departure_clearance_height_m']:g}米并完成编队，再沿目标方向边飞边升至指令高度{climb['requested_arrival_height_m']:g}米；低空编队和三维路径仍须实时避障，不保证目标始终在画面内。")
        plan['warnings'].insert(0, '已知地图坐标解析：原始语义指令保留为样本标签；飞行沿用数值阶段，不进行视觉识别。目标以解析预览登记的编队中心或附近接近点为准。')
        return plan
    if _selection_snapshot is not None:
        raise InputError('选点任务指令必须明确指向已选地标前方并停止')
    text = re.sub(r"V\s+(?=字|形|型)", "V", req["instruction"]).replace("v", "V")
    for key, value in NUMBERS.items():
        text = re.sub(key+r"(?=架|米|秒)", str(value), text)
    n = req["drone_count"]
    counts = re.findall(r"(\d+)架", text)
    if any(int(x) != n for x in counts):
        raise InputError("指令中的飞机数量与节点设置不一致")
    has_formation = any(k in text for k in FORMATIONS)
    if req["instruction_class"] == "F" and not has_formation:
        raise InputError("F 类需要明确编队：一字、三角、V 字、圆形或六边形")
    if req["instruction_class"] == "A" and (has_formation or "编队" in text or "队形" in text):
        raise InputError("A 类不能显式包含编队信息；请改为 F 或移除编队描述")
    if airborne and "起飞" in text:
        raise InputError("空中编队出生指令不得包含起飞；请直接描述任务动作")
    if not airborne and ("起飞" not in text or (not _allow_arrival_end and not re.search("落地|降落", text))):
        raise InputError("完整任务必须明确包含起飞和落地")
    # Only supported tokens and harmless grammar may be consumed. Never ignore unknown requests.
    forms = "|".join(re.escape(k) for k in sorted(FORMATIONS, key=len, reverse=True))
    token = re.compile(rf"(?P<heading>编队朝向\(X=(?P<hx>[+-]?\d+(?:\.\d+)?),Y=(?P<hy>[+-]?\d+(?:\.\d+)?)\))|(?P<form>{forms})|(?P<takeoff>起飞(?:至|到)?(?:\s*(?P<height>\d+(?:\.\d+)?)\s*米)?)|(?P<climb>三维爬升直飞\(X=(?P<cx>[+-]?\d+(?:\.\d+)?)米,Y=(?P<cy>[+-]?\d+(?:\.\d+)?)米,爬升=(?P<rise>\d+(?:\.\d+)?)米\))|(?P<vector>水平直飞\(X=(?P<dx>[+-]?\d+(?:\.\d+)?)米,Y=(?P<dy>[+-]?\d+(?:\.\d+)?)米\))|(?P<move>(?:向)?(?P<direction>前|后|左|右)(?:方)?(?:飞行|飞|移动|平移)?\s*(?P<distance>\d+(?:\.\d+)?)\s*米)|(?P<vertical>(?P<vertical_direction>上升|下降)\s*(?P<vertical_distance>\d+(?:\.\d+)?)\s*米)|(?P<hover>悬停\s*(?P<seconds>\d+(?:\.\d+)?)\s*秒)|(?P<land>落地|降落)")
    matches = list(token.finditer(text))
    residual = token.sub("", text)
    residual = re.sub(r"\d+架|从|无人机|飞机|横向|同时|然后|之后|最后|并且|并|再|后|先|以|转换为|变换为|变为|变成|形成|收拢为|展开为|恢复|保持|编队|队形|原地|在当前位置|就地|全部|垂直|，|。|、|；|,|;|\s", "", residual)
    if (_allow_arrival_end or airborne) and residual == "结束任务":
        residual = ""
    if residual:
        if airborne:
            raise InputError(f"未支持的空中任务片段：{residual}。支持保持队形、换队形、前后左右移动N米、上升/下降N米、悬停N秒、降落；地标自动解析尚未接入空中初态。")
        raise InputError(f"未支持的指令片段：{residual}。支持起飞[高度米]、编队、向前/后/左/右飞行N米、悬停N秒、落地；不会猜测建筑或目标。")
    points = [[p[k] for k in ("x", "y", "z")] for p in req["spawn_positions_ned_m"]]
    ground = [p[2]+.3 for p in points]
    phases, flying, landed, pending = [], airborne, False, None
    pending_heading = None
    if airborne:
        pending = req["initial_state"]["formation"]
        angle = math.radians(req["initial_state"]["heading_degrees"])
        pending_heading = [math.cos(angle), math.sin(angle)]
    formation_seen = False
    default_height = SCENES[req["scene_id"]]["default_height_m"]
    def add(name, targets, kind="move", hold=0):
        nonlocal points
        path_clear(points, targets)
        phases.append({"name": name, "kind": kind, "targets": {f"Drone{i+1}": p for i,p in enumerate(targets)}, "hold_s": hold})
        points = [p[:] for p in targets]
    def form(kind):
        center = [sum(p[k] for p in points)/n for k in range(3)]
        shape = offsets(kind, n)
        heading = _formation_offsets_xy if pending_heading is None else pending_heading
        if heading is not None and (airborne or pending == kind):
            if len(heading) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in heading):
                raise InputError("编队朝向坐标无效")
            length = math.hypot(*heading)
            if length < 1e-9:
                raise InputError("编队朝向必须是非零向量")
            cosine, sine = heading[0]/length, heading[1]/length
            shape = [[p[0]*cosine-p[1]*sine, p[0]*sine+p[1]*cosine, p[2]] for p in shape]
        goals = [[p[k]+center[k] for k in range(3)] for p in shape]
        assigned = assign_nearest(points, goals)
        if not airborne or any(math.dist(a, b) > 1e-6 for a,b in zip(points, assigned)):
            add(f"编队：{kind}", assigned)
    for m in matches:
        if landed:
            raise InputError("落地必须是最后一步")
        g = m.groupdict()
        if g.get("heading"):
            if airborne:
                raise InputError("空中模式初始朝向由 initial_state 配置；旋转任务尚未接入此编译器")
            pending_heading = [finite(g['hx'], '编队朝向X', -1e6, 1e6), finite(g['hy'], '编队朝向Y', -1e6, 1e6)]
        elif g["form"]:
            kind = FORMATIONS[g["form"]]
            if airborne and not formation_seen and not phases and kind != pending:
                prefix = text[:m.start()]
                if not re.search(r"转换为|变换为|变为|变成|形成|收拢为|展开为|恢复", prefix):
                    raise InputError("指令中的初始队形与空中出生队形不一致；换队形任务须明确变换动作")
            formation_seen = True
            if flying:
                form(kind)
            else:
                pending = kind
        elif g["takeoff"]:
            if flying:
                raise InputError("不支持重复起飞")
            height = finite(g["height"] or default_height, "起飞高度", 1, 60)
            if pending:
                offsets(pending, n)
                # Airborne re-formation is explicit in preview, no ground teleport after capture.
            add(f"起飞至 {height:g} m", [[p[0], p[1], ground[i]-height] for i,p in enumerate(points)])
            flying = True
            if pending:
                form(pending)
        elif g["land"]:
            if not flying:
                raise InputError("请先起飞再落地")
            add("受控垂直降落", [[p[0], p[1], p[2] if airborne else ground[i]-.2] for i,p in enumerate(points)], "land")
            if airborne:
                phases[-1]["altitude_reference"] = "runtime_measured_surface"
            landed = True
        elif g["climb"]:
            if airborne:
                raise InputError("空中原子任务请使用上升/下降动作；连续三维爬升尚未接入空中协议")
            if not flying:
                raise InputError("三维爬升必须在必要离地之后")
            if not req['capture']['obstacle_avoidance_enabled']:
                raise InputError("三维爬升必须启用避障及物理扫掠预检")
            dx = finite(g['cx'], '世界X位移', -100, 100)
            dy = finite(g['cy'], '世界Y位移', -100, 100)
            rise = finite(g['rise'], '连续爬升高度', .000001, 59)
            finite(math.hypot(dx, dy), '爬升段水平距离', .2, 100)
            dest = [[p[0]+dx, p[1]+dy, p[2]-rise] for p in points]
            for i, target in enumerate(dest):
                finite(ground[i]-target[2], '爬升后离地高度', 1, 60)
            add(f"连续三维爬升 X={dx:g} m, Y={dy:g} m, 上升={rise:g} m", dest)
        elif g["vector"]:
            if not flying:
                raise InputError("位移动作必须在起飞之后")
            dx = finite(g["dx"], "世界X位移", -100, 100)
            dy = finite(g["dy"], "世界Y位移", -100, 100)
            finite(math.hypot(dx, dy), "直线飞行距离", .2, 100)
            # Both axes share ONE target phase. Translate every slot equally;
            # never send the individual vehicles to the formation centroid.
            dest = [[p[0]+dx, p[1]+dy, p[2]] for p in points]
            add(f"水平直飞 X={dx:g} m, Y={dy:g} m", dest)
        elif g["move"]:
            if not flying:
                raise InputError("位移动作必须在起飞之后")
            distance = finite(g["distance"], "飞行距离", .2, 100)
            axis, sign = {"前": (0,1), "后": (0,-1), "左": (1,-1), "右": (1,1)}[g["direction"]]
            dest = [p[:] for p in points]
            for p in dest:
                if airborne:
                    angle = math.radians(req['initial_state']['heading_degrees'])
                    dx, dy = (distance*sign, 0.) if axis == 0 else (0., distance*sign)
                    p[0] += dx*math.cos(angle)-dy*math.sin(angle)
                    p[1] += dx*math.sin(angle)+dy*math.cos(angle)
                else:
                    p[axis] += distance*sign
            add(f"向{g['direction']}飞行 {distance:g} m", dest)
        elif g["vertical"]:
            if not airborne:
                raise InputError("上升/下降原子动作当前仅接入空中编队出生模式")
            distance = finite(g["vertical_distance"], "升降距离", .2, 30)
            sign = -1 if g["vertical_direction"] == "上升" else 1
            add(f"{g['vertical_direction']} {distance:g} m", [[p[0],p[1],p[2]+sign*distance] for p in points])
        elif g["hover"]:
            if not flying:
                raise InputError("悬停必须在起飞之后")
            seconds = finite(g["seconds"], "悬停时间", .2, 30)
            add(f"悬停 {seconds:g} s", [p[:] for p in points], "hover", seconds)
    if (not landed and not _allow_arrival_end and not airborne) or not phases or len(phases) > 25:
        raise InputError("任务必须落地且不超过 25 个阶段")
    avoidance_warning = ("已启用采集内置 SwarmFormation 路径搜索：编队平移及连续三维爬升时保存雷达障碍地图并协同绕行，保持原任务终点；起降与变队保留安全检查。不是全场景已知地图，不保证建筑内部终点可达；传感器异常或没有安全通道时停止。"
                         if req["capture"]["obstacle_avoidance_enabled"]
                         else "未启用自动避障；操作者须自行核查建筑、地形和执行路径。")
    if airborne:
        if landed and not req['capture']['obstacle_avoidance_enabled']:
            raise InputError("空中出生的降落任务需要启用避障和物理降落通道检查")
        return {"request": req, "coordinate_frame": "AirSim world-local NED; x forward, y right, z down",
                "controller": "closed_loop_velocity", "phases": phases,
                "initialization": {"mode": "airborne_formation", "takeoff_required": False,
                    "pre_task_reformation_required": False, "record_after_validation": True,
                    "direction_reference": "initial_formation_heading_fixed"},
                "terminal_mode": "land" if landed else "airborne_hold",
                "warnings": [avoidance_warning, "直接在空中生成初始编队；稳定与净空检查通过后开始任务记录。任务结束时保持暂停悬停，只有明确降落指令才落地。",
                    "Z 是世界 NED 坐标，实际离地高度由运行时传感器验证；出生位置及路径尚未经过本次物理验证。"]}
    return {"request": req, "coordinate_frame": "AirSim world-local NED; x forward, y right, z down", "controller": "closed_loop_velocity", "phases": phases,
            "warnings": [avoidance_warning, "仿真逐步推进以保留高画质；墙钟预览刷新速度不是仿真 FPS。", "同一任务内所有出生点需处于同一平坦地面，Z 为机体中心；启动后会测量实际接地高度，起飞高度按接地点计算。"]}
