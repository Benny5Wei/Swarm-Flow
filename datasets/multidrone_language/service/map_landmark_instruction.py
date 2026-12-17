"""Known-map semantic instruction -> existing numeric compiler. No RPC or vision.

Original semantic text remains request.instruction (the training label).
Numeric expansion and coordinate provenance are server-generated plan metadata.
Supports the existing single-drone semantic task and registered multi-drone
formation tasks; formation translation is compiled by the original planner.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'known-map-landmark-instruction-v1'
ENVIRONMENT_ID = 'citysample_landmark_hub_v1'
NATIVE_ENVIRONMENT_ID = 'citysample_native_map_v2'
class LandmarkInstructionError(ValueError):
    pass

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def clean(text):
    return re.sub(r'[\s，,。；;、]', '', text)

NUMBER = r'\d+(?:\.\d+)?'
SINGLE_ROUNDTRIP = re.compile(rf'(?:(?P<count>1|一)架)?(?:无人机)?(?:先)?起飞(?:至|到)?(?P<height>{NUMBER})米(?:然后|再)?(?:飞到|飞向|前往)(?P<destination>[^，,。；;]+?)(?:然后|再)?悬停(?P<hold>{NUMBER})秒(?:然后|再)?返回出生点(?:然后|最后|再)?(?:落地|降落)')
MULTI_ROUNDTRIP = re.compile(rf'(?:(?P<count>[3-6]|三|四|五|六)架)?(?:无人机)?(?P<formation>V字|V形|V型|三角|一字|横向一字|纵队|圆形|环形)(?:编队|队形)?(?:先)?起飞(?:至|到)?(?P<height>{NUMBER})米(?:然后|再)?(?:以队伍中心为参考)?(?:飞到|飞向|前往)(?P<destination>[^，,。；;]+?)(?:然后|再)?悬停(?P<hold>{NUMBER})秒(?:然后|再)?返回出生点(?:然后|最后|再)?(?:落地|降落)')


MULTI_PREFIX = rf'(?:(?P<count>[3-6]|三|四|五|六)架)?(?:无人机)?(?P<formation>V字|V形|V型|三角|一字|横向一字|纵队|圆形|环形)(?:编队|队形)?(?:先)?起飞(?:至|到)?(?P<height>{NUMBER})米(?:然后|再)?'
NEAR_LAND = re.compile(MULTI_PREFIX + rf'(?:飞到|飞向|前往)(?P<destination>[^，,。；;]+?)(?:然后|再)?悬停(?P<hold>{NUMBER})秒(?:然后|最后|再)?(?:在该地标附近|在地标附近|在附近|就近)(?:落地|降落|着陆)')
BYPASS = re.compile(MULTI_PREFIX + rf'(?:从|沿)(?P<side>左|右)侧绕过(?P<destination>[^，,。；;]+?)(?:然后|再)?悬停(?P<hold>{NUMBER})秒(?:然后|再)?返回出生点(?:然后|最后|再)?(?:落地|降落|着陆)')

AUTO_HEIGHT_PREFIX = MULTI_PREFIX.replace(rf'(?:至|到)?(?P<height>{NUMBER})米', rf'(?:(?:至|到)?(?P<height>{NUMBER})米)?')
# A terminal 停止 ends an arrival task by itself. Legacy explicit endings remain
# valid; fullmatch plus exact landmark lookup prevents swallowing later actions.
ARRIVAL_END = re.compile(AUTO_HEIGHT_PREFIX + rf'(?:飞到|飞向|前往)(?P<destination>[^，,。；;]+?)(?:然后|再)?(?:(?:悬停(?P<hold>{NUMBER})秒|(?:到达后)?停止)?(?:然后|最后|后|再)?结束任务|(?:到达后)?停止)')
AIRBORNE_ARRIVAL_END = re.compile(ARRIVAL_END.pattern.replace(
    AUTO_HEIGHT_PREFIX, AUTO_HEIGHT_PREFIX.replace(
        rf'(?:先)?起飞(?:(?:至|到)?(?P<height>{NUMBER})米)?(?:然后|再)?',
        r'(?P<height>(?!))?(?:然后|再)?')))
BYPASS_END = re.compile(MULTI_PREFIX + rf'(?:从|沿)(?P<side>左|右)侧绕过(?P<destination>[^，,。；;]+?)(?:然后|再)?(?:在另一侧)?悬停(?P<hold>{NUMBER})秒(?:然后|最后|后|再)?结束任务')

def _match_task(text):
    cleaned=clean(text)
    for pattern,kind in ((ARRIVAL_END,'arrival_end'),(BYPASS_END,'bypass_end'),(BYPASS,'bypass'),(NEAR_LAND,'near_land'),(MULTI_ROUNDTRIP,'roundtrip'),(SINGLE_ROUNDTRIP,'roundtrip')):
        match=pattern.fullmatch(cleaned)
        if match:return match,kind
    return None,None

def _match_roundtrip(text):
    cleaned = clean(text)
    return MULTI_ROUNDTRIP.fullmatch(cleaned) or SINGLE_ROUNDTRIP.fullmatch(cleaned)

def load_catalog(root=ROOT):
    try:
        data=json.loads((Path(root)/'config/landmarks/citysample.json').read_text())
        if data.get('schema')!='map-assisted-landmark-catalog-v1' or data.get('scene_id')!='citysample':raise ValueError('invalid catalog schema')
        return data
    except (OSError,ValueError,TypeError) as exc:
        raise LandmarkInstructionError('已知地标数据库不可用；不会改用视觉识别') from exc

def aliases(record):
    names=[record.get('name_zh',''),record.get('semantic_destination_zh',''),*record.get('aliases_zh',[])]
    return {name for name in names if isinstance(name,str) and name}

def is_landmark_instruction(text,root=ROOT):
    if not isinstance(text,str):return False
    if re.match(r'\s*Fly\s+in\s+a\s+', text, re.IGNORECASE):return True
    text=clean(text)
    if _match_task(text)[0]:return True
    if not re.search(r'飞到|飞向|前往|绕过',text):return False
    return any(alias in text for record in load_catalog(root)['landmarks'] for alias in aliases(record))

def finite_vector(value,label):
    if not isinstance(value,list) or len(value)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
        raise LandmarkInstructionError(label+'必须是已登记的有限三维坐标')
    return value

def decimal(value):
    return format(abs(value),'.10f').rstrip('0').rstrip('.')

def orient_formation_offsets(offsets, heading_xy):
    """Rotate a +X-forward formation frame onto the outbound route vector."""
    length=math.hypot(*heading_xy)
    if not math.isfinite(length) or length<1e-9:
        raise LandmarkInstructionError('编队朝向缺少有效目标运动方向')
    cosine,sine=heading_xy[0]/length,heading_xy[1]/length
    return [[p[0]*cosine-p[1]*sine,
             p[0]*sine+p[1]*cosine,
             p[2]] for p in offsets]

def expand(req,raw,root=ROOT, *, _resolved_auto_height=None, _selection_snapshot=None):
    if any(k in raw for k in ('instruction_resolution','execution_request','resolved_instruction','resolved_plan','automatic_altitude','_resolved_auto_height')):
        raise LandmarkInstructionError('执行拆解只能由服务端生成，不接受客户端目标或解析结果')
    text=req['instruction']
    if any(k in raw for k in ('terminal_contract','single_target_contract','camera_phase_contract')):
        raise LandmarkInstructionError('阶段与结束合同只能由服务端生成')
    if _selection_snapshot is None and not is_landmark_instruction(text,root):
        if 'landmark_resolution_sha256' in raw:raise LandmarkInstructionError('地标计划校验码不能用于非地标指令')
        return None
    if req.get('scene_id') != 'citysample':
        raise LandmarkInstructionError('当前地标坐标仅适用于 City Sample，请在此场景使用通用飞行指令')
    raw_capture=raw.get('capture') if isinstance(raw.get('capture'),dict) else {}
    if any(k in raw for k in ('visual_context','visual_task')) or raw_capture.get('visual') or raw_capture.get('profile') not in (None,'legacy_rgb') or req['capture'].get('visual') or req['capture'].get('profile') not in (None,'legacy_rgb'):
        raise LandmarkInstructionError('已知坐标地标指令不混用视觉/RGBD任务或视觉上下文')
    airborne = req.get('initial_state', {}).get('mode') == 'airborne_formation'
    from english_landmark_instruction import internal_instruction
    records = ([_selection_snapshot['landmark_record']] if _selection_snapshot is not None
               else load_catalog(root)['landmarks'])
    try:
        translated = internal_instruction(text, records, selected=_selection_snapshot is not None)
    except ValueError as exc:
        raise LandmarkInstructionError(str(exc)) from exc
    parse_text = translated if translated is not None else text
    if translated is not None and not airborne:
        raise LandmarkInstructionError('英文到达停止指令要求空中出生，不隐含起飞或落地')
    if airborne:
        match = AIRBORNE_ARRIVAL_END.fullmatch(clean(parse_text).removeprefix('保持'))
        task_kind = 'arrival_end' if match else None
    else:
        match,task_kind=_match_task(text)
    if not match:
        if airborne:
            raise LandmarkInstructionError('空中地标任务请使用：Fly in a triangular formation to the position in front of the circular tree planter in the plaza, then stop. 空中已出生，不重复起飞或返航。')
        raise LandmarkInstructionError('地标任务须完整明确：V形编队起飞，飞到长椅前方，停止。停止即为任务结束标志，无人机数量独立指定；未指定高度须在解锁前按真实地面和障碍观测解析。')
    multi = match.re is not SINGLE_ROUNDTRIP
    # Fleet size is configuration, not part of the semantic training label.
    count=req['drone_count']
    legacy_count=match['count']
    if legacy_count is not None:
        declared={'一':1,'二':2,'三':3,'四':4,'五':5,'六':6}.get(legacy_count,int(legacy_count) if legacy_count.isdigit() else 0)
        if declared!=count:raise LandmarkInstructionError('语义指令中的机数与节点设置不一致')
    if multi:
        if req['instruction_class']!='F':raise LandmarkInstructionError('三机以上地标任务必须使用 F 类并明确编队')
        if not 3<=count<=6:raise LandmarkInstructionError('地标编队任务的无人机数量须单独设置为3–6；仅支持已登记配置')
    elif req['instruction_class']!='A' or count!=1:
        raise LandmarkInstructionError('无编队的地标任务使用 A 类，且无人机数量须单独设置为1；多机任务请使用 F 类并明确编队')
    if not req['capture'].get('obstacle_avoidance_enabled'):raise LandmarkInstructionError('地标任务必须启用避障及物理扫掠落地检查')
    single_stage = task_kind in ('arrival_end','bypass_end','near_land')
    bypass = task_kind in ('bypass','bypass_end')
    returns = task_kind in ('roundtrip','bypass')
    data=({'landmarks': [_selection_snapshot['landmark_record']]} if _selection_snapshot is not None
          else load_catalog(root));destination=match['destination']
    nearby = single_stage and destination.endswith('附近')
    base=destination[:-2] if destination.endswith('前方') or nearby else destination
    candidates=[r for r in data['landmarks'] if destination in aliases(r) or base in aliases(r)]
    if len(candidates)!=1:raise LandmarkInstructionError('地标名称未知或有歧义：'+destination+'；请使用唯一已登记名称')
    record=candidates[0];meta=record.get('teacher_metadata',{})
    if _selection_snapshot is not None and (not airborne or task_kind != 'arrival_end'
            or destination != record['name_zh'] + '前方'):
        raise LandmarkInstructionError('选点任务须使用选中的完整名称：飞到'+record['name_zh']+'前方，停止')
    if meta.get('native_surface_registration'):
        if not destination.endswith('前方') or task_kind not in ('roundtrip', 'arrival_end'):
            raise LandmarkInstructionError('路口目标须使用明确的前方接近点：飞到'+record['name_zh']+'前方，停止。停止即结束任务；绕行及附近降落尚未开放，仍须通过表面级起飞前可见性检查。')
    if (record.get('scene_id')!='citysample' or
            meta.get('target_role')!='approach_waypoint_xy_not_mesh_origin' or
            meta.get('goal_coordinate_frame')!='airsim_world_ned_m'):
        raise LandmarkInstructionError('该地标没有可执行的已登记接近航点；建筑原点不能作为目标')
    goal=finite_vector(meta.get('target_world_ned_m'),'目标');actor=finite_vector(meta.get('actor_world_ned_m'),'模型原点')
    native_map = (record.get('navigation_mode') == 'native_map_coordinate_to_ordinary_request' or
                  record.get('environment_id') == NATIVE_ENVIRONMENT_ID)
    if native_map:
        # Native map landmarks must explicitly bind to a tested spawn profile.
        # They do not invoke the reversible LMHub scene-edit layout.
        from native_spawn_registration import validate_request
        validate_request(meta,req.get('spawn_positions_ned_m',[]),count,airborne=airborne)
    else:
        from landmark_environment import load_layout, matches_request
        layout=load_layout(root)
        registered = matches_request(layout,req) if layout else False
        if not layout or layout.get('environment_id')!=ENVIRONMENT_ID or not registered:
            raise LandmarkInstructionError('出生点必须逐机匹配已登记地标环境配置')
        rows=[r for r in layout['landmarks'] if r['actor_name']==meta.get('actor_path')]
        if len(rows)!=1 or any(abs(a-b)>1e-6 for a,b in zip(rows[0]['position'],actor)) or any(abs(a-b)>1e-6 for a,b in zip(rows[0]['approach_world_ned_m'][:2],goal[:2])):
            raise LandmarkInstructionError('地标数据库与场景布置不一致，拒绝编译')
    # Explicit v2 destination contract. Preserve registered approach coordinates
    # for '前方', but plain low-landmark destinations use the formation centroid
    # vertically above the surveyed actor anchor. Landing can never rewrite this.
    approach_goal=goal[:]
    arrival_policy=meta.get('centroid_arrival_v2')
    overhead=bool(count>1 and arrival_policy is not None and not bypass and not nearby and not destination.endswith('前方'))
    automatic_height = match['height'] is None
    if overhead and (not isinstance(arrival_policy, dict) or type(arrival_policy.get('minimum_takeoff_height_m')) not in (int,float)
                     or not math.isfinite(arrival_policy['minimum_takeoff_height_m']) or arrival_policy['minimum_takeoff_height_m'] < 1):
        raise LandmarkInstructionError('编队中心到达最低高度登记无效')
    minimum_auto_height = max(2.0, arrival_policy['minimum_takeoff_height_m']) if overhead else 2.0
    requested_height = float(match['height']) if not automatic_height else (minimum_auto_height if _resolved_auto_height is None else _resolved_auto_height)
    if type(requested_height) not in (int,float) or not math.isfinite(requested_height) or not 1 <= requested_height <= 60:
        raise LandmarkInstructionError('起飞高度必须是有限安全范围值')
    if automatic_height and not minimum_auto_height <= requested_height <= 30:
        raise LandmarkInstructionError('自动高度超出已登记最低高度或实时爬升上限')
    if overhead:
        if not isinstance(arrival_policy,dict) or arrival_policy.get('reference')!='landmark_anchor_overhead_xy':
            raise LandmarkInstructionError('编队中心到达登记无效')
        minimum=arrival_policy.get('minimum_takeoff_height_m')
        if type(minimum) not in (int,float) or not math.isfinite(minimum) or minimum<1:
            raise LandmarkInstructionError('编队中心到达最低高度登记无效')
        if requested_height<minimum:
            raise LandmarkInstructionError(f'该地标上方编队到达至少需要起飞{minimum:g}米，并通过实时三维安全预检')
        goal=[actor[0],actor[1],goal[2]]
    spawns=req['spawn_positions_ned_m']
    reference=[sum(p[k] for p in spawns)/count for k in ('x','y')]
    dx,dy=goal[0]-reference[0],goal[1]-reference[1]
    if abs(dx)<1e-9 and abs(dy)<1e-9:raise LandmarkInstructionError('出生点已经位于目标，不能生成伪到达航迹')
    formation_heading_xy=(dx,dy)
    formation_kind=None
    formation_goals=[ [p['x'],p['y'],p['z']] for p in spawns ]
    oriented_offsets_xy=None
    if multi:
        from planner import FORMATIONS, offsets, assign_nearest
        formation_kind=FORMATIONS[match['formation']]
        formation_offsets=orient_formation_offsets(offsets(formation_kind,count),(dx,dy))
        oriented_offsets_xy=[[offset[0],offset[1]] for offset in formation_offsets]
        center=[reference[0],reference[1],spawns[0]['z']]
        desired=[[center[k]+offset[k] for k in range(3)] for offset in formation_offsets]
        formation_goals=assign_nearest([[p['x'],p['y'],p['z']] for p in spawns],desired)
        if airborne:
            if req['initial_state']['formation'] != formation_kind:
                raise LandmarkInstructionError('地标任务编队必须与空中出生编队一致')
            # Already formed: preserve stable vehicle-slot identities.
            formation_goals = [[p[k] for k in ('x','y','z')] for p in spawns]
            oriented_offsets_xy = [[p[0]-reference[0],p[1]-reference[1]] for p in formation_goals]
    # Bound the entire formation against measured landmark XY bounds, not Actor origin.
    waypoints=[]
    clearance=2.0
    landing_offset=None
    landing_goal=None
    if bypass or task_kind=='near_land' or nearby:
        bounds=meta.get('measured_bounds')
        if not isinstance(bounds,dict):raise LandmarkInstructionError('绕行/附近着陆必须登记真实地标包围盒')
        c=finite_vector(bounds.get('center_world_ned_m'),'包围盒中心')
        e=finite_vector(bounds.get('extent_m'),'包围盒半尺寸')
        if any(v<=0 for v in e):raise LandmarkInstructionError('包围盒尺寸必须为正')
        ox=[p[0]-reference[0] for p in formation_goals];oy=[p[1]-reference[1] for p in formation_goals]
        # Use the full rotated fleet envelope on every side. A slot on the
        # opposite side of the formation can be the one nearest the obstacle.
        extent_x=max((abs(value) for value in ox),default=0.)
        extent_y=max((abs(value) for value in oy),default=0.)
        west=min(approach_goal[0],c[0]-e[0]-extent_x-clearance)
        # Quantize outward to centimetres, never inward into the safety envelope.
        west=math.floor(west*100)/100
        if nearby:
            # '附近' is an explicit immutable registered approach, not a buffer
            # recomputed from formation size. If unsafe, preflight must reject.
            goal=approach_goal[:]
        if task_kind=='near_land':
            profiles=meta.get('near_landing_staging_offsets_m',{})
            if not isinstance(profiles,dict):
                raise LandmarkInstructionError('附近着陆集结配置必须按机数和编队登记')
            landing_offset=profiles.get(f'{count}:{formation_kind}',[0.,0.])
            if (not isinstance(landing_offset,list) or len(landing_offset)!=2
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in landing_offset)
                    or math.hypot(*landing_offset)>4. or landing_offset[0]>0):
                raise LandmarkInstructionError('附近着陆集结偏移必须是4米内的有限XY数值，且不得侵入地标西侧安全边界')
            landing_goal=[west+landing_offset[0],approach_goal[1]+landing_offset[1],goal[2]]
            # Visit the navigation destination FIRST. The safe landing staging
            # transfer becomes ordinary motion AFTER the arrival hover.
            waypoints=[[goal[0],reference[1]],goal[:2]]
        elif bypass:
            side=-1 if match['side']=='左' else 1
            side_y=(c[1]-e[1]-extent_y-clearance) if side<0 else (c[1]+e[1]+extent_y+clearance)
            side_y=(math.floor(side_y*100) if side<0 else math.ceil(side_y*100))/100
            if 1e-8<abs(side_y-reference[1])<.2:side_y=round(reference[1]+side*.2,10)
            # A bypass must finish at a safe observation point beyond the
            # obstacle.  The registered approach target remains unchanged for
            # ordinary approach/roundtrip tasks and for target framing.
            extra=meta.get('bypass_standoff_extra_m',0.0)
            # Match coordinate validation: JSON numbers only, never booleans or
            # numeric strings; malformed metadata must be a domain error.
            if type(extra) not in (int,float) or not math.isfinite(extra) or extra<0.0 or extra>20.0:
                raise LandmarkInstructionError('绕行安全停靠增量必须是0到20米之间的有限数值')
            east=math.ceil((c[0]+e[0]+extent_x+clearance+extra)*100)/100
            waypoints=[[west,reference[1]],[west,side_y],[east,side_y],[east,goal[1]]]
            goal=[east,goal[1],goal[2]]
        else:
            waypoints=[[goal[0],reference[1]],goal[:2]]
    else:
        waypoints=[[goal[0],reference[1]],goal[:2]]
    route_selection=None
    if overhead and not single_stage:
        from landmark_route_geometry import choose_axis_route
        formation_offsets_xy=[[p[k]-reference[k] for k in (0,1)] for p in formation_goals]
        waypoints,route_selection=choose_axis_route(reference,goal,formation_offsets_xy,
            finite_vector(meta.get('look_at_world_ned_m',actor),'地标观察锚点'))
        from registered_landmark_routes import select_registered_route
        try:
            registered=select_registered_route(meta,reference,goal,count=count,
                formation=formation_kind,height=float(match['height']),task_kind=task_kind)
        except ValueError as exc:
            raise LandmarkInstructionError(str(exc)) from exc
        if registered is not None:
            waypoints,route_selection=registered
    if single_stage and not bypass:
        # Supersedes gaze-driven XY/YX and old axis-route profiles. These
        # profiles are NOT collision certificates; the new path requires a
        # fresh full-formation physical preflight and runtime avoidance.
        waypoints=[goal[:2]]
        route_selection={'schema':'direct-coordinate-route-v1',
            'axis_order':'simultaneous_xy',
            'reason':'one_vector_translation_to_registered_centroid',
            'geometry_live_preflight_required':True,
            'clearance_certified_by_registration':False,
            'visual_processing_enabled':False}
    outbound=[];path=[reference[:]]
    def append_axis_motion(target, output):
        # planner.py bounds each ordinary motion token to 100 m. Split long
        # semantic-coordinate legs without changing the authored world path.
        nonlocal path
        for axis,positive,negative in [(0,'前','后'),(1,'右','左')]:
            delta=target[axis]-path[-1][axis]
            if abs(delta)<1e-8:continue
            if abs(delta)<.2-1e-8:raise LandmarkInstructionError('地标航点间距小于数值规划最小步长；请重新登记航点')
            while abs(delta)>100.0+1e-8:
                step=100.0 if delta>0 else -100.0
                p=path[-1][:];p[axis]+=step;path.append(p)
                output.append(f'向{positive if step>0 else negative}飞行{decimal(step)}米')
                delta-=step
            p=path[-1][:];p[axis]=target[axis];path.append(p)
            output.append(f'向{positive if delta>0 else negative}飞行{decimal(delta)}米')
    def append_direct_motion(target, output):
        nonlocal path
        start=path[-1][:]
        delta=[target[k]-start[k] for k in (0,1)]
        distance=math.hypot(*delta)
        if distance<1e-8:return
        if distance<.2-1e-8:
            raise LandmarkInstructionError('地标航点间距小于数值规划最小步长；请重新登记航点')
        # Split long legs into equal COLLINEAR vectors, never X then Y.
        # A 99m nominal cap leaves rounding margin below planner's 100m limit.
        parts=max(1,math.ceil(distance/99.0))
        for j in range(1,parts+1):
            endpoint=[start[k]+delta[k]*j/parts for k in (0,1)] if j<parts else list(target)
            step=[endpoint[k]-path[-1][k] for k in (0,1)]
            def signed(v):return ('-' if v<0 else '')+decimal(v)
            if not airborne and (abs(step[0])<1e-8 or abs(step[1])<1e-8):
                axis=0 if abs(step[0])>=abs(step[1]) else 1
                direction=('前' if step[0]>0 else '后') if axis==0 else ('右' if step[1]>0 else '左')
                output.append(f'向{direction}飞行{decimal(step[axis])}米')
            else:
                output.append(f'水平直飞(X={signed(step[0])}米,Y={signed(step[1])}米)')
            path.append(endpoint)
    for waypoint in waypoints:
        (append_direct_motion if single_stage and not bypass else append_axis_motion)(waypoint,outbound)
    returning=[]
    if returns:
        for start,end in zip(reversed(path[1:]),reversed(path[:-1])):
            target=start[:]
            # Reverse one authored axis segment, splitting only if needed.
            # The current path is axis-aligned, so at most one axis changes.
            append_start=list(end)
            cur=list(start)
            for axis,positive,negative in [(0,'前','后'),(1,'右','左')]:
                delta=end[axis]-cur[axis]
                if abs(delta)<1e-8:continue
                while abs(delta)>100.0+1e-8:
                    step=100.0 if delta>0 else -100.0
                    cur[axis]+=step
                    returning.append(f'向{positive if step>0 else negative}飞行{decimal(step)}米')
                    delta-=step
                returning.append(f'向{positive if delta>0 else negative}飞行{decimal(delta)}米')
    arrival_path=copy.deepcopy(path)
    landing_transfer=[]
    if landing_goal is not None:
        (append_direct_motion if single_stage else append_axis_motion)(landing_goal[:2],landing_transfer)
    landing_path=copy.deepcopy(path[len(arrival_path)-1:]) if landing_goal is not None else []
    path=arrival_path
    dx,dy=goal[0]-reference[0],goal[1]-reference[1]
    formation_token = f'{match["formation"]}编队' if multi else ''
    signed=lambda v: ('-' if v<0 else '')+decimal(v)
    heading_token = (f'编队朝向(X={signed(formation_heading_xy[0])},'
                     f'Y={signed(formation_heading_xy[1])})' if multi else '')
    reformation = '恢复一字' if multi and returns else None
    from continuous_climb import expand_departure
    climb_policy = None
    departure_height = requested_height
    if single_stage and not airborne:
        outbound, departure_height, climb_policy = expand_departure(
            outbound, path, departure_height, bypass=bypass)
    elif airborne:
        climb_policy = {'enabled':False}
    hold_s = float(match['hold']) if match['hold'] is not None else 0.0
    arrival_stop = task_kind == 'arrival_end' and hold_s == 0.0
    hover_parts = [] if arrival_stop else [f'悬停{hold_s:g}秒']
    numeric_parts=[f'{heading_token}{formation_token}起飞{departure_height:g}米',*outbound,*hover_parts,*returning,*landing_transfer]
    if airborne:
        numeric_parts = [formation_token, *outbound, *hover_parts]
    if reformation:numeric_parts.append(reformation)
    numeric='，'.join(numeric_parts)+('，结束任务。' if task_kind in ('arrival_end','bypass_end') else '，然后落地。')
    execution=copy.deepcopy(req);execution['instruction']=numeric
    # The private numeric compilation is not a second selected semantic task.
    execution.pop('selection_ref', None)
    formation_phase_count=1 if multi else 0
    resolution={'schema':SCHEMA,'source':'registered_map_coordinates','original_instruction':text,'numeric_instruction':numeric,'landmark_id':record['landmark_id'],'destination_phrase_zh':destination,'goal_world_ned_xy_m':goal[:2],'actor_world_ned_m':actor,'target_role':meta['target_role'],'altitude_mode':'height_above_runtime_home_ground','takeoff_height_m':requested_height,'hold_s':hold_s,'arrival_hover_phase_index':1+formation_phase_count+len(outbound),'outbound_phase_indices':list(range(1+formation_phase_count,1+formation_phase_count+len(outbound))),'arrival_tolerance_m':0.5,'return_to_spawn':returns,'axis_order':route_selection['axis_order'] if route_selection else 'xy','direction_convention':'前=+X, 后=-X, 右=+Y, 左=-Y; fixed scene axes, not camera heading','landmark_record_sha256':digest(record),'layout_sha256':(hashlib.sha256(json.dumps(layout,sort_keys=True,ensure_ascii=False).encode()).hexdigest() if not native_map else None),'native_map':native_map,'visual_processing_enabled':False,'goal_z_is_runtime_resolved':True,'arrival_verified':False}
    if _selection_snapshot is not None:
        from english_landmark_instruction import landmark_name
        resolution['landmark_name_en'] = landmark_name(record)
        resolution['source'] = 'frozen_manual_scene_selection'
        resolution['selection_ref'] = copy.deepcopy(req['selection_ref'])
        if _selection_snapshot.get('surface_survey') is not None:
            resolution['selection_surface_survey'] = copy.deepcopy(_selection_snapshot['surface_survey'])
    from landmark_altitude import geometry
    try:
        registered_geometry = geometry(record)
    except ValueError as exc:
        raise LandmarkInstructionError(str(exc)) from exc
    resolution['landmark_geometry_3d'] = registered_geometry
    if automatic_height and not overhead:
        if not registered_geometry or registered_geometry.get('status') == 'pending_measurement':
            raise LandmarkInstructionError('该地标尚无可靠三维中部高度，请先补测；禁止使用模型原点或旧航点Z代替')
    if arrival_stop:
        resolution['arrival_stop'] = True
    if automatic_height:
        resolution['automatic_altitude'] = {
            'schema':'observed-corridor-altitude-v1',
            'status':'pending_live_resolution' if _resolved_auto_height is None else 'resolved',
            'source':'runtime_ground_and_all_vehicle_lidar',
            'minimum_height_m':minimum_auto_height, 'maximum_height_m':30.0,
            'user_specified_height':False,
            'selected_height_m':None if _resolved_auto_height is None else requested_height,
            'unobserved_space_certified':False, 'live_motion_guards_required':True}
    if automatic_height and not overhead:
        resolution['automatic_altitude'].update(
            schema='registered-middle-observed-corridor-v2',
            mode='registered_middle_world_altitude',
            source='registered_3d_middle_runtime_ground_camera_mount_and_all_vehicle_lidar',
            desired_camera_world_ned_z_m=registered_geometry['middle_world_ned_m'][2],
            low_target_policy='explicit_above_middle_for_minimum_home_ground_clearance',
            obstacle_height_fallback_allowed=False)
        if airborne:
            resolution['automatic_altitude'].update(
                schema='landmark-relative-observation-candidates-v4',
                arrival_height_strategy='registered_landmark_top_plus_2m',
                source='registered_landmark_upper_edge_camera_mount_and_observed_route',
                landmark_reference_world_ned_z_m=registered_geometry['top_world_ned_z_m'],
                landmark_reference_scope=('registered_local_surface_upper_edge'
                    if registered_geometry['status'] == 'registered_surface_vertical_section'
                    else 'registered_actor_bounds_top'),
                height_above_landmark_m=2.,
                low_target_policy='landmark_upper_edge_plus_2m_with_minimum_ground_clearance',
                obstacle_height_fallback_allowed=True,
                candidate_step_m=.5, automatic_descent_allowed=True,
                descent_policy='complete_before_final_approach_no_descent_zone')
            if _selection_snapshot is not None:
                policy = resolution['automatic_altitude']
                policy.pop('height_above_landmark_m')
                policy.update(schema='selected-route-altitude-v1',
                    arrival_height_strategy='selected_route_from_spawn_plane',
                    source='saved_spawn_plane_and_shared_route_candidates',
                    selected_spawn_world_ned_z_m=req['initial_state']['center_world_ned_m'][2],
                    low_target_policy='no_fixed_landmark_or_home_ground_arrival_plane')
    if meta.get('native_surface_registration'):
        resolution['native_surface_registration'] = copy.deepcopy(meta['native_surface_registration'])
        resolution['landmark_anchor_role'] = meta['anchor_role']
    if climb_policy is not None:
        resolution['continuous_climb'] = climb_policy
    if single_stage:
        resolution['navigation_path_contract']={
            'schema':'single-target-direct-navigation-v1',
            'nominal_route':'explicit_bypass_waypoints' if bypass else ('direct_3d_climb_segment' if climb_policy['enabled'] else 'direct_horizontal_segment'),
            'all_slots_share_translation':True,
            'horizontal_route_length_m':sum(math.dist(a,b) for a,b in zip(path,path[1:])),
            'direct_endpoint_distance_m':math.dist(reference,goal[:2]),
            'landing_transfer_route':'direct_horizontal_segment' if landing_goal is not None else None,
            'avoidance_may_deviate':True,
            'new_geometry_preflight_required':True,
            'final_approach_no_descent_radius_m':3.0}
    resolution.update({'drone_count':count,
        'goal_reference':'single_vehicle' if count==1 else 'formation_centroid_xy',
        'formation':match['formation'] if multi else None,
        'formation_kind':formation_kind,
        'formation_phase_index':1 if multi else None,
        'reformation_before_landing':'一字' if reformation else None,
        'reference_spawn_world_ned_xy_m':reference,
        'translation_world_ned_xy_m':[dx,dy],
        'offset_policy':'compile_registered_formation_then_translate_centroid; restore_line_only_for_return_to_spawn',
        'per_vehicle_goal_world_ned_xy_m':{p['vehicle_name']:[formation_goals[i][0]+dx,formation_goals[i][1]+dy] for i,p in enumerate(spawns)},
        'oriented_formation_offsets_xy_m':oriented_offsets_xy,
        'per_vehicle_spawn_offset_xy_m':{p['vehicle_name']:[p['x']-reference[0],p['y']-reference[1]] for p in spawns},
        'minimum_planned_horizontal_separation_m':min((math.hypot(a[0]-b[0],a[1]-b[1]) for i,a in enumerate(formation_goals) for b in formation_goals[i+1:]),default=None),
        'obstacle_avoidance_required':True})
    if airborne:
        resolution.update(airborne_initial_formation=True, formation_phase_index=None,
            arrival_hover_phase_index=len(outbound), outbound_phase_indices=list(range(len(outbound))),
            offset_policy='preserve_airborne_vehicle_slots_then_translate_centroid')
    resolution.update({'task_kind':task_kind,'route_centroid_world_ned_xy_m':path,
        'bypass_side':match['side'] if bypass else None,
        'bypass_side_frame':'fixed_world_ned_left_negative_y_right_positive_y',
        'landmark_horizontal_clearance_m':clearance if bypass or task_kind=='near_land' or nearby else None,
        'bypass_standoff_extra_m':extra if bypass else None,
        'landing_policy':'runtime_physics_swept_ground_within_4m_of_per_vehicle_endpoint' if task_kind=='near_land' else 'return_to_spawn_then_runtime_physics_swept_ground',
        'near_landing_staging_offset_xy_m':landing_offset,
        'near_landing_site_verified':False if task_kind=='near_land' else None})
    resolution.update({
        'goal_definition_version':2,
        'coordinate_route_selection':route_selection,
        'navigation_target_role':('landmark_anchor_overhead_centroid_xy' if overhead else
                                  'bypass_exit_centroid_xy' if bypass else 'registered_approach_centroid_xy'),
        'landmark_anchor_world_ned_m':actor[:],
        'registered_approach_world_ned_m':approach_goal,
        'landing_staging_centroid_world_ned_xy_m':landing_goal[:2] if landing_goal is not None else None,
        'landing_transfer_phase_indices':list(range(resolution['arrival_hover_phase_index']+1,
                                                   resolution['arrival_hover_phase_index']+1+len(landing_transfer))),
        'landing_transfer_centroid_world_ned_xy_m':landing_path,
        'per_vehicle_landing_staging_world_ned_xy_m':({p['vehicle_name']:[formation_goals[i][0]+landing_goal[0]-reference[0],
            formation_goals[i][1]+landing_goal[1]-reference[1]] for i,p in enumerate(spawns)} if landing_goal is not None else None),
        'arrival_contract':{'schema':'formation-centroid-arrival-v1','centroid_xy_tolerance_m':0.5,
            'maximum_slot_error_m':0.2,'maximum_speed_mps':0.2,'minimum_peer_separation_m':2.0,
            'required_stable_s':hold_s,'synchronized_all_vehicles_required':True,
            'maximum_sample_gap_s':0.1,'landing_cannot_substitute_for_arrival':True},
    })
    if 'selected_approach_heading_degrees' in meta:
        resolution['selected_approach_heading_degrees'] = meta['selected_approach_heading_degrees']
    # Gaze target is distinct from the arrival flight altitude; never fly into the mesh.
    gaze = finite_vector(meta.get('look_at_world_ned_m', actor), '地标观察锚点')
    resolution['target_framing'] = {
        'schema':'known-coordinate-target-framing-v1',
        'look_at_world_ned_m':gaze,
        'anchor_source':'registered_look_at_point' if 'look_at_world_ned_m' in meta else 'registered_actor_origin_not_visual_center',
        'active_phase_indices':resolution['outbound_phase_indices']+[resolution['arrival_hover_phase_index']],
        'arrival_phase_index':resolution['arrival_hover_phase_index'],
        'max_yaw_rate_deg_s':30.,'max_yaw_acceleration_deg_s2':60.,
        'yaw_tolerance_degrees':5.,'max_camera_pitch_degrees':80.,
        'max_camera_pitch_rate_deg_s':45.,'settling_grace_s':3.,
        'max_camera_position_error_m':.01,'camera_mount_calibration':'paused_parent_relative_pose_v2',
        'yaw_mode':'per_vehicle_body_yaw_rate_toward_registered_anchor',
        'camera_mode':'forward_camera_pitch_only_no_pan',
        'translation_frame':'fixed_world_ned_unchanged',
        'avoidance_priority':'unchanged_velocity_safety_guards',
        'occlusion_verified':False,'visual_processing_enabled':False}
    if single_stage:
        resolution['single_target_contract']={'schema':'single-target-phase-v1','terminal_mode':'arrive_hold' if task_kind in ('arrival_end','bypass_end') else 'near_land','nearby':nearby,'multitask_enabled':False}
        resolution['landing_policy']='none_arrival_hold_pause' if task_kind in ('arrival_end','bypass_end') else 'whole_fleet_nearby_landing_with_centroid_gate'
    fingerprint={'request':{k:v for k,v in req.items() if k!='safety_confirmed'},'resolution':resolution}
    resolution['resolution_sha256']=digest(fingerprint)
    if not single_stage and 'landmark_resolution_sha256' in raw and raw['landmark_resolution_sha256']!=resolution['resolution_sha256']:
        raise LandmarkInstructionError('地标坐标或任务参数在预览后改变；请重新解析并确认')
    return execution,resolution
