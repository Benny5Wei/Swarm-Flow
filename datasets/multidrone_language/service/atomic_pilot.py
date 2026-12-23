"""Bound Swarm-Flow pilot tasks; never infer research semantics from free text."""
import hashlib
import json
import math
import re
from pathlib import Path

from planner import InputError, compile_plan, finite, normalize_request, offsets, path_clear

PROFILE = 'swarmflow_atomic_v1'
PROTOCOL = '20261115-airborne5hz4'
TABLE = Path(__file__).resolve().parents[3]/'swarm/dataset_design/20261115_5hz/INSTRUCTIONS.jsonl'
LINES = {'column': 'column', 'lateral_line': 'line'}
SHAPES = {**LINES, 'v':'v', 'triangle':'triangle', 'grid':'grid', 'diamond':'diamond', 'circle':'circle'}
SHAPE_NAMES = {'column':'纵队','lateral_line':'横队','v':'V字','triangle':'三角',
               'grid':'正方点阵', 'diamond':'菱形', 'circle':'圆形'}
PILOT_SIZES = {'triangle': (3,), 'grid': (4, 9), 'diamond': (4, 8), 'circle': (7, 8, 9, 10)}
VERSION = 'swarmflow-pilot-serial-v1'
# Exact pilot schema/QA compatibility pin; do not accept new builds implicitly.
COLLECTOR = 74
LIMITS = {'standoff_m': (2,100), 'duration_s': (1,30), 'distance_m': (1,100), 'height_change_m': (1,30), 'spacing_m': (2.5,10), 'angle_deg':(15,90)}


def supported_templates(*, site=False):
    for row in map(json.loads, TABLE.read_text().splitlines()):
        task, fixed = row['task_id'], row['semantic_bindings']
        if (row['profile_id'],row['protocol_version']) != (PROFILE,PROTOCOL):
            continue
        if (row['type'] == 1 and task in ('M01','M02','M04','M05') or
            site and (row['type'] == 2 and task in ('E01','E02','E03') or row['type']==1 and task in ('M03','M06')) or
            row['type'] == 3 and (task == 'F01' or task == 'F02' and
                fixed['source_formation'] in LINES and fixed['target_formation'] in LINES and
                fixed['source_formation'] != fixed['target_formation'])):
            yield row


def catalog():
    items = []
    for row in supported_templates():
        fixed = row['semantic_bindings']
        ranges = {k:LIMITS[k] for k in row['unbound_parameters']}
        if row['task_id'] == 'F01':
            ranges['spacing_m'] = (3.5,10) if fixed['scale_action'] == 'expand' else (2.5,2.5)
        items.append({'template_id':row['template_id'],'task_id':row['task_id'],
                      'collection_type':'type'+str(row['type']),'instruction':row['instruction_en'],
                      'parameters':ranges,'formations':[fixed['source_formation']] if 'source_formation' in fixed else list(SHAPES if row['type']==1 else LINES),
                      'completion':row['completion_zh'],'target_formation':fixed.get('target_formation')})
    shapes = {k:{'name':SHAPE_NAMES[k],'slots':{n:offsets(v,n) for n in PILOT_SIZES.get(k,range(3,11))}}
              for k,v in SHAPES.items()}
    return {'profile_id':PROFILE,'protocol_version':PROTOCOL,'items':items,'formation_info':shapes}


def neighbor_edges(formation, n):
    if formation == 'grid':
        side = math.isqrt(n)
        return ([[i, i + 1] for i in range(n) if (i + 1) % side] +
                [[i, i + side] for i in range(n - side)])
    if formation in ('diamond', 'circle'):
        return [[i, (i + 1) % n] for i in range(n)]
    if formation == 'v' and n % 2:
        return [[0, 1], [0, 2]] + [[i - 2, i] for i in range(3, n)]
    return [[i, i + 1] for i in range(n - 1)]


def bind(raw, load_snapshot=None, *, legacy_site_preflight=False):
    s = raw.get('atomic_spec')
    keys = {'case_id','template_id','parameters','scene_id','drone_count','formation',
            'center_world_ned_m','heading_degrees'}
    if not isinstance(s, dict) or set(s)-{'spawn_ref','site_ref','size_regime'} != keys or not isinstance(s['case_id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', s['case_id']):
        raise InputError('atomic_spec 字段或 case_id 无效')
    # Registering a UE level for free flight does not extend this versioned protocol.
    if s['scene_id'] not in ('citysample', 'soulcity'):
        raise InputError('当前原子任务协议仅支持原有城市场景，野外场景请使用通用飞行指令')
    regime = s.get('size_regime','standard')
    sizes = {'standard':range(3,7), 'scale_test':range(7,11)}
    if not isinstance(regime,str) or regime not in sizes or type(s['drone_count']) is not int or s['drone_count'] not in sizes[regime]:
        raise InputError('常规采集使用 3–6 架；7–10 架须显式选择规模外测试')
    template = next((r for r in supported_templates(site='site_ref' in s) if r['template_id'] == s['template_id']), None)
    if not template:
        raise InputError('不在可执行目录中；type2、M03 和 M06 原子任务需要已保存的 UE 点位组')
    task = template['task_id']
    if 'selection_ref' in raw:
        raise InputError('type2 必须走 UE 选点；自动模板不能混用 selection_ref')
    if 'site_ref' in s:
        from scene_catalog import SCENES
        if not SCENES[s['scene_id']]['site_batch_supported']:
            raise InputError('该场景尚未接入点位自动批次')
        from site_collection import check_ref, site_ref, shape_names
        from manual_selection import SelectionStore
        ref = check_ref(s['site_ref'])
        store = load_snapshot or SelectionStore(Path(__file__).resolve().parents[1]).load_atomic_source
        site = store(ref)
        if ('spawn_ref' in s or site_ref(site)!=ref or s['formation'] not in shape_names(s['drone_count']) or
                any(s[k]!=site[k] for k in ('scene_id','center_world_ned_m','heading_degrees'))):
            raise InputError('点位组身份、出生质心、朝向或合法队形不匹配')
    if 'spawn_ref' in s:
        from selection_contract import normalize_ref
        if load_snapshot is None:
            from manual_selection import SelectionStore
            load_snapshot = SelectionStore(Path(__file__).resolve().parents[1]).load_snapshot
        try:
            saved = load_snapshot(normalize_ref(s['spawn_ref']))['request']
        except FileNotFoundError as exc:
            raise InputError('引用的出生点不存在，请刷新选点库') from exc
        initial = saved['initial_state']
        if (s['scene_id'] != saved['scene_id'] or s['center_world_ned_m'] != initial['center_world_ned_m']
                or s['heading_degrees'] != initial['heading_degrees']):
            raise InputError('任务场景、出生中心或朝向与已保存选点不一致')
    if (s['formation'] not in (LINES if template['type']==3 else SHAPES) or
            template['semantic_bindings'].get('formation',s['formation']) != s['formation']):
        raise InputError('该模板不支持此初始队形')
    if s['drone_count'] not in PILOT_SIZES.get(s['formation'], range(3, 11)):
        raise InputError('所选机数不在该原子任务队形的模板目录内')
    p, fixed = s['parameters'], template['semantic_bindings']
    if not isinstance(p, dict) or set(p) != set(template['unbound_parameters']):
        raise InputError('模板参数缺失或多余')
    for k,v in p.items():
        if template['type']==2 and k=='target':
            from site_landmark import target_label
            if v != target_label(site):
                raise InputError('目标标签与冻结点位不一致')
            continue
        if k not in LIMITS or type(v) not in (float,int):
            raise InputError('pilot 参数类型不正确')
        finite(v, k, *LIMITS[k])
    source = s['formation']
    target = fixed.get('target_formation', source)
    if task == 'F02' and (fixed['source_formation'] != source or target == source or target not in LINES):
        raise InputError('F02 需要匹配且不同的已登记源／目标队形')
    initial = {'mode':'airborne_formation', 'formation':SHAPES[source],
               'center_world_ned_m':s['center_world_ned_m'], 'heading_degrees':s['heading_degrees']}
    req = {'scene_id':s['scene_id'], 'drone_count':s['drone_count'], 'initial_state':initial,
           'instruction_class':'F', 'instruction':template['instruction_en'].format(**p),
           'collection_context':{'profile_id':PROFILE,'protocol_version':PROTOCOL,'task_id':task,'attempt_id':s['case_id']},
           'safety_confirmed':raw.get('safety_confirmed'), 'capture':{'obstacle_avoidance_enabled':True}}
    req = normalize_request(req)
    kind = 'type'+str(template['type'])
    if raw.get('collection_type', kind) != kind:
        raise InputError('collection_type 与绑定模板冲突')
    # The runner resubmits the normalized request. Never let extra caller fields override the binding.
    for k,v in raw.items():
        if k not in ('atomic_spec','collection_type') and (k not in req or req[k] != v):
            raise InputError('输入与原子模板绑定不一致：'+k)
    n = req['drone_count']
    old = [[r[k] for k in ('x','y','z')] for r in req['spawn_positions_ned_m']]
    landmark_contract = {}
    if template['type']==2:
        import site_landmark
        from site_collection import origin_key
        if s['case_id'] != site_landmark.case_id(origin_key(site),site,n,source,s['template_id'],p):
            raise InputError('地标任务指纹与目标或参数不匹配')
        phases, geometry = site_landmark.compile_route(req,site,task,fixed,p,legacy_preflight=legacy_site_preflight)
        landmark_contract = {'site_landmark':geometry}
        plan = {'coordinate_frame':'AirSim world-local NED','controller':'closed_loop_velocity',
                'initialization':{'mode':'airborne_formation','takeoff_required':False,'pre_task_reformation_required':False,
                                  'record_after_validation':True,'direction_reference':'initial_formation_heading_fixed'},
                'terminal_mode':'airborne_hold','warnings':[],'phases':phases}
    elif task in ('M03','M06'):
        from site_motion import compile_motion
        phases, motion = compile_motion(req,task,fixed,p)
        landmark_contract={'site_motion':motion}
        plan={'coordinate_frame':'AirSim world-local NED','controller':'closed_loop_velocity',
              'initialization':{'mode':'airborne_formation','takeoff_required':False,'pre_task_reformation_required':False,
                                'record_after_validation':True,'direction_reference':'initial_formation_heading_fixed'},
              'terminal_mode':'land' if task=='M06' else 'airborne_hold','phases':phases,
              'warnings':['需要本次 UE 逐机通道与实测终态证据']}
    elif task.startswith('F'):
        spacing = p['spacing_m']
        base = math.dist(old[0],old[1])
        if task == 'F01' and (spacing-base)*(1 if fixed['scale_action']=='expand' else -1) < .49:
            raise InputError('F01 目标间距与扩张／收缩方向不一致或变化太小')
        angle = math.radians(req['initial_state']['heading_degrees']); co,si = math.cos(angle),math.sin(angle)
        center = req['initial_state']['center_world_ned_m']
        shape = offsets(LINES[target],n)
        factor = spacing/math.dist(shape[0],shape[1])
        goals = [[center[0]+factor*(x*co-y*si),center[1]+factor*(x*si+y*co),center[2]] for x,y,_ in shape]
        path_clear(old, goals)
        targets = {r['vehicle_name']:g for r,g in zip(req['spawn_positions_ned_m'],goals)}
        plan = {'coordinate_frame':'AirSim world-local NED', 'controller':'closed_loop_velocity',
                'initialization':{'mode':'airborne_formation','takeoff_required':False,'pre_task_reformation_required':False,
                                  'record_after_validation':True,'direction_reference':'initial_formation_heading_fixed'},
                'terminal_mode':'airborne_hold', 'warnings':['pilot 几何；出生与全队过渡路径仍须场地复核'],
                'phases':[{'name':req['instruction'],'kind':'move','targets':targets,'hold_s':.5}]}
    else:
        commands = {'M01':lambda:f"悬停{p['duration_s']}秒", 'M02':lambda:'向'+
                    {'forward':'前','backward':'后','left':'左','right':'右'}[fixed['direction']]+f"移动{p['distance_m']}米",
                    'M04':lambda:f"上升{p['height_change_m']}米", 'M05':lambda:f"下降{p['height_change_m']}米"}
        if task not in commands:
            raise InputError('该任务尚未绑定执行器')
        formation_text = '保持'+SHAPE_NAMES[source]
        plan = compile_plan({**req, 'instruction':formation_text+'，'+commands[task]()})
    if 'site_ref' in s and (task=='M03' or s['template_id']=='SFAT-F01-expand'):
        landmark_contract['slot_progress_profile']='synchronized_smoothstep_v1'
    edges = neighbor_edges(target, n)
    # Multi-axis shapes need a versioned, ID-indexed body-frame template in
    # the episode so its geometry can be reconstructed without the compiler.
    topology = {}
    if target in ('grid', 'diamond', 'circle') or (target == 'v' and n % 2):
        topology['formation_template'] = {'id': f'{target}_n{n}_v1',
            'frame': 'initial_heading_forward_right_down_m', 'slot_offsets_m': offsets(SHAPES[target], n)}
    return {**plan, 'request':{**req,'atomic_spec':s}, 'task_id':task, 'collection_type':kind,
            'capture_workflow':'auto_collect', 'atomic_contract':{'version':VERSION,
                'template_sha256':hashlib.sha256(json.dumps(template,sort_keys=True).encode()).hexdigest(),
                'target_formation':SHAPES[target],
                'completion':template['completion_zh'], 'position_tol_m':.25,'speed_tol_mps':.2,
                **landmark_contract, **topology, 'neighbor_edges':edges, 'slot_order':[r['vehicle_name'] for r in req['spawn_positions_ned_m']]}}


class PilotAudit:
    """Observe the original world-frame slots, not obstacle-adjusted control targets."""
    def __init__(self, plan):
        self.plan = plan
        self.first = [[r[k] for k in ('x','y','z')] for r in plan['request']['spawn_positions_ned_m']]
        self.landmark = None
        self.motion = None
        if 'site_motion' in plan['atomic_contract']:
            from site_motion import MotionAudit
            self.motion = MotionAudit(plan)
        if 'site_landmark' in plan['atomic_contract']:
            from site_landmark_audit import LandmarkAudit
            self.landmark = LandmarkAudit(plan,self.first)
        self.valid = True
        self.since = self.last = None
        self.max_error = 0.
        self.furthest_scale_m = 0.
        self.samples = 0

    def observe(self, stamp, positions, speeds, phase_index=0, timestamps=None, tilts=None):
        if self.motion:
            return self.motion.observe(stamp,positions,speeds,phase_index,timestamps,tilts)
        if self.landmark:
            return self.landmark.observe(stamp,positions,speeds,phase_index,timestamps)
        c = self.plan['atomic_contract']
        task = self.plan['task_id']
        names = c['slot_order']
        pts = [positions[n] for n in names]
        goals = [self.plan['phases'][-1]['targets'][n] for n in names]
        center = lambda rows: [sum(col)/len(rows) for col in zip(*rows)]
        shift = [b-a for a,b in zip(center(self.first),center(pts))]
        if task == 'F02':
            # Inside the transition neither endpoint shape is required. Check each
            # stable slot along its own segment and the common stationary centroid.
            def residual(p,a,b):
                d = [y-x for x,y in zip(a,b)]
                t = max(0,min(1,sum((y-x)*z for x,y,z in zip(a,p,d))/(sum(z*z for z in d) or 1)))
                return math.dist(p,[x+t*z for x,z in zip(a,d)])
            err = max(math.hypot(*shift),*(residual(p,a,b) for p,a,b in zip(pts,self.first,goals)))
        elif task == 'F01':
            origin = center(self.first)
            span = math.dist(self.first[0],self.first[-1]); factor = math.dist(pts[0],pts[-1])/span
            reversal = 0.
            if self.plan['request']['atomic_spec'].get('site_ref'):
                # Compare progress in metres at the outermost slot, not a dimensionless scale tolerance.
                end = math.dist(goals[0],goals[-1])/span
                extent = max(math.dist(p,origin) for p in self.first)
                progress = (factor-1)*extent*(1 if end>1 else -1)
                reversal = self.furthest_scale_m-progress
                self.furthest_scale_m = max(self.furthest_scale_m,progress)
                factor = max(min(1,end),min(max(1,end),factor))
            err = max(math.dist(p,[o+(x-o)*factor for x,o in zip(a,origin)]) for p,a in zip(pts,self.first))
            err = max(err,reversal)
        else:
            # Translation must stay on its indicated segment; shifting all slots
            # sideways together is still a wrong demonstration.
            d = [b-a for a,b in zip(self.first[0],goals[0])]
            t = max(0,min(1,sum(x*y for x,y in zip(shift,d))/(sum(x*x for x in d) or 1)))
            err = max(math.dist(p,[x+t*y for x,y in zip(a,d)]) for p,a in zip(pts,self.first))
        tol = c['position_tol_m']
        self.max_error = max(self.max_error,err)
        self.valid &= (err <= tol and min(math.dist(a,b) for i,a in enumerate(pts) for b in pts[:i]) >= 1.8
                       and (self.last is None or 0 < stamp-self.last <= 50_000_000))
        at_goal = (all(math.dist(p,g)<=tol for p,g in zip(pts,goals)) and
                   all(speeds[n]<=c['speed_tol_mps'] for n in names) and
                   all(abs(math.dist(pts[i],pts[j])-math.dist(goals[i],goals[j])) <= tol for i,j in c['neighbor_edges']))
        self.since = (self.since if self.since is not None else stamp) if at_goal else None
        self.last = stamp
        self.samples += 1

    def report(self, final_landing=None):
        if self.motion:
            return self.motion.report(final_landing)
        if self.landmark:
            return self.landmark.report()
        held = (self.last-self.since)/1e9 if self.since is not None else 0.
        required = max(.25,self.plan['phases'][-1]['hold_s'])
        return {'task_id':self.plan['task_id'],'samples':self.samples,'max_path_error_m':self.max_error,
                'terminal_stable_s':held,'required_stable_s':required,'pass':self.valid and held >= required}
