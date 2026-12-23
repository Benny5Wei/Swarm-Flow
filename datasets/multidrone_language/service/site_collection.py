"""One immutable UE site, many independent joint episodes. No flight or model clients."""
import copy
import json
import math
import re
from collections import Counter
from pathlib import Path

from english_landmark_instruction import normalize_landmark_name
from scene_catalog import require_site_scene
from selection_contract import digest, trace, validate_snapshot, vector

SCHEMA = 'swarmflow-site-v1'
MF_CASE_RULES = 'site-atomic-pilot-v1'  # Immutable historical M/F dedup namespace.
RULES = 'site-atomic-pilot-v5'
SITE_GATE = 'site-paused-ue-corridors-v1'
SITE_COLLECTOR = 74  # Exact pin for the site-specific QA contract.
TYPE2_SUPPLEMENT = 'type2_supplement'
TYPE2_SUPPLEMENT_MAX = 40
TYPE2_RECOVERY = 'type2_failed_or_newly_eligible_v1'
MOTION_SUPPLEMENT = 'motion_supplement'
REMAINING = 'unsubmitted_remaining'
E03_HEIGHT = 'e03_height_supplement'
E03_TEMPLATES = ('SFAT-E03-left','SFAT-E03-right')
E03_PER_SIDE = 3
E03_LIMIT = len(E03_TEMPLATES)*E03_PER_SIDE


def from_snapshot(snapshot):
    """Offline preview from an authentic legacy record; never reuse its route/slots."""
    saved = validate_snapshot(snapshot)
    e = saved['ue_evidence']
    return make_site(e, saved['id'], saved['revision'])


def make_site(e, source, revision):
    scene = require_site_scene(e.get('scene_id'))
    if not re.fullmatch(r'SEL_[0-9a-f]{16}', source) or type(revision) is not int or revision < 1:
        raise ValueError('点位组来源无效')
    s, target, frame = e['spawn'], e['landmark'], e['coordinate_frame']
    center = vector(s['center_world_ned_m'], '出生质心')
    heading = s['heading_degrees']
    if type(heading) not in (float, int) or not math.isfinite(heading) or not -180 <= heading <= 180:
        raise ValueError('出生朝向无效')
    support = trace(s['support_hit'], '出生支撑面')
    p = support['impact_world_ned_m']
    if math.dist(center[:2], p[:2]) > .05 or not 2 <= p[2]-center[2] <= 30:
        raise ValueError('质心不在登记支撑面正上方 2–30 米')
    anchor = trace(target['hit_record'], '所选地标')
    target = {**copy.deepcopy(target), 'hit_record':anchor}
    if 'name_en' in target:
        target['name_en'] = normalize_landmark_name(target['name_en'])
    scale = frame.get('world_to_meters')
    if (type(scale) not in (int,float) or not math.isfinite(scale) or scale <= 0 or
            any(not isinstance(frame.get(k),list) or len(frame[k])!=3 or
                any(type(x) not in (int,float) or not math.isfinite(x) for x in frame[k])
                for k in ('origin_ue_cm','world_origin_location_ue'))):
        raise ValueError('缺少 UE 坐标标定')
    value = {'schema':SCHEMA, 'id':'SITE_'+digest([source,revision])[:16], 'revision':revision,
             'source_session_id':source, 'scene_id':scene['id'], 'coordinate_frame':copy.deepcopy(frame),
             'center_world_ned_m':center, 'heading_degrees':float(heading), 'support_hit':support,
             'target':target,
             'scene_population':copy.deepcopy(e['preflight'].get('scene_population')),
             'flight_verified':False}
    if scene.get('binding_error') or ('map_asset' in e and e['map_asset'] != scene['map']):
        raise ValueError('实测 UE 关卡与点位场景不匹配')
    # Preserve the original City Sample snapshot schema accepted on render nodes.
    if scene['id'] != 'citysample':
        if not e.get('map_asset'):
            raise ValueError('缺少实测 UE 关卡')
        value['map_asset'] = e['map_asset']
    return {**value,'sha256':digest(value)}


SKILLS = ('M01','M02','M03','M04','M05','M06','E01','E02','E03','F01','F02')
NOT_OPEN = {}


def validate_attempt_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('尝试次数请留空以采集全部可用组合，或填写正整数')


def options(regime='standard', limit=None):
    if regime not in ('standard','scale_test'):
        raise ValueError('点位组用途须为 standard 或 scale_test')
    validate_attempt_limit(limit)
    return {'size_regime':regime, 'limit':limit}


def supplement_options(parent, limit, scope=TYPE2_SUPPLEMENT):
    if not isinstance(parent,str) or not re.fullmatch(r'BATCH_[0-9a-f]{16}',parent):
        raise ValueError('补采需要原受管批次 ID')
    if scope not in (TYPE2_SUPPLEMENT,TYPE2_RECOVERY,MOTION_SUPPLEMENT,REMAINING,E03_HEIGHT):raise ValueError('未知补采类型')
    if scope==REMAINING and limit is not None:raise ValueError('只能提交原冻结清单的全部未开始项')
    validate_attempt_limit(limit)
    if scope==E03_HEIGHT and limit!=E03_LIMIT:raise ValueError('E03 高度补采只允许左右各三条')
    if scope in (TYPE2_SUPPLEMENT,TYPE2_RECOVERY) and (limit is None or limit > TYPE2_SUPPLEMENT_MAX):
        raise ValueError(f'Type 02 专项补采上限须为 1–{TYPE2_SUPPLEMENT_MAX} 的整数')
    return {'scope':scope, 'parent_batch_id':parent, 'limit':limit}


def e03_preview_hash(parent, parent_sha, completed, completed_sha, items):
    return digest([E03_HEIGHT,parent,parent_sha,completed,completed_sha,items])


def site_ref(site):
    return {k:site[k] for k in ('id','revision','sha256')}


def check_ref(ref):
    if (not isinstance(ref,dict) or set(ref)!= {'id','revision','sha256'} or
            not isinstance(ref['id'],str) or not re.fullmatch(r'SITE_[0-9a-f]{16}',ref['id']) or
            type(ref['revision']) is not int or ref['revision']<1 or not isinstance(ref['sha256'],str) or
            not re.fullmatch('[0-9a-f]{64}',ref['sha256'])):
        raise ValueError('点位组引用无效')
    return ref


def shape_names(n):
    return ('column','lateral_line') + tuple(k for k, sizes in (
        ('v',(3,5,7,9)), ('grid',(4,9)), ('diamond',(4,8)), ('circle',(7,8,9,10))) if n in sizes)


def coverage_axes(task, spec):
    # String keys survive persistence and reloading without changing ranking.
    return {'task':task, 'size':str(spec['drone_count']), 'formation':spec['formation'], 'template':spec['template_id']}


def coverage_counts(snapshot=None):
    return {k:Counter((snapshot or {}).get(k,{})) for k in ('task','size','formation','template')}


def origin_key(site):
    return {k:site[k] for k in ('scene_id','coordinate_frame','center_world_ned_m','heading_degrees')}


def site_plan(site, *, size_regime='standard', limit=None, seen=(), coverage=None, type2_parent=None, motion_parent=None):
    """Freeze an ordered list before authorizing; no environment, HTTP, RNG or state writes."""
    if not require_site_scene(site['scene_id'])['site_batch_supported']:
        raise ValueError('该场景支持保存点位组，尚未接入点位自动批次')
    import atomic_pilot as pilot
    from site_motion import DEFAULT_ANGLE, GAP_TEMPLATES
    if type2_parent is not None and motion_parent is not None:raise ValueError('不能混用补采范围')
    if type2_parent is not None and limit is None:
        limit = TYPE2_SUPPLEMENT_MAX
    opts = options(size_regime, limit)
    if type2_parent is not None:
        opts.update(supplement_options(type2_parent, limit))
    if motion_parent is not None:
        opts.update(supplement_options(motion_parent, limit, MOTION_SUPPLEMENT))
    counts = coverage_counts(coverage)
    rows, skipped, theoretical = [], [], Counter()
    seen = set(seen)
    import site_landmark as landmark
    origin = origin_key(site)
    templates = list(pilot.supported_templates(site=True))
    skills = SKILLS if type2_parent is None else landmark.TASKS
    if type2_parent is not None:
        templates = [r for r in templates if r['type']==2 and r['task_id'] in skills]
    elif motion_parent is not None:
        skills=('M03','M06','F01')
        templates=[r for r in templates if r['template_id'] in GAP_TEMPLATES]
    sizes = range(3,7) if size_regime=='standard' else range(7,11)
    for n in sizes:
        shapes = shape_names(n)
        for shape in shapes:
            for skill, variants in zip(SKILLS,(1,4,2,1,1,1,1,1,2,2,len(shapes)-1)):
                if skill in skills:
                    theoretical[skill] += 1 if motion_parent is not None and skill=='F01' else variants
            for row in templates:
                skill, fixed = row['task_id'], row['semantic_bindings']
                if skill.startswith('F') and (shape not in pilot.LINES or fixed.get('source_formation',shape)!=shape):
                    continue
                if row['type']==2 and fixed.get('formation',shape)!=shape:
                    continue
                defaults = dict(duration_s=2, distance_m=3, height_change_m=1,angle_deg=DEFAULT_ANGLE,
                    spacing_m=4 if fixed.get('scale_action')=='expand' else 2.5 if fixed.get('scale_action')=='contract' else 3)
                label_error = None
                if row['type']==2:
                    try:
                        label = landmark.target_label(site)
                    except ValueError as exc:
                        label_error, label = str(exc), None
                    defaults.update(standoff_m=landmark.STANDOFF, distance_m=landmark.RETREAT, target=label)
                params = {k:defaults[k] for k in row['unbound_parameters']}
                key = (landmark.case_id(origin,site,n,shape,row['template_id'],params) if row['type']==2 else
                       'SG_'+digest([origin, MF_CASE_RULES, n, shape, row['template_id'],params])[:24])
                spec = dict(case_id=key, template_id=row['template_id'], parameters=params,
                    scene_id=site['scene_id'], formation=shape, drone_count=n, size_regime=size_regime,
                    center_world_ned_m=site['center_world_ned_m'],heading_degrees=site['heading_degrees'],site_ref=site_ref(site))
                reason = '同初态同任务已提交或结果未确认' if key in seen else label_error
                if not reason:
                    try:
                        plan = pilot.bind({'atomic_spec':spec,'safety_confirmed':True}, lambda ref:site)
                        goals = plan['phases'][0]['targets']
                        if row['type']!=2 and any(math.dist([p[k] for k in ('x','y','z')],goals[p['vehicle_name']])>12.
                               for p in plan['request']['spawn_positions_ned_m']):
                            reason = '超过现有逐机 12m 实时扫掠能力，未验证'
                    except ValueError as exc:
                        if row['type']!=2 and not isinstance(exc,pilot.InputError): raise
                        reason = str(exc)
                if reason:
                    skipped.append({'case_id':key,'task_id':skill,'spec':spec,'reason':reason})
                else:
                    rows.append((skill,spec))
    eligible = Counter(t for t,s in rows)
    local = coverage_counts()
    selected = []
    mixed = type2_parent is None and motion_parent is None
    type2_selected = 0
    while rows and (limit is None or len(selected) < limit):
        def rank(item):
            t,s = item
            balance = tuple(v for k,key in coverage_axes(t,s).items() for v in (local[k][key],counts[k][key]))
            # Alternate E with M/F; fall back to the available pool when one runs out.
            prefer_e = 2 * type2_selected <= len(selected)
            mismatch = mixed and (t.startswith('E') != prefer_e)
            return (mismatch,*balance,SKILLS.index(t),s['drone_count'],s['template_id'],s['formation'])
        item = min(rows,key=rank)
        rows.remove(item)
        t,s = item
        selected.append(s)
        type2_selected += t.startswith('E')
        for k,key in coverage_axes(t,s).items():
            local[k][key]+=1
    considered = eligible + Counter(x['task_id'] for x in skipped)
    return {'rule_version':RULES, 'site_ref':site_ref(site), **opts, 'split':'unassigned',
            'site_inputs':{k:site[k] for k in ('scene_id','center_world_ned_m','heading_degrees','target')},
            'preview_sha256':digest([RULES,digest(templates),site_ref(site),opts,selected]),
            'coverage_basis':'retained_nonmock_site_qa_pass_same_size_regime', 'coverage_snapshot':{k:dict(v) for k,v in counts.items()},
            'theoretical':dict(theoretical),'unavailable_counts':{t:theoretical[t]-considered[t] for t in skills},
            'type2_limit':'E01/E02/E03 不做飞行前净空和视野预检；E03 规划使用所选实例边界',
            'not_open':dict(NOT_OPEN) if type2_parent is None else {}, 'type3_limit':'F01 仅横/纵队；F02 仅横纵互换',
            'type_counts':{kind:sum(s['template_id'].startswith(prefix) for s in selected)
                           for kind,prefix in [('type1','SFAT-M'),('type2','SFAT-E'),('type3','SFAT-F')]},
            'eligible':dict(eligible), 'skipped':skipped, 'budget_deferred':len(rows),'specs':selected,
            'flight_verified':False}


def freeze_native(e, session):
    """Accept evidence from the owned native picker only; no fake approach or fleet."""
    pre = e.get('preflight') or {}
    if (session.get('mode')!='site_auto' or e.get('mode')!='site_auto' or e.get('state')!='ready' or
            e.get('session_id')!=session['id'] or e.get('scene_id')!=session['scene_id'] or
            pre.get('schema')!='site-anchor-check-v1' or pre.get('pass') is not True or
            pre.get('streaming_complete') is not True or pre.get('flight_verified') is not False or
            e.get('approach') is not None or {'formation','drone_count'} & (e.get('spawn') or {}).keys()):
        raise ValueError('需要本次 UE 点位模式的两个已复核锚点，不接受编队或到达点')
    return _freeze_evidence(e, session['id'], session['site_options'])


def verify_imported_site(site):
    """Recheck the stored anchors, calibration, inventory and derived identity on the render node."""
    validate_site(site)
    evidence = {
        'revision': site['revision'], 'scene_id': site['scene_id'], 'coordinate_frame': site['coordinate_frame'],
        **({'map_asset':site['map_asset']} if 'map_asset' in site else {}),
        'spawn': {k: site[k] for k in ('center_world_ned_m', 'heading_degrees', 'support_hit')},
        'landmark': site['target'],
        'preflight': {k: site[k] for k in ('identity_checks', 'scene_population')},
    }
    if _freeze_evidence(evidence, site['source_session_id'], site['options']) != site:
        raise ValueError('导入点位组与原始选点证据不一致')


def _freeze_evidence(e, source, opts):
    from ambient_population import validate_inventory
    pre = e['preflight']
    for k in ('spawn','landmark'):
        check = pre.get('identity_checks',{}).get(k,{})
        raw = e[k]['support_hit' if k=='spawn' else 'hit_record']
        actual = trace(check.get('observed'),k)
        original = trace(check.get('original'),k)
        support_refresh = (k=='spawn' and check.get('support_remeasured') is True and
                           check.get('reason')=='fastgeo_support_remeasured')
        if (check.get('pass') is not True or actual['component_path']!=original['component_path'] or
                (actual['hit_item']!=original['hit_item'] and not support_refresh) or
                math.dist(actual['impact_world_ned_m'],original['impact_world_ned_m'])>.05 or
                original['component_path']!=raw['component_path'] or
                original['hit_item']!=raw['hit_item'] or original['impact_world_ned_m']!=raw['impact_world_ned_m']):
            raise ValueError(f'{k} 与复核的静态实例不匹配')
        if k=='spawn':
            normals = [vector(hit.get('impact_normal_world_ned'),'出生支撑面法向') for hit in (original,actual)]
            if any(n[2]>-.9 for n in normals) or math.dist(*normals)>.01:
                raise ValueError('出生支撑面法向已改变或不水平')
    site = make_site(e,source,e['revision'])
    population = site['scene_population']
    if site['scene_id'] == 'citysample':
        validate_inventory(population)
        frame = site['coordinate_frame']; scale = frame['world_to_meters']
        center_ue = [o+s*scale*c for o,s,c in zip(frame['origin_ue_cm'],(1,1,-1),site['center_world_ned_m'])]
        if abs(population['radius_ue_cm']-100*scale)>.05 or math.dist(center_ue,population['center_ue_cm'])>1:
            raise ValueError('人车核查区域不对应所选出生质心与 100 米半径')
    elif population is not None:
        raise ValueError('非 City Sample 点位不能使用 City Sample 人车证据')
    value = {k:v for k,v in site.items() if k!='sha256'}
    value['identity_checks'] = copy.deepcopy(pre['identity_checks'])
    value['options'] = options(opts['size_regime'],opts['limit'])
    return {**value,'sha256':digest(value)}


def validate_site(value):
    if (value.get('schema')!=SCHEMA or digest({k:v for k,v in value.items() if k!='sha256'})!=value.get('sha256')):
        raise ValueError('点位组快照不一致')
    check_ref(site_ref(value))
    return value


class SiteStore:
    def __init__(self, root):
        self.root = Path(root)/'system/console/sites'

    def read(self, ident):
        if not isinstance(ident,str) or not re.fullmatch(r'SITE_[0-9a-f]{16}',ident):
            raise ValueError('点位组 ID 无效')
        value = json.loads((self.root/(ident+'.json')).read_text())
        if value.get('id')!=ident:
            raise ValueError('点位组快照身份不一致')
        return validate_site(value)

    def load(self, ref):
        site = self.read(check_ref(ref)['id'])
        if site_ref(site)!=ref:
            raise ValueError('点位组版本已改变')
        return site

    def save(self, e, session):
        from manual_selection import write_json
        site = freeze_native(e,session)
        path = self.root/(site['id']+'.json')
        if path.exists():
            return self.load(site_ref(site))
        write_json(path,site)  # Called under the application's exclusive lock.
        return site
