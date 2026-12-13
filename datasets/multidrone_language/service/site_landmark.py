"""Deterministic CitySample landmark-relative tasks. No RPCs, perception model or flight here."""
import itertools
import math

from english_landmark_instruction import SELECTED_SURFACE, normalize_landmark_name
from planner import InputError, path_clear
from selection_contract import digest, vector

TASKS = ('E01', 'E02', 'E03')
VERSION = 'site-landmark-relative-v1'
STANDOFF, RETREAT = 8, 3
MARGIN = 2.
MAX_ROUTE = 100.
BOUNDS_SCHEMA = 'selected-static-body-aabb-v1'
E01_CLEARANCE = 'citysample-e01-contact-not-point-distance-v1'
NO_PREFLIGHT_POLICY = 'site-e-no-preflight-v1'
NO_PREFLIGHT_COLLECTOR = 74


def e01_contact_policy(plan):
    # A compiled CitySample site contract, not a user-settable global switch.
    req = plan.get('request', {})
    c = plan.get('atomic_contract', {}).get('site_landmark', {})
    return (req.get('scene_id') == 'citysample' and bool(req.get('atomic_spec', {}).get('site_ref'))
            and plan.get('task_id') == c.get('task_id') == 'E01'
            and c.get('clearance_policy') == E01_CLEARANCE)


def target_label(site):
    name = normalize_landmark_name(site['target'].get('name_en', SELECTED_SURFACE))
    return 'the ' + name if not name.lower().startswith('the ') else name


def case_id(origin, site, n, shape, template_id, parameters):
    hit = site['target']['hit_record']
    identity = [hit['component_path'],hit['hit_item']]
    if template_id.startswith('SFAT-E03-'):
        b = site['target'].get('instance_bounds')
        b = b if isinstance(b,dict) else {}
        identity.extend(b.get(k) for k in ('min_world_ned_m','max_world_ned_m'))
    else:
        identity.append(hit['impact_world_ned_m'])
    return 'SG_'+digest([origin, VERSION, n, shape, template_id, identity,
                         {k:v for k,v in parameters.items() if k != 'target'}])[:24]


def same_instance(a, b):
    return (a.get('component_path') == b['component_path'] and type(a.get('hit_item')) is int
            and a['hit_item'] == b['hit_item'])


def landmarks(site):
    target = site['target']; hit = target['hit_record']
    # Greedy farthest-point sampling, seeded at the click. Use only distinct,
    # measured hits on this instance, never invented corners of the surface.
    samples = target.get('surface_samples')
    if not isinstance(samples,list): raise InputError('所选地标缺少同一实例的表面测量记录')
    pool = {tuple(vector(r.get('impact_world_ned_m'), '地标表面测量')) for r in samples
            if isinstance(r,dict) and r.get('blocking_hit') is True and not r.get('start_penetrating') and same_instance(r,hit)}
    if len(pool) < 9:
        raise InputError('所选地标缺少同一实例的九个不同表面测量点')
    p = hit['impact_world_ned_m']; points = [min(pool, key=lambda q:(math.dist(q,p),q))]
    while len(points) < 9:
        pool.discard(points[-1]); points.append(max(pool, key=lambda q:(min(math.dist(q,v) for v in points),q)))
    return [list(q) for q in points]


def body_bounds(target):
    b = target.get('instance_bounds') or {}; hit = target['hit_record']
    if not isinstance(b,dict) or b.get('schema') != BOUNDS_SCHEMA or not same_instance(b,hit):
        raise InputError('E03 需要所选静态实例的完整碰撞体边界；不能使用局部表面或整座 Actor 包围盒')
    lo, hi = (vector(b.get(k), '目标实例边界') for k in ('min_world_ned_m','max_world_ned_m'))
    if any(y <= x or not x-.05 <= p <= y+.05 for x,y,p in zip(lo,hi,hit['impact_world_ned_m'])):
        raise InputError('所选实例的碰撞体边界无效或不包含命中点')
    return b, list(itertools.product(*zip(lo,hi)))


def dot(a, b):
    return sum(x*y for x,y in zip(a,b))


def sub(a, b):
    return [x-y for x,y in zip(a,b)]


def centroid(points):
    return [sum(c)/len(c) for c in zip(*points)]


def pass_height_shift(slots, bounds, support_z, clearance):
    """Common NED translation through the selected landmark's height band."""
    top = bounds['min_world_ned_m'][2]
    bottom = bounds['max_world_ned_m'][2]
    if support_z is not None:
        bottom = min(bottom, support_z - clearance)
    lo = max(top - p[2] for p in slots)
    hi = min(bottom - p[2] for p in slots)
    if lo <= 0 <= hi:
        return 0.  # Keep the original level pass, including its compiled manifest.
    if lo >= hi:
        raise InputError('E03 地标高度与全队支撑面净空没有可用的通过高度区间')
    # Aim inside the band, not exactly at the top/bottom; use the midpoint for thin signs.
    inset = min(.25, (hi-lo)/2)
    return lo+inset if lo > 0 else hi-inset


def compile_route(req, site, task, fixed, params, *, legacy_preflight=False):
    from airborne_start import POLICY

    target = site['target']; hit = target['hit_record']; point = hit['impact_world_ned_m']
    center = site['center_world_ned_m']; names = [r['vehicle_name'] for r in req['spawn_positions_ned_m']]
    slots = [[r[k] for k in ('x','y','z')] for r in req['spawn_positions_ned_m']]
    try:
        surface_points = landmarks(site)
    except ValueError:
        if legacy_preflight:
            raise
        surface_points = []
    c = {'version':VERSION, 'task_id':task, 'reference_hit':{k:hit[k] for k in
         ('component_path','hit_item','impact_world_ned_m','trace_start_world_ned_m','trace_end_world_ned_m')},
         'surface_points':surface_points, 'distance_metric':'euclidean_world_ned_m'}
    delta = sub(point,center); distance = math.hypot(*delta)
    if legacy_preflight and not 1. <= distance <= 200.:
        raise InputError('地标与出生质心距离不在点位模式的 1–200 m 范围内')
    contact_policy = task == 'E01' and site['scene_id'] == 'citysample'
    if contact_policy:
        c['clearance_policy'] = E01_CLEARANCE
    shifts = []  # Cumulative translations; do not rotate or reassign slots.
    if task in ('E01','E02'):
        length = distance - params['standoff_m'] if task == 'E01' else -params['distance_m']
        if task == 'E01' and (length <= 0. or legacy_preflight and length < 1.):
            raise InputError('出生质心已在停止距离带内，无法执行指定接近动作')
        if distance == 0.:
            raise InputError('地标与出生质心重合，无法计算径向航向')
        shift = [v*length/distance for v in delta]; shifts.append(shift)
        c.update(initial_distance_m=distance, radial_sign=-1 if task=='E01' else 1,
                 terminal_distance_m=params['standoff_m'] if task=='E01' else distance+params['distance_m'])
        if legacy_preflight and not contact_policy:
            for start in slots:
                t = max(0.,min(1.,dot(sub(point,start),shift)/dot(shift,shift)))
                if math.dist(point,[a+t*b for a,b in zip(start,shift)]) < 1.25:
                    raise InputError('逐机航段离选中表面不足 1.25 m')
    else:
        b,corners = body_bounds(target); angle = math.radians(site['heading_degrees'])
        f = [math.cos(angle),math.sin(angle),0.]; r = [-f[1],f[0],0.]
        # Project relative to spawn, not global left or the click's surface normal.
        forward = [dot(sub(p,center),f) for p in corners]; right = [dot(sub(p,center),r) for p in corners]
        sf = [dot(sub(p,center),f) for p in slots]; sr = [dot(sub(p,center),r) for p in slots]
        near,far = min(forward), max(forward); side = fixed['left_or_right']; sign = 1 if side=='right' else -1
        edge = max(right) if sign==1 else min(right)
        if legacy_preflight and max(sf) > near-MARGIN:
            raise InputError('E03 需全队从目标前方起步，留出对齐通道')
        lateral = sign*max(sign*(edge-v)+MARGIN for v in sr)
        advance = max(MARGIN, far+MARGIN-min(sf)) if not legacy_preflight else far+MARGIN-min(sf)
        align = [v*lateral for v in r]
        support_z = site['support_hit']['impact_world_ned_m'][2] if legacy_preflight else None
        dz = pass_height_shift(slots, b, support_z,
                               POLICY['minimum_surface_clearance_m'])
        if dz:
            # Align sideways and vertically before the pass leg.
            align[2] = dz
            c['height_alignment'] = {'policy':'before_pass_v1','shift_ned_z_m':dz,
                                     'pass_center_world_ned_z_m':center[2]+dz}
        if dz or abs(lateral) > .01:
            shifts.append(align)
        shifts.append([a+v*advance for a,v in zip(align,f)])
        c.update(instance_bounds=b, forward=f, right=r, center=center, near=near, far=far, side=side,
                 side_sign=sign, side_edge=edge, clearance_m=1., max_pass_clearance_m=MARGIN+max(sr)-min(sr)+.25)
    prev = slots; phases = []; total = 0.
    for shift in shifts:
        goals = [[a+b for a,b in zip(s,shift)] for s in slots]
        if legacy_preflight:
            if not contact_policy and any(site['support_hit']['impact_world_ned_m'][2]-p[2]<POLICY['minimum_surface_clearance_m'] for p in goals):
                raise InputError('Type 02 航段终点低于所选出生支撑面的 2 m 净空，不自动改高度')
            total += math.dist(prev[0],goals[0]); path_clear(prev,goals); prev=goals
        phases.append({'kind':'move','name':req['instruction'],'targets':dict(zip(names,goals)), 'hold_s':.5})
    if legacy_preflight and total > MAX_ROUTE:
        raise InputError('Type 02 整条路线超出 100 m 点位核验范围，不截短任务')
    return phases, c
