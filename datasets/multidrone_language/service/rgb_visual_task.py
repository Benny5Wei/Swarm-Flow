"""Engineering pilot: observe a public static marker from existing viewpoints.

Not autonomous search/navigation, not the full six-task benchmark. An A pilot
holds each initial viewpoint; it has NO formation template and does not claim
adaptive layout optimization. F has explicitly named slots during observation.
Depth and target world coordinates are neither accepted nor required.
"""
import copy
import csv
import json
import math
from pathlib import Path

SCHEMA = 'rgb-static-observe-pilot-v1'


def number(value, label, low, high):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label} must be in [{low}, {high}]')
    return value


def validate_task(task, req):
    common = {'schema','target_id','takeoff_height_m','hold_s','max_sample_gap_s',
              'min_box_area_fraction','max_center_error_fraction','max_image_state_delta_ns',
              'max_fleet_timestamp_spread_ns','min_pair_separation_m'}
    required = common | ({'formation'} if req['instruction_class'] == 'F' else set())
    if not isinstance(task, dict) or set(task) != required or task.get('schema') != SCHEMA:
        raise ValueError('invalid RGB static observation pilot contract; A cannot contain formation fields')
    config = req['capture'].get('visual', {})
    if task['target_id'] != config.get('target_id') or type(task['target_id']) is not int:
        raise ValueError('task target must match the public RGB detector target ID')
    if config.get('sample_every_n_packets') != 1:
        raise ValueError('observation pilot requires every RGB packet; subsampling is not accepted')
    for k,lo,hi in [('takeoff_height_m',1,20),('hold_s',.2,20),('max_sample_gap_s',.02,.5),
                    ('min_box_area_fraction',.0001,.5),('max_center_error_fraction',0,.5),
                    ('min_pair_separation_m',2,20)]:
        number(task[k],k,lo,hi)
    for k in ('max_image_state_delta_ns','max_fleet_timestamp_spread_ns'):
        if type(task[k]) is not int or not 0 <= task[k] <= 500000000:
            raise ValueError('timestamp tolerance must be an explicit integer in 0..500000000 ns')
    if task['hold_s'] < task['max_sample_gap_s']:
        raise ValueError('hold duration must not be shorter than the maximum audit gap')
    names = [p['vehicle_name'] for p in req['spawn_positions_ned_m']]
    if req['instruction_class'] == 'F':
        f = task['formation']
        if (not isinstance(f,dict) or set(f) != {'frame','scope','deformation','offsets_m','max_error_m'} or
                f['frame'] != 'world_NED' or f['scope'] != 'observation_phase_only' or f['deformation'] != 'forbidden' or
                not isinstance(f['offsets_m'],dict) or set(f['offsets_m']) != set(names)):
            raise ValueError('F requires frozen world-NED named slots, observation scope and forbidden deformation')
        number(f['max_error_m'],'max_error_m',.01,.5)
        for point in f['offsets_m'].values():
            if not isinstance(point,list) or len(point) != 3:
                raise ValueError('F offsets must be xyz vectors')
            for v in point:number(v,'F offset',-30,30)
            if point[2] != 0:raise ValueError('pilot supports level observation slots only')
        if any(abs(sum(v[k] for v in f['offsets_m'].values())) > 1e-6 for k in range(3)):
            raise ValueError('F offsets must be centered')
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if math.dist(f['offsets_m'][a],f['offsets_m'][b]) < task['min_pair_separation_m'] + 2*f['max_error_m']:
                    raise ValueError('F slots do not provide the explicit pair-separation margin')
    return copy.deepcopy(task)


def task_instruction(task, category):
    text = (f"起飞至{task['takeoff_height_m']:g}米，在已有视角共同观察 ArUco 标记 ID {task['target_id']}，"
            f"连续{task['hold_s']:g}秒，每机目标框面积至少占图像{task['min_box_area_fraction']:g}，"
            f"目标中心距图像中心的归一化偏差不超过{task['max_center_error_fraction']:g}，最后安全降落。")
    if category == 'F':
        f=task['formation'];slots='；'.join(n+'='+','.join(f'{v:g}' for v in point) for n,point in sorted(f['offsets_m'].items()))
        text += f"观察期间保持具名槽位（世界NED米，{slots}），误差不超过{f['max_error_m']:g}米，禁止变形。"
    return text


def compile_observe_plan(req):
    # The language is a checked rendering of a structured public contract,
    # NOT an LLM parser. Do not silently ignore conflicting free-form text.
    from planner import compile_plan, path_clear
    task=req['visual_task']
    if req['instruction'] != task_instruction(task,req['instruction_class']):
        raise ValueError('visual_task 指令必须与结构化合同一致；请使用任务样例或 task_instruction 生成，不猜测自由文本')
    base=copy.deepcopy(req);base.pop('visual_task')
    base['instruction_class']='A'
    base['instruction']=f"起飞{task['takeoff_height_m']:g}米，悬停{task['hold_s']+.5:g}秒，最后落地。"
    plan=compile_plan(base)
    if req['instruction_class']=='F':
        takeoff=plan['phases'][0]['targets'];names=list(takeoff)
        center=[sum(takeoff[n][k] for n in names)/len(names) for k in range(3)]
        goals={n:[center[k]+task['formation']['offsets_m'][n][k] for k in range(3)] for n in names}
        path_clear([takeoff[n] for n in names],[goals[n] for n in names])
        plan['phases'].insert(1,{'name':'观察前具名槽位就位','kind':'move','targets':goals,'hold_s':0})
        for phase in plan['phases'][2:]:
            for n in names:
                phase['targets'][n][:2]=goals[n][:2]
    window=next(p for p in plan['phases'] if p['kind']=='hover')
    window.update(name=f"静态 RGB 观察标记 ID {task['target_id']}",rgb_observation_window=True)
    plan['request']=copy.deepcopy(req)
    plan['visual_task']={'schema':SCHEMA,'scope':'stationary_marker_observation_only',
                         'teacher':'named_slots_then_hold' if req['instruction_class']=='F' else 'hold_initial_viewpoints_no_formation_cost',
                         'reactive_visual_control':False,'research_ready':False}
    plan['warnings'].insert(0,'工程 pilot：目标须已布置且从现有视角可见；不自动放置目标、不搜索或接近目标。视觉证据不合格即任务失败；A 不代表已实现自适应布局。')
    return plan


def score_trace(trace, task, category, names):
    """Measured RGB predicates + state; no plan-success or teacher labels."""
    longest=0.;start=previous=None;failures=set();safety_failed=False;count=0
    for sample in trace:
        t=number(sample['t_s'],'audit time',0,1e12)
        if previous is not None and t <= previous:raise ValueError('non-increasing task audit time')
        if set(sample['vehicles']) != set(names):raise ValueError('incomplete task audit fleet')
        gap=previous is not None and t-previous > task['max_sample_gap_s'] + 1e-9
        bad=[]
        if gap:bad.append('AUDIT_GAP')
        if sample['image_state_delta_ns'] > task['max_image_state_delta_ns']:bad.append('IMAGE_STATE_SKEW')
        if sample['fleet_timestamp_spread_ns'] > task['max_fleet_timestamp_spread_ns']:bad.append('FLEET_TIME_SKEW')
        positions={}
        for n,item in sample['vehicles'].items():
            p=item['position_world_ned_m']
            if len(p)!=3 or any(not math.isfinite(v) for v in p):raise ValueError('invalid measured position')
            positions[n]=p
            if item.get('collision') is True:bad.append('COLLISION');safety_failed=True
            if item['status']!='detected' or item['marker_id']!=task['target_id']:bad.append('TARGET_MISSING_WRONG_OR_AMBIGUOUS')
            if number(item['area_fraction'],'area',0,1) < task['min_box_area_fraction']:bad.append('TARGET_TOO_SMALL')
            if number(item['center_error_fraction'],'center',0,1) > task['max_center_error_fraction']:bad.append('TARGET_OFF_CENTER')
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if math.dist(positions[a],positions[b]) < task['min_pair_separation_m']:
                    bad.append('SEPARATION');safety_failed=True
        if category=='F':
            center=[sum(positions[n][k] for n in names)/len(names) for k in range(3)]
            if any(math.dist([positions[n][k]-center[k] for k in range(3)],task['formation']['offsets_m'][n]) > task['formation']['max_error_m'] for n in names):bad.append('FORMATION_OR_ROLE')
        if bad:start=None;failures.update(bad)
        else:
            if start is None:start=t
            longest=max(longest,t-start)
        previous=t;count+=1
    success=bool(count and longest+1e-9>=task['hold_s'] and not safety_failed and
                 not (category=='F' and 'FORMATION_OR_ROLE' in failures))
    observed_violations = sorted(failures)
    if longest+1e-9 < task['hold_s']:failures.add('OBSERVATION_DURATION')
    if success:failures.clear()
    return {'schema':'rgb-observation-score-v1','task_success':success,'longest_valid_hold_s':longest,
            'samples':count,'failure_reasons':sorted(failures),'observed_violations':observed_violations,
            'formation_compliant': (bool(count and 'FORMATION_OR_ROLE' not in failures) if category=='F' else None),
            'research_accepted':False,'scope':'stationary_marker_observation_only'}


def full_flight_safety_pass(checks, req):
    """Require all mandatory collector gates; absence is not a passing result.

    These are recorded collector safety gates, not an independent reconstruction
    of full-flight safety. The RGB checker independently judges task evidence.
    """
    required = {'execution_completed', 'all_streams', 'landed_and_disarmed',
                'encoded_all_frames',
                'visual_shadow_healthy', 'rgb_visual_artifacts_valid'}
    if req['capture'].get('sampling_policy') == 'simulation_grid_5hz_v1' and req['capture'].get('rgb_hz') == 5:
        required |= {'rgb_5hz_schedule_complete', 'rgb_5hz_timestamps_valid',
                     'rgb_streams_synchronized', 'on_demand_rendering_verified'}
    elif req['capture'].get('min_fps') == 30 and 'rgb_hz' not in req['capture']:
        required |= {'native_fps_at_least_30', 'max_gap_within_30fps'}
    else:
        return False
    if req['capture'].get('obstacle_avoidance_enabled'):
        required |= {'safe_landing_verified', 'obstacle_avoidance_healthy', 'swarm_routes_completed'}
    return (isinstance(checks, dict) and required <= set(checks) and
            all(value is True for key, value in checks.items() if key != 'rgb_visual_task_success'))


def evaluate_episode(episode, req, plan, *, safety_pass, output_dir=None):
    """Separate re-detection from original RGB; never trust cached detection flags.

    Safety is the existing collector's full-flight gate, not inferred from RGB.
    No pilot is promoted to the frozen research catalog by this checker.
    """
    from visual_rgb import audit_rgb_artifacts, ArucoStaticMarkerDetector, sha256, write_json, _canonical_hash
    from visual_collection import ARUCO_SHA256
    from planner import compile_plan
    root=Path(episode);task=req['visual_task'];names=[p['vehicle_name'] for p in req['spawn_positions_ned_m']]
    session=json.loads((root/'config/visual/session.json').read_text())
    if sha256(Path(__file__)) != session['implementation_snapshots_sha256'].get('rgb_visual_task.py'):
        raise ValueError('RGB task checker differs from frozen collection snapshot')
    audit=audit_rgb_artifacts(root)
    if not audit['pass']:raise ValueError('RGB observation evidence failed artifact audit: '+str(audit['errors']))
    frozen_request_path=root/'config/visual/task-request.json'
    if (session.get('task_request_sha256') is None or
            sha256(frozen_request_path) != session['task_request_sha256'] or
            _canonical_hash(json.loads(frozen_request_path.read_text())) != _canonical_hash(req) or
            plan.get('request') != req):
        raise ValueError('task request/plan differs from the pre-flight frozen contract')
    if req['capture']['visual'] != session['config']:
        raise ValueError('task detector configuration differs from collection')
    expected=compile_plan(req)
    signature=lambda p:(p.get('kind'),p.get('hold_s'),p.get('rgb_observation_window',False))
    if [signature(p) for p in plan['phases']] != [signature(p) for p in expected['phases']]:
        raise ValueError('observation phase signature differs from the frozen task compiler')
    # Never execute a binary merely because an untrusted episode supplies its own
    # matching hash. Only the locally trusted pinned decoder is permitted here.
    binary=root/'config/visual/aruco_marker_detector'
    if sha256(binary) != ARUCO_SHA256:
        raise ValueError('task replay detector is not the trusted pinned binary')
    states={}
    with (root/'trajectory/all_drones.csv').open() as stream:
        for row in csv.DictReader(stream):
            key=(row['drone_id'],int(row['simulation_timestamp_ns']))
            if key in states:raise ValueError('duplicate state timestamp')
            states[key]=row
    windows={i for i,p in enumerate(plan['phases']) if p.get('rgb_observation_window')}
    detector=ArucoStaticMarkerDetector(root/'config/visual/aruco_marker_detector',target_id=task['target_id'])
    from PIL import Image
    import numpy as np
    trace=[]
    zero_stamp=None
    for path in sorted((root/'policy/rgb').glob('*/packet.json')):
        packet=json.loads(path.read_text());vehicles={};rows={}
        for n,item in packet['vehicles'].items():
            key=(n,item['state_timestamp_ns'])
            if key not in states:raise ValueError('RGB has no exact timestamp-linked flight state')
            rows[n]=states[key]
        if not all(int(rows[n]['phase']) in windows for n in names):continue
        for n,item in packet['vehicles'].items():
            with Image.open(path.parent/item['rgb_path']) as image:
                w,h=image.size;detections=detector.detect(np.array(image),req['instruction'])
            detections=[d for d in detections if d['confidence']>=req['capture']['visual']['min_confidence']]
            unique=len(detections)==1
            box=detections[0]['bbox_xyxy'] if unique else [0,0,0,0]
            if unique and not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError('invalid re-detected bbox')
            vehicles[n]={'position_world_ned_m':[float(rows[n][k]) for k in ('x_ned_m','y_ned_m','z_ned_m')],
                         'status':'detected' if unique else ('not_found' if not detections else 'ambiguous'),
                         'marker_id':detections[0]['marker_id'] if unique else None,
                         'area_fraction':(box[2]-box[0])*(box[3]-box[1])/(w*h),
                         'center_error_fraction':max(abs((box[0]+box[2])/(2*w)-.5),abs((box[1]+box[3])/(2*h)-.5)) if unique else 1.}
        stamps=[int(rows[n]['simulation_timestamp_ns']) for n in names]
        if zero_stamp is None:zero_stamp=min(stamps)
        trace.append({'t_s':(max(stamps)-zero_stamp)/1e9,'vehicles':vehicles,
                      'image_state_delta_ns':packet['max_image_state_delta_ns'],
                      'fleet_timestamp_spread_ns':packet['image_timestamp_spread_ns']})
    score=score_trace(trace,task,req['instruction_class'],names)
    score.update(full_flight_safety_and_collection_pass=safety_pass,
                 checker='independent_rgb_redetection_and_timestamp_join_not_cached_detection_flags',
                 task_contract=copy.deepcopy(task),trajectory_sha256=sha256(root/'trajectory/all_drones.csv'))
    score['task_success']=score['task_success'] and safety_pass is True
    if safety_pass is not True:score['failure_reasons'].append('FULL_FLIGHT_OR_COLLECTION_GATE')
    output=Path(output_dir) if output_dir is not None else root/'evaluation'
    write_json(output/'rgb-observation-trace.json',trace)
    write_json(output/'rgb-visual-task.json',score)
    return score
