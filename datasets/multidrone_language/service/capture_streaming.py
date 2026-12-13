"""Explicit, bounded World Partition activation for selected collection routes."""
import json
import math
from pathlib import Path
import time
import uuid


def region(plan):
    points = [[p[k] for k in ('x','y','z')] for p in plan['request']['spawn_positions_ned_m']]
    points += [p for phase in plan['phases'] for p in phase['targets'].values()]
    r = plan.get('instruction_resolution',{})
    if r.get('native_surface_registration'):
        points.append(r['native_surface_registration']['impact_world_ned_m'])
    landmark = plan.get('atomic_contract',{}).get('site_landmark')
    if landmark:
        points += [landmark['reference_hit']['impact_world_ned_m'], *landmark['surface_points']]
    if not points or any(len(p)!=3 or not all(math.isfinite(x) for x in p) for p in points):
        raise ValueError('采集区域缺少有效任务坐标')
    center = [(min(p[k] for p in points)+max(p[k] for p in points))/2 for k in range(3)]
    # Cover all authored slots and a bounded detour/climb envelope, not only
    # the player camera. This does not certify the loaded geometry as safe.
    radius = max(math.dist(p,center) for p in points)+60.
    if radius>400.:
        raise ValueError('采集任务区域超出400米流式加载范围')
    return {'center_world_ned_m':center,'radius_m':radius}


def atomic_region(root, req):
    """Keep nearby actions at one registered origin in the same loaded game cells."""
    spec = req.get('atomic_spec', {})
    if req.get('scene_id') != 'citysample' or not (spec.get('spawn_ref') or spec.get('site_ref')):
        return None
    from atomic_pilot import bind
    from manual_selection import SelectionStore
    plan = bind(req, SelectionStore(root).load_atomic_source)
    center = plan['request']['initial_state']['center_world_ned_m']
    bounds = region(plan)
    radius = 25. * math.ceil((math.dist(center, bounds['center_world_ned_m']) + bounds['radius_m']) / 25.)
    if 'site_ref' in spec:
        # A short hold can have a 75 m action region. It must still load the entire
        # 100 m parked-population reference region used for replay parity.
        radius = max(radius,100.)
    if radius > 400.:
        raise ValueError('原子编队任务超出400米流式加载范围')
    key = 'site_ref' if 'site_ref' in spec else 'spawn_ref'
    frame = {}
    if key=='site_ref':
        from site_collection import SiteStore
        frame['coordinate_frame'] = SiteStore(root).load(spec[key])['coordinate_frame']
    return {**frame,key:spec[key], 'center_world_ned_m':center, 'radius_m':radius}


def prepare(root, req, directory, project, *, selection_snapshot=None, atomic_area=None):
    if req.get('scene_id') != 'citysample' or not (req.get('selection_ref') or atomic_area):
        return None
    from manual_selection import SelectionStore, write_json
    from planner import compile_plan
    from selection_plugin import verify_plugin
    verify_plugin(Path(project).parent/'Plugins/ManualSceneSelection')
    if atomic_area is None:
        snapshot = (SelectionStore(root).load_snapshot(req['selection_ref'])
                    if selection_snapshot is None else selection_snapshot)
        plan = compile_plan(req,_selection_snapshot=snapshot)
        area = {'selection_ref':req['selection_ref'], **region(plan)}
    else:
        area = atomic_area
    path = Path(directory)/'capture-streaming-request.json'
    request = dict(schema='capture-region-streaming-v1',nonce=uuid.uuid4().hex,
        result_path=str((Path(directory)/'capture-streaming-response.json').resolve()), **area)
    write_json(path,request)
    return path


def assess(request, result, now):
    if (not isinstance(result,dict) or result.get('schema')!=request['schema']
            or result.get('nonce')!=request['nonce']
            or result.get('center_world_ned_m')!=request['center_world_ned_m']
            or result.get('radius_m')!=request['radius_m']):
        return False
    if 'site_ref' in request and (not request.get('coordinate_frame') or result.get('coordinate_frame') != request['coordinate_frame']):
        return False
    stamp = result.get('updated_at_unix_s')
    frames = result.get('complete_frames')
    return (result.get('streaming_complete') is True
        and type(frames) is int and frames>=3
        and type(stamp) in (int,float) and math.isfinite(stamp) and -.5<=now-stamp<=5.)


def wait_ready(path, process, cancel=None, timeout=90.):
    request = json.loads(Path(path).read_text())
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        if cancel and cancel.is_set():
            raise RuntimeError('操作者取消采集区域加载')
        if process.poll() is not None:
            raise RuntimeError('UE在采集区域加载期间退出')
        try:
            result=json.loads(Path(request['result_path']).read_text())
        except (OSError,ValueError):
            result=None
        if assess(request,result,time.time()):
            return dict(result,evidence=request['result_path'],request=str(path))
        time.sleep(.25)
    raise RuntimeError('采集目标区域流式加载未完成，禁止启动任务')
