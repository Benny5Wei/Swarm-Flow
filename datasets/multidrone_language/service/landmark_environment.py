"""Reversible, coordinate-authored scene props; no recognition or flight commands."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

CONFIG = 'config/environments/citysample_landmark_hub_v1.json'
PREFIX = 'LMHubV1_'

class LandmarkEnvironmentError(RuntimeError):
    pass

def _vector(value, label, positive=False):
    if (not isinstance(value, list) or len(value) != 3 or
        any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise LandmarkEnvironmentError(f'{label}: expected three finite numbers')
    if positive and any(v <= 0 or v > 10 for v in value):
        raise LandmarkEnvironmentError(f'{label}: scale out of bounds')
    return value

def validate(layout):
    if layout.get('schema') != 'coordinate-landmark-environment-v1':
        raise LandmarkEnvironmentError('Unsupported environment schema')
    if layout.get('scene_id') != 'citysample' or layout.get('map_asset') != '/Game/Map/Big_City_LVL':
        raise LandmarkEnvironmentError('Layout is restricted to CitySample Big_City_LVL')
    _vector(layout['spawn']['world_ned_m'], 'spawn')
    seen_profiles = set()
    for profile in layout.get('spawn_profiles', []):
        n = profile.get('drone_count')
        poses = profile.get('spawn_positions_ned_m', [])
        profile_id = profile.get('id')
        if type(n) is not int or n not in (2, 3, 4, 5, 6) or not isinstance(profile_id, str) or not profile_id.strip() or profile_id in seen_profiles or len(poses) != n or profile.get('reference') != 'spawn_centroid_xy':
            raise LandmarkEnvironmentError('Invalid registered multi-drone spawn profile')
        seen_profiles.add(profile_id)
        for i, pose in enumerate(poses):
            if pose.get('vehicle_name') != f'Drone{i+1}':
                raise LandmarkEnvironmentError('Spawn profile vehicle ordering mismatch')
            _vector([pose.get(k) for k in ('x','y','z')], 'spawn profile')
        for i, a in enumerate(poses):
            for b in poses[i+1:]:
                if math.hypot(a['x']-b['x'], a['y']-b['y']) < 3.0-1e-6:
                    raise LandmarkEnvironmentError('Spawn profile requires >=3m horizontal separation')
    rows = layout.get('landmarks', [])
    if not rows or len(rows) > 16:
        raise LandmarkEnvironmentError('Expected 1..16 authored landmarks')
    names = set()
    for row in rows:
        name = row['actor_name']
        if name != PREFIX + row['id'] or name in names or not row['id'].replace('_', '').isalnum():
            raise LandmarkEnvironmentError('Only unique names in the reserved LMHubV1_ namespace are allowed')
        names.add(name)
        _vector(row['position'], name + '.position')
        _vector(row['scale'], name + '.scale', positive=True)
        _vector(row['approach_world_ned_m'], name + '.approach')
        if not isinstance(row['asset'], str) or not row['asset']:
            raise LandmarkEnvironmentError('Missing native mesh asset')
        yaw = row['yaw_degrees']
        if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or not math.isfinite(yaw):
            raise LandmarkEnvironmentError('Invalid yaw')
    return layout

def load_layout(root):
    path = Path(root) / CONFIG
    if not path.exists():
        return None
    try:
        layout = json.loads(path.read_text())
        if layout.get('enabled') is not True:
            return None
        return validate(layout)
    except (KeyError, TypeError, ValueError) as exc:
        raise LandmarkEnvironmentError(f'Invalid layout {path}: {exc}') from exc

def matches_request(layout, request):
    if request.get('scene_id') != layout['scene_id']:
        return False
    candidates = [[{'vehicle_name': 'Drone1', **dict(zip(('x','y','z'), layout['spawn']['world_ned_m']))}]]
    candidates += [p['spawn_positions_ned_m'] for p in layout.get('spawn_profiles', [])]
    poses = request.get('spawn_positions_ned_m', [])
    for expected in candidates:
        if request.get('drone_count') != len(expected) or len(poses) != len(expected):
            continue
        if request.get('initial_state', {}).get('mode') == 'airborne_formation':
            from airborne_start import normalize_initial
            _, generated = normalize_initial(request['initial_state'], len(poses))
            if poses != generated:
                return False
            if math.dist([sum(p[k] for p in poses)/len(poses) for k in ('x','y')],
                         [sum(p[k] for p in expected)/len(expected) for k in ('x','y')]) <= 1e-6:
                return True
            continue
        if all(p.get('vehicle_name') == e['vehicle_name'] and
               all(type(p.get(k)) in (int, float) and math.isfinite(p[k]) and abs(p[k]-e[k]) <= 1e-6
                   for k in ('x','y','z')) for p,e in zip(poses,expected)):
            return True
    return False

def _xyz(v):
    return [v.x_val, v.y_val, v.z_val]

def inspect_layout(c, layout):
    validate(layout)
    existing = set(c.simListSceneObjects(PREFIX + '.*'))
    rows = []
    for row in layout['landmarks']:
        name = row['actor_name']
        result = {'actor_name': name, 'exists': name in existing}
        if result['exists']:
            pose, scale = c.simGetObjectPose(name), c.simGetObjectScale(name)
            q = pose.orientation
            expected = math.radians(row['yaw_degrees']) / 2
            actual_q = [q.x_val, q.y_val, q.z_val, q.w_val]
            want_q = [0, 0, math.sin(expected), math.cos(expected)]
            rotation_error = min(max(abs(a - s*b) for a,b in zip(actual_q,want_q)) for s in (1,-1))
            p, scale = _xyz(pose.position), _xyz(scale)
            result.update(position_world_ned_m=p, scale=scale, quaternion_xyzw=actual_q)
            result['matches_config'] = (all(math.isfinite(v) for v in p+scale+actual_q) and
                max(abs(a-b) for a,b in zip(p,row['position'])) < .002 and
                max(abs(a-b) for a,b in zip(scale,row['scale'])) < .002 and rotation_error < .002)
        rows.append(result)
    return {'environment_id': layout['environment_id'],
            'layout_sha256': hashlib.sha256(json.dumps(layout, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            'all_match': all(r.get('matches_config',False) for r in rows), 'landmarks': rows,
            'unexpected_owned_names': sorted(existing - {r['actor_name'] for r in layout['landmarks']}),
            'visual_processing_enabled': False, 'flight_executed': False}

def apply_layout(c, layout, api=None):
    validate(layout)
    if not c.simIsPause():
        raise LandmarkEnvironmentError('Environment edits require an idle paused simulator')
    if api is None:
        import cosysairsim as api
    before = inspect_layout(c, layout)
    if before['unexpected_owned_names']:
        raise LandmarkEnvironmentError('Unexpected owned actor suffixes; inspect before modifying scene')
    if before['all_match']:
        before.update(changed=False, created=[])
        return before
    missing = {r['actor_name'] for r in before['landmarks'] if not r['exists']}
    if missing:
        assets = set(c.simListAssets())
        unknown = [r['asset'] for r in layout['landmarks'] if r['actor_name'] in missing and r['asset'] not in assets]
        if unknown:
            raise LandmarkEnvironmentError(f'Native assets not registered; refusing unsafe spawn: {unknown}')
    created = []
    try:
        for row, old in zip(layout['landmarks'], before['landmarks']):
            if old.get('matches_config'):
                continue
            t = math.radians(row['yaw_degrees']) / 2
            pose = api.Pose(api.Vector3r(*row['position']), api.Quaternionr(0,0,math.sin(t),math.cos(t)))
            scale = api.Vector3r(*row['scale'])
            name = row['actor_name']
            if name in missing:
                returned = c.simSpawnObject(name,row['asset'],pose,scale,False,False)
                if returned != name:
                    raise LandmarkEnvironmentError(f'Spawn returned {returned!r}, expected {name!r}; inspect scene')
                created.append(name)
            else:
                if not c.simSetObjectPose(name,pose,True):
                    raise LandmarkEnvironmentError(f'Cannot place {name}')
                if not c.simSetObjectScale(name,scale):
                    raise LandmarkEnvironmentError(f'Cannot scale {name}')
        report = inspect_layout(c,layout)
        if not report['all_match']:
            raise LandmarkEnvironmentError('Actor readback does not match layout')
        report.update(changed=True, created=created)
        return report
    except LandmarkEnvironmentError:
        raise
    except Exception as exc:
        raise LandmarkEnvironmentError(f'Environment setup failed: {exc}') from exc

def ensure_environment(c, root, request):
    try:
        layout = load_layout(root)
        if layout is None or not matches_request(layout,request):
            return None
        return apply_layout(c,layout)
    except LandmarkEnvironmentError:
        raise
    except Exception as exc:
        raise LandmarkEnvironmentError(f'Environment setup failed: {exc}') from exc

def remove_layout(c, layout):
    validate(layout)
    if not c.simIsPause():
        raise LandmarkEnvironmentError('Removal requires an idle paused simulator')
    existing = set(c.simListSceneObjects(PREFIX + '.*'))
    removed = []
    for row in layout['landmarks']:
        name = row['actor_name']
        if name in existing:
            if not c.simDestroyObject(name):
                raise LandmarkEnvironmentError(f'Could not remove owned actor {name}')
            removed.append(name)
    return {'removed': removed, 'original_map_objects_modified': False}
