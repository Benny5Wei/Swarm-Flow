"""Apply the collection population policy before a scene can become ready."""
import json
import math
from collections import Counter
from pathlib import Path
import time
import uuid

from landmark_environment import LandmarkEnvironmentError


def validate_inventory(value):
    if (not isinstance(value, dict) or value.get('schema') != 'scene-population-v1'
            or value.get('policy') != 'static_parked_no_moving_population_v1'
            or any(value.get(key) is not True for key in
                   ('pass', 'fixed_seed', 'startup_policy_enabled', 'moving_population_absent'))):
        raise LandmarkEnvironmentError('场景人车启动策略未通过实测核查：' + str(value.get('error') if isinstance(value, dict) else value))
    def vector(v, size):
        return (isinstance(v, list) and len(v) == size
                and all(type(x) in (int, float) and math.isfinite(x) for x in v))
    kinds = {'parked', 'traffic', 'trailers', 'disturbed', 'pedestrians'}
    rows, counts = value.get('entities'), value.get('region_counts')
    global_counts = value.get('global_counts')
    radius = value.get('radius_ue_cm')
    if (not vector(value.get('center_ue_cm'), 3) or type(radius) not in (int, float)
            or not math.isfinite(radius) or not 0 < radius <= 40000
            or not isinstance(rows, list) or not isinstance(counts, dict) or set(counts) != kinds
            or not isinstance(global_counts, dict) or set(global_counts) != kinds
            or any(type(n) is not int or n < 0 for n in [*counts.values(), *global_counts.values()])
            or global_counts['parked'] == 0
            or any(global_counts[k] != 0 for k in kinds - {'parked'})
            or any(counts[k] > global_counts[k] for k in kinds)):
        raise LandmarkEnvironmentError('场景人车清单格式或数量无效')
    for row in rows:
        if (not isinstance(row, dict) or row.get('kind') not in kinds
                or not vector(row.get('position_ue_cm'), 3)
                or not vector(row.get('orientation_xyzw'), 4) or not vector(row.get('scale'), 3)
                or abs(sum(x*x for x in row['orientation_xyzw']) - 1.) > .001
                or math.dist(row['position_ue_cm'], value['center_ue_cm']) > radius + .01):
            raise LandmarkEnvironmentError('场景人车清单包含无效实体姿态')
    if Counter(row['kind'] for row in rows) != Counter({k: v for k, v in counts.items() if v}):
        raise LandmarkEnvironmentError('场景人车清单数量与实测实体不一致')
    return value


def compare_population(expected, actual):
    """Match measured poses, not spawn settings or transient Mass entity IDs."""
    validate_inventory(expected)
    validate_inventory(actual)
    for key in ('center_ue_cm', 'radius_ue_cm', 'region_counts'):
        if expected[key] != actual[key]:
            raise LandmarkEnvironmentError('采集场景与选点预览的人车不一致：' + key
                                           + f' preview={expected[key]} capture={actual[key]}')
    # Positions are UE centimeters. Ignore entity enumeration order and the
    # equivalent q/-q quaternion representation; never move an entity to match.
    remaining = list(actual['entities'])
    max_error = 0.
    for source in expected['entities']:
        match = None
        for i, target in enumerate(remaining):
            if source['kind'] != target['kind']:
                continue
            error = math.dist(source['position_ue_cm'], target['position_ue_cm'])
            q, r = source['orientation_xyzw'], target['orientation_xyzw']
            orientation = min(math.dist(q, r), math.dist(q, [-x for x in r]))
            if error <= 1. and orientation <= 1e-4 and math.dist(source['scale'], target['scale']) <= 1e-4:
                match = i
                max_error = max(max_error, error)
                break
        if match is None:
            raise LandmarkEnvironmentError('采集场景人车位置与选点预览不一致：' + str(source))
        remaining.pop(match)
    if remaining:
        raise LandmarkEnvironmentError('采集场景包含预览中不存在的人车')
    return {'pass': True, 'matched_entities': len(expected['entities']),
            'position_tolerance_m': .01, 'maximum_position_error_m': max_error / 100.,
            'region_counts': actual['region_counts'], 'scope': actual['scope']}


def measure_population(client, root, region):
    if not client.simIsPause():
        raise LandmarkEnvironmentError('Population inventory requires a paused simulator')
    nonce = uuid.uuid4().hex
    directory = Path(root) / 'system/console/population' / nonce
    directory.mkdir(parents=True)
    response = directory / 'inventory.json'
    path = directory / 'inventory-request.json'
    request = {k: region[k] for k in ('center_ue_cm', 'radius_ue_cm')}
    request.update(nonce=nonce, result_path=str(response.resolve()))
    path.write_text(json.dumps(request))
    if not client.simRunConsoleCommand('Collection.PopulationSnapshot "' + str(path.resolve()) + '"'):
        raise LandmarkEnvironmentError('UE refused the population inventory')
    deadline = time.monotonic() + 30
    while not response.exists():
        if time.monotonic() >= deadline:
            raise LandmarkEnvironmentError('场景人车实测超时，请重新启动场景以加载新插件')
        time.sleep(.1)
    result = json.loads(response.read_text())
    if result.get('nonce') != nonce:
        raise LandmarkEnvironmentError('Population inventory nonce mismatch')
    validate_inventory(result)
    result['evidence'] = str(response)
    return result


def prepare_population(client, root, request, *, selection_snapshot=None):
    if request.get('scene_id') != 'citysample':
        return None
    if not client.simIsPause():
        raise LandmarkEnvironmentError('Population setup requires a paused simulator')
    nonce = uuid.uuid4().hex
    directory = Path(root) / 'system/console/population' / nonce
    directory.mkdir(parents=True)
    response_path = directory / 'response.json'
    request_path = directory / 'request.json'
    request_path.write_text(json.dumps({'nonce': nonce, 'result_path': str(response_path.resolve())}))
    template = Path(__file__).with_name('ambient_population_ue.py').read_text()
    script = directory / 'apply.py'
    script.write_text(template.replace('REQUEST_PATH = None', 'REQUEST_PATH = ' + repr(str(request_path.resolve())), 1))
    if not client.simRunConsoleCommand('py ' + str(script.resolve())):
        raise LandmarkEnvironmentError('UE refused the CitySample population setup')
    deadline = time.monotonic() + 30
    while not response_path.exists():
        if time.monotonic() >= deadline:
            raise LandmarkEnvironmentError('CitySample population setup timed out')
        time.sleep(.1)
    result = json.loads(response_path.read_text())
    if result.get('nonce') != nonce or result.get('pass') is not True:
        raise LandmarkEnvironmentError('CitySample population setup failed: ' + str(result.get('error', result)))
    result['evidence'] = str(response_path)
    expected = None
    if request.get('selection_ref'):
        from manual_selection import SelectionStore
        if selection_snapshot is None:
            snapshot = SelectionStore(root).load_snapshot(request['selection_ref'])
        else:
            from selection_contract import validate_snapshot
            snapshot = validate_snapshot(selection_snapshot, request)
        expected = snapshot['ue_evidence'].get('preflight', {}).get('scene_population')
    elif request.get('atomic_spec',{}).get('site_ref'):
        from site_collection import SiteStore
        expected = SiteStore(root).load(request['atomic_spec']['site_ref'])['scene_population']
        validate_inventory(expected)
    # Even legacy/no-selection startup measures global moving-population counts.
    # Historical selections cannot acquire a fabricated preview baseline.
    region = expected or {'center_ue_cm': [0., 0., 0.], 'radius_ue_cm': 40000.}
    actual = measure_population(client, root, region)
    result['inventory'] = actual
    result['preview_comparison'] = {'pass': False, 'reason': 'preview_baseline_missing'}
    if expected:
        try:
            result['preview_comparison'] = compare_population(expected, actual)
        except LandmarkEnvironmentError as exc:
            from site_landmark_audit import site_e_task
            if not site_e_task(request):
                raise
            result['preview_comparison'] = {'pass': False, 'reason': str(exc)}
    return result
