"""Frozen manual selections used only as teacher-side task configuration.

HTTP callers supply a reference. Only the service loads the matching snapshot;
neither executable target metadata nor survey evidence comes from a request.
"""
from __future__ import annotations

from capture_quality import DEFAULT_CAPTURE_RESOLUTION
import copy
import hashlib
import json
import math
from pathlib import Path
import re

DATA = Path(__file__).resolve().parents[1]
SCHEMA = 'manual-selection-snapshot-v1'
FORMATIONS = {'triangle': '三角', 'v': 'V形', 'circle': '圆形'}
PREFLIGHT_SCHEMA = 'manual-selection-preflight-v2'
STARTUP_PREFLIGHT_SCHEMA = 'manual-selection-preflight-v3'
PREFLIGHT_SCOPE = 'selection_configuration_only'
ORIENTED_APPROACH_SCOPE = 'advisory_selected_approach_heading_slots_not_route_feasibility'
APPROACH_SCOPE = 'advisory_initial_heading_slots_not_route_feasibility'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def configuration_key(result):
    """Deduplicate a rechecked choice within one picker, ignoring revisions.

    Called only AFTER build_snapshot validates the current measured slots.
    Point/formation/population changes still create independent snapshots.
    """
    def surface(hit):
        return {k: hit.get(k) for k in ('component_path', 'hit_item', 'impact_world_ned_m')}
    spawn, landmark, approach = (result[k] for k in ('spawn', 'landmark', 'approach'))
    population = copy.deepcopy(result.get('preflight', {}).get('scene_population'))
    if population:
        population['entities'] = sorted(population.get('entities', []), key=digest)
    return digest({'scene': result['scene_id'], 'coordinate_frame': result['coordinate_frame'],
                   'spawn': {k: v for k, v in spawn.items() if k != 'support_hit'},
                   'support': surface(spawn['support_hit']),
                   'landmark': {k: v for k, v in landmark.items() if k not in ('hit_record', 'surface_samples')},
                   'landmark_surface': surface(landmark['hit_record']),
                   'approach': approach['world_ned_m'], 'approach_surface': surface(approach['hit_record']),
                   **({'approach_heading_degrees': approach['heading_degrees']} if 'heading_degrees' in approach else {}),
                   **({'preview_min_clearance_m': float(approach['preview_min_clearance_m'])}
                      if approach.get('preview_min_clearance_m', 2.) != 2. else {}),
                   'population': population})


def normalize_ref(value):
    if (not isinstance(value, dict) or set(value) != {'id', 'revision', 'sha256'}
            or not isinstance(value['id'], str) or not re.fullmatch(r'SEL_[0-9a-f]{16}', value['id'])
            or type(value['revision']) is not int or value['revision'] < 1
            or not isinstance(value['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', value['sha256'])):
        raise ValueError('选点引用需要有效 ID、revision 和 sha256')
    return dict(value)


def selection_ref(snapshot):
    return normalize_ref({k: snapshot.get(k) for k in ('id', 'revision', 'sha256')})


def vector(value, label):
    if (not isinstance(value, list) or len(value) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 10000 for v in value)):
        raise ValueError(label + '需要有限的三维共享 NED 米坐标')
    return [float(v) for v in value]


def trace(value, label):
    if (not isinstance(value, dict) or value.get('blocking_hit') is not True
            or not isinstance(value.get('actor_name'), str) or not value['actor_name']
            or not isinstance(value.get('component_path'), str) or not value['component_path']
            or type(value.get('hit_item')) is not int):
        raise ValueError(label + '缺少有效实际表面命中身份')
    result = copy.deepcopy(value)
    for key in ('impact_world_ned_m', 'trace_start_world_ned_m', 'trace_end_world_ned_m'):
        result[key] = vector(result.get(key), label + key)
    if math.dist(result['trace_start_world_ned_m'], result['trace_end_world_ned_m']) < .01:
        raise ValueError(label + '射线长度无效')
    return result


def _request_binding(request):
    return {k: request.get(k) for k in ('scene_id', 'drone_count', 'initial_state', 'spawn_positions_ned_m')}


def _spawn_body_clearance(row, measured):
    label = '出生机体球扫净空'
    body = row.get('body_clearance')
    if (not isinstance(body, dict) or body.get('pass') is not True or body.get('label') != 'flat'
            or body.get('sphere_radius_cm') != 80 or body.get('minimum_clearance_m') != 2
            or type(body.get('clearance_m')) not in (int, float)
            or not math.isfinite(body['clearance_m']) or body['clearance_m'] < 2):
        raise ValueError(label + '缺少 0.8m 半径球扫的有效 2m 净空证据')
    support = trace(body.get('support_hit'), label)
    normal = vector(support.get('impact_normal_world_ned'), label + '法向')
    if (support.get('start_penetrating') is not False or normal[2] > -.98 + 1e-6
            or math.dist(support['trace_start_world_ned_m'], measured) > .03
            or abs(support['impact_world_ned_m'][2]-measured[2]-body['clearance_m']) > .03):
        raise ValueError(label + '与支撑面命中证据不一致')


def _preflight_evidence(preflight, positions, goal, landmark, *, approach_positions=None, preview_min_clearance_m=2.):
    # Only explicitly versioned evidence changes the meaning of the approach
    # slots. Old picker results retain their original strict pass semantics.
    version = preflight.get('schema')
    if version == STARTUP_PREFLIGHT_SCHEMA:
        if (preflight.get('scope') != 'startup_geometry_only'
                or preflight.get('route_checked') is not False
                or preflight.get('flight_verified') is not False
                or any(preflight.get(k) is not True for k in ('spawn_body_clearance_pass',
                    'geometry_complete', 'selection_identity_current', 'streaming_complete'))):
            raise ValueError('选点缺少当前版本的出生机体、地标身份或场景加载证据')
        slots = preflight.get('spawn_slots')
        if not isinstance(slots, list) or len(slots) != len(positions):
            raise ValueError('选点缺少全部出生槽位的机体预检')
        for row, expected in zip(slots, positions):
            if not isinstance(row,dict) or row.get('vehicle_name') != expected['vehicle_name']:
                raise ValueError('出生槽位与机体预检不匹配')
            point = vector(row.get('position_world_ned_m'), '实测出生槽位')
            if math.dist(point, [expected[k] for k in ('x', 'y', 'z')]) > .03:
                raise ValueError('预检槽位与选定编队不一致')
            _spawn_body_clearance(row, point)
        return
    advisory = version == PREFLIGHT_SCHEMA
    if (type(preview_min_clearance_m) not in (float, int) or not .6 <= preview_min_clearance_m <= 30.
            or (not advisory and preview_min_clearance_m != 2.)):
        raise ValueError('到达预览净空阈值须在 0.6–30 米之间；旧版预检固定为 2 米')
    if approach_positions is not None and not advisory:
        raise ValueError('接近点朝向缺少对应的槽位检查')
    if version is not None and not advisory:
        raise ValueError('选点几何预检版本无效')
    if advisory and (preflight.get('scope') != PREFLIGHT_SCOPE
            or preflight.get('spawn_clearance_scope') != 'mandatory_initial_labelled_formation'
            or preflight.get('approach_clearance_scope') != (ORIENTED_APPROACH_SCOPE if approach_positions is not None else APPROACH_SCOPE)
            or preflight.get('point_separation_pass') is not True
            or preflight.get('route_checked') is not False
            or preflight.get('flight_verified') is not False
            or preflight.get('route_feasibility') != 'unverified'
            or type(preflight.get('approach_clearance_pass')) is not bool):
        raise ValueError('选点配置预检范围或到达槽位提示证据不完整')
    required = ('formation_clearance_pass', 'geometry_complete',
                'selection_identity_current', 'streaming_complete')
    if not advisory:
        required += ('approach_clearance_pass',)
    if any(preflight.get(key) is not True for key in required):
        raise ValueError('选点缺少完整编队、接近点、表面身份或场景加载检查')
    preview = vector(preflight.get('approach_preview_center_world_ned_m'), '接近位置预览')
    if math.dist(preview[:2], goal[:2]) > .03:
        raise ValueError('接近点预检中心与已选位置不一致')
    spawn_center = [sum(p[k] for p in positions)/len(positions) for k in ('x', 'y', 'z')]
    if advisory and (math.dist(goal[:2], spawn_center[:2]) < .2
                     or math.dist(goal[:2], landmark[:2]) < 2.):
        raise ValueError('到达位置与出生中心或地标的距离未通过检查')
    # Old frozen selections did not carry this field; they still need runtime QA.
    body_check = 'spawn_body_clearance_pass' in preflight
    if body_check and preflight['spawn_body_clearance_pass'] is not True:
        raise ValueError('出生机体球扫净空未通过')
    for kind in ('spawn_slots', 'approach_slots'):
        threshold = preview_min_clearance_m if kind == 'approach_slots' else 2.
        rows = preflight.get(kind)
        if not isinstance(rows, list) or len(rows) != len(positions):
            raise ValueError('选点缺少逐机槽位几何证据')
        for row, expected in zip(rows, approach_positions if kind == 'approach_slots' and approach_positions is not None else positions):
            if (not isinstance(row, dict) or row.get('vehicle_name') != expected['vehicle_name']
                    or type(row.get('pass')) is not bool or type(row.get('blocking_overlap')) is not bool
                    or type(row.get('surface_clearance_m')) not in (int, float)
                    or not math.isfinite(row['surface_clearance_m'])
                    or type(row.get('envelope_radius_m')) not in (int, float)
                    or not math.isfinite(row['envelope_radius_m']) or row['envelope_radius_m'] < .6-1e-6):
                raise ValueError('选点逐机槽位净空检查不完整或未通过')
            if (not advisory or kind == 'spawn_slots') and (row['pass'] is not True
                    or row['blocking_overlap'] is not False or row['surface_clearance_m'] < 2.-1e-4):
                raise ValueError('选点逐机槽位净空检查不完整或未通过')
            measured = vector(row.get('position_world_ned_m'), '实测槽位')
            desired = [expected[k] for k in ('x', 'y', 'z')]
            if kind == 'approach_slots':
                desired = [desired[k]-spawn_center[k]+preview[k] for k in range(3)]
            if math.dist(measured, desired) > .03:
                raise ValueError('预检槽位与选定编队不一致')
            if kind == 'spawn_slots' and body_check:
                _spawn_body_clearance(row, measured)
            if advisory:
                present, level = row.get('support_hit_present'), row.get('support_surface_level')
                if type(present) is not bool or type(level) is not bool:
                    raise ValueError('选点逐机支撑面检查缺少明确结果')
                if not present:
                    if ('support_hit' in row or level or row['surface_clearance_m'] != -1.
                            or row['pass']):
                        raise ValueError('未命中支撑面的槽位证据不一致')
                    continue
            support = trace(row.get('support_hit'), '逐机支撑面')
            if abs(support['impact_world_ned_m'][2]-measured[2]-row['surface_clearance_m']) > .03:
                raise ValueError('逐机离地高度与实际支撑面证据不一致')
            if advisory:
                normal = vector(support.get('impact_normal_world_ned'), '逐机支撑面法向')
                passed = not row['blocking_overlap'] and level and row['surface_clearance_m'] >= threshold-1e-4
                if level != (normal[2] <= -.9) or row['pass'] != passed:
                    raise ValueError('选点逐机槽位检查结果与实际证据不一致')
        if advisory:
            field = 'formation_clearance_pass' if kind == 'spawn_slots' else 'approach_clearance_pass'
            if preflight[field] != all(row['pass'] for row in rows):
                raise ValueError('选点槽位汇总与逐机检查结果不一致')


def validate_snapshot(snapshot, request=None):
    if not isinstance(snapshot, dict) or snapshot.get('schema') != SCHEMA:
        raise ValueError('选点快照格式无效')
    reference = selection_ref(snapshot)
    if digest({k: v for k, v in snapshot.items() if k != 'sha256'}) != reference['sha256']:
        raise ValueError('选点快照已改变，请重新选点并确认')
    saved = snapshot.get('request')
    if not isinstance(saved, dict) or 'selection_ref' in saved:
        raise ValueError('选点快照缺少原始配置')
    from planner import normalize_request
    normalized = normalize_request(dict(saved, safety_confirmed=True))
    if (normalized['scene_id'] != 'citysample' or not 3 <= normalized['drone_count'] <= 5
            or normalized.get('initial_state', {}).get('mode') != 'airborne_formation'
            or normalized['initial_state']['formation'] not in FORMATIONS):
        raise ValueError('选点快照仅支持 CitySample 的3–5机空中三角/V形/圆形编队')
    record = snapshot.get('landmark_record')
    if (not isinstance(record, dict) or record.get('scene_id') != normalized['scene_id']
            or not isinstance(record.get('landmark_id'), str) or not record['landmark_id']):
        raise ValueError('选点快照缺少唯一地标')
    if request is not None:
        if normalize_ref(request.get('selection_ref')) != reference:
            raise ValueError('选点引用与服务端快照不一致')
        if _request_binding(request) != _request_binding(normalized):
            raise ValueError('场景、机数或出生队形已改变，请重新选点并校验')
        if not request['capture'].get('obstacle_avoidance_enabled'):
            raise ValueError('选点任务必须启用避障与实时几何检查')
    return copy.deepcopy(snapshot)


def selected_record(plan):
    snapshot = plan.get('selection_snapshot')
    if snapshot is None:
        return None
    validated = validate_snapshot(snapshot, plan['request'])
    record = validated['landmark_record']
    if record['landmark_id'] != plan.get('instruction_resolution', {}).get('landmark_id'):
        raise ValueError('任务地标与冻结选点身份不一致')
    return record


def require_collection_population(snapshot):
    """Both a trial and a formal selected capture need a measured baseline."""
    from ambient_population import validate_inventory
    from landmark_environment import LandmarkEnvironmentError
    inventory = snapshot['ue_evidence'].get('preflight', {}).get('scene_population')
    if inventory is None:
        raise ValueError('选点缺少人车位置记录，请在 UE 中重新检查当前选点，按 Enter 保存后再采集。')
    try:
        validate_inventory(inventory)
    except LandmarkEnvironmentError as exc:
        raise ValueError(str(exc)) from exc


def capture_request(snapshot):
    """English label for a new capture; the frozen historical snapshot is unchanged."""
    from english_landmark_instruction import arrival_instruction
    from map_landmark_instruction import AIRBORNE_ARRIVAL_END, clean
    request = copy.deepcopy(snapshot['request'])
    match = AIRBORNE_ARRIVAL_END.fullmatch(clean(request['instruction']).removeprefix('保持'))
    formation = request['initial_state']['formation']
    if (match and match['count'] is None and match['hold'] is None
            and match['formation'] == FORMATIONS[formation]
            and match['destination'] == snapshot['landmark_record']['name_zh'] + '前方'):
        request['instruction'] = arrival_instruction(formation, snapshot['landmark_record'])
    return request


def build_snapshot(result, session, catalog_root=DATA, *, snapshot_id=None):
    """Normalize a service-owned UE result; this does not certify flight."""
    from airborne_start import normalize_initial
    from planner import normalize_request
    from landmark_altitude import geometry
    from map_landmark_instruction import load_catalog
    from english_landmark_instruction import normalize_landmark_name, landmark_name
    if (not isinstance(result, dict) or result.get('schema') != 'manual-selection-ue-result-v1'
            or result.get('session_id') != session['id'] or result.get('scene_id') != session['scene_id']
            or result.get('state') != 'ready' or type(result.get('revision')) is not int
            or any(not isinstance(result.get(key), dict) for key in (
                'preflight', 'coordinate_frame', 'spawn', 'landmark', 'approach'))
            or result['revision'] < 1 or result.get('preflight', {}).get('pass') is not True):
        raise ValueError('UE 选点尚未完成或实际几何预检未通过')
    ident = session['id'] if snapshot_id is None else snapshot_id
    if not isinstance(ident, str) or not re.fullmatch(r'SEL_[0-9a-f]{16}', ident):
        raise ValueError('选点快照 ID 无效')
    snapshot_ident = ident
    coordinate = result.get('coordinate_frame', {})
    origin = coordinate.get('origin_ue_cm')
    if (not isinstance(origin, list) or len(origin) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in origin)
            or type(coordinate.get('world_to_meters')) not in (int, float)
            or not math.isfinite(coordinate['world_to_meters']) or coordinate['world_to_meters'] <= 0):
        raise ValueError('选点缺少实际 UE 与 NED 坐标标定')
    spawn = result.get('spawn', {})
    count, formation = spawn.get('drone_count'), spawn.get('formation')
    if (type(count) is not int or not 3 <= count <= 5
            or not isinstance(formation, str) or formation not in FORMATIONS):
        raise ValueError('选点支持3–5机三角/V形/圆形编队')
    initial, positions = normalize_initial({'mode': 'airborne_formation', 'formation': formation,
        'center_world_ned_m': vector(spawn.get('center_world_ned_m'), '出生中心'),
        'heading_degrees': spawn.get('heading_degrees')}, count)
    support = trace(spawn.get('support_hit'), '出生支撑面')
    center = initial['center_world_ned_m']
    if (math.dist(center[:2], support['impact_world_ned_m'][:2]) > .05
            or not 2 <= support['impact_world_ned_m'][2] - center[2] <= 30):
        raise ValueError('出生中心须位于所选支撑面正上方2–30米')
    approach = result.get('approach', {})
    approach_hit = trace(approach.get('hit_record'), '接近点')
    goal = vector(approach.get('world_ned_m'), '接近点')
    if math.dist(goal[:2], approach_hit['impact_world_ned_m'][:2]) > .05:
        raise ValueError('接近点与实际点击位置不一致')
    if math.dist(goal[:2], center[:2]) < .2:
        raise ValueError('接近点与出生中心至少相距0.2米')
    landmark = result.get('landmark', {})
    hit = trace(landmark.get('hit_record'), '地标')
    approach_positions = None
    if 'heading_degrees' in approach:
        yaw = approach['heading_degrees']
        if type(yaw) not in (float, int) or not math.isfinite(yaw) or not -180 <= yaw <= 180:
            raise ValueError('接近点朝向须为 -180 至 180 度的有限数值')
        _, approach_positions = normalize_initial(dict(initial, heading_degrees=yaw), count)
    _preflight_evidence(result['preflight'], positions, goal, hit['impact_world_ned_m'],
                        approach_positions=approach_positions, preview_min_clearance_m=approach.get('preview_min_clearance_m', 2.))
    if 'scene_population' in result['preflight']:
        from ambient_population import validate_inventory
        validate_inventory(result['preflight']['scene_population'])
    matches = []
    for record in load_catalog(catalog_root)['landmarks']:
        registered = record.get('teacher_metadata', {}).get('native_surface_registration', {})
        if (registered.get('component_path') == hit['component_path']
                and registered.get('hit_item') == hit['hit_item']
                and math.dist(vector(registered.get('impact_world_ned_m'), '已登记锚点'),
                              hit['impact_world_ned_m']) <= .05):
            matches.append(record)
    if len(matches) > 1:
        raise ValueError('同一表面实例匹配多个已登记地标，请消除歧义')
    survey = None
    if matches:
        record = copy.deepcopy(matches[0])
        # Retain the surveyed anchor, not an arbitrary point on the same instance.
        # The raw clicked location remains in ue_evidence for operator review.
        record['selection_origin'] = 'existing_registered_surface'
        record['name_en'] = landmark_name(record)
        from surface_visibility_samples import freeze_registered_survey
        survey = freeze_registered_survey(record, catalog_root)
    else:
        english_name = None
        if 'name_en' in landmark:
            english_name = normalize_landmark_name(landmark['name_en'])
            # Compatibility token for the internal Chinese numeric compiler.
            # Display and training labels use name_en; spaces are never removed.
            name = '选中表面区域'
        else:
            # Read old evidence without rewriting historical snapshots.
            name = landmark.get('name_zh', '')
            if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 60
                    or re.search(r'[\s，,。；;、]', name) or name.endswith(('前方', '附近'))):
                raise ValueError('旧地标名称格式无效；新选点请使用可含空格的英文名称')
            if not any(word in name for word in ('区域', '局部', '表面')):
                raise ValueError('旧地标须明确局部表面测量范围')
        samples = landmark.get('surface_samples')
        if not isinstance(samples, list) or not 9 <= len(samples) <= 10000:
            raise ValueError('新地标需要至少9个实际表面采样命中')
        samples = [trace(sample, '地标表面采样') for sample in samples]
        if any(sample['component_path'] != hit['component_path'] or sample['hit_item'] != hit['hit_item'] for sample in samples):
            raise ValueError('地标表面采样命中了不同实例')
        measured = copy.deepcopy(landmark.get('geometry_3d'))
        evidence = f'system/console/selections/{snapshot_ident}/selection.json'
        if not isinstance(measured, dict) or measured.get('status') != 'registered_surface_vertical_section':
            raise ValueError('新地标缺少实际局部表面高度测量')
        measured.update(source_evidence=evidence, full_object_bounds_verified=False, flight_validated=False)
        z_values = [sample['impact_world_ned_m'][2] for sample in samples] + [hit['impact_world_ned_m'][2]]
        if (type(measured.get('top_world_ned_z_m')) not in (int, float)
                or type(measured.get('bottom_world_ned_z_m')) not in (int, float)
                or abs(measured['top_world_ned_z_m'] - min(z_values)) > .05
                or abs(measured['bottom_world_ned_z_m'] - max(z_values)) > .05):
            raise ValueError('地标高度范围与实际采样不一致')
        ident = 'citysample.manual.' + snapshot_ident[4:]
        registration = {k: copy.deepcopy(hit[k]) for k in (
            'trace_start_world_ned_m', 'trace_end_world_ned_m', 'impact_world_ned_m', 'component_path', 'hit_item')}
        registration.update(schema='native-static-surface-v1', evidence=evidence,
                            method='manual UE surface click and identity-matched local-section ray survey')
        survey = {'schema': 'manual-selection-surface-survey-v1', 'landmark_id': ident,
                  'reference_trace': hit, 'samples': samples,
                  'profiles': [{'hits_world_ned_m': [sample['impact_world_ned_m'] for sample in samples]}],
                  'source_evidence': evidence, 'full_object_bounds_verified': False}
        record = {'landmark_id': ident, 'name_zh': name, 'semantic_destination_zh': name + '前方',
                  'aliases_zh': [], 'scene_id': 'citysample', 'map_asset': '/Game/Map/Big_City_LVL',
                  'environment_id': 'citysample_native_map_v2',
                  'navigation_mode': 'native_map_coordinate_to_ordinary_request',
                  'status': 'manually_selected_surface_pending_live_flight',
                  'selection_origin': 'new_measured_local_surface',
                  'teacher_metadata': {'actor_path': hit['actor_name'],
                    'actor_world_ned_m': hit['impact_world_ned_m'],
                    'anchor_role': 'surveyed_visible_surface_not_actor_origin',
                    'look_at_world_ned_m': measured.get('middle_world_ned_m'),
                    'geometry_3d': measured, 'native_surface_registration': registration}}
        if english_name is not None:
            record['name_en'] = english_name
    meta = record['teacher_metadata']
    geometry(record)
    if approach_positions is not None:
        meta['selected_approach_heading_degrees'] = approach['heading_degrees']
    meta.update(target_world_ned_m=goal, target_role='approach_waypoint_xy_not_mesh_origin',
                goal_coordinate_frame='airsim_world_ned_m',
                goal_registration_source='operator-confirmed UE approach click; live runtime gates required',
                spawn_profile={'id': snapshot_ident, 'drone_count': count, 'spawn_positions_ned_m': positions,
                               'flight_verified': False, 'live_ground_preflight_required': True},
                spawn_profile_variants=[], approach_path_verified=False, new_live_preflight_pass=False)
    record['selection_approach_confirmed'] = True
    from english_landmark_instruction import arrival_instruction
    request = normalize_request({'scene_id': 'citysample', 'instruction_class': 'F', 'drone_count': count,
        'instruction': arrival_instruction(formation, record),
        'initial_state': initial, 'spawn_positions_ned_m': positions,
        'spawn_preset_id': 'manual_' + snapshot_ident, 'safety_confirmed': True,
        'capture': {'fpv_native_resolution': DEFAULT_CAPTURE_RESOLUTION, 'third_person_native_resolution': DEFAULT_CAPTURE_RESOLUTION,
                    'obstacle_avoidance_enabled': True}})
    request['safety_confirmed'] = False
    snapshot = {'schema': SCHEMA, 'id': snapshot_ident, 'revision': result['revision'],
                'request': request, 'landmark_record': record, 'surface_survey': survey,
                'ue_evidence': copy.deepcopy(result), 'flight_verified': False}
    if snapshot_ident != session['id']:
        snapshot['source_session_id'] = session['id']
        snapshot['source_revision'] = result['revision']
    snapshot['sha256'] = digest(snapshot)
    validate_snapshot(snapshot)
    return snapshot
