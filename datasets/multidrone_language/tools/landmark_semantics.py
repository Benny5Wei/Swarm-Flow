#!/usr/bin/env python3
"""Offline map-coordinate -> ordinary request + semantic sidecar.

No RPC, imagery, visual model, service changes, flight submission or source
sample edits. All positions are scene/world-local AirSim NED metres.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA / 'service'))
from planner import compile_plan, normalize_request  # noqa: E402

SCHEMA = 'map-coordinate-semantic-pair-v1'


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def number(value, label, low=-10000, high=10000):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{label}: expected finite number in [{low}, {high}]')
    return float(value)


def vector(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{label}: 需要已标定的三维 NED 米坐标；不得猜测或用出生点代替')
    return [number(v, label) for v in value]


def normalized_request(raw):
    # Only compile/compare in memory. This is NOT a safety approval or submission.
    raw = copy.deepcopy(raw)
    raw['safety_confirmed'] = True
    result = normalize_request(raw)
    result['safety_confirmed'] = False
    return result


def plan_for(raw):
    raw = copy.deepcopy(raw)
    raw['safety_confirmed'] = True
    plan = compile_plan(raw)
    plan['request']['safety_confirmed'] = False
    return plan


def decimal(value):
    # Fixed decimal notation is required by the existing Chinese parser.
    result = format(abs(value), '.12f').rstrip('0').rstrip('.')
    if abs(float(result) - abs(value)) > 1e-9:
        raise ValueError('坐标精度不能由现有指令解析器无损表达')
    return result


def prepare(base, landmark, *, ground_z=None, tolerance_m=.5, hold_s=3.0,
            axis_order='xy', takeoff_height_m=None):
    """Convert landmark XY to ordinary moves; keep the existing collection flow.

    A target_world_ned_m record uses XY only and keeps the base takeoff height
    (or an explicit override). No measured ground or airborne standoff is needed.
    Legacy safe_standoff_world_ned_m records still support absolute 3D goals.
    """
    base = normalized_request(base)
    if base['drone_count'] != 1 or base['instruction_class'] != 'A':
        raise ValueError('首版仅单机 A 类；不改变多机/编队语义')
    if landmark.get('scene_id') != base['scene_id']:
        raise ValueError('地标场景与请求场景不一致')
    if axis_order not in ('xy', 'yx'):
        raise ValueError('axis_order must be xy or yx')
    ident = landmark.get('landmark_id')
    label = landmark.get('semantic_destination_zh')
    if not isinstance(ident, str) or not ident or not isinstance(label, str) or not 1 <= len(label.strip()) <= 80:
        raise ValueError('地标必须有唯一 ID 和 semantic_destination_zh')
    meta = landmark.get('teacher_metadata', {})
    spawn = base['spawn_positions_ned_m'][0]
    landmark_position = meta.get('target_world_ned_m')
    relative_height = landmark_position is not None
    if relative_height:
        landmark_position = vector(landmark_position, 'target_world_ned_m')
        if takeoff_height_m is None:
            base_plan = plan_for(base)
            takeoff_height_m = spawn['z'] + .3 - base_plan['phases'][0]['targets']['Drone1'][2]
        height = number(takeoff_height_m, 'takeoff_height', 1, 60)
        # Preview reference only; runtime measures its own ground as before.
        preview_ground_source = 'supplied_preview_reference' if ground_z is not None else 'existing_planner_spawn_z_plus_0.3'
        ground_z = number(spawn['z'] + .3 if ground_z is None else ground_z, 'ground_z')
        goal = [*landmark_position[:2], ground_z - height]
    else:
        goal = vector(meta.get('safe_standoff_world_ned_m'), 'safe_standoff_world_ned_m')
        if takeoff_height_m is not None:
            raise ValueError('指定普通起飞高度时请填写 target_world_ned_m；不会覆盖旧三维航点')
        ground_z = number(ground_z, 'ground_z')
        height = number(ground_z - goal[2], 'takeoff_height', 1, 60)
        preview_ground_source = 'supplied_absolute_waypoint_ground_reference'
    source = meta.get('goal_registration_source')
    if not isinstance(source, str) or not source.strip():
        raise ValueError('需要记录地标坐标来源；不是视觉识别结果')
    if meta.get('goal_coordinate_frame') != 'airsim_world_ned_m':
        raise ValueError('到达航点必须明确为 airsim_world_ned_m，禁止直接使用 UE 厘米或机体坐标')
    tolerance_m = number(tolerance_m, 'tolerance_m', 0.01, 5)
    hold_s = number(hold_s, 'hold_s', .2, 30)
    start = [spawn['x'], spawn['y'], goal[2]]
    point = start[:]
    moves = []
    for axis in axis_order:
        index = 'xy'.index(axis)
        delta = goal[index] - point[index]
        if abs(delta) <= 1e-9:
            continue
        if abs(delta) < .2:
            raise ValueError('现有解析器不支持小于 0.2m 的位移；不能静默忽略坐标差')
        # Equal splits avoid an unsupported final remainder smaller than 0.2m.
        parts = math.ceil(abs(delta) / 100)
        direction = ('前' if delta > 0 else '后') if index == 0 else ('右' if delta > 0 else '左')
        reverse = {'前': '后', '后': '前', '右': '左', '左': '右'}[direction]
        for _ in range(parts):
            distance = abs(delta) / parts
            moves.append((f'向{direction}飞行{decimal(distance)}米',
                          f'向{reverse}飞行{decimal(distance)}米'))
        point[index] = goal[index]
    if not moves:
        raise ValueError('到达点与起飞点 XY 重合；不能把原地悬停标成飞到地标')
    if 2 * len(moves) + 3 > 25:
        raise ValueError('往返航迹超过现有解析器的 25 阶段上限')
    ordinary = [f'1架无人机起飞{decimal(height)}米', *[m[0] for m in moves],
                f'悬停{decimal(hold_s)}秒', *[m[1] for m in reversed(moves)], '然后落地']
    request = copy.deepcopy(base)
    request['instruction'] = '，'.join(ordinary) + '。'
    request['safety_confirmed'] = False
    plan = plan_for(request)
    arrival_phase = 1 + len(moves)
    # Resolve the preview with the supplied ground reference exactly as runtime does.
    resolved = copy.deepcopy(plan['phases'])
    for phase in resolved:
        target = phase['targets']['Drone1']
        target[2] += ground_z - (spawn['z'] + .3)
        if phase['kind'] == 'land':
            target[2] = ground_z
    if math.dist(resolved[arrival_phase]['targets']['Drone1'], goal) > 1e-8:
        raise ValueError('普通指令的终点与地图目标不一致')
    semantic = {
        'schema': SCHEMA, 'landmark_id': ident, 'scene_id': base['scene_id'],
        'landmark_map_asset': landmark.get('map_asset'),
        'coordinate_frame': 'airsim_world_ned_m',
        'ordinary_instruction': request['instruction'],
        'semantic_instruction': f'1架无人机起飞{decimal(height)}米，飞到{label}，悬停{decimal(hold_s)}秒，返回出生点，然后落地。',
        'outbound_semantic_instruction': f'飞到{label}',
        'destination_phrase_zh': label, 'goal_world_ned_m': goal,
        'goal_registration_source': source,
        'landmark_position_world_ned_m': landmark_position,
        'goal_world_ned_xy_m': goal[:2],
        'altitude_mode': 'height_above_runtime_home_ground' if relative_height else 'absolute_world_ned_z',
        'goal_z_is_preview_only': relative_height,
        'ground_reference_source': preview_ground_source,
        'ground_reference_ned_z_m': ground_z, 'takeoff_height_m': height,
        'arrival_tolerance_m': tolerance_m, 'axis_order': axis_order,
        'direction_convention': 'existing planner fixed scene axes: 前=+X, 后=-X, 右=+Y, 左=-Y; not camera/body heading',
        'arrival_hover_phase_index': arrival_phase,
        'semantic_outbound_phase_indices': list(range(1, arrival_phase)),
        'return_phases_excluded_from_outbound_label': True,
        'request_sha256': digest(normalized_request(request)),
        'landmark_record_sha256': digest(landmark),
        'status': 'planned_not_collected', 'arrival_verified': False,
        'safety_confirmed': False, 'execution_authorized': False,
        'visual_processing_enabled': False, 'dataset_accepted': False,
        'notes': ['ground reference is not current preflight',
                  'axis-order path is a candidate, not a collision-free certification',
                  'keep existing request/recording/QA/review unchanged; semantic text is a sidecar, not parser input'],
    }
    return {'request': request, 'semantic': semantic, 'preview_phases': resolved}


def bind(package, episode, annotation, reviewer):
    """Produce a sidecar and existing-console annotation POST body, never send it."""
    episode = Path(episode)
    request, semantic = package['request'], copy.deepcopy(package['semantic'])
    if semantic.get('schema') != SCHEMA or semantic.get('request_sha256') != digest(normalized_request(request)):
        raise ValueError('语义包与普通请求哈希不匹配')
    if (request.get('drone_count') != 1 or request.get('instruction_class') != 'A' or
            semantic.get('coordinate_frame') != 'airsim_world_ned_m'):
        raise ValueError('语义绑定只支持单机 A 类场景 NED 坐标')
    expected = plan_for(request)
    goal = vector(semantic.get('goal_world_ned_m'), 'goal')
    tolerance = number(semantic.get('arrival_tolerance_m'), 'arrival_tolerance_m', .01, 5)
    index = semantic.get('arrival_hover_phase_index')
    if type(index) is not int or not 1 < index < len(expected['phases']):
        raise ValueError('非法到达阶段索引')
    if expected['phases'][index]['kind'] != 'hover':
        raise ValueError('到达阶段必须是原计划中的悬停阶段')
    files = ['manifest.json', 'quality_report.json', 'config/resolved-execution-plan.json',
             'trajectory/all_drones.csv']
    before = {name: file_digest(episode / name) for name in files}
    manifest = read(episode / 'manifest.json')
    qa = read(episode / 'quality_report.json')
    resolved = read(episode / 'config/resolved-execution-plan.json')
    if manifest.get('status') not in ('pending_review', 'saved', 'accepted', 'approved'):
        raise ValueError('只能绑定已结束且未失败/拒绝的采集；不改变审核状态')
    if qa.get('pass') is not True or qa.get('checks', {}).get('execution_completed') is not True:
        raise ValueError('原采集未完成或 QA 未通过，不能标成到达地标')
    if normalized_request(manifest['request']) != normalized_request(request):
        raise ValueError('采集执行的普通请求不是本语义包对应的请求；禁止误改标旧航迹')
    if normalized_request(resolved['request']) != normalized_request(request):
        raise ValueError('resolved plan 请求不匹配')
    actual = resolved['phases']
    if len(actual) != len(expected['phases']):
        raise ValueError('resolved plan 阶段数不匹配')
    for observed, planned in zip(actual, expected['phases']):
        if observed['kind'] != planned['kind'] or observed['hold_s'] != planned['hold_s']:
            raise ValueError('resolved plan 阶段类型或悬停时长不匹配')
        a = vector(observed['targets'].get('Drone1'), 'resolved target')
        # The existing controlled landing pins XY to the measured hover pose.
        # Do not reject its documented small XY correction as a route rewrite.
        xy_tolerance = tolerance if observed['kind'] == 'land' else 1e-7
        if math.dist(a[:2], planned['targets']['Drone1'][:2]) > xy_tolerance:
            raise ValueError('resolved plan XY 目标被修改')
    if semantic.get('altitude_mode') == 'height_above_runtime_home_ground':
        # The ordinary collector owns the actual ground reference, not the map
        # Actor's Z or this tool's preview. Retain its resolved flight altitude.
        goal[2] = vector(actual[index]['targets']['Drone1'], 'arrival target')[2]
    if math.dist(vector(actual[index]['targets']['Drone1'], 'arrival target'), goal) > tolerance:
        raise ValueError('实际地面标定后的到达航点偏离地标目标；请更新高度再采集')
    selected = []
    outbound = []
    previous_time = -math.inf
    with (episode / 'trajectory/all_drones.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['drone_id'] != 'Drone1':
                raise ValueError('轨迹机群与单机请求不一致')
            stamp = number(float(row['simulation_elapsed_s']), 'trajectory time', 0, 86400)
            if stamp <= previous_time:
                raise ValueError('轨迹时间戳必须严格递增')
            previous_time = stamp
            phase = int(row['phase'])
            position = vector([float(row[k]) for k in ('x_ned_m', 'y_ned_m', 'z_ned_m')], 'trajectory position')
            if 1 <= phase <= index:
                outbound.append(stamp)
            if phase == index:
                selected.append((stamp, position))
    if not selected or not outbound or math.dist(selected[-1][1], goal) > tolerance:
        raise ValueError('实测轨迹未在对应到达阶段到达地标航点')
    after = {name: file_digest(episode / name) for name in files}
    if before != after:
        raise ValueError('检查过程中采集文件改变，拒绝绑定')
    revision = annotation.get('revision')
    if type(revision) is not int or revision < 0 or not isinstance(reviewer, str) or not 1 <= len(reviewer.strip()) <= 80:
        raise ValueError('需要当前 annotation revision 和复核人名称')
    if not isinstance(annotation.get('tags', []), list) or not isinstance(annotation.get('markers', []), list):
        raise ValueError('现有 tags/markers 必须为列表；不会覆盖非法标注')
    tags = list(annotation.get('tags', []))
    for tag in ('map_semantic', semantic['landmark_id']):
        if tag not in tags:
            tags.append(tag)
    note = ('[map-coordinate-semantic]\n语义指令：' + semantic['semantic_instruction'] +
            '\n执行指令：' + request['instruction'] +
            f'\n地标：{semantic["landmark_id"]}；到达段仿真时间：{outbound[0]:.6f}–{selected[-1][0]:.6f}s。' +
            '\n来源：预先标定地图坐标 + 普通采集轨迹；无视觉处理；不等于人工审核通过。')
    notes = (annotation.get('notes', '') + '\n\n' + note).strip()
    markers = copy.deepcopy(annotation.get('markers', []))
    markers.append({'time_s': selected[-1][0], 'note': semantic['outbound_semantic_instruction'] + '：地图坐标/轨迹到达核对'})
    if len(tags) > 20 or any(not isinstance(t, str) or not 1 <= len(t) <= 40 for t in tags) or len(notes) > 6000 or len(markers) > 100:
        raise ValueError('追加语义会超过现有标注接口限制；不会丢弃原标注')
    body = {key: copy.deepcopy(annotation[key]) for key in ('reason',) if key in annotation}
    body.update(revision=revision, tags=tags, notes=notes, markers=markers, reviewer=reviewer)
    semantic.update(status='trajectory_bound_pending_human_review', arrival_verified=True,
                    episode_id=manifest['id'], source_status=manifest['status'],
                    resolved_goal_world_ned_m=goal,
                    observed_arrival_world_ned_m=selected[-1][1],
                    observed_arrival_error_m=math.dist(selected[-1][1], goal),
                    outbound_segment_simulation_s=[outbound[0], selected[-1][0]],
                    source_files_sha256=before, source_files_unchanged=True,
                    annotation_submitted=False, dataset_accepted=False)
    return {'semantic': semantic, 'annotation_request': body}


def save_new(directory, files):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--landmark-id', required=True)
    p.add_argument('--base-request', type=Path, required=True)
    p.add_argument('--takeoff-height-m', type=float, help='地标 XY 模式的普通起飞高度；默认沿用 base-request')
    p.add_argument('--ground-z', type=float, help='可选预览地面 Z；仅旧三维航点模式必填')
    p.add_argument('--arrival-tolerance-m', type=float, default=.5)
    p.add_argument('--hold-s', type=float, default=3)
    p.add_argument('--axis-order', choices=('xy', 'yx'), default='xy')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('bind')
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--current-annotation', type=Path, required=True)
    p.add_argument('--reviewer', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == 'prepare':
            matches = [r for r in read(args.catalog)['landmarks'] if r['landmark_id'] == args.landmark_id]
            if len(matches) != 1:
                raise ValueError('地标 ID 不存在或不唯一')
            result = prepare(read(args.base_request), matches[0], ground_z=args.ground_z,
                             tolerance_m=args.arrival_tolerance_m, hold_s=args.hold_s,
                             axis_order=args.axis_order, takeoff_height_m=args.takeoff_height_m)
            save_new(args.output, {'request.json': result['request'], 'semantic.json': result['semantic'],
                                  'package.json': result})
            print(json.dumps({'status': result['semantic']['status'], 'output': str(args.output),
                              'instruction': result['request']['instruction'],
                              'semantic_instruction': result['semantic']['semantic_instruction'],
                              'flight_submitted': False}, ensure_ascii=False))
        else:
            result = bind(read(args.package), args.episode, read(args.current_annotation), args.reviewer)
            save_new(args.output, {'semantic.bound.json': result['semantic'],
                                  'annotation-request.json': result['annotation_request']})
            print(json.dumps({'status': result['semantic']['status'], 'output': str(args.output),
                              'annotation_submitted': False}, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f'landmark_semantics: {exc}\n')


if __name__ == '__main__':
    main()
