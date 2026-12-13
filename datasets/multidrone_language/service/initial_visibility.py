"""Pre-arm geometric target visibility. No detector, pixel inference, or flight control.

The evidence is a geometric proxy, NOT an RGB recognition certificate. Teacher-only
coordinates never become a new student observation. All required vehicles must pass.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import uuid
from landmark_framing import projection, quaternion, xyz

SCHEMA = 'initial-target-visibility-v1'


def make_policy(plan):
    r = plan['instruction_resolution']
    surface_target = bool(r.get('native_surface_registration'))
    names = [p['vehicle_name'] for p in plan['request']['spawn_positions_ned_m']]
    index = next((i for i in r['outbound_phase_indices']
                  if plan['phases'][i]['kind'] == 'move' and all(
                      math.hypot(*plan['phases'][i].get('heading_hint_xy', {}).get(n, [0, 0])) > .01
                      for n in names)), None)
    if index is None:
        raise ValueError('起飞前朝向缺少有效首段水平导航方向，拒绝回退为出生机头方向')
    headings = {n: math.degrees(math.atan2(*reversed(plan['phases'][index]['heading_hint_xy'][n]))) for n in names}
    policy = {'schema': SCHEMA, 'required': True, 'all_vehicles_required': True,
            'initial_heading_source': 'first_outbound_navigation_tangent',
            'heading_phase_index': index, 'headings_degrees': headings,
            'camera_pitch_degrees': 0., 'camera_roll_degrees': 0.,
            'frame_margin_fraction': .04, 'minimum_visible_rays': 5, 'ray_count': 9,
            'minimum_bbox_width_fraction': .02, 'minimum_bbox_height_fraction': .04,
            'maximum_prearm_speed_mps': .1, 'maximum_camera_pose_error_m': .01,
            'maximum_camera_orientation_error_degrees': .1,
            'actor_pose_tolerance_m': .05, 'surface_impact_tolerance_m': .05,
            'fleet_registration_tolerance_m': .03,
            'target_geometry_mode': 'surface' if surface_target else 'actor',
            'trace_channel': 'Visibility', 'trace_complex_modes': [False, True],
            'only_own_vehicle_ignored': True, 'visual_processing_enabled': False,
            'rgb_visibility_certified': False, 'teacher_only': True}
    if surface_target:
        from surface_visibility_samples import measured_samples
        policy['surface_samples'] = measured_samples(r)
    return policy


def validate_policy(plan):
    actual = plan.get('terminal_contract', {}).get('initial_visibility')
    expected = make_policy(plan)
    if actual != expected:
        raise ValueError('起飞前可见性合同缺失或被修改；请重新解析任务')
    return expected


def assess_geometry(plan, cameras, evidence, nonce, *, predicted_camera_poses=False):
    """Pure, fail-closed assessment of a fresh UE trace response."""
    policy = validate_policy(plan)
    r = plan['instruction_resolution']
    names = set(policy['headings_degrees'])
    errors, rows = [], {}
    if set(cameras) != names or set(evidence.get('vehicles', {})) != names:
        errors.append('incomplete_fleet')
    if evidence.get('nonce') != nonce or evidence.get('resolution_sha256') != r['resolution_sha256']:
        errors.append('stale_or_wrong_plan_evidence')
    if evidence.get('error'):
        errors.append('ue_probe_error: ' + str(evidence['error']))
    finite3 = lambda a: isinstance(a, (list, tuple)) and len(a) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in a)
    target = evidence.get('target', {})
    surface_target = policy['target_geometry_mode'] == 'surface'
    registration = r.get('native_surface_registration')
    if surface_target:
        expected_impact = registration.get('impact_world_ned_m', []) if isinstance(registration, dict) else []
        observed_impact = target.get('impact_world_ned_m', [])
        if (target.get('name') != r['target_actor_name'] or target.get('geometry_mode') != 'surface'
                or target.get('component_path') != registration.get('component_path')
                or target.get('hit_item') != registration.get('hit_item')
                or not finite3(expected_impact) or not finite3(observed_impact)
                or math.dist(observed_impact, expected_impact) > policy['surface_impact_tolerance_m']):
            errors.append('target_surface_identity_or_impact_mismatch')
        if target.get('hidden') is not False:
            errors.append('target_hidden_or_unknown')
        center, extent = expected_impact, None
    else:
        actual = target.get('actor_world_ned_m', [])
        if (target.get('name') != r['target_actor_name'] or not finite3(actual)
                or math.dist(actual, r['actor_world_ned_m']) > policy['actor_pose_tolerance_m']):
            errors.append('target_identity_or_pose_mismatch')
        center, extent = target.get('bounds_center_world_ned_m', []), target.get('bounds_extent_m', [])
        if not finite3(center) or not finite3(extent) or any(v <= 0 for v in extent):
            errors.append('invalid_target_bounds')
        if target.get('hidden') is not False:
            errors.append('target_hidden_or_unknown')
    if errors:
        return {'pass': False, 'errors': errors, 'vehicles': rows}
    corners = [] if surface_target else [[center[k] + sign[k]*extent[k] for k in range(3)]
               for sign in __import__('itertools').product((-1, 1), repeat=3)]
    for name in sorted(names):
        camera, vehicle = cameras[name], evidence['vehicles'][name]
        rejected = []
        reg_error = vehicle.get('body_registration_error_m')
        if not predicted_camera_poses and (type(reg_error) not in (int, float) or not math.isfinite(reg_error)
                or not 0 <= reg_error <= policy['fleet_registration_tolerance_m']):
            rejected.append('body_registration_mismatch')
        project = lambda p: projection(p, camera['position_world_ned_m'], camera['quaternion_xyzw'], camera['horizontal_fov_degrees'], camera['width']/camera['height'])
        ps = [project(p) for p in (policy['surface_samples']['points_world_ned_m'] if surface_target else corners)]
        margin = policy['frame_margin_fraction']
        full_bounds = all(p['in_front'] and margin <= p['u'] <= 1-margin and margin <= p['v'] <= 1-margin for p in ps)
        width = max(p['u'] for p in ps)-min(p['u'] for p in ps) if all(p['in_front'] for p in ps) else 0.
        height = max(p['v'] for p in ps)-min(p['v'] for p in ps) if all(p['in_front'] for p in ps) else 0.
        if not full_bounds: rejected.append('target_bounds_outside_margin')
        if not surface_target and (width < policy['minimum_bbox_width_fraction'] or height < policy['minimum_bbox_height_fraction']):
            rejected.append('target_projection_too_small')
        rays = vehicle.get('rays', [])
        visible = []
        if len(rays) != policy['ray_count'] or {x.get('index') for x in rays} != set(range(policy['ray_count'])):
            rejected.append('invalid_ray_set')
        for ray in rays:
            traces = ray.get('traces', [])
            point = ray.get('sample_world_ned_m')
            if not finite3(point):
                rejected.append('invalid_ray_point'); continue
            pr = project(point)
            if surface_target:
                expected_points = policy['surface_samples']['points_world_ned_m']
                index = ray.get('index')
                if type(index) is not int or not 0 <= index < len(expected_points) or math.dist(point, expected_points[index]) > 1e-6:
                    rejected.append('unregistered_or_duplicate_surface_sample')
                    continue
                hit_target = (len(traces) == 2 and [t.get('complex') for t in traces] == [False, True]
                              and all(t.get('blocking_hit') is True
                                      and t.get('component_path') == registration['component_path']
                                      and t.get('hit_item') == registration['hit_item']
                                      and finite3(t.get('impact_world_ned_m'))
                                      and math.dist(t['impact_world_ned_m'], point) <= policy['surface_impact_tolerance_m']
                                      and t.get('start_penetrating') is False for t in traces))
            else:
                hit_target = (len(traces) == 2 and [t.get('complex') for t in traces] == [False, True]
                              and all(t.get('blocking_hit') is True and t.get('actor_name') == r['target_actor_name']
                                      and t.get('start_penetrating') is False for t in traces))
            if hit_target and pr['in_frame'] and margin <= pr['u'] <= 1-margin and margin <= pr['v'] <= 1-margin:
                visible.append(ray['index'])
        if len(visible) < policy['minimum_visible_rays']: rejected.append('insufficient_unoccluded_target_rays')
        rows[name] = {'pass': not rejected, 'reasons': rejected, 'visible_ray_count': len(visible),
                      'visible_ray_indices': visible, 'ray_count': len(rays),
                      'full_bounds_in_frame_with_margin': full_bounds,
                      'projected_bbox_width_fraction': width, 'projected_bbox_height_fraction': height,
                      'projected_bbox_width_px': width*camera['width'], 'projected_bbox_height_px': height*camera['height'],
                      'bbox_corner_projections': ps, 'surface_target': surface_target,
                      'body_registration_error_m': reg_error}
    return {'pass': all(v['pass'] for v in rows.values()) and len(rows) == len(names), 'errors': errors, 'vehicles': rows}


def _save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def _archive_frame(response, path):
    """Normal RGB video encoding, never recognition/segmentation or a raw PNG."""
    import av
    import numpy as np
    w, h = int(response.width), int(response.height)
    pixels = np.frombuffer(bytes(response.image_data_uint8), dtype=np.uint8)
    if w <= 0 or h <= 0 or pixels.size != w*h*3:
        raise RuntimeError('解锁前RGB帧为空或不是原生packed RGB')
    with av.open(str(path), 'w') as output:
        stream = output.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'fast'}
        frame = av.VideoFrame.from_ndarray(pixels.reshape(h, w, 3), format='rgb24')
        frame.pts = 0
        for packet in stream.encode(frame): output.mux(packet)
        for packet in stream.encode(): output.mux(packet)
    return {'file': str(path.name), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'frames': 1, 'simulation_timestamp_ns': int(response.time_stamp),
            'role': 'unarmed_initial_observation_evidence_not_flight_video'}


def run_gate(client, api, plan, origins, rig, directory, cancel=None, timeout_s=90., initialization_report=None):
    """Run only under the collector lock or an idle preflight owner; never arms."""
    from single_target_camera import orientation_error
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory/'initial-visibility-report.json'
    if report_path.exists():
        raise RuntimeError('初始可见性证据已存在；拒绝覆盖或复用旧检查')
    nonce = uuid.uuid4().hex
    airborne = plan['request'].get('initial_state', {}).get('mode') == 'airborne_formation'
    report = {'schema': SCHEMA, 'required': True, 'pass': False, 'nonce': nonce,
              'resolution_sha256': plan['instruction_resolution']['resolution_sha256'],
              'check_before_arming': not airborne, 'check_before_task_recording': True,
              'initial_state_mode': 'airborne_formation' if airborne else 'ground_legacy',
              'flight_executed_by_gate': False,
              'visual_processing_enabled': False, 'rgb_visibility_certified': False,
              'evidence_kind': 'render-pose-verified_geometric_visibility_proxy',
              'cameras': {}, 'policy': None}
    _save(report_path, report)
    try:
        policy = validate_policy(plan)
        report['policy'] = policy
        if set(origins) != set(policy['headings_degrees']): raise RuntimeError('缺少完整机群')
        def check_idle_state():
            if cancel is not None and cancel.is_set(): raise RuntimeError('操作者取消起飞前可见检查')
            if not client.simIsPause(): raise RuntimeError('起飞前可见检查必须暂停仿真')
            states = {n: client.getMultirotorState(vehicle_name=n) for n in origins}
            if airborne:
                from airborne_start import CHECKS, readback
                verified = initialization_report or {}
                if (verified.get('mode') != 'airborne_formation'
                        or verified.get('initial_state') != plan['request']['initial_state']
                        or not all(verified.get('checks', {}).get(k) is True
                                   for k in CHECKS if k != 'sensors_ready_and_causal')):
                    raise RuntimeError('空中目标可见检查缺少本次完整初态与净空验收')
                sample = readback(states, origins, plan['request']['initial_state'])
                if not all(v['stable'] and client.isApiControlEnabled(vehicle_name=n)
                           for n,v in sample.items()):
                    raise RuntimeError('空中目标可见检查必须稳定悬停并保持控制接管')
            for n,s in states.items():
                velocity = xyz(s.kinematics_estimated.linear_velocity)
                if (not airborne and int(s.landed_state) != 0) or not all(math.isfinite(x) for x in velocity) or math.dist(velocity, [0,0,0]) > policy['maximum_prearm_speed_mps']:
                    raise RuntimeError(f'{n}: 必须落地静止后检查初始视野')
            return states
        states = check_idle_state()
        positions = {n: [a+b for a,b in zip(xyz(s.kinematics_estimated.position), origins[n])] for n,s in states.items()}
        rig.initialize_before_arming(states, positions)
        for name in origins:
            check_idle_state()
            # Two paused renders flush the changed camera transform without moving the aircraft.
            request = [api.ImageRequest('0', api.ImageType.Scene, False, False)]
            client.simGetImages(request, vehicle_name=name)
            responses = client.simGetImages(request, vehicle_name=name)
            if len(responses) != 1: raise RuntimeError(f'{name}: 解锁前图像响应缺失')
            image = responses[0]
            info = client.simGetCameraInfo('0', vehicle_name=name)
            cp = [a+b for a,b in zip(xyz(image.camera_position), origins[name])]
            cq = quaternion(image.camera_orientation)
            expected = rig.records[name]
            pos_error = math.dist(cp, expected['camera_world_ned_m'])
            angle_error = orientation_error(cq, expected['desired_camera_world_quaternion_xyzw'])
            if (pos_error > policy['maximum_camera_pose_error_m'] or angle_error > policy['maximum_camera_orientation_error_degrees']
                    or int(image.time_stamp) <= 0):
                raise RuntimeError(f'{name}: 实际渲染相机与计划初始朝向不一致')
            archive = _archive_frame(image, directory/f'{name}-prearm.mp4')
            if airborne:
                archive['role'] = 'paused_airborne_initial_observation_outside_task_recording'
            report['cameras'][name] = {'position_world_ned_m': cp, 'quaternion_xyzw': cq,
                'body_world_ned_m': positions[name], 'horizontal_fov_degrees': float(info.fov),
                'width': int(image.width), 'height': int(image.height),
                'simulation_timestamp_ns': int(image.time_stamp), 'body_timestamp_ns': int(states[name].timestamp),
                'initial_heading_degrees': policy['headings_degrees'][name],
                'camera_position_error_m': pos_error, 'camera_orientation_error_degrees': angle_error,
                'archive': archive}
        stamps = {x['simulation_timestamp_ns'] for x in report['cameras'].values()}
        if len(stamps) != 1: raise RuntimeError('解锁前多机图像不同步')
        _save(report_path, report)
        resolution = plan['instruction_resolution']
        payload = {'nonce': nonce, 'resolution_sha256': report['resolution_sha256'],
                   'target_actor_name': resolution['target_actor_name'],
                   'target_world_ned_m': resolution['actor_world_ned_m'],
                   'target_geometry_mode': policy['target_geometry_mode'],
                   'native_surface_registration': copy.deepcopy(resolution.get('native_surface_registration')),
                   'surface_sample_points_world_ned_m': policy.get('surface_samples', {}).get('points_world_ned_m'),
                   'cameras': report['cameras'], 'result_path': str((directory/'geometry-response.json').resolve())}
        request_path = directory/'geometry-request.json'
        _save(request_path, payload)
        template = Path(__file__).with_name('initial_visibility_ue.py').read_text()
        script = directory/'geometry-probe.py'
        script.write_text(template.replace('REQUEST_PATH = None', 'REQUEST_PATH = ' + repr(str(request_path.resolve()))))
        if not client.simRunConsoleCommand('py ' + str(script.resolve())):
            raise RuntimeError('UE拒绝执行解锁前几何可见查询')
        result_path = Path(payload['result_path'])
        deadline = time.monotonic() + timeout_s
        while not result_path.exists():
            if cancel is not None and cancel.is_set(): raise RuntimeError('操作者取消起飞前可见检查')
            if time.monotonic() >= deadline: raise RuntimeError('解锁前几何可见查询超时；禁止解锁')
            time.sleep(.1)
        evidence = json.loads(result_path.read_text())
        report['geometry'] = evidence
        report.update(assess_geometry(plan, report['cameras'], evidence, nonce))
        final_states = check_idle_state()
        for n,s in final_states.items():
            now = [a+b for a,b in zip(xyz(s.kinematics_estimated.position), origins[n])]
            if math.dist(now, positions[n]) > .002: raise RuntimeError(f'{n}: 检查期间位置改变')
        _save(report_path, report)
        if not report['pass']:
            failures = {n: x['reasons'] for n,x in report.get('vehicles', {}).items() if not x['pass']}
            raise RuntimeError(f'起飞前目标几何可见检查未通过，禁止解锁：{report["errors"] or failures}')
        rig.initial_observations = copy.deepcopy(report['cameras'])
        rig.initial_visibility_verified = True
        return report
    except Exception as exc:
        report['pass'] = False
        report['error'] = f'{type(exc).__name__}: {exc}'
        _save(report_path, report)
        raise
