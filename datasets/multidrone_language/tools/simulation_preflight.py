#!/usr/bin/env python3
"""Unarmed UE-only spawn measurements; never arm, teleport, approve or fly.

A ground-contact solver tolerance is not a collision-free-flight guarantee.
Each actual episode still repeats the executor's own fail-closed preflight.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.dont_write_bytecode = True
import auto_collect as ac

MODE = 'user_authorized_simulation_preflight_v1'
SAFETY_FILES = ('runtime.py', 'planner.py', 'server.py', 'ground_calibration.py',
                'avoidance.py', 'motion_guard.py', 'swarm_navigation.py', 'landing.py', 'image_capture.py')


def source_hashes():
    return {name: hashlib.sha256((ac.DATASET/'service'/name).read_bytes()).hexdigest()
            for name in SAFETY_FILES}


def configuration(request):
    return {key: request[key] for key in ('scene_id', 'drone_count', 'spawn_positions_ned_m', 'capture')}


def validate_authorization(auth):
    ac.require(isinstance(auth, dict) and auth.get('mode') == 'user_authorized_ue_simulation'
               and auth.get('human_site_survey_claimed') is False
               and isinstance(auth.get('user_request'), str) and bool(auth['user_request'].strip()),
               '缺少明确的 UE 仿真用户授权；不是人工场地勘察')
    try:
        stamp = datetime.fromisoformat(auth['authorized_at'])
        ac.require(stamp.tzinfo is not None and stamp <= datetime.now(timezone.utc), '仿真授权时间无效')
    except (KeyError, ValueError, TypeError) as exc:
        raise ac.BatchError('仿真授权时间无效') from exc


def assess_samples(ground, samples):
    """Conservative, inspectable limits; normal ground-envelope overlap is expected."""
    checks = {'ground_stable': ground.get('pass') is True, 'vehicles_measured': bool(samples)}
    positions = []
    for name, s in samples.items():
        v = ground.get('vehicles', {}).get(name, {})
        pos = v.get('position_world_ned_m', [])
        checks[name+'/finite_pose'] = len(pos) == 3 and all(math.isfinite(x) for x in pos)
        if checks[name+'/finite_pose']:
            positions.append(pos)
        checks[name+'/landed_unarmed'] = s.get('landed_state') == 0 and s.get('api_control_enabled') is False
        c = s.get('collision', {})
        normal = c.get('normal_ned', [])
        depth = c.get('penetration_depth_m', math.inf)
        checks[name+'/ground_contact_not_wall'] = (
            c.get('has_collided') is True and c.get('time_stamp', 0) > 0
            and len(normal) == 3 and all(math.isfinite(x) for x in normal)
            and normal[2] <= -.98 and math.isfinite(depth) and 0 <= depth <= .05)
        row = s.get('motion_sweep', [])
        valid = len(row) == 13 and all(math.isfinite(x) for x in row)
        checks[name+'/swept_body_ground_only'] = valid and (row[1] == 0 or (row[1] == 1 and row[7] <= -.98))
        checks[name+'/actor_pose_matches'] = valid and math.dist(row[10:13], s['estimated_local_ned_m']) <= .25
        distance = s.get('nearest_obstacle_m')
        checks[name+'/obstacle_clearance'] = distance is None or (math.isfinite(distance) and distance >= 1.45)
        checks[name+'/lidar_and_landing_capable'] = (s.get('lidar_valid') is True and s.get('landing_grid_valid') is True)
    checks['all_vehicles_measured'] = set(samples) == set(ground.get('vehicles', {}))
    minimum = min((math.dist(a, b) for i,a in enumerate(positions) for b in positions[i+1:]), default=None)
    checks['peer_separation'] = minimum is not None and minimum >= 2.5
    return {'pass': all(checks.values()), 'checks': checks,
            'minimum_peer_distance_m': minimum, 'failed_checks': [k for k,v in checks.items() if not v],
            'limits': {'max_ground_contact_penetration_m': .05, 'min_lidar_obstacle_clearance_m': 1.45,
                       'min_peer_separation_m': 2.5, 'max_actor_estimate_deviation_m': .25},
            'limitation': 'Measured spawn checks only, not full-route certification. Ground contact allows <=5cm solver penetration; no pose teleport. Runtime obstacle avoidance and QA remain mandatory.'}


def validate_simulation_review(review, manifest):
    validate_authorization(review.get('authorization'))
    ac.require(review.get('mode') == MODE, '未知仿真授权模式')
    report = review.get('preflight', {})
    ac.require(isinstance(report, dict) and report.get('pass') is True
               and review.get('preflight_sha256') == ac.digest(report), '自动预检报告缺失、失败或被修改')
    ac.require(report.get('manifest_sha256') == ac.digest(manifest), '自动预检不属于当前批次')
    ac.require(report.get('safety_source_sha256') == source_hashes(), '预检后安全执行代码发生变化')
    configs = {ac.digest(configuration(x['request'])) for x in manifest['items']}
    ac.require(configs == {report.get('configuration_sha256')}, '自动预检未覆盖所有出生点/场景/采集配置')
    ac.require(all(x['request']['capture'].get('obstacle_avoidance_enabled') is True for x in manifest['items']),
               '自动确认必须启用路线避障')
    expected_names = {p['vehicle_name'] for p in manifest['items'][0]['request']['spawn_positions_ned_m']}
    ac.require(set(report.get('vehicles', {})) == expected_names, '预检缺少无人机测量')
    assessment = assess_samples(report.get('ground', {}), report.get('vehicles', {}))
    ac.require(assessment['pass'] and report.get('assessment') == assessment, '实测出生点未通过安全判据')
    ac.require(report.get('rpc_endpoint') == '127.0.0.1:41461' and report.get('service_url') == 'http://127.0.0.1:8765'
               and report.get('collector_version') == 15 and type(report.get('scene_pid')) is int,
               '预检不是指定 UE 仿真端点')
    try:
        stamp = datetime.fromisoformat(report['measured_at'])
        ac.require(stamp.tzinfo is not None and 0 <= (datetime.now(timezone.utc)-stamp).total_seconds() <= 21600,
                   '自动预检超过6小时或时间非法；启动/续跑前重新预检')
    except (KeyError, ValueError, TypeError) as exc:
        raise ac.BatchError('自动预检时间无效') from exc



def safe_to_wait_for_scene(health):
    # The service's collection_busy also covers scene-only startup. Waiting is
    # safe, but no AirSim reset/probe is permitted until ready AND any_busy=false.
    return (not health.get('swarm_expert', {}).get('busy')
            and (not health.get('collection_busy')
                 or (health.get('active_id') is None
                     and health.get('scene', {}).get('status') == 'starting')))


def probe(manifest, auth, output, wait_seconds=900):
    ac.validate_manifest(manifest, 400)
    validate_authorization(auth)
    output = Path(output)
    ac.require(not output.exists(), '预检输出已存在；拒绝覆盖现场证据')
    output.mkdir(parents=True)
    api = ac.LocalAPI()
    request = copy.deepcopy(manifest['items'][0]['request'])
    configs = {ac.digest(configuration(x['request'])) for x in manifest['items']}
    ac.require(len(configs) == 1 and request['capture'].get('obstacle_avoidance_enabled') is True,
               '本预检仅支持相同出生配置并开启避障的批次')
    request['safety_confirmed'] = True
    sys.path.insert(0, str(ac.DATASET/'service'))
    import runtime as rt
    from ground_calibration import assess_ground
    from avoidance import ObstacleAvoidance
    from landing import SafeLanding
    lock = Path(tempfile.gettempdir())/f'multidrone-auto-{os.getuid()}-{api.port}.lock'
    c = None
    report = {'mode': MODE, 'measured_at': ac.now(), 'pass': False,
              'manifest_sha256': ac.digest(manifest), 'configuration_sha256': next(iter(configs)),
              'safety_source_sha256': source_hashes(), 'rpc_endpoint': '127.0.0.1:41461',
              'service_url': api.url, 'human_site_survey_claimed': False}
    with ac.exclusive_lock(lock):
        try:
            deadline = time.monotonic()+wait_seconds
            while True:
                h = api.get('/api/health')
                ac.require(h.get('ok') is True and h.get('mode') == 'real' and h.get('collector_version') == 15
                           and not h.get('automation_test_mode'), '预检拒绝非真实仿真控制台')
                ac.require(safe_to_wait_for_scene(h), '其他采集正忙，禁止预检接管')
                if h['scene']['status'] == 'ready' and not h.get('any_busy'):
                    break
                ac.require(h['scene']['status'] not in ('error', 'stopped'), 'UE 场景未启动或启动失败')
                ac.require(time.monotonic() < deadline, '等待 UE 就绪超时')
                time.sleep(2)
            scene = h['scene']
            ac.require(scene['scene_id'] == request['scene_id'] and scene.get('pid'), 'UE 场景不匹配')
            actual_settings = ac.load_json(Path(scene['settings']))
            ac.require(actual_settings == rt.settings_for(request), '正在运行的 UE 出生配置不匹配')
            report.update(scene_pid=scene['pid'], scene=scene, collector_version=h['collector_version'])
            c = rt.client(timeout=30)
            names = [p['vehicle_name'] for p in request['spawn_positions_ned_m']]
            ac.require(set(c.listVehicles()) == set(names), 'RPC 无人机集合不匹配')
            ac.require(all(not c.isApiControlEnabled(vehicle_name=n) for n in names), '已有控制权，禁止重置')
            c.reset()
            c.simPause(True)
            avoidance, landing = ObstacleAvoidance(), SafeLanding()
            avoidance.enable_navigation()
            origins = {p['vehicle_name']: [p[k] for k in ('x','y','z')] for p in request['spawn_positions_ned_m']}
            for _ in range(100):
                c.simContinueForTime(.020)
                c.simPause(True)
                for name in names:
                    state = c.getMultirotorState(vehicle_name=name)
                    position = [a+b for a,b in zip(rt.xyz(state.kinematics_estimated.position),origins[name])]
                    avoidance.record_pose(name, state, position)
            states = {n:c.getMultirotorState(vehicle_name=n) for n in names}
            ground = assess_ground(states, origins)
            report['ground'] = ground
            ac.atomic_json(output/'preflight.json', report)
            ac.require(ground['pass'], '出生点地面不稳定/高差超限；未解锁')
            samples = {}
            for name in names:
                state = states[name]
                local = rt.xyz(state.kinematics_estimated.position)
                position = [a+b for a,b in zip(local, origins[name])]
                points, lidar = avoidance.read_points(c, name, state, position, ground['ground_world_ned_m'][name], calibrate_ground=True)
                grid, labels, grid_evidence = landing.read_grid(c, name, state, position)
                avoidance.preflight_motion(c, name)
                sweep = avoidance.motion_guard.read(c,name,[[0.,0.,0.]])[0].tolist()
                collision = c.simGetCollisionInfo(vehicle_name=name)
                samples[name] = {'landed_state': int(state.landed_state), 'api_control_enabled': bool(c.isApiControlEnabled(vehicle_name=name)),
                    'estimated_local_ned_m': local, 'motion_sweep': sweep,
                    'collision': {'has_collided': bool(collision.has_collided), 'time_stamp': int(collision.time_stamp),
                                  'normal_ned': rt.xyz(collision.normal), 'penetration_depth_m': float(collision.penetration_depth),
                                  'object_name': str(collision.object_name)},
                    'nearest_obstacle_m': min((math.dist(p,[0,0,0]) for p in points),default=None),
                    'lidar_valid': True, 'lidar': lidar, 'ground_plane_ned_z_m': avoidance.ground_planes[name],
                    'landing_grid_valid': True, 'landing_grid': grid_evidence,
                    'landing_grid_center_label': labels[40]}
                report['vehicles'] = samples
                ac.atomic_json(output/'preflight.json', report)
            report['assessment'] = assess_samples(ground, samples)
            report['pass'] = report['assessment']['pass']
            report['measured_at'] = ac.now()
            ac.atomic_json(output/'preflight.json', report)
            ac.require(report['pass'], '出生点实测未通过：'+','.join(report['assessment']['failed_checks']))
            review = {'mode':MODE, 'manifest_sha256':ac.digest(manifest), 'confirmed':True,
                      'reviewer':'simulation_preflight.py (automated, not human site survey)',
                      'reviewed_at':ac.now(), 'evidence':'Unarmed live UE measurements in preflight.json; per-episode runtime gates retained.',
                      'case_ids':[r['case_id'] for r in manifest['items']], 'authorization':auth,
                      'preflight':report, 'preflight_sha256':ac.digest(report)}
            validate_simulation_review(review,manifest)
            ac.atomic_json(output/'simulation_review.json', review)
            return report
        except Exception as exc:
            report['pass'] = False
            report['error'] = f'{type(exc).__name__}: {exc}'
            ac.atomic_json(output/'preflight.json', report)
            raise
        finally:
            if c is not None:
                c.simPause(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = probe(ac.load_json(args.manifest), ac.load_json(args.authorization), args.output)
    print(json.dumps({'pass':report['pass'], 'scene_pid':report['scene_pid'], 'assessment':report['assessment'],
                      'review':str(args.output/'simulation_review.json')},ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
