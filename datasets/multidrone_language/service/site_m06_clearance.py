"""Negative evidence only: a measured fixed-column refusal before descent in owned UE."""
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from airborne_start import POLICY, readback
from avoidance import AvoidanceError
from capture_quality import capture_dimensions

SCHEMA = 'site-m06-clearance-stop-v1'
STAGE = 'before_descent'
REASON = 'observed_fixed_column_blocked'
CLEARANCE_M = 1.05


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def vec(v, length=3):
    return isinstance(v, list) and len(v) == length and all(number(x) for x in v)


def nearest_observation(points, start, target):
    """Distance and witness in the existing two-segment predicted landing envelope."""
    if not len(points):
        return None, None
    start, target = np.asarray(start), np.asarray(target)
    above = np.array([target[0], target[1], start[2]])
    end = target + np.array([0., 0., .5 * (1.2 + .5 / 2)])
    minimum, witness = math.inf, None
    for a, b in ((start, above), (above, end)):
        delta = b - a
        alpha = np.clip((points-a) @ delta / max(float(delta @ delta), 1e-12), 0, 1)
        distances = np.linalg.norm(points-a-alpha[:, None]*delta, axis=1)
        i = int(np.argmin(distances))
        if distances[i] < minimum:
            minimum, witness = float(distances[i]), points[i].tolist()
    return minimum, witness


class FixedSlotClearanceError(AvoidanceError):
    def __init__(self, proof):
        self.proof = proof
        super().__init__(description(proof))


def description(p):
    n = p['vehicle']
    return f"{n} 原槽位下降前实测净空 {p['columns'][n]['clearance_m']:.3f} m，低于 {CLEARANCE_M} m"


def fresh(stamp, age, state_stamp, max_age):
    return (type(stamp) is int and 0 < stamp <= state_stamp and number(age) and
            0 <= age <= max_age and abs((state_stamp-stamp)/1e9-age) < 1e-6)


def validate_measurement(p, homes):
    cols, vehicle = p['columns'], p['vehicle']
    require(p['schema']==SCHEMA and p['stage']==STAGE and p['reason']==REASON and
            p['sample_at'] in ('selection','recheck') and p['threshold_m']==CLEARANCE_M and
            isinstance(cols,dict) and set(cols)==set(homes) and vehicle in homes, '净空证据范围不符')
    stamps = []
    for n,r in cols.items():
        stamp, pos, support, target = r['state_stamp_ns'], r['position'], r['support'], r['sweep_target']
        plane, grid, lidar = r['survey_z'], r['grid'], r['lidar']
        require(type(stamp) is int and stamp>0 and vec(pos) and vec(support) and vec(target) and
                r['label']=='landing_grid_v1:flat' and number(plane) and abs(support[2]-plane)<=.12 and
                support[2]-pos[2]>=1 and abs(target[2]-support[2])<=.5 and
                math.dist(pos[:2],homes[n][:2])<=.15 and math.dist(support[:2],homes[n][:2])<=.15 and
                math.dist(target[:2],homes[n][:2])<=.15, '原槽位、平面或下降通道测量不一致')
        require(vec(grid['center_world_xy_m'],2) and math.dist(grid['center_world_xy_m'],support[:2])<=.005 and
                fresh(grid['timestamp_ns'],grid['age_s'],stamp,.15) and
                fresh(lidar['lidar_timestamp_ns'],lidar['lidar_age_s'],stamp,.5) and
                lidar['motion_compensated'] is True and type(lidar['obstacle_points']) is int and lidar['obstacle_points']>=0,
                '全队网格或雷达测量缺失、过期或不因果')
        require(type(r['world_return_count']) is int and r['world_return_count']>=lidar['obstacle_points'] and
                type(r['points_above_support']) is int and 0<=r['points_above_support']<=sum(c['world_return_count'] for c in cols.values()),
                '障碍点计数不符')
        witness, distance, source = r['witness'], r['clearance_m'], r['witness_source']
        if r['points_above_support']:
            sensor=cols[source['vehicle']]
            require(type(source['index']) is int and 0<=source['index']<sensor['world_return_count'] and
                    source['timestamp_ns']==sensor['lidar']['lidar_timestamp_ns'] and vec(witness) and
                    witness[2]<support[2]-.12 and number(distance) and distance>=0 and
                    abs(nearest_observation(np.array([witness]),pos,target)[0]-distance)<1e-6,
                    '不能从当次雷达障碍点复核通道净空')
        else:
            require(n!=vehicle and witness is distance is source is None, '被拒槽位缺少实测障碍点')
        stamps.append(stamp)
    require(max(stamps)-min(stamps)<=POLICY['maximum_timestamp_skew_ns'] and cols[vehicle]['clearance_m']<CLEARANCE_M,
            '测量不同步或未达到拒绝条件')


def frozen_fleet(client, req, homes, proof):
    client.simPause(True)
    require(client.simIsPause() is True and set(client.listVehicles())==set(homes), '未确认当前全队仿真暂停')
    states = {n:client.getMultirotorState(vehicle_name=n) for n in homes}
    fleet = readback(states,homes,req['initial_state'])
    for n,r in fleet.items():
        r['collision_free'] = client.simGetCollisionInfo(vehicle_name=n).has_collided is False
        r['controlled'] = client.isApiControlEnabled(vehicle_name=n) is True
    require(client.simIsPause() is True, '复核期间仿真不再暂停')
    validate_fleet(fleet,homes,proof)
    return fleet


def validate_fleet(fleet, homes, p):
    require(set(fleet)==set(homes), '暂停回执缺少飞机')
    for n,r in fleet.items():
        col = p['columns'][n]
        require(r['simulation_timestamp_ns']==col['state_stamp_ns'] and r['stable'] is True and
                r['collision_free'] is True and r['controlled'] is True and vec(r['position_world_ned_m']) and
                math.dist(r['position_world_ned_m'],col['position'])<=.005 and
                math.dist(r['position_world_ned_m'],homes[n])<=POLICY['position_tolerance_m'] and
                number(r['speed_mps']) and 0<=r['speed_mps']<=POLICY['speed_tolerance_mps'] and
                number(r['angular_speed_radps']) and 0<=r['angular_speed_radps']<=POLICY['angular_speed_tolerance_radps'] and
                vec(r['linear_velocity_ned_mps']) and abs(math.hypot(*r['linear_velocity_ned_mps'])-r['speed_mps'])<1e-6 and
                vec(r['angular_velocity_radps']) and abs(math.hypot(*r['angular_velocity_radps'])-r['angular_speed_radps'])<1e-6 and
                number(r['heading_error_deg']) and 0<=r['heading_error_deg']<=POLICY['heading_tolerance_deg'] and
                all(number(r[k]) and abs(r[k])<=POLICY['attitude_tolerance_deg'] for k in ('roll_deg','pitch_deg')),
                '未证明下降前各机在原槽位稳定无碰撞')


def validate_attempt(q, req, p, homes):
    """The clearance stop must be the only fault, at the last control timestamp."""
    checks, avoid = q['checks'], q['obstacle_avoidance']
    land, sampling = avoid['safe_landing'], q['rgb_sampling']
    first=p['sample_at']=='selection'
    require(checks['all_streams'] is True and checks['no_raw_frame_files'] is True and
            all(q['capture_rendering'][key]['pass'] is True for key in ('apply','before_training')) and
            avoid['emergency_stop'] is True and not avoid.get('collision_detected') and avoid['sensor_failures']==0 and
            avoid['sensor_reads']>=len(homes) and land['sensor_failures']==0 and land['sensor_reads']>=len(homes) and
            land['policy']=='physics_swept_fixed_vertical_slots_v1' and land['observed_envelope_enabled'] is True and
            land['observed_clearance_m']==CLEARANCE_M and land['stage']==('not_started' if first else 'reposition'),
            '传感器、着陆阶段、渲染或碰撞回执不一致')
    n=p['vehicle']; measured=p['columns'][n]['clearance_m']
    if first:
        rows=[d['candidates'][40] for d in land['candidate_diagnostics'] if d['vehicle_name']==n]
        require(len(rows)==1 and rows[0]['rejected_by']==['observed_approach_or_descent_envelope_blocked'] and
                rows[0]['minimum_observed_envelope_clearance_m']==measured,'首次拒绝不是单一的实测净空不足')
    else:
        require(land['pre_descent_observed_clearance_m']=={n:c['clearance_m'] for n,c in p['columns'].items()},
                '下降前复测与拒绝记录不一致')
    channels=set(homes)|{'overview'}; frames=sampling['captured_samples']
    require(type(frames) is int and (frames==0 if first else frames>0) and set(q['streams'])==channels and
            all(type(row['frames']) is int and row['frames']==frames for row in q['streams'].values()) and
            sampling['end_timestamp_ns']==p['columns'][next(iter(homes))]['state_stamp_ns'] and
            type(sampling['origin_timestamp_ns']) is int and 0<sampling['origin_timestamp_ns']<=sampling['end_timestamp_ns'],
            '采样时钟、原始通道或实际帧数不符')
    if first:
        require(sampling['control_samples']==1 and sampling['origin_timestamp_ns']==sampling['end_timestamp_ns'] and
                not q['encoded'], '首次拒绝的时间或零帧记录不符')
    else:
        require(all(checks[k] is True for k in ('encoded_all_frames','encoded_native_dimensions','rgb_5hz_schedule_complete','rgb_5hz_timestamps_valid','rgb_streams_synchronized')) and
                set(q['encoded'])==channels and all(e['frames']==frames and (e['width'],e['height'])==capture_dimensions(req,n)
                for n,e in q['encoded'].items()), '已有视频帧不能完整核验')


def validate_receipt(entry, req):
    """Used at initial QA and again for persisted records before a resume."""
    try:
        q, spec = entry['quality'], req['atomic_spec']
        p, checks = q['site_geometry_rejection'], q['checks']
        ident = entry.get('id') or entry.get('episode_id')
        require(spec['template_id']=='SFAT-M06-default' and spec['site_ref'] and p['site_ref']==spec['site_ref'] and
                p['case_id']==spec['case_id'] and isinstance(ident,str) and re.fullmatch(r'UI_[0-9a-f]{16}',ident) and
                Path(entry.get('path') or entry['episode_directory']).name==ident and
                p['episode_id']==ident and q['pass'] is False and q['site_precontrol_status']=='passed' and
                checks['site_precontrol_corridor_verified'] is True and checks['airborne_initialization_verified'] is True and
                all(checks[k] is False for k in ('execution_completed','pilot_task_semantics_verified','safe_landing_verified',
                    'landed_and_disarmed','atomic_window_complete')) and q['final_landing']=={} and
                q['site_motion']['touchdown_verified'] is False and q['site_motion']['errors']==[], '任务、实例或负例终态不匹配')
        homes = {r['vehicle_name']:[r[k] for k in 'xyz'] for r in req['spawn_positions_ned_m']}
        validate_measurement(p,homes)
        validate_attempt(q,req,p,homes)
        require(q['error']=='FixedSlotClearanceError: '+description(p), '存在其他执行错误')
        end = p['safe_end']
        validate_fleet(end['fleet'],homes,p)
        confirmed,finished=(datetime.fromisoformat(s) for s in (end['confirmed_at'],q['finished_at']))
        submitted_at=entry.get('submitted_at')
        require(confirmed.tzinfo and finished.tzinfo and confirmed<=finished and
                (submitted_at is None or datetime.fromisoformat(submitted_at)<=confirmed), '退出时间与本条任务不符')
        require(end['episode_id']==ident and end['case_id']==p['case_id'] and end['paused'] is True and
                end['before_descent'] is True and end['scene_stopped'] is True and end['rpc_released'] is True and
                type(end['pid']) is int and end['pid']>0 and type(end['exit_code']) is int and
                end['exit_code'] in (0,-15,143), '没有本条受管场景的安全退出回执')
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        return False, f'M06 净空或安全结束证据不完整：{exc}'
    return True, None
