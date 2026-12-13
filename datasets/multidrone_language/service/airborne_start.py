"""Airborne formation reset, measured startup gates and recording boundaries.

No takeoff API, ground settling, or slot-seeking flight is used. Settings give
each vehicle its own home; reset supplies zero velocities and resets controllers.
All stabilization observations stay outside the recorded task window.
"""
import copy
import math
from capture_quality import capture_dimensions

POLICY = {
    'version': 'airborne-start-v1', 'step_s': .020, 'timeout_s': 8.,
    'stable_s': .5, 'warmup_s': .5, 'position_tolerance_m': .15,
    'maximum_startup_drift_m': .5, 'speed_tolerance_mps': .08,
    'angular_speed_tolerance_radps': .08, 'attitude_tolerance_deg': 5.,
    'heading_tolerance_deg': 5., 'minimum_surface_clearance_m': 2.,
    'minimum_pairwise_distance_m': 2., 'actor_tolerance_m': .25,
    'maximum_timestamp_skew_ns': 1_000_000,
}
CHECKS = (
    'complete_fleet_and_stable_slot_assignment', 'readback_pose_matches_spawn',
    'all_agents_airborne', 'near_zero_linear_and_angular_velocity',
    'formation_and_heading_within_tolerance', 'per_agent_surface_and_obstacle_clearance',
    'pairwise_clearance', 'controller_airborne_hold_valid', 'sensors_ready_and_causal',
)


def normalize_initial(raw, n):
    from planner import InputError, finite, offsets
    if n < 3:
        raise InputError('空中编队采集要求 3–10 架无人机')
    formation = raw.get('formation')
    if formation == 'lateral_line':
        formation = 'line'
    if formation not in ('line', 'column', 'v', 'triangle', 'circle', 'grid', 'diamond'):
        raise InputError('空中初始队形支持横队、纵队、V 字、三角（三机）、正方点阵、菱形、圆形')
    center = raw.get('center_world_ned_m')
    if not isinstance(center, list) or len(center) != 3:
        raise InputError('空中出生需要三维世界 NED 编队质心')
    center = [finite(v, '编队质心', -10000, 10000) for v in center]
    yaw = finite(raw.get('heading_degrees', 0), '初始编队朝向', -180, 180)
    co, si = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rows = []
    for i, (x, y, z) in enumerate(offsets(formation, n)):
        rows.append({'vehicle_name': f'Drone{i+1}', 'x': center[0]+co*x-si*y,
                     'y': center[1]+si*x+co*y, 'z': center[2]+z})
    return {'mode': 'airborne_formation', 'formation': formation,
            'center_world_ned_m': center, 'heading_degrees': yaw,
            'slot_assignment': {r['vehicle_name']: i for i,r in enumerate(rows)},
            'policy_version': POLICY['version']}, rows


def vector(v):
    return [float(v.x_val), float(v.y_val), float(v.z_val)]


def readback(states, origins, initial, *, check_geometry=True):
    """Pure state gate, also used on the first atomic observation."""
    if set(states) != set(origins) or not states:
        raise RuntimeError('空中初始化缺少飞机状态')
    result, stamps = {}, []
    for name, state in states.items():
        k = state.kinematics_estimated
        position = [v+o for v,o in zip(vector(k.position), origins[name])]
        velocity, angular = vector(k.linear_velocity), vector(k.angular_velocity)
        q = k.orientation
        x,y,z,w = (float(getattr(q, key)) for key in ('x_val','y_val','z_val','w_val'))
        values = position+velocity+angular+[x,y,z,w]
        if not all(math.isfinite(v) for v in values) or abs(x*x+y*y+z*z+w*w-1) > .01:
            raise RuntimeError(f'{name} 初态包含无效位姿或速度')
        roll = math.degrees(math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)))
        pitch = math.degrees(math.asin(max(-1.,min(1.,2*(w*y-z*x)))))
        yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        yaw_error = abs((yaw-initial['heading_degrees']+180)%360-180)
        stamp = int(state.timestamp)
        stamps.append(stamp)
        drift = math.dist(position, origins[name])
        speed, spin = math.sqrt(sum(v*v for v in velocity)), math.sqrt(sum(v*v for v in angular))
        result[name] = {'position_world_ned_m': position, 'linear_velocity_ned_mps': velocity,
                        'angular_velocity_radps': angular, 'quaternion_xyzw': [x,y,z,w],
                        'simulation_timestamp_ns': stamp, 'raw_landed_state': int(state.landed_state),
                        'position_error_m': drift, 'speed_mps': speed, 'angular_speed_radps': spin,
                        'heading_error_deg': yaw_error, 'roll_deg': roll, 'pitch_deg': pitch,
                        'stable': (drift <= POLICY['position_tolerance_m'] and speed <= POLICY['speed_tolerance_mps']
                            and spin <= POLICY['angular_speed_tolerance_radps'] and yaw_error <= POLICY['heading_tolerance_deg']
                            and max(abs(roll), abs(pitch)) <= POLICY['attitude_tolerance_deg'])}
    if min(stamps) <= 0 or max(stamps)-min(stamps) > POLICY['maximum_timestamp_skew_ns']:
        raise RuntimeError('空中初始化状态时间戳无效或不同步')
    if not check_geometry:
        return result
    points = [v['position_world_ned_m'] for v in result.values()]
    if any(math.dist(a,b) < POLICY['minimum_pairwise_distance_m'] for i,a in enumerate(points) for b in points[:i]):
        raise RuntimeError('空中初始化机间净空不足')
    if any(v['position_error_m'] > POLICY['maximum_startup_drift_m'] for v in result.values()):
        raise RuntimeError('空中初始化偏离出生槽位，禁止通过任务前成形补救')
    return result


def new_report(req, episode_id, collector_version, *, check_geometry=True):
    checks = CHECKS if check_geometry else ('controller_airborne_hold_valid', 'sensors_ready_and_causal')
    return {'schema_version': 'airborne-formation-initialization-report-v1',
            **req.get('collection_context', {}), 'episode_id': episode_id,
            'mode': 'airborne_formation', 'initial_formation': {'line':'lateral_line'}.get(
                req['initial_state']['formation'], req['initial_state']['formation']),
            'initial_state': copy.deepcopy(req['initial_state']), 'policy': copy.deepcopy(POLICY),
            'collector_version': collector_version, 'takeoff_executed': False,
            'pre_task_reformation_executed': False, 'initialization_frames_in_training': 0,
            'initial_state_verified_timestamp_ns': None, 'atomic_start_timestamp_ns': None,
            'checks': dict.fromkeys(checks, False), 'observations': [], 'pass': False,
            'flight_evidence': ('measured surface clearance, physics sweep, stable controlled hold; raw landed enum retained'
                                if check_geometry else 'controlled hover warmup and simulator state readback')}


class MeasuredGeometryRejection(RuntimeError):
    """Only used for an observed negative measurement; sensor/identity faults are not geometry."""
    def __init__(self, stage, reason, vehicle, message):
        super().__init__(message)
        self.record = {'stage':stage,'reason':reason,'vehicle':vehicle}


def verify_atomic_corridors(c, plan, origins, evidence):
    """Paused UE scene, actual actors, one straight atomic phase, before controller handoff."""
    from motion_guard import MotionGuard
    from planner import path_clear
    req = plan['request']
    if (plan.get('collection_type') not in ('type1','type3') or req['scene_id']!='citysample'
            or not ({'spawn_ref','site_ref'} & req.get('atomic_spec',{}).keys()) or len(plan['phases'])!=1
            or not req['capture'].get('obstacle_avoidance_enabled') or not c.simIsPause()):
        raise RuntimeError('实时预检不支持该任务或仿真未暂停')
    targets = plan['phases'][0]['targets']
    if set(c.listVehicles()) != set(origins) or set(targets) != set(origins):
        raise RuntimeError('实时预检机群或目标不匹配')
    evidence.update(schema='ue-atomic-route-sweeps-v1', vehicles={}, **{'pass':False})
    guard = MotionGuard()
    vertical = plan.get('task_id')=='M06'
    if vertical:
        from landing import SafeLanding
        from site_collection import SITE_GATE
        if (not req['atomic_spec'].get('site_ref') or plan.get('live_route_gate')!=SITE_GATE or
                plan['phases'][0].get('altitude_reference')!='runtime_measured_surface'):
            raise RuntimeError('垂直降落只允许在授权点位测量原槽位下方通道')
        survey=SafeLanding(fixed_slots=True); evidence.update(schema='site-vertical-columns-v1',case_id=req['atomic_spec']['case_id'],site_ref=req['atomic_spec']['site_ref'])
    starts=[]
    for name,home in origins.items():
        state=c.getMultirotorState(vehicle_name=name);local=vector(state.kinematics_estimated.position)
        start=[a+b for a,b in zip(home,local)]
        if math.dist(start,home)>POLICY['position_tolerance_m']:
            raise RuntimeError(f'{name} 未在登记出生槽位')
        delta=[b-a for a,b in zip(start,targets[name])]
        rows=guard.read(c,name,[[0.,0.,0.],delta])
        evidence['vehicles'][name]={'start':start,'goal':targets[name],'sweeps':rows.tolist()}
        if any(math.dist(row[10:13],local)>POLICY['actor_tolerance_m'] for row in rows):
            raise RuntimeError(f'{name} 物理扫掠原点与实测机体不符')
        if rows[0,1]!=0 or any(row[1]==1 or row[9]!=0 for row in rows):
            evidence['status'] = 'geometry_blocked'
            raise MeasuredGeometryRejection('precontrol','swept_volume_blocked',name,f'{name} 实测出生体积或原子航线未通过')
        if vertical:
            points,labels,grid=survey.read_grid(c,name,state,start);support=points[40].tolist()
            evidence['vehicles'][name].update(center_grid=grid,support=support,label=labels[40])
            if grid['timestamp_ns']>int(state.timestamp) or math.dist(support[:2],home[:2])>.15:
                raise RuntimeError(f'{name} 原槽位降落扫掠时间或坐标不匹配')
            if labels[40] in ('landing_grid_v1:blocked','landing_grid_v1:path_blocked'):
                evidence['status']='geometry_blocked'
                raise MeasuredGeometryRejection('precontrol','swept_volume_blocked',name,f'{name} 垂直降落通道被阻挡')
            clearance=support[2]-start[2]
            if labels[40]!='landing_grid_v1:flat' or clearance<=0:
                raise RuntimeError(f'{name} 缺少正下方实测平坦落点，禁止降落')
            if clearance<POLICY['minimum_surface_clearance_m']:
                evidence['status']='geometry_blocked'
                raise MeasuredGeometryRejection('precontrol','low_clearance',name,f'{name} 正下方已测净空仅 {clearance:.3f}m')
        starts.append(start)
    path_clear(starts,[targets[name] for name in origins])
    evidence['pass']=True


def initialize(c, req, origins, cancel, airsim, avoidance, report, *, check_geometry=True):
    from landing import SafeLanding
    from motion_guard import MotionGuard
    names = list(origins)
    initial = req['initial_state']
    guard, survey = MotionGuard(), SafeLanding()
    states = {n:c.getMultirotorState(vehicle_name=n) for n in names}
    first = readback(states, origins, initial, check_geometry=check_geometry)
    # Check the actual actor before advancing physics; a valid settings file is
    # not evidence that UE generated the pawn in a clear location.
    def sweep(states):
        evidence = {}
        for n in names:
            rows = guard.read(c, n, [[0.,0.,0.]])
            if rows[0,1] != 0 or rows[0,9] != 0:
                raise RuntimeError(f'{n} 空中出生位置与场景或其他飞机重叠')
            if math.dist(rows[0,10:13], vector(states[n].kinematics_estimated.position)) > POLICY['actor_tolerance_m']:
                raise RuntimeError(f'{n} 空中出生实际机体与状态坐标不符')
            evidence[n] = rows.tolist()
        return evidence
    report['spawn_readback'] = first
    if check_geometry:
        report['spawn_physics_sweep'] = sweep(states)
    for n in names:
        if check_geometry and (first[n]['position_error_m'] > POLICY['position_tolerance_m']
                               or first[n]['speed_mps'] > POLICY['speed_tolerance_mps']):
            raise RuntimeError(f'{n} reset 初态未在空中槽位静止')
        c.enableApiControl(True, vehicle_name=n)
        if not c.armDisarm(True, vehicle_name=n) or not c.isApiControlEnabled(vehicle_name=n):
            raise RuntimeError(f'{n} 空中悬停控制器无法接管')
    if check_geometry:
        report['checks']['complete_fleet_and_stable_slot_assignment'] = True
    start = previous = int(states[names[0]].timestamp)
    stable_since = None
    # Bounded in iterations as well as simulation time (detect a stalled clock).
    for step in range(math.ceil(POLICY['timeout_s']/POLICY['step_s'])+1):
        if cancel.is_set():
            raise RuntimeError('操作者取消空中初始化')
        states = {n:c.getMultirotorState(vehicle_name=n) for n in names}
        sample = readback(states, origins, initial, check_geometry=check_geometry)
        stamp = int(states[names[0]].timestamp)
        if stamp < previous or (step > 0 and stamp == previous):
            raise RuntimeError('空中初始化仿真时钟没有前进')
        previous = stamp
        elapsed = (stamp-start)/1e9
        for n in names:
            col = c.simGetCollisionInfo(vehicle_name=n)
            if col.has_collided:
                raise RuntimeError(f'{n} 空中初始化发生碰撞：{col.object_name}')
            if avoidance:
                avoidance.record_pose(n, states[n], sample[n]['position_world_ned_m'])
        report['observations'].append({'timestamp_ns': stamp, 'vehicles': sample})
        if elapsed >= POLICY['warmup_s'] and all(v['stable'] for v in sample.values()):
            stable_since = stamp if stable_since is None else stable_since
            if (stamp-stable_since)/1e9 >= POLICY['stable_s']:
                break
        else:
            stable_since = None
        if not check_geometry and elapsed >= POLICY['warmup_s'] + POLICY['stable_s']:
            break
        if elapsed >= POLICY['timeout_s']:
            raise RuntimeError('空中出生悬停未在限定时间内稳定')
        for n in names:
            # Hold the reset slot; never climb from a ground start or seek a
            # different formation. Startup drift beyond 0.5m is a hard failure.
            p,v = sample[n]['position_world_ned_m'], sample[n]['linear_velocity_ned_mps']
            command = [max(-.5,min(.5,.9*(origins[n][k]-p[k])-.5*v[k])) for k in range(3)]
            c.moveByVelocityAsync(*command, .25, vehicle_name=n,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=initial['heading_degrees']))
        c.simContinueForTime(POLICY['step_s'])
        c.simPause(True)
    else:
        raise RuntimeError('空中初始化超过最大步数')
    if not check_geometry:
        report.update(vehicles=sample, stable_duration_s=(stamp-stable_since)/1e9 if stable_since is not None else 0.)
        report['checks']['controller_airborne_hold_valid'] = True
        return dict.fromkeys(names)
    report['final_physics_sweep'] = sweep(states)
    ground, sensors = {}, {}
    # Persist what was actually measured even if a slot fails the gate.
    report.update(vehicles=sample, sensors=sensors, stable_duration_s=(stamp-stable_since)/1e9)
    threshold = POLICY['minimum_surface_clearance_m']
    for n in names:
        p = sample[n]['position_world_ned_m']
        points, labels, evidence = survey.read_grid(c, n, states[n], p)
        sensors[n] = {'landing_grid': evidence, 'label': labels[40],
                      'minimum_clearance_m': threshold, 'clearance_pass': False}
        if evidence['timestamp_ns'] <= stamp and labels[40] in ('landing_grid_v1:blocked','landing_grid_v1:path_blocked'):
            raise MeasuredGeometryRejection('initialization','support_blocked',n,f'{n} 实测出生下方通道阻挡：{labels[40]}')
        if labels[40] != 'landing_grid_v1:flat' or evidence['timestamp_ns'] > stamp:
            raise RuntimeError(f'{n} 无有效、因果一致的下方平面和垂直通道证据：{labels[40]}')
        surface = float(points[40,2])
        clearance = surface-p[2]
        sensors[n].update(support_surface_world_ned_m=points[40].tolist(), clearance_m=clearance,
                          clearance_pass=clearance >= threshold)
        if clearance < threshold:
            raise MeasuredGeometryRejection('initialization','low_clearance',n,f'{n} 实测出生离地净空 {clearance:.3f}m，低于 {threshold:.2f}m（0.8m 半径球扫）')
        ground[n] = surface
        if avoidance:
            # This is a measured support surface, NOT a calibrated body-contact
            # height. The landing controller still requires fresh physical contact.
            avoidance.ground_planes[n] = surface
            _, sensors[n]['lidar'] = avoidance.read_points(c, n, states[n], p, surface,
                calibrate_ground=False, peer_names=[peer for peer in names if peer != n])
            if sensors[n]['lidar']['lidar_timestamp_ns'] > stamp:
                raise RuntimeError(f'{n} 雷达时间戳晚于初态')
            avoidance.preflight_motion(c, n)
    report.update(support_surface_world_ned_z_m=ground, ground_reference='measured_surface_not_body_contact')
    for key in CHECKS:
        report['checks'][key] = key != 'sensors_ready_and_causal'  # RGB must also pass.
    return ground


def verify_rgb(groups, names, req, stamp):
    seen, evidence = set(), {}
    for _, channels, responses, _, _ in groups:
        for (name, camera), response in zip(channels, responses):
            expected = capture_dimensions(req, name)
            timestamp = int(response.time_stamp)
            if (name in seen or (response.width,response.height) != expected
                    or len(response.image_data_uint8) != expected[0]*expected[1]*3
                    or not 0 < timestamp <= stamp or stamp-timestamp > 33_333_334):
                raise RuntimeError(f'{name} 初始 RGB 缺失、错配或不满足因果时间边界')
            seen.add(name)
            evidence[name] = {'timestamp_ns': timestamp, 'width': response.width, 'height': response.height}
    if seen != set(names)|{'overview'}:
        raise RuntimeError('初始 RGB 未覆盖完整机群及第三视角')
    return evidence


def resolve_surfaces(plan, ground):
    """Only landing references depend on terrain; flight goals stay world-fixed."""
    result = copy.deepcopy(plan)
    from landmark_altitude import selected_route_altitude
    from site_landmark import e01_contact_policy
    project_spawn_ground = not e01_contact_policy(result)
    selected_mode = selected_route_altitude(result.get('instruction_resolution', {}).get('automatic_altitude', {}))
    for phase in result['phases']:
        if phase['kind'] != 'land' and not selected_mode and project_spawn_ground:
            for name, target in phase['targets'].items():
                if ground[name]-target[2] < POLICY['minimum_surface_clearance_m']:
                    if 'site_landmark' in result.get('atomic_contract',{}):
                        raise MeasuredGeometryRejection('initialization','goal_below_measured_support_clearance',name,
                            f'{name} 已测出生支撑面与地标航段终点的高度差仅 {ground[name]-target[2]:.3f} m')
                    raise RuntimeError(f'{name} 非降落目标低于出生区域实测表面的最小净空')
        if phase['kind'] == 'land':
            if phase.get('altitude_reference') != 'runtime_measured_surface':
                raise RuntimeError('空中计划缺少降落表面引用')
            for name, target in phase['targets'].items():
                target[2] = ground[name]
            phase['altitude_reference'] = 'measured_surface_pending_fresh_touchdown'
    return result
