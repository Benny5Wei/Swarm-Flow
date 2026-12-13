"""Single registered target, level FPV camera and explicit terminal contract.
No vision, RPC, extra target, hidden return, or client-authored executable fields.
"""
import copy
import math
import os

from landmark_camera_yaw import MODE as SMOOTH_FORWARD, TURN_POLICY

SCHEMA = 'single-target-phase-v1'


def finalize_plan(plan, raw):
    from map_landmark_instruction import digest, LandmarkInstructionError, load_catalog
    r = plan['instruction_resolution']
    contract = r['single_target_contract']
    from selection_contract import selected_record
    record = selected_record(plan)
    if record is None:
        record = next(item for item in load_catalog()['landmarks'] if item['landmark_id']==r['landmark_id'])
    r['target_actor_name'] = record['teacher_metadata']['actor_path']
    if 'native_surface_registration' in record['teacher_metadata']:
        r['native_surface_registration'] = copy.deepcopy(record['teacher_metadata']['native_surface_registration'])
    old = plan['phases']
    arrival = r['arrival_hover_phase_index']
    formation_phase = r.get('formation_phase_index')
    formed_airborne = r.get('airborne_initial_formation', False)
    formation_heading = r.get('translation_world_ned_xy_m')
    bypass = r['task_kind'] == 'bypass_end'
    phases, remap, outbound, target_phases = [], {}, [], []
    starts = {p['vehicle_name']: [p[k] for k in ('x','y','z')] for p in plan['request']['spawn_positions_ned_m']}

    def add(phase, role, mode, hints=None, body_heading_hints=None):
        p = copy.deepcopy(phase)
        p.update(single_target_role=role, camera_mode=mode)
        if hints is not None:
            p['heading_hint_xy'] = copy.deepcopy(hints)
        if body_heading_hints is not None:
            p['body_heading_hint_xy'] = copy.deepcopy(body_heading_hints)
        phases.append(p)
        return len(phases)-1

    def stationary(targets, name, hold):
        return {'name':name, 'kind':'hover', 'targets':copy.deepcopy(targets), 'hold_s':hold}

    # Preserve every numeric leg; insert only stationary navigation alignment
    # and complete-fleet checks. No target gaze, camera pan, or hidden return.
    for i, phase in enumerate(old):
        if i == arrival:
            arrival_body_hints = None
            if formation_phase is not None or formed_airborne:
                if not isinstance(formation_heading, list) or len(formation_heading) != 2:
                    raise LandmarkInstructionError('编队移动缺少统一目标运动方向')
                arrival_body_hints = {n: list(formation_heading) for n in starts}
            contract['arrival_gate_phase_index'] = add(
                stationary(starts,'编队中心到达并稳定（水平前视）',.5),
                'arrival_gate', 'level_motion_forward', body_heading_hints=arrival_body_hints)
            remap[i] = add(
                dict(phase, numeric_phase_index=i), 'arrival_hold',
                'level_motion_forward', body_heading_hints=arrival_body_hints)
            contract['camera_verification_phase_index'] = add(
                stationary(starts,'确认水平前视及全队稳定',.5),
                'forward_verify', 'level_motion_forward', body_heading_hints=arrival_body_hints)
            continue
        hints = {n: [p[k]-starts[n][k] for k in (0,1)] for n,p in phase['targets'].items()}
        body_hints = None
        if ((formed_airborne or (formation_phase is not None and i >= formation_phase))
                and phase['kind'] in ('move', 'hover')):
            # After the layout is formed, per-slot motion and hover hints must
            # not make individual aircraft turn away from the shared route.
            if not isinstance(formation_heading, list) or len(formation_heading) != 2:
                raise LandmarkInstructionError('编队移动缺少统一目标运动方向')
            body_hints = {n: list(formation_heading) for n in phase['targets']}
        is_action = bypass and i in r['outbound_phase_indices'][1:]
        idx = add(dict(phase, numeric_phase_index=i), 'bypass' if is_action else 'landing' if phase['kind']=='land' else 'transit', 'level_motion_forward', hints, body_hints)
        remap[i] = idx
        if i in r['outbound_phase_indices']:
            outbound.append(idx)
        starts = copy.deepcopy(phase['targets'])
    if r.get('arrival_stop'):
        # No numerical hover leg and no extra arrival/verification dwell phases.
        # One terminal check retains complete-fleet centroid, slot, speed, camera
        # and the existing 0.25 s control debounce; it is not a requested hover.
        if arrival != len(old) or contract['terminal_mode'] != 'arrive_hold' or r['hold_s'] != 0:
            raise LandmarkInstructionError('到达即停合同与数值阶段不一致')
        body_hints = {n:list(formation_heading) for n in starts} if formation_phase is not None or formed_airborne else None
        index = add(stationary(starts, '到达目标并停止（全队校验）', 0.),
                    'forward_verify', 'level_motion_forward', body_heading_hints=body_hints)
        remap[arrival] = index
        contract.update(arrival_gate_phase_index=index, camera_verification_phase_index=index,
                        requested_hold_s=0., completion_trigger='complete_fleet_centroid_arrived_and_stopped',
                        stop_confirmation_s=.25)
    if len(phases)>25:
        raise LandmarkInstructionError('单目标分阶段计划超过25阶段；拒绝截断或丢弃动作')
    plan['phases'] = phases
    r['arrival_hover_phase_index'] = remap[arrival]
    r['outbound_phase_indices'] = outbound
    if (formation_phase is not None or formed_airborne) and contract['terminal_mode'] == 'arrive_hold' and not bypass:
        r['formation_motion_policy'] = {
            'schema': 'safe-route-tangent-formation-v1', 'phase_indices': outbound,
            'initial_heading_degrees': math.degrees(math.atan2(formation_heading[1], formation_heading[0])),
            'frame': 'bounded_labelled_slots_about_registered_centroid',
            'heading_source': 'current_safe_route_tangent', 'turn_policy': 'brake_rotate_then_translate',
            'maximum_turn_rate_degrees_s': 8., 'low_speed_policy': 'retain_last_route_heading',
            'rotation_sweep_required': True, 'goal_translation_allowed': False}
        from formation_motion import BOUNDED_ADJUSTMENT_POLICY
        r['formation_motion_policy']['bounded_adjustment'] = copy.deepcopy(BOUNDED_ADJUSTMENT_POLICY)
        if formed_airborne:
            r['formation_motion_policy']['initial_heading_degrees'] = plan['request']['initial_state']['heading_degrees']
        backend = os.environ.get('SWARMCV_TRAJECTORY_BACKEND', '')
        if backend:
            from full_trajectory import BACKEND
            if backend != BACKEND:
                raise LandmarkInstructionError('未知的完整轨迹优化后端；拒绝静默降级')
            r['formation_motion_policy'].update(trajectory_backend=backend,
                turn_policy='joint_polynomial_tangent_tracking',
                frame='labelled_nominal_slots_with_0.15m_tracking_tolerance')

    if r.get('formation_phase_index') is not None:
        r['formation_phase_index'] = remap[r['formation_phase_index']]
    r['landing_transfer_phase_indices'] = [remap[i] for i in r['landing_transfer_phase_indices']]
    policy = r['target_framing']
    policy.update(active_phase_indices=target_phases, arrival_phase_index=remap[arrival],
                  yaw_mode='camera_yaw_from_actual_horizontal_velocity',
                  camera_mode='constant_level_motion_forward', target_centering_required=False,
                  max_forward_error_degrees=15., minimum_heading_speed_mps=.05,
                  level_tolerance_degrees=1., motion_yaw_tolerance_degrees=1., stationary_heading_policy='last_measured_horizontal_motion_else_verified_initial_navigation_heading', single_target_phase_schema=SCHEMA)
    smooth_camera = r.get('arrival_stop') and plan['request']['scene_id'] == 'citysample'
    if smooth_camera:
        for key in ('max_forward_error_degrees', 'motion_yaw_tolerance_degrees'):
            policy.pop(key)
        for phase in phases:
            phase['camera_mode'] = SMOOTH_FORWARD
        policy.update(camera_mode=SMOOTH_FORWARD, yaw_mode='shared_fleet_forward_with_2d_frame_guard',
                      active_phase_indices=list(range(len(phases))), camera_turn=dict(TURN_POLICY),
                      stationary_heading_policy='hold_last_view_with_frame_guard',
                      reference_yaw_tolerance_degrees=1.)
    if bypass:
        r['bypass_side_frame']='fixed_at_bypass_entry_heading_world_positive_x'
    terminal_mode = contract['terminal_mode']
    landing_center = r.get('landing_staging_centroid_world_ned_xy_m')
    contract.update(target_count=1, return_to_spawn=False, terminal_phase_index=len(phases)-1,
                    camera_policy=policy['camera_mode'], camera_reset_required=False, completion_cleanup='paused_simulation_keep_control' if terminal_mode=='arrive_hold' else 'verified_landing_disarm',
                    arrival_goal_world_ned_xy_m=r['goal_world_ned_xy_m'],
                    final_landing_centroid_world_ned_xy_m=landing_center,
                    # Translation of independent landing sites must not move the
                    # fleet center outside the explicitly previewed staging zone.
                    landing_centroid_tolerance_m=.5,
                    landing_near_anchor_radius_m=(math.dist(landing_center,r['actor_world_ned_m'][:2])+.5) if landing_center else None)
    from semantic_arrival import make_policy as semantic_policy, validate_plan
    r['semantic_arrival'] = semantic_policy(plan, record)
    validate_plan(plan, r['semantic_arrival'])
    contract['semantic_arrival'] = copy.deepcopy(r['semantic_arrival'])
    from initial_visibility import make_policy
    contract['initial_visibility'] = make_policy(plan)
    plan['terminal_contract'] = copy.deepcopy(contract)
    r['phase_sequence'] = [{k:copy.deepcopy(p[k]) for k in ('single_target_role','camera_mode','hold_s')} for p in phases]
    r['resolution_sha256'] = digest({'request':{k:v for k,v in plan['request'].items() if k!='safety_confirmed'},
                                      'resolution':{k:v for k,v in r.items() if k!='resolution_sha256'}, 'phases':phases})
    if 'landmark_resolution_sha256' in raw and raw['landmark_resolution_sha256'] != r['resolution_sha256']:
        raise LandmarkInstructionError('地标坐标或阶段合同在预览后改变；请重新解析并确认')
    if smooth_camera:
        plan['warnings'].insert(0, '相机平视编队前方；转弯不跟随单机横移。地标接近画面边缘时平滑修正方位，必要时微调俯仰；不持续居中。')
    else:
        plan['warnings'].insert(0,'单目标阶段控制：解锁前按首段导航航向初始化并验证每机目标几何可见；全程保持水平并朝向实际水平运动方向，悬停保持最后运动朝向；不跟随机头、不凝视目标；不返航、不串联第二目标。')


def landing_centroid_report(plan, positions):
    c = plan.get('terminal_contract', {})
    if c.get('terminal_mode') != 'near_land':
        return {'enabled':False}
    expected = set(plan['phases'][-1]['targets'])
    valid = set(positions)==expected and bool(expected) and all(len(p)==3 and all(math.isfinite(x) for x in p) for p in positions.values())
    if not valid:
        return {'enabled':True,'pass':False,'reason':'missing_or_nonfinite_fleet'}
    center=[sum(p[k] for p in positions.values())/len(positions) for k in (0,1)]
    error=math.dist(center,c['final_landing_centroid_world_ned_xy_m'])
    near=math.dist(center,plan['instruction_resolution']['actor_world_ned_m'][:2])
    return {'enabled':True,'pass':error<=c['landing_centroid_tolerance_m'] and near<=c['landing_near_anchor_radius_m'],
            'reference':'complete_fleet_centroid','centroid_world_ned_xy_m':center,
            'goal_world_ned_xy_m':c['final_landing_centroid_world_ned_xy_m'], 'error_m':error,
            'tolerance_m':c['landing_centroid_tolerance_m'],'anchor_distance_m':near,
            'near_anchor_radius_m':c['landing_near_anchor_radius_m']}


def arrival_terminal_report(plan, positions, speeds, timestamps, *, paused, camera_verified, completed, motion_targets=None):
    c=plan.get('terminal_contract',{})
    if c.get('terminal_mode')!='arrive_hold':
        return {'enabled':False}
    targets=plan['phases'][-1]['targets'];names=set(targets)
    if motion_targets is not None:
        from formation_motion import validate_rotated_targets
        targets=validate_rotated_targets(targets, motion_targets)
    valid=(bool(names) and set(positions)==set(speeds)==set(timestamps)==names and
           all(len(p)==3 and all(math.isfinite(x) for x in p) for p in positions.values()) and
           all(math.isfinite(x) and 0<=x<.2 for x in speeds.values()) and
           all(type(t) is int and t>0 for t in timestamps.values()) and len(set(timestamps.values()))==1)
    center_error=slot_error=peer=center=center_xyz_error=None
    goal_xyz=[sum(p[k] for p in targets.values())/len(names) for k in range(3)] if names else None
    if valid:
        center=[sum(p[k] for p in positions.values())/len(names) for k in range(3)]
        center_error=math.dist(center[:2],c['arrival_goal_world_ned_xy_m'])
        center_xyz_error=math.dist(center,goal_xyz)
        slot_error=max(math.dist(positions[n],targets[n]) for n in names)
        points=list(positions.values())
        peer=min(math.dist(a,b) for i,a in enumerate(points) for b in points[i+1:])
    from semantic_arrival import make_policy, validate_plan, observe
    try:
        semantic_policy = make_policy(plan)
        validate_plan(plan, semantic_policy)
        semantic = observe(semantic_policy, positions, names)
        if c.get('semantic_arrival') != semantic_policy:
            semantic['pass'] = False
            semantic['reason'] = 'terminal_semantic_contract_mismatch'
    except (ValueError, KeyError, TypeError) as exc:
        semantic = {'enabled': True, 'pass': False, 'reason': str(exc)}
    passed=bool(valid and completed and paused and camera_verified and center_error<=.5 and slot_error<.2 and peer>=2. and semantic['pass'])
    return {'enabled':True,'schema':'arrival-hold-terminal-v1','pass':passed,
            'semantic_arrival':semantic,'mode':'arrive_hold','simulation_paused':bool(paused),'camera_policy':c.get('camera_policy'),
            ('camera_smooth_forward_verified' if c.get('camera_policy')==SMOOTH_FORWARD else 'camera_level_motion_forward_verified'):bool(camera_verified),
            'completion_reference':'current_complete_fleet_centroid_and_stopped_slots',
            'centroid_world_ned_m':center,'expected_centroid_world_ned_m':goal_xyz,
            'centroid_xyz_error_m':center_xyz_error,
            'complete_fleet_synchronized':valid,'centroid_xy_error_m':center_error,'maximum_slot_error_m':slot_error,
            'minimum_peer_separation_m':peer,'positions_world_ned_m':positions,'speeds_mps':speeds,
            'timestamps_ns':timestamps,'effective_slot_targets_world_ned_m':targets,'landing_claimed':False,'disarm_requested':False,
            'api_control_retained':True,'cleanup_outside_semantic_trajectory':True}


def registered_target_report(plan, actual):
    """A world-coordinate identity gate, never recognition or dynamic tracking."""
    r=plan['instruction_resolution'];expected=r['actor_world_ned_m']
    valid=isinstance(actual,(list,tuple)) and len(actual)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in actual)
    error=math.dist(actual,expected) if valid else None
    return {'schema':'registered-target-pose-gate-v1','pass':valid and error<=.05,
            'actor_name':r['target_actor_name'],'registered_world_ned_m':expected,
            'actual_world_ned_m':list(actual) if valid else None,'error_m':error,'tolerance_m':.05,
            'check_before_arming':True,'visual_processing_enabled':False,'dynamic_tracking':False}
