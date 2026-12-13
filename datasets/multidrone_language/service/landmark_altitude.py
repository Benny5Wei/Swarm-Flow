"""Evidenced landmark geometry and absolute level-camera observation altitude.

Landmark middle, approach XY and vehicle flight position are different things.
Never infer object height from an actor pivot or a conservative route envelope.
"""
import copy
import math

SELECTED_ROUTE_ALTITUDE = 'selected_route_from_spawn_plane'


def selected_route_altitude(policy):
    return policy.get('arrival_height_strategy') == SELECTED_ROUTE_ALTITUDE


def static_route_key(plan, *, instruction=None):
    """Bind the altitude hint to geometry and formation, not to the save revision."""
    from map_landmark_instruction import digest
    r, req = plan['instruction_resolution'], plan['request']
    target = r.get('native_surface_registration')
    snapshot = plan.get('selection_snapshot') or {}
    source = snapshot.get('source_session_id')
    # The picker measures the parent, while batch save relocates its very same
    # evidence into a child. Preserve the original preview hash on both sides.
    if (source and target and target.get('evidence') ==
            f"system/console/selections/{snapshot['id']}/selection.json"):
        target = dict(target, evidence=f'system/console/selections/{source}/selection.json')
    return digest({'policy':r['automatic_altitude'].get('arrival_height_strategy'),
        'scene_id':req['scene_id'], 'instruction':req['instruction'] if instruction is None else instruction,
        'initial_state':req['initial_state'], 'slots':req['spawn_positions_ned_m'],
        'target':target, 'goal':r['goal_world_ned_xy_m'],
        'course':r.get('selected_approach_heading_degrees')})


def geometry(record):
    value = copy.deepcopy(record.get('teacher_metadata', {}).get('geometry_3d'))
    if value is None:
        return None
    if value.get('schema') != 'landmark-geometry-3d-v1':
        raise ValueError('地标三维登记格式无效')
    if value.get('status') == 'pending_measurement':
        return value
    point = value.get('middle_world_ned_m')
    top, bottom = value.get('top_world_ned_z_m'), value.get('bottom_world_ned_z_m')
    if (value.get('status') not in ('registered_actor_bounds', 'registered_surface_vertical_section')
            or not isinstance(point, list) or len(point) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in [*point, top, bottom])
            or not top < bottom or abs(point[2]-(top+bottom)/2) > 1e-6
            or not value.get('source_evidence')):
        raise ValueError('地标三维中部高度缺少有效测量证据')
    return value


def measure_camera_offsets(client, names, *, fovs=None):
    """Read physical body-frame camera offsets without moving camera or aircraft."""
    from landmark_framing import xyz, quaternion, rotate
    if not client.simIsPause():
        raise ValueError('相机安装高度必须在解锁前暂停状态测量')
    result = {}
    for name in names:
        # CameraInfo and VehiclePose both describe rendered UE transforms in
        # vehicle-local NED. A paused/parked pawn's physics estimate can lag its
        # actual transform by metres; mixing it with the camera invents a mount
        # offset (e.g. -13m) and corrupts the preview observation altitude.
        body = client.simGetVehiclePose(vehicle_name=name)
        info = client.simGetCameraInfo('0', vehicle_name=name)
        if fovs is not None:
            fov = float(info.fov)
            if not 0. < fov < 180.: raise ValueError('无法测量 FPV 水平视场角')
            fovs[name] = fov
        after = client.simGetVehiclePose(vehicle_name=name)
        if (math.dist(xyz(body.position), xyz(after.position)) > .002
                or 1.-abs(sum(a*b for a,b in zip(quaternion(body.orientation), quaternion(after.orientation)))) > 1e-6):
            raise ValueError('暂停期间机体位姿发生变化，请重新测量相机安装位置')
        result[name] = rotate(quaternion(body.orientation),
            [a-b for a, b in zip(xyz(info.pose.position), xyz(body.position))], inverse=True)
        if len(result[name]) != 3 or not all(math.isfinite(v) for v in result[name]):
            raise ValueError('相机安装位置测量无效')
    return result


def observation_plane(policy, ground, offsets):
    """Use middle world Z, or explicitly fly above low objects for clearance.

    A common level camera plane preserves a rigid fleet when ground levels differ.
    This is home-ground clearance, not a claim about unseen terrain at the target.
    """
    if offsets is None or set(offsets) != set(ground):
        raise ValueError('地标中部高度规划缺少全机相机安装位置测量')
    if any(not isinstance(v, (list, tuple)) or len(v) != 3
           or any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
           for v in offsets.values()):
        raise ValueError('相机安装位置测量无效')
    middle = policy['desired_camera_world_ned_z_m']
    camera_z = min(middle, min(ground[n]-policy['minimum_height_m']+offsets[n][2] for n in ground))
    body_z = {n:camera_z-offsets[n][2] for n in ground}
    heights = {n:ground[n]-body_z[n] for n in ground}
    if max(heights.values()) > policy['maximum_height_m']+1e-8:
        raise ValueError('地标中部观察高度超出自动飞行30米上限；需另行登记低层观察区域，禁止截断高度冒充中部')
    return camera_z, body_z, heights


def observation_candidates(policy, ground, offsets, positions=None):
    """Shared preview/runtime candidates; NED decreases when climbing.

    The registered upper edge plus two metres defines the desired body plane.
    Spawn height does not select the arrival plane. Any descent must satisfy
    the production route's final-approach constraint.
    Candidates do not certify collision clearance or visibility.
    """
    if selected_route_altitude(policy):
        from volume_navigation import MAX_CLIMB_M
        spawn_z = policy['selected_spawn_world_ned_z_m']
        if (not math.isfinite(spawn_z) or not ground or offsets is None or set(offsets) != set(ground)
                or any(len(offsets[n]) != 3 or not all(math.isfinite(x) for x in [ground[n], *offsets[n]]) for n in ground)):
            raise ValueError('选点路线高度缺少有效出生平面或相机安装测量')
        deltas = [0., *[sign * step for step in (.5, 1., 2., 4., 8., 16., MAX_CLIMB_M)
                         for sign in (-1, 1)]]  # NED: climb then descend at equal displacement.
        return [dict(body_z={n:spawn_z+dz for n in ground},
                     heights={n:ground[n]-spawn_z-dz for n in ground},
                     camera_z=spawn_z+dz+sum(offset[2] for offset in offsets.values())/len(offsets),
                     reason='keep_spawn_plane' if not dz else 'adjust_height_for_route_geometry') for dz in deltas]
    if policy.get('arrival_height_strategy') != 'registered_landmark_top_plus_2m':
        camera_z, body_z, heights = observation_plane(policy, ground, offsets)
        return [dict(camera_z=camera_z, body_z=body_z, heights=heights,
                     reason='registered_middle_plane')]
    if offsets is None or set(offsets) != set(ground):
        raise ValueError('地标中部高度规划缺少全机相机安装位置测量')
    if (not ground or positions is None or set(positions) != set(ground)
            or any(len(offsets[n]) != 3 or len(positions[n]) != 3
                   or not all(type(v) in (int, float) and math.isfinite(v)
                              for v in [ground[n], *offsets[n], *positions[n]]) for n in ground)):
        raise ValueError('到达高度候选缺少有效全机当前位姿或相机安装测量')
    minimum, maximum = policy['minimum_height_m'], policy['maximum_height_m']
    # Preserve a rigid, level body formation. Unequal camera mounts must not
    # alter the labelled formation's vertical slots to align the camera planes.
    reference = policy.get('landmark_reference_world_ned_z_m')
    clearance = policy.get('height_above_landmark_m')
    if (type(reference) not in (int,float) or not math.isfinite(reference)
            or type(clearance) not in (int,float) or clearance != 2.):
        raise ValueError('到达高度缺少登记地标上沿及2米相对高度')
    desired = reference-clearance
    first = min(desired, min(ground[n]-minimum for n in ground))
    ceiling = max(ground[n]-maximum for n in ground)
    if first < ceiling-1e-8:
        raise ValueError('地标上沿加2米超出自动飞行30米上限，禁止截断高度')
    step = policy.get('candidate_step_m', .5)
    if not math.isfinite(step) or step <= 0:
        raise ValueError('到达高度候选步长无效')
    result = []
    for index in range(int(math.ceil(max(0., first-ceiling)/step))+1):
        body_plane = max(ceiling, first-index*step)
        body_z = {n:body_plane for n in ground}
        camera_z = sum(body_plane+offsets[n][2] for n in ground)/len(ground)
        heights = {n:ground[n]-body_z[n] for n in ground}
        result.append(dict(camera_z=camera_z, body_z=body_z, heights=heights,
            reason=(('landmark_upper_edge_plus_2m' if abs(first-desired) < 1e-8
                     else 'above_landmark_for_minimum_ground_clearance')
                    if index == 0 else 'ascend_for_feasible_route')))
    return result


def align_plan(plan, ground, body_z, heights, camera_z, offsets, *, selection_reason=None):
    """Fix absolute mission Z before arming; retain departure clearance and XY."""
    from map_landmark_instruction import digest
    r = plan['instruction_resolution']
    arrival = r['arrival_hover_phase_index']
    nominal = r['takeoff_height_m']
    departure = r.get('continuous_climb', {}).get('departure_clearance_height_m', nominal)
    endpoints = {n:list(p) for n, p in plan['phases'][arrival]['targets'].items()}
    airborne = plan['request'].get('initial_state', {}).get('mode') == 'airborne_formation'
    for phase in plan['phases']:
        for n, target in phase['targets'].items():
            if phase['kind'] == 'land':
                continue
            if airborne:
                target[2] = body_z[n]
                continue
            altitude = ground[n]-target[2]
            progress = 1. if nominal-departure < 1e-8 else max(0., min(1., (altitude-departure)/(nominal-departure)))
            target[2] += progress*(body_z[n]-endpoints[n][2])
    r.update(altitude_mode='registered_middle_world_ned_with_measured_camera_mount',
        goal_world_ned_m=[*r['goal_world_ned_xy_m'], sum(body_z.values())/len(body_z)],
        per_vehicle_goal_world_ned_m={n:[*endpoints[n][:2], body_z[n]] for n in endpoints},
        goal_z_resolution_status='resolved_before_arming')
    r['automatic_altitude'].update(selected_camera_world_ned_z_m=camera_z,
        desired_middle_world_ned_z_m=r['automatic_altitude']['desired_camera_world_ned_z_m'],
        camera_height_above_middle_m=r['automatic_altitude']['desired_camera_world_ned_z_m']-camera_z,
        alignment='middle' if abs(camera_z-r['automatic_altitude']['desired_camera_world_ned_z_m']) < 1e-6 else 'above_middle_for_minimum_home_ground_clearance',
        per_vehicle_arrival_height_above_home_ground_m=heights,
        measured_camera_body_offsets_m=copy.deepcopy(offsets))
    if r['automatic_altitude'].get('arrival_height_strategy') == 'registered_landmark_top_plus_2m':
        r['altitude_mode'] = 'registered_landmark_upper_edge_relative_body_height'
        r['automatic_altitude'].update(alignment=selection_reason or 'airborne_observation_candidate',
            selected_height_m=sum(heights.values())/len(heights),
            per_vehicle_camera_world_ned_z_m={n:body_z[n]+offsets[n][2] for n in body_z},
            target_middle_is_height_command=False,
            per_vehicle_height_above_landmark_m={n:
                r['automatic_altitude']['landmark_reference_world_ned_z_m']-body_z[n] for n in body_z})
    if selected_route_altitude(r['automatic_altitude']):
        r['altitude_mode'] = 'selected_route_resolved_world_ned'
        r['automatic_altitude'].update(status='resolved', alignment=selection_reason,
            selected_height_m=sum(heights.values())/len(heights), target_middle_is_height_command=False,
            per_vehicle_camera_world_ned_z_m={n:body_z[n]+offsets[n][2] for n in body_z})
        plan['execution_ready'] = True
    # Rebind the server-owned provenance after adding measured world-Z values.
    r.pop('resolution_sha256', None)
    r['resolution_sha256'] = digest({'request': {k:v for k,v in plan['request'].items() if k != 'safety_confirmed'},
        'resolution': {k:v for k,v in r.items() if k != 'resolution_sha256'}, 'phases':plan['phases']})
    return plan
