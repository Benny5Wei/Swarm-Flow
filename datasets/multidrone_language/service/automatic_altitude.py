"""Resolve unspecified arrival altitude before arming, from live observations.

This is an observed-point corridor screen, NOT a certificate for unseen space.
The normal continuous LiDAR, fleet separation and physics sweep guards remain
mandatory. No target movement, return leg or fallback fixed altitude is allowed.
"""
import copy
import math
import time
import numpy as np
from formation_motion import MAP_CLEARANCE_M
from landmark_altitude import selected_route_altitude, observation_candidates, align_plan


class ObservedRouteBridge:
    """Use the production route verifier against observed points only.

    This deliberately cannot certify unseen geometry or target visibility.
    Runtime collision guards and the real initial visibility gate remain required.
    """
    def __init__(self, points):
        self.observed_points = points.tolist()
        self.points = points
        self.checked_segments = 0
        self.route_attempts = 0
        self.deadline = time.monotonic()+120.

    def check_current(self):
        from selection_preview import PreviewUnverified
        if time.monotonic() >= self.deadline:
            raise PreviewUnverified('高度及朝向联合路线检查达到时间预算，未开始采集',
                                    reason='time_budget_exhausted')

    def query(self, segments):
        self.check_current()
        rows = []
        for item in segments:
            start = np.asarray(item['start_world_ned_m'])
            end = np.asarray(item['end_world_ned_m'])
            delta = end-start
            t = np.clip((self.points-start) @ delta / max(float(delta @ delta), 1e-12), 0., 1.)
            distances = np.linalg.norm(self.points-(start+t[:,None]*delta),axis=1)
            hits = np.flatnonzero(distances < item['radius_m'])
            rows.append({'blocked':bool(len(hits)), 'start_penetrating':False,
                'hit_position_world_ned_m':self.points[hits[0]].tolist() if len(hits) else None})
        self.checked_segments += len(rows)
        return rows


def ground_plan(plan, ground, origins):
    plan = copy.deepcopy(plan)
    if plan['request'].get('initial_state', {}).get('mode') == 'airborne_formation':
        return plan  # Airborne targets already use measured world coordinates.
    for phase in plan['phases']:
        for name, target in phase['targets'].items():
            target[2] += ground[name] - (origins[name][2] + .3)
            if phase['kind'] == 'land':
                target[2] = ground[name]
    return plan


def blocked_segment(points, start, end, clearance=MAP_CLEARANCE_M):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    t = np.clip((points-start) @ delta / max(float(delta @ delta), 1e-12), 0., 1.)
    distances = np.linalg.norm(points - (start + t[:, None]*delta), axis=1)
    return bool(np.any(distances < clearance))


def resolve(plan, ground, origins, positions, clouds, sensors, report, *, camera_offsets=None, camera_fovs=None, preferred_candidate_index=None):
    """Return a recompiled, ground-adjusted plan; caller persists report on error."""
    from planner import compile_plan
    policy = plan['instruction_resolution']['automatic_altitude']
    if policy['status'] != 'pending_live_resolution':
        raise ValueError('自动高度必须从待解析计划开始，禁止重复使用旧观测')
    names = set(origins)
    report.update(schema=policy['schema'], status='failed', source=policy['source'],
                  ground_world_ned_m=ground, sensor_evidence=sensors,
                  clearance_m=MAP_CLEARANCE_M, candidates=[],
                  unobserved_space_certified=False, live_motion_guards_required=True)
    if not names or any(set(data) != names for data in (ground, positions, clouds, sensors)):
        raise ValueError('自动高度缺少全机地面、位姿或激光观测')
    for name in names:
        if not all(math.isfinite(v) for v in [ground[name], *positions[name], *origins[name]]):
            raise ValueError('自动高度地面或位姿非有限值')
        evidence = sensors[name]
        if (not evidence.get('motion_compensated') or evidence.get('lidar_timestamp_ns', 0) <= 0
                or not 0 <= evidence.get('lidar_age_s', math.inf) <= .5):
            raise ValueError('自动高度缺少新鲜有效激光观测')
    arrays = [np.asarray(clouds[name], dtype=float) for name in sorted(names)]
    if any(a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() for a in arrays):
        raise ValueError('自动高度障碍点云格式无效')
    points = np.concatenate(arrays)
    report['obstacle_points'] = len(points)
    # Empty filtered clouds are allowed only after the sensor packet + ground
    # calibration checks above (an empty/missing raw sensor packet is rejected).
    minimum, maximum = policy['minimum_height_m'], policy['maximum_height_m']
    middle_mode = policy.get('mode') == 'registered_middle_world_altitude'
    selected_mode = selected_route_altitude(policy)
    joint_mode = selected_mode or policy.get('arrival_height_strategy') == 'registered_landmark_top_plus_2m'
    if middle_mode:
        planes = observation_candidates(policy, ground, camera_offsets, positions)
        candidates = [sum(p['heights'].values())/len(p['heights']) for p in planes]
        report.update(measured_camera_body_offsets_m=camera_offsets,
                      candidate_policy=policy.get('arrival_height_strategy','registered_middle_plane'))
    else:
        candidates = [min(maximum, minimum + step*.5)
                      for step in range(int(math.ceil((maximum-minimum)/.5))+1)]
    route_bridge = ObservedRouteBridge(points) if joint_mode else None
    if route_bridge is not None: route_bridge.camera_fovs=camera_fovs
    indices = list(range(len(candidates)))
    if selected_mode and type(preferred_candidate_index) is int and preferred_candidate_index in indices:
        indices.remove(preferred_candidate_index)
        indices.insert(0, preferred_candidate_index)
        report['preferred_static_candidate_index'] = preferred_candidate_index
    for candidate_index in indices:
        height = candidates[candidate_index]
        candidate = copy.deepcopy(plan) if selected_mode else ground_plan(compile_plan(
            plan['request'], _resolved_auto_height=height,
            _selection_snapshot=plan.get('selection_snapshot')), ground, origins)
        if (not middle_mode and candidate['request'].get('initial_state', {}).get('mode') == 'airborne_formation'):
            for phase in candidate['phases']:
                for name, target in phase['targets'].items():
                    target[2] = ground[name]-height
        if middle_mode:
            plane = planes[candidate_index]
            camera_z, body_z, heights = (plane[k] for k in ('camera_z','body_z','heights'))
            candidate = align_plan(candidate, ground, body_z, heights, camera_z, camera_offsets,
                                   selection_reason=plane['reason'])
        if joint_mode:
            # Fixed initial-heading endpoint slots are not an arrival contract:
            # the production planner must check the moving labelled formation,
            # its turns and the approach together before recording can begin.
            from selection_preview import preview_route, PreviewUnverified
            row = {'height_m':height,'selection_reason':plane['reason'],
                   'body_world_ned_z_m':body_z,'observed_collision':None}
            report['candidates'].append(row)
            try:
                route = preview_route(candidate, route_bridge, start_positions=positions,
                                      sample_route_visibility=not selected_mode)
            except PreviewUnverified as exc:
                row.update(observed_collision=exc.reason,diagnostics=exc.diagnostics)
                collision = exc.reason
                if exc.reason in ('time_budget_exhausted','candidate_budget_exhausted',
                                  'initial_formation_geometry_blocked'):
                    break
                continue
            if candidate['instruction_resolution']['goal_world_ned_xy_m'] != plan['instruction_resolution']['goal_world_ned_xy_m']:
                raise ValueError('自动高度不得改变登记目标中心')
            # The shared verifier does not turn point-cloud screening into a
            # static-world certificate. Persist the route with explicit scope.
            route.update(static_geometry_verified=False, target_visibility_certified=False,
                         source='production_navigation_observed_lidar_points_only',
                         message='已通过已观测点云路线检查，未认证未观测空间或目标可见性')
            report.update(status='resolved',selected_height_m=height, selected_candidate_index=candidate_index,
                goal_world_ned_m=candidate['instruction_resolution']['goal_world_ned_m'],
                selected_camera_world_ned_z_m=camera_z,
                per_vehicle_arrival_height_above_home_ground_m=heights,
                camera_height_above_middle_m=policy['desired_camera_world_ned_z_m']-camera_z,
                observed_route=route,live_routing_required=True,route_feasibility_certified=False,
                target_visibility_certified=False,
                resolution_sha256=candidate['instruction_resolution']['resolution_sha256'])
            return candidate
        previous = copy.deepcopy(positions)
        collision = None
        # A blocked transit is a routing problem, not evidence that the
        # observation plane is invalid. Only airborne move phases with the
        # mandatory full-fleet navigator may defer that problem to live routing.
        route_enabled = (candidate['request'].get('initial_state', {}).get('mode') == 'airborne_formation'
                         and candidate['request']['capture'].get('obstacle_avoidance_enabled')
                         and candidate['instruction_resolution'].get('formation_motion_policy'))
        routing_required = []
        for index, phase in enumerate(candidate['phases']):
            for name, end in phase['targets'].items():
                for role, point in (('start', previous[name]), ('endpoint', end)):
                    if blocked_segment(points, point, point):
                        collision = {'phase_index': index, 'vehicle_name': name, 'kind': role + '_clearance'}
                        break
                if collision:
                    break
                if blocked_segment(points, previous[name], end):
                    blocked = {'phase_index': index, 'vehicle_name': name, 'kind': 'transit_clearance'}
                    if route_enabled and phase['kind'] == 'move':
                        routing_required.append(blocked)
                    else:
                        collision = blocked
                        break
            if collision:
                break
            previous = phase['targets']
        report['candidates'].append({'height_m': height, 'observed_collision': collision,
                                     'blocked_direct_transits': routing_required})
        if collision is None:
            if middle_mode:
                report.update(selected_camera_world_ned_z_m=camera_z,
                    per_vehicle_arrival_height_above_home_ground_m=heights,
                    camera_height_above_middle_m=policy['desired_camera_world_ned_z_m']-camera_z)
            if candidate['instruction_resolution']['goal_world_ned_xy_m'] != plan['instruction_resolution']['goal_world_ned_xy_m']:
                raise ValueError('自动高度不得改变登记目标中心')
            report.update(status='resolved', selected_height_m=height,
                          live_routing_required=bool(routing_required),
                          route_feasibility_certified=False,
                          resolution_sha256=candidate['instruction_resolution']['resolution_sha256'])
            return candidate
    if selected_mode:
        raise ValueError(f'实时观测未验证出同时满足编队与进场要求的路线和高度：{collision}；不代表不可达')
    raise ValueError('实时观测中无满足全机安全余量的自动高度：' + str(collision)
                     + '；出生/终点空间不足或非导航阶段受阻，未改变目标或降低安全余量')


def require_resolved(plan):
    policy = plan.get('instruction_resolution', {}).get('automatic_altitude')
    if policy and (policy.get('status') != 'resolved' or plan.get('execution_ready') is not True):
        raise ValueError('自动高度尚未由真实观测解析，禁止解锁')
