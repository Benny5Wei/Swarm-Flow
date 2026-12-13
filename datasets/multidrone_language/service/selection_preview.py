"""Static selection preview in the current UE, and an explicit diagnostic trial helper."""
from __future__ import annotations

import copy
import csv
import json
import math
import re
from pathlib import Path
import tempfile
import threading
import time
import uuid

import numpy as np

from approach_course import UnverifiedApproachCourse, final_course, suffix_matches, error as course_error, PLAN_TOLERANCE_DEG
from formation_motion import FormationMotion, MAP_CLEARANCE_M, heading, wrap, validate_rotated_targets
from landmark_altitude import observation_candidates, align_plan, measure_camera_offsets, selected_route_altitude, static_route_key
from manual_selection import write_json
from planner import compile_plan
from selection_contract import build_snapshot, capture_request, require_collection_population, selection_ref
from swarm_navigation import SwarmNavigation
from volume_navigation import GridCapacityError

PREVIEW_SCHEMA = 'manual-selection-route-preview-v1'
MAX_PREVIEW_SECONDS = 20.  # Wall-clock budget; exhausted means unverified.
MAX_ATTEMPTS = 8  # Across all outbound phases at one altitude.
MAX_TOTAL_ATTEMPTS = 32  # Across all altitudes; the original wall-clock deadline still applies.
MAX_SEGMENTS_PER_REQUEST = 512


class PreviewError(ValueError):
    pass


class PreviewUnverified(PreviewError):
    """A bounded search is incomplete, not proof of an impossible route."""
    def __init__(self, message, *, reason='search_exhausted', diagnostics=None):
        super().__init__(message)
        self.reason = reason
        self.diagnostics = diagnostics or {}


def segment(a, b, radius):
    return {'start_world_ned_m': list(map(float, a)),
            'end_world_ned_m': list(map(float, b)), 'radius_m': float(radius)}


def endpoint_geometry(nav, positions, bridge):
    """Explain a failed search with actual sweeps, not inflated-grid occupancy.

    These finite endpoint samples neither establish a route nor rule out other
    headings/heights. In particular grid.start_clear=False is not evidence of a
    colliding spawn: the planar grid can evaluate the start at the goal height.
    """
    names = nav.names
    checks = [segment(positions[n], positions[n], MAP_CLEARANCE_M) for n in names]
    angles = [nav.required_course] if nav.required_course is not None else [float(a) for a in range(-180, 180, 15)]
    for angle in angles:
        for slot in nav.motion.nominal_slots_at(angle):
            point = nav.goal + slot
            checks.append(segment(point, point, MAP_CLEARANCE_M))
    rows = bridge.query(checks)
    initial = [{'vehicle_name': n, 'position_world_ned_m': list(map(float, positions[n])),
                **row} for n, row in zip(names, rows[:len(names)])]
    arrivals = []
    for i, angle in enumerate(angles):
        offset = len(names)*(i+1)
        measured = [{'vehicle_name': n, **row} for n, row in zip(names, rows[offset:offset+len(names)])]
        arrivals.append({'heading_degrees': angle, 'clear': all(not r['blocked'] for r in measured),
                         'slots': measured})
    return {'source': ('observed_lidar_points_only' if hasattr(bridge,'observed_points')
                       else 'live_ue_simple_and_complex_sweeps'), 'clearance_m': MAP_CLEARANCE_M,
        'initial_slots': initial, 'initial_slots_clear': all(not r['blocked'] for r in initial),
        'goal_world_ned_m': nav.goal.tolist(), 'arrival_heading_candidates': arrivals,
        'clear_arrival_candidate_count': sum(r['clear'] for r in arrivals),
        'scope': 'nominal formation at fixed resolved height; finite headings only; no route certification',
        'global_impossibility_proven': False}


class GeometryBridge:
    """A revision-bound request/response bridge; UE owns collision queries."""
    def __init__(self, store, ident, revision, current, deadline):
        self.directory = store.directory(ident)
        self.ident, self.revision = ident, revision
        self.current, self.deadline = current, deadline
        self.checked_segments = 0

    def check_current(self):
        self.current()
        if time.monotonic() >= self.deadline:
            raise PreviewUnverified('轨迹预览达到时间预算，尚未完成验证；不代表路线不可达，可重新预览',
                                    reason='time_budget_exhausted')

    def query(self, segments):
        answers = []
        for offset in range(0, len(segments), MAX_SEGMENTS_PER_REQUEST):
            self.check_current()
            batch = segments[offset:offset+MAX_SEGMENTS_PER_REQUEST]
            nonce = uuid.uuid4().hex
            request = {'schema': 'manual-selection-geometry-request-v1',
                       'session_id': self.ident, 'revision': self.revision,
                       'nonce': nonce, 'segments': batch}
            write_json(self.directory/'geometry-request.json', request)
            while True:
                self.check_current()
                try:
                    response = json.loads((self.directory/'geometry-response.json').read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    response = None
                if response is not None and not isinstance(response,dict):
                    raise PreviewError('场景几何回复格式无效')
                if response and response.get('nonce') == nonce:
                    if (response.get('schema') != 'manual-selection-geometry-response-v1'
                            or response.get('session_id') != self.ident
                            or response.get('revision') != self.revision):
                        raise PreviewError('场景几何回复与当前选点不一致')
                    if response.get('error'):
                        raise PreviewError('场景几何检查失败：'+str(response['error']))
                    if response.get('complete') is True:
                        rows = response.get('segments')
                        if (response.get('streaming_complete') is not True
                                or not isinstance(rows, list) or len(rows) != len(batch)):
                            raise PreviewError('场景尚未完整加载或几何回复不完整')
                        for row in rows:
                            if (not isinstance(row,dict) or type(row.get('blocked')) is not bool
                                    or type(row.get('start_penetrating')) is not bool):
                                raise PreviewError('场景几何回复格式无效')
                            if row['start_penetrating'] and not row['blocked']:
                                raise PreviewError('场景几何回复将起始穿透误标为畅通')
                            if row['blocked']:
                                point = row.get('hit_position_world_ned_m')
                                if (not isinstance(point, list) or len(point) != 3
                                        or any(type(v) not in (int,float) or not math.isfinite(v) for v in point)):
                                    raise PreviewError('碰撞命中缺少有效位置')
                        answers.extend(rows)
                        self.checked_segments += len(rows)
                        break
                time.sleep(.025)
        return answers


def selection_ground(result):
    return {row['vehicle_name']: (row.get('body_clearance', {}).get('support_hit')
                or row['support_hit'])['impact_world_ned_m'][2] for row in result['preflight']['spawn_slots']}


def check_initial_view(plan, bridge, offsets, fovs):
    """Same per-ray release rules as capture, at predicted (not rendered) poses."""
    from initial_visibility import assess_geometry, validate_policy
    from initial_visibility_ue import surface_trace_endpoint
    from landmark_framing import rotate
    from single_target_camera import level_orientation
    from capture_quality import capture_dimensions

    rule = validate_policy(plan)
    r = plan['instruction_resolution']
    reg = r['native_surface_registration']
    request = plan['request']
    headings = rule['headings_degrees']
    # Recheck the clicked surface locally, so the old picker camera's full beam does not widen the scene bounds.
    impact = np.asarray(reg['impact_world_ned_m'], dtype=float)
    direction = np.subtract(reg['trace_end_world_ned_m'], reg['trace_start_world_ned_m'])
    direction /= np.linalg.norm(direction)
    identity = segment(impact-.15*direction, impact+.03*direction, 0.)
    identity['purpose'] = 'landmark_view'
    probes, cameras = [identity], {}
    camera_body_q, _ = level_orientation([0., 0., 0., 1.], request['initial_state']['heading_degrees'])
    for slot in request['spawn_positions_ned_m']:
        n = slot['vehicle_name']
        start = [slot[k]+v for k,v in zip(('x','y','z'), rotate(camera_body_q, offsets[n]))]
        q, _ = level_orientation(camera_body_q, headings[n])
        w, h = capture_dimensions(request, n)
        cameras[n] = dict(position_world_ned_m=start, quaternion_xyzw=q,
                          horizontal_fov_degrees=fovs[n], width=w, height=h)
        for point in rule['surface_samples']['points_world_ned_m']:
            probes.append(dict(segment(start, surface_trace_endpoint(start, point), 0.), purpose='landmark_view'))
    rows = bridge.query(probes)
    if (len(rows) != len(probes) or any(row.get('channel') != 'Visibility'
            or not isinstance(row.get('traces'), list)
            or [trace.get('complex') for trace in row['traces']] != [False, True] for row in rows)):
        raise PreviewUnverified('选点 UE 没有返回完整的双模式视线证据，请检查插件版本', reason='visibility_probe_incomplete')
    hit = rows[0]['traces'][1]
    nonce = uuid.uuid4().hex
    evidence = dict(nonce=nonce, resolution_sha256=r['resolution_sha256'], vehicles={}, target={})
    if hit.get('blocking_hit') is True and hit.get('start_penetrating') is False:
        evidence['target'] = dict(name=r['target_actor_name'], geometry_mode='surface', hidden=False,
            component_path=hit.get('component_path'), hit_item=hit.get('hit_item'),
            impact_world_ned_m=hit.get('impact_world_ned_m'))
    samples = rule['surface_samples']['points_world_ned_m']
    for i,n in enumerate(cameras):
        evidence['vehicles'][n] = {'rays': [dict(index=j, sample_world_ned_m=point,
            traces=rows[1+i*len(samples)+j]['traces']) for j,point in enumerate(samples)]}
    return dict(assess_geometry(plan, cameras, evidence, nonce, predicted_camera_poses=True),
                scope='predicted_initial_cameras_on_current_loaded_static_scene_no_rgb_or_live_peers')


def prepare_plan(result, session, camera_offsets, catalog_root, *, candidate_index=0):
    snapshot = build_snapshot(result, session, catalog_root=catalog_root)
    request = dict(copy.deepcopy(snapshot['request']), safety_confirmed=True,
                   selection_ref=selection_ref(snapshot))
    plan = compile_plan(request, _selection_snapshot=snapshot)
    names = [p['vehicle_name'] for p in request['spawn_positions_ned_m']]
    ground = selection_ground(result)
    if set(ground) != set(names) or set(camera_offsets) != set(names):
        raise PreviewError('预览缺少所选全部无人机的支撑面或实际相机安装测量')
    positions = {p['vehicle_name']:[p[k] for k in ('x','y','z')]
                 for p in request['spawn_positions_ned_m']}
    candidates = observation_candidates(plan['instruction_resolution']['automatic_altitude'],
                                        ground, camera_offsets, positions)
    candidate = candidates[candidate_index]
    camera_z, body_z, heights = (candidate[k] for k in ('camera_z','body_z','heights'))
    align_plan(plan, ground, body_z, heights, camera_z, camera_offsets,
               selection_reason=candidate['reason'])
    # This resolved plan remains exclusively a preview artifact. Capture still
    # compiles the immutable snapshot and measures its own spawned vehicles.
    return plan, {'policy': 'production_observation_candidates',
        'candidate_count':len(candidates), 'candidate_index':candidate_index,
        'selection_reason':candidate['reason'],
        'landmark_reference_scope':plan['instruction_resolution']['automatic_altitude'].get('landmark_reference_scope'),
        'landmark_reference_world_ned_z_m':plan['instruction_resolution']['automatic_altitude'].get('landmark_reference_world_ned_z_m'),
        'per_vehicle_height_above_landmark_m':plan['instruction_resolution']['automatic_altitude'].get('per_vehicle_height_above_landmark_m'),
        'selected_height_m':sum(heights.values())/len(heights),
        'camera_offsets_source': 'measured_parked_selection_vehicles',
        'ground_source': 'selected_spawn_slots_support_traces_prefer_body_sweep',
        'camera_offsets_body_m': camera_offsets, 'ground_world_ned_z_m': ground,
        'body_world_ned_z_m': body_z, 'runtime_remeasurement_required': True,
        'flight_verified': False}


def route_sweeps(motion, path, clear, *, start_scale=1.):
    """Record the exact checks used by production rotating-fleet validation."""
    checks = []
    seen = set()
    def record(a, b, slots=None, radius=MAP_CLEARANCE_M):
        if not clear(a, b, slots=slots, radius=radius):
            return False
        slots = motion.slots if slots is None else np.asarray(slots)
        for slot in slots:
            item = segment(np.asarray(a)+slot, np.asarray(b)+slot, radius)
            key = (*item['start_world_ned_m'], *item['end_world_ned_m'], radius)
            if key not in seen:
                checks.append(item)
                seen.add(key)
        return True
    if not motion.trajectory_clear(path, record, start_scale=start_scale):
        raise PreviewError('原规划路径未通过整队严格几何与最终接近约束')
    if len(checks) > 8192:
        raise PreviewUnverified('候选轨迹超过预览扫掠预算，尚未完成静态检查；不代表不可达',
            reason='sweep_budget_exhausted', diagnostics={'required_segments':len(checks),'maximum_segments':8192})
    return checks


def display_paths(motion, path, names, *, start_scale=1.):
    """Draw the same labelled body maneuvers used by the live controller."""
    pieces = list(motion.trajectory_segments(path, start_scale=start_scale))
    if not pieces:
        raise PreviewError('候选轨迹缺少完整的无人机路径')
    paths = {name: [list(map(float, point))] for name, point in
             zip(names, pieces[0]['start_world_ned_m'])}
    for piece in pieces:
        for name, point in zip(names, piece['end_world_ned_m']):
            paths[name].append(list(map(float, point)))
    angle, turns = motion.heading, []
    for a, b in zip(path, path[1:]):
        after = heading(b-a, angle)
        delta = wrap(after-angle)
        if abs(delta) > .1:
            turns.append({'center_world_ned_m': a.tolist(), 'degrees': delta})
        angle = after
    return paths, turns


def preview_route(plan, bridge, progress=None, *, start_positions=None, sample_route_visibility=True):
    """Preview every outbound production phase under one search/time budget."""
    names = [p['vehicle_name'] for p in plan['request']['spawn_positions_ned_m']]
    positions = {p['vehicle_name']: np.asarray([p[k] for k in ('x','y','z')],dtype=float)
                 for p in plan['request']['spawn_positions_ned_m']}
    if start_positions is not None:
        if set(start_positions) != set(names):
            raise PreviewError('路线检查缺少全机起始位姿')
        positions = {n:np.asarray(start_positions[n],dtype=float) for n in names}
    start = np.mean(list(positions.values()),axis=0)
    resolution = plan['instruction_resolution']
    indices = resolution.get('outbound_phase_indices')
    phases = plan['phases']
    arrival_index = resolution.get('arrival_hover_phase_index')
    if (not isinstance(indices,list) or not indices
            or any(type(i) is not int or not 0 <= i < len(phases) for i in indices)
            or indices != sorted(set(indices))
            or type(arrival_index) is not int or not 0 <= arrival_index < len(phases)
            or arrival_index <= indices[-1] or phases[arrival_index].get('kind') != 'hover'
            or any(phases[i].get('kind') != 'move' for i in indices)):
        raise PreviewError('预览缺少完整有序的出航阶段与到达悬停目标')
    final_targets = phases[arrival_index]['targets']
    final_goal = np.asarray([final_targets[n] for n in names],dtype=float).mean(axis=0)
    registered_goal = np.asarray(resolution.get('goal_world_ned_m'),dtype=float)
    last_goal = np.asarray([phases[indices[-1]]['targets'][n] for n in names],dtype=float).mean(axis=0)
    if (registered_goal.shape != (3,) or not np.isfinite(registered_goal).all()
            or not np.allclose(final_goal,registered_goal,atol=1e-6,rtol=0)
            or not np.allclose(last_goal,final_goal,atol=1e-6,rtol=0)):
        raise PreviewError('出航阶段终点与所选到达位置不一致，不能生成完整轨迹预览')
    if np.max(np.abs(final_goal-start)) > 240.:
        raise PreviewError('出生点与到达位置超出当前轨迹预览范围（240米）')
    observed = list(getattr(bridge, 'observed_points', []))
    # Hits are positive collision evidence; never reuse a previous clear sweep or its verdict.
    known_hits = getattr(bridge,'route_hit_points',{})
    bridge.route_hit_points = known_hits
    observed.extend(known_hits.values())
    center_route, vehicle_paths, turns, phase_reports = [], {n:[] for n in names}, [], []
    attempts, length, motion_budget = getattr(bridge, 'route_attempts', 0), 0., 0.
    limit = min(MAX_TOTAL_ATTEMPTS,attempts+MAX_ATTEMPTS)
    camera_state = {}
    adjustments = []
    current_heading = None
    directions = [np.array([math.cos(t),math.sin(t),z],dtype=float)
                  for z in (-.6,0.,.6) for t in np.linspace(0,2*math.pi,8,endpoint=False)]
    for phase_index in indices:
        bridge.check_current()
        targets = np.asarray([phases[phase_index]['targets'][n] for n in names],dtype=float)
        goal = targets.mean(axis=0)
        phase_start = np.mean(list(positions.values()),axis=0)
        # Survey each authored leg. Previously observed collisions remain in
        # the map; final body sweeps, not empty ray returns, certify each leg.
        count = max(2, math.ceil(float(np.linalg.norm(goal-phase_start))/6.)+1)
        centers = np.linspace(phase_start,goal,count)
        scans = [segment(p,p+12*d/np.linalg.norm(d),0.) for p in centers for d in directions]
        scans += [segment(p,p+[0.,0.,12.],0.) for p in centers]
        rows = bridge.query(scans)
        for row in rows:
            if row['blocked']:
                p = row['hit_position_world_ned_m']; known_hits[tuple(p)] = p
                observed.append(p)
        first_attempt, last_blocked = attempts, None
        while attempts < limit:
            attempts += 1
            bridge.route_attempts = attempts
            bridge.check_current()
            if progress:
                progress(attempts)
            nav = SwarmNavigation()
            nav.configure_motion_frame(plan)
            nav.names, nav.goal = names, goal
            # Match production phase changes: authored slots retain their
            # reference frame; only the previous settled heading carries over.
            nav.motion = FormationMotion(targets-goal,
                nav.motion_policy['initial_heading_degrees'],current_heading,
                adjustment_policy=nav.motion_policy.get('bounded_adjustment'))
            nav.slots = nav.motion.slots
            measured_slots = np.asarray([positions[n] for n in names])-phase_start
            if not np.allclose(measured_slots,nav.slots,
                               atol=.15 if start_positions is not None else 1e-6,rtol=0):
                raise PreviewError('阶段衔接未保留完整标号编队槽位，不能预览瞬移或换位')
            nav.allow_ascent = True
            nav.phase, nav.phase_started = phase_index, 0.
            if observed:
                nav.remember_obstacles(observed)
            try:
                nav._plan(positions,0.)
            except UnverifiedApproachCourse as exc:
                raise PreviewUnverified(str(exc),reason='selected_approach_course_unverified',
                    diagnostics={'phase_index':phase_index,'attempts':nav.stats.get('polynomial_attempts',[])}) from exc
            except GridCapacityError as exc:
                raise PreviewUnverified('规划搜索域达到容量上限，路线尚未验证；不代表障碍无法绕过',
                    reason='search_capacity_exhausted', diagnostics={'phase_index':phase_index,
                    'detail':str(exc)}) from exc
            bridge.check_current()
            if nav.path is None:
                measured = endpoint_geometry(nav, positions, bridge)
                message = f'出航阶段 {phase_index+1} 尚未找到经过完整检查的路线；不能据此认定不可达'
                reason = 'search_exhausted'
                if not measured['initial_slots_clear']:
                    blocked_names = [r['vehicle_name'] for r in measured['initial_slots'] if r['blocked']]
                    message = '真实几何复核：出生槽位 ' + '、'.join(blocked_names) + ' 不满足1.45米路线安全包络；未移动出生点或放宽检查'
                    reason = 'initial_formation_geometry_blocked'
                elif nav.required_course is not None:
                    reason = 'selected_approach_course_unverified'
                    message = f'所选接近朝向 {nav.required_course:.2f}° 尚无已验证的安全进场路线；未替换朝向或移动终点'
                elif measured['clear_arrival_candidate_count'] == 0:
                    message = ('出生槽位1.45米真实几何检查通过；当前解析高度下测试的24个到达朝向均有槽位碰撞，'
                               '路线尚未验证。仅覆盖这些候选，不代表其他高度/朝向不可行；未修改终点')
                    reason = 'sampled_arrival_envelopes_blocked'
                raise PreviewUnverified(message, reason=reason,
                    diagnostics={'phase_index':phase_index,'candidate_attempts':attempts,
                                 'endpoint_geometry':measured,
                                 'last_search':nav.stats.get('last_no_route',{}),
                                 'formation_search':nav.stats.get('bounded_adjustment_search',[])})
            path = np.asarray(nav.path,dtype=float)
            if (path.ndim != 2 or path.shape[1:] != (3,) or len(path) < 2
                    or not np.isfinite(path).all()
                    or not np.allclose(path[0],phase_start,atol=1e-6,rtol=0)
                    or not np.allclose(path[-1],goal,atol=1e-6,rtol=0)):
                raise PreviewError('候选轨迹未覆盖本阶段原始起终点')
            motion = nav.planned_motion or nav.motion
            start_scale = nav.route_start_scale
            polynomial = nav.polynomial
            if polynomial is not None:
                # Certify the actual per-aircraft curves, not a rigid projection
                # of their centroid. Acceleration bounds enclose every chord.
                ts = np.unique(np.r_[np.linspace(0.,polynomial.duration,
                    math.ceil(polynomial.duration/.25)+1),polynomial.ends.ravel()])
                body_paths = polynomial.evaluate(ts)
                path = body_paths.mean(axis=1)
                _, acceleration = polynomial.bounds()
                sweeps = [segment(a[i],b[i],MAP_CLEARANCE_M+acceleration*(ts[k+1]-ts[k])**2/8)
                    for k,(a,b) in enumerate(zip(body_paths,body_paths[1:])) for i in range(len(names))]
            else:
                sweeps = route_sweeps(motion,path,nav._planning_route_clear,start_scale=start_scale)
            rows = bridge.query(sweeps)
            blocked = [(i,row) for i,row in enumerate(rows) if row['blocked']]
            if not blocked:
                if polynomial is not None:
                    paths = {n:body_paths[:,i].tolist() for i,n in enumerate(names)}
                    phase_turns = []  # Continuous curved motion, not stopped-pivot turns.
                else:
                    paths, phase_turns = display_paths(motion,path,names,start_scale=start_scale)
                sampled_view = None
                if sample_route_visibility and (isinstance(bridge,GeometryBridge) or getattr(bridge,'camera_fovs',None)) and resolution.get('source')=='frozen_manual_scene_selection':
                    from route_visibility import assess
                    sampled_view = assess(plan,paths,motion,names,bridge,camera_state,trace_static=isinstance(bridge,GeometryBridge))
                begin = len(center_route)-1 if center_route else 0
                if center_route:
                    for name in names:
                        if not np.allclose(vehicle_paths[name][-1],paths[name][0],atol=1e-6,rtol=0):
                            raise PreviewError('阶段间无人机路径不连续')
                center_route.extend(path[1:].tolist() if center_route else path.tolist())
                for name in names:
                    vehicle_paths[name].extend(paths[name][1:] if vehicle_paths[name] else paths[name])
                phase_length = sum(float(np.linalg.norm(b-a)) for a,b in zip(path,path[1:]))
                length += phase_length
                motion_budget += polynomial.duration if polynomial is not None else motion.trajectory_cost(path,start_scale=start_scale)
                end_heading = motion.heading
                for a,b in zip(path,path[1:]):
                    end_heading = heading(b-a,end_heading)
                if polynomial is not None:
                    from full_trajectory import frame_angles
                    end_heading = float(frame_angles(body_paths[-1:],motion.base,motion.reference)[0])
                if nav.required_course is not None and (not suffix_matches(path,nav.required_course) or
                        course_error(end_heading,nav.required_course)>PLAN_TOLERANCE_DEG):
                    raise PreviewUnverified('候选路线末段或编队朝向与选定的接近朝向不符，不能显示为通过',
                                            reason='selected_approach_course_unverified')
                phase_reports.append({'phase_index':phase_index,'goal_world_ned_m':goal.tolist(),
                    'spawn_center_world_ned_m':phase_start.tolist(),
                    'initial_heading_degrees':motion.heading,'final_heading_degrees':end_heading,
                    'formation_scale':motion.scale,'nominal_formation_restored':True,
                    'center_route_start_index':begin,'center_route_end_index':len(center_route)-1,
                    'route_length_m':phase_length,'candidate_attempts':attempts-first_attempt})
                if sampled_view is not None:
                    phase_reports[-1]['sampled_landmark_view'] = sampled_view
                if nav.required_course is not None:
                    phase_reports[-1].update(selected_approach_heading_degrees=nav.required_course,
                        planned_centroid_course_degrees=final_course(path))
                turns.extend(dict(turn,phase_index=phase_index) for turn in phase_turns)
                if polynomial is not None:
                    phase_reports[-1]['trajectory_backend'] = nav.trajectory_backend
                    phase_reports[-1]['polynomial_trajectory'] = polynomial.wire()
                for piece in (() if polynomial is not None else motion.trajectory_segments(path,start_scale=start_scale)):
                    if piece['kind'] == 'formation_adjustment':
                        adjustments.append({'phase_index':phase_index,
                            'center_world_ned_m':list(map(float,piece['center_world_ned_m'])),
                            'scale_before':piece['scale_before'],'scale_after':piece['scale_after'],
                            'maximum_slot_shift_m':float(np.max(np.linalg.norm(
                                np.asarray(piece['end_world_ned_m'])-piece['start_world_ned_m'],axis=1)))})
                current_heading = end_heading
                positions = {name:np.asarray(paths[name][-1],dtype=float) for name in names}
                observed = list(nav.memory.values())
                break
            last_blocked = {'phase_index':phase_index,'candidate_attempt':attempts,
                            'blocked_segments':len(blocked),
                            'first_hit_world_ned_m':blocked[0][1]['hit_position_world_ned_m']}
            points = [row['hit_position_world_ned_m'] for _,row in blocked]
            for p in points: known_hits[tuple(p)] = p
            last_blocked.update(first_hit_actor=blocked[0][1].get('actor_name'),
                first_hit_component=blocked[0][1].get('component_path'),
                first_blocked_sweep=sweeps[blocked[0][0]])
            previous = len(nav.memory)
            nav.remember_obstacles(points)
            if len(nav.memory) == previous:
                raise PreviewUnverified('当前候选路线受阻，重复采样未取得新的通路证据；其他路线尚未验证',
                    reason='candidate_collision_without_new_map_evidence', diagnostics=last_blocked)
            observed = list(nav.memory.values())
        else:
            total = attempts >= MAX_TOTAL_ATTEMPTS
            raise PreviewUnverified(('全高度' if total else '当前高度')+'候选预算已用完，路线尚未验证；不代表不可达',
                reason='candidate_budget_exhausted' if total else 'height_candidate_budget_exhausted',
                diagnostics={'candidate_attempts':attempts,'last_blocked':last_blocked})
    bridge.check_current()
    if not np.allclose(center_route[-1],final_goal,atol=1e-6,rtol=0):
        raise PreviewError('完整预览未到达所选最终位置')
    validate_rotated_targets(final_targets,{n:positions[n].tolist() for n in names})
    static_verified = not hasattr(bridge, 'observed_points')
    message = ('完整规划轨迹已显示在 UE 中；所有出航阶段的整队静态碰撞检查通过，正式飞行仍会实时检查'
               if static_verified else '已通过已观测点云路线检查，未认证未观测空间或目标可见性')
    final = phase_reports[-1]
    if 'selected_approach_heading_degrees' in final:
        message += (f"；所选接近朝向 {final['selected_approach_heading_degrees']:.2f}°，"
                    f"编队中心末段进场朝向 {final['planned_centroid_course_degrees']:.2f}°")
    if 'minimum_visible_vehicles' in final.get('sampled_landmark_view',{}):
        minimum=min(p['sampled_landmark_view']['minimum_visible_vehicles'] for p in phase_reports)
        message += f'；沿途静态采样最少 {minimum}/{len(names)} 机可见地标（非实飞）'
    view = {}
    if static_verified and selected_route_altitude(resolution.get('automatic_altitude', {})) and getattr(bridge, 'camera_fovs', None):
        from route_visibility import terminal_anchor_envelope
        view['terminal_fpv'] = terminal_anchor_envelope(plan, positions, final['final_heading_degrees'], bridge.camera_fovs)
    return {'status':'ready', 'message':message,
        'center_route_world_ned_m':center_route,'vehicle_paths':vehicle_paths, **view,
        'goal_world_ned_m':final_goal.tolist(),'spawn_center_world_ned_m':start.tolist(),
        'route_length_m':length,'turns':turns,'turn_count':len(turns),
        'formation_adjustments':adjustments,'nominal_formation_restored':True,
        'phase_count':len(phase_reports),'outbound_phase_indices':indices,'phases':phase_reports,
        'estimated_motion_budget_s':motion_budget,
        'estimate_scope':'planning motion cost; excludes rendering/capture and physical tracking delays',
        'maximum_height_change_m':float(np.max(start[2]-np.asarray(center_route)[:,2])),
        'geometry_checked_segments':bridge.checked_segments,
        'candidate_attempts':attempts,'candidate_budget_scope':'entire_outbound_route',
        'clearance_m':MAP_CLEARANCE_M,'static_geometry_verified':static_verified,'flight_verified':False,
        'runtime_replanning_possible':True,'source':('production_swarm_navigation_with_live_ue_static_sweeps'
            if static_verified else 'production_navigation_observed_lidar_points_only')}


def actual_trajectory(path, names, max_samples=240):
    """Draw physical telemetry from Collector, never predicted waypoints."""
    tracks = {n: [] for n in names}
    with Path(path).open(newline='') as f:
        for row in csv.DictReader(f):
            point = [float(row[k]) for k in ('x_ned_m','y_ned_m','z_ned_m')]
            if row['drone_id'] not in tracks or not all(map(math.isfinite, point)):
                raise PreviewError('试采轨迹包含不匹配的机号或无效坐标')
            tracks[row['drone_id']].append(point)
    count = len(tracks[names[0]])
    if count < 2 or any(len(points) != count for points in tracks.values()):
        raise PreviewError('试采没有完整的全机轨迹证据')
    centers = [[sum(p[k] for p in group)/len(names) for k in range(3)]
               for group in zip(*tracks.values())]
    samples = min(max_samples, count)
    indices = [i*(count-1)//(samples-1) for i in range(samples)]
    return {'center_route_world_ned_m':[centers[i] for i in indices],
            'vehicle_paths':{n:[tracks[n][i] for i in indices] for n in names},
            'route_length_m':sum(math.dist(a,b) for a,b in zip(centers,centers[1:])),
            'trajectory_source':'collector_measured_trajectory'}


def run_collection_trial(root, plan, directory, cancel, update):
    """Use the exact formal collector and encoder; only the RPC port and output sink differ."""
    from runtime import Collector, SceneManager, SELECTION_TRIAL_PORT, dump
    directory.mkdir(parents=True, exist_ok=True)
    names = [p['vehicle_name'] for p in plan['request']['spawn_positions_ned_m']]
    scene = SceneManager(root, port=SELECTION_TRIAL_PORT, selection_snapshot=plan['selection_snapshot'])
    with tempfile.TemporaryDirectory(prefix='trial-', dir=directory) as scratch:
        scratch = Path(scratch)
        try:
            report = Collector(scene, scratch, plan, lambda *_: None, update, cancel,
                               rpc_factory=scene.client_factory).run()
            dump(directory/'quality_report.json', report)
            if cancel.is_set() or report.get('pass') is not True:
                return report, {}
            return report, actual_trajectory(scratch/'trajectory/all_drones.csv', names)
        finally:
            # Only our manager/child. Never stop or command the picker process.
            status = scene.status()
            try:
                scene.stop()
            finally:
                dump(directory/'scene.json', status)


def matching_static_candidate(root, plan):
    """Prefer an exact preview candidate after save/revision changes; never skip live validation."""
    if not selected_route_altitude(plan.get('instruction_resolution', {}).get('automatic_altitude', {})):
        return None
    snapshot = plan.get('selection_snapshot') or {}
    ident = snapshot.get('source_session_id') or snapshot.get('ue_evidence', {}).get('session_id')
    if not isinstance(ident,str) or not re.fullmatch(r'SEL_[0-9a-f]{16}',ident):
        return None
    directory = Path(root)/'system/console/selections'/ident/'preview-history'
    revisions = sorted((int(p.stem),p) for p in directory.glob('*.json') if p.stem.isdecimal())
    wanted = {static_route_key(plan)}
    # Operators may name a freshly clicked surface after previewing it under
    # the picker's default label. Only accept that specific generated alias.
    from english_landmark_instruction import SELECTED_SURFACE, arrival_instruction
    record = snapshot.get('landmark_record') or {}
    request = plan['request']
    formation = request['initial_state']['formation']
    if (record.get('selection_origin') == 'new_measured_local_surface' and record.get('name_en')
            and request['instruction'] == arrival_instruction(formation, record)):
        generic = arrival_instruction(formation, {'name_en': SELECTED_SURFACE})
        wanted.add(static_route_key(plan, instruction=generic))
    for revision,path in reversed(revisions[-32:]):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(row,dict) and row.get('schema') == PREVIEW_SCHEMA
                and row.get('preview_mode') == SelectionPreview.mode and row.get('session_id') == ident
                and row.get('revision') == revision and row.get('status') == 'ready'
                and row.get('startup_status') == row.get('route_status') == 'pass'
                and row.get('static_geometry_verified') is True and row.get('flight_verified') is False
                and isinstance(row.get('route_key'), str) and row['route_key'] in wanted
                and type(row.get('altitude_candidate_index')) is int):
            return row['altitude_candidate_index']
    return None


class SelectionPreview:
    """Read-only geometry in the live picker; never launch a collector or render a frame."""
    mode = 'lightweight_static_preflight'

    def __init__(self, app):
        self.app = app
        self.thread = None
        self.stop_event = threading.Event()
        self.trigger_seen = None

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def cancel(self):
        self.stop_event.set()

    def join(self, timeout=None):
        if self.thread is not None:
            self.thread.join(timeout)

    def start(self, ident, raw):
        if not isinstance(raw,dict) or type(raw.get('revision')) is not int:
            raise PreviewError('轻量预检需要当前选点版本')
        if ident != self.app.selection_active or self.app.job and self.app.job.is_alive():
            raise PreviewError('请先等待选点窗口就绪')
        result = self.app.selections.read_result(ident)
        revision = raw['revision']
        if result['state'] != 'ready' or result['revision'] != revision:
            raise PreviewError('选点已改变，请在 UE 中重新检查当前选点')
        if self.running():
            raise PreviewError('上一次预检尚未结束，请稍候')
        picker = self.app.scenes.process
        if picker is None or picker.poll() is not None:
            raise PreviewError('选点窗口已退出，请重新进入选点环境')
        session = self.app.selections.get(ident)
        stop = threading.Event()
        self.stop_event = stop
        directory = self.app.selections.directory(ident)
        path = directory/'route-preview.json'
        try:
            trigger = json.loads((directory/'preview-trigger.json').read_text())
            if (isinstance(trigger,dict) and trigger.get('schema') == 'manual-selection-preview-trigger-v1'
                    and trigger.get('session_id') == ident and trigger.get('revision') == revision
                    and isinstance(trigger.get('nonce'),str)):
                self.trigger_seen = (ident,trigger['nonce'])
        except (OSError,ValueError):
            pass
        base = {'schema':PREVIEW_SCHEMA,'preview_mode':self.mode,'session_id':ident,'revision':revision,
                'flight_verified':False,'video_verified':False,'static_geometry_verified':False,
                'startup_status':'unverified','route_status':'unverified',
                'center_route_world_ned_m':[],'vehicle_paths':{},
                'formation':result['spawn']['formation'],'drone_count':result['spawn']['drone_count']}
        write_json(path,dict(base,status='planning',message='正在检查当前场景的启动条件（不实飞、不录制）'))

        def current():
            if (stop.is_set() or self.app.selection_active != ident
                    or self.app.scenes.process is not picker or picker.poll() is not None):
                raise PreviewError('选点已改变或预检已取消')
            latest = self.app.selections.read_result(ident)
            if latest['revision'] != revision or latest['state'] != 'ready':
                raise PreviewError('选点已改变，请重新预检')

        def finish(status, message, **extra):
            report = {**base, **extra, 'status':status, 'message':message,
                      'flight_verified':False,'video_verified':False}
            # Do not publish an obsolete result as the active route.
            current()
            write_json(directory/'preview-history'/f'{revision}.json', report)
            write_json(path, report)

        def work():
            from runtime import DATA, managed_client
            bridge = GeometryBridge(self.app.selections, ident, revision, current,
                                    time.monotonic()+MAX_PREVIEW_SECONDS)
            try:
                current()
                snapshot = build_snapshot(result, session, catalog_root=DATA)
                require_collection_population(snapshot)
                req = dict(capture_request(snapshot), safety_confirmed=True, selection_ref=selection_ref(snapshot))
                plan = compile_plan(req, _selection_snapshot=snapshot)
                base.update(instruction=req['instruction'], selection_ref=selection_ref(snapshot),
                            route_key=static_route_key(plan),
                            landmark_name=plan['instruction_resolution'].get('landmark_name_en'))
                names = [p['vehicle_name'] for p in req['spawn_positions_ned_m']]
                fovs = {}
                with managed_client(timeout=2, factory=self.app.scenes.client_factory) as client:
                    offsets = measure_camera_offsets(client, names, fovs=fovs)
                bridge.camera_fovs = fovs
                bridge.check_current()
                visibility = check_initial_view(plan, bridge, offsets, fovs)
                base.update(initial_visibility=visibility, startup_status='pass' if visibility['pass'] else 'failed')
                if not visibility['pass']:
                    details = list(visibility['errors']) + [
                        f"{name}：{row['visible_ray_count']}/{row['ray_count']} 条有效射线 ({', '.join(row['reasons'])})"
                        for name,row in visibility['vehicles'].items() if not row['pass']]
                    finish('error', '首视角预检未通过：'+'；'.join(details))
                    return
                write_json(path,dict(base,status='planning',message='启动条件通过；正在检查静态航线'))
                ground = selection_ground(result)
                positions = {p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in req['spawn_positions_ned_m']}
                candidates = observation_candidates(plan['instruction_resolution']['automatic_altitude'], ground, offsets, positions)
                last = PreviewUnverified('没有验证出静态候选', reason='no_static_candidate')
                for index,plane in enumerate(candidates):
                    bridge.check_current()
                    candidate = align_plan(copy.deepcopy(plan), ground, plane['body_z'], plane['heights'],
                                           plane['camera_z'], offsets, selection_reason=plane['reason'])
                    try:
                        route = preview_route(candidate, bridge, sample_route_visibility=False)
                    except PreviewUnverified as exc:
                        last = exc
                        if exc.reason in ('time_budget_exhausted','candidate_budget_exhausted','initial_formation_geometry_blocked'):
                            break
                        continue
                    base['route_status'] = 'pass'
                    route = {k:v for k,v in route.items() if k not in ('status','message')}
                    warning = route.get('terminal_fpv', {}).get('warning', '')
                    finish('ready', f'启动条件通过。静态路线通过。{warning}实飞与视频未验证。', **route,
                           altitude_candidate_index=index, altitude_selection_reason=plane['reason'])
                    return
                raise last
            except PreviewUnverified as exc:
                try:
                    finish('unverified', f'{exc}；不代表不可达。', reason=exc.reason, diagnostics=exc.diagnostics)
                except (OSError, ValueError):
                    pass  # Revision changed during the read-only query.
            except Exception as exc:
                try:
                    finish('error', str(exc), error=type(exc).__name__)
                except (OSError, ValueError):
                    pass

        self.thread = threading.Thread(target=work,name='manual-selection-static-preflight',daemon=True)
        self.thread.start()
        return self.status(ident,revision)

    def status(self, ident, revision, *, consume_trigger=False):
        directory = self.app.selections.directory(ident)
        if consume_trigger and ident == self.app.selection_active:
            try:
                trigger = json.loads((directory/'preview-trigger.json').read_text())
                if not isinstance(trigger,dict):
                    raise ValueError('无效预览请求')
                key = (ident,trigger.get('nonce'))
                if (trigger.get('schema') == 'manual-selection-preview-trigger-v1'
                        and trigger.get('session_id') == ident and trigger.get('revision') == revision
                        and isinstance(trigger.get('nonce'),str) and key != self.trigger_seen and not self.running()):
                    self.start(ident,{'revision':revision})
            except (OSError,ValueError,KeyError):
                pass
        try:
            result = json.loads((directory/'route-preview.json').read_text())
        except (OSError,ValueError):
            return {'status':'none','message':'就绪后可运行轻量预检（不飞、不录）'}
        if (result.get('schema') != PREVIEW_SCHEMA or result.get('preview_mode') != self.mode
                or result.get('session_id') != ident or result.get('revision') != revision
                or ident != self.app.selection_active):
            return {'status':'stale','message':'配置已改变或结果来自旧版，请重新预检'}
        if result.get('status') == 'ready' and not (result.get('startup_status') == 'pass'
                and result.get('route_status') == 'pass' and result.get('static_geometry_verified') is True
                and result.get('flight_verified') is False and result.get('video_verified') is False):
            return {'status':'unverified','message':'缺少当前配置的静态预检证据，请重新预检'}
        return result
