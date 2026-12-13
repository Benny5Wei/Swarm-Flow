"""Project immutable collector evidence into the public, single-JSON episode format."""
import csv
import json
import math
import os
import re

import av

from capture_quality import capture_dimensions
from collection_workflow import manifest_view


FORMAT = 'multidrone-episode-v1'
STATE_FIELDS = ('x_ned_m', 'y_ned_m', 'z_ned_m', 'vx_mps', 'vy_mps', 'vz_mps', 'qx', 'qy', 'qz', 'qw')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def select(row, *keys):
    return {k: row[k] for k in keys if k in row}


def config(source, filename, *, required=False):
    path = source / 'config' / filename
    if not required and not path.exists():
        return {}
    with path.open(encoding='utf-8') as f:
        data = json.load(f)
    check(isinstance(data, dict), f'{filename}: expected an object')
    return data


def channels(manifest):
    req = manifest['request']
    names = [row['vehicle_name'] for row in req['spawn_positions_ned_m']]
    check(len(names) == req['drone_count'] == len(set(names)) and names and
          all(re.fullmatch(r'Drone[1-9][0-9]*', n) for n in names), 'Invalid or duplicate vehicle names')
    return [*names, 'overview']


def check_tree(directory):
    check(not directory.is_symlink(), f'Symbolic link: {directory.name}')
    for path in directory.rglob('*'):
        check(not path.is_symlink(), f'Symbolic link: {path.relative_to(directory)}')
        check(path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'},
              'Archive contains raw images')


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_states(source, names, origin):
    tracks = {n: [] for n in names}
    with (source/'trajectory/all_drones.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            n = row['drone_id']
            check(n in tracks, f'Unknown vehicle in trajectory: {n}')
            stamp = int(row['simulation_timestamp_ns'])
            if origin is None:
                # Older collectors also wrote elapsed time relative to the first control tick.
                origin = stamp - round(float(row['simulation_elapsed_s']) * 1e9)
            t = stamp - origin
            track = tracks[n]
            check(not track or t > track[-1][0], f'{n}: non-monotonic state time')
            track.append([t, *(float(row[k]) for k in STATE_FIELDS), int(row['landed_state']), int(row['phase'])])
    check(all(tracks.values()), 'Missing per-vehicle state samples')
    return origin, {'columns': ['t_ns', *STATE_FIELDS, 'landed_state', 'phase'], 'by_agent': tracks}


def read_frames(source, manifest, names, origin):
    req = manifest['request']
    streams = {}
    for n in names:
        path = source/'video'/n
        with av.open(str(path/'video.mp4')) as video:
            s = video.streams.video[0]
            size, count = (s.width, s.height), s.frames
        check(size == capture_dimensions(req, n), f'{n}: 视频尺寸错误')
        check(count >= 2 and count == manifest['quality']['encoded'][n]['frames'], f'{n}: invalid MP4 or QA mismatch')
        times = []
        with (path/'timestamps.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                t = int(row['simulation_timestamp_ns']) - origin
                check(int(row['frame']) == len(times) and (not times or t > times[-1]),
                      f'{n}: invalid video timestamp/index')
                times.append(t)
        check(len(times) == count, f'{n}: timestamp count does not match MP4')
        streams[n] = {'path': f'video/{n}.mp4', 'role': 'review' if n == 'overview' else 'fpv',
                      'width': size[0], 'height': size[1], 't_ns': times}
    schedule = source/'rgb_samples.jsonl'
    hz = req.get('capture', {}).get('rgb_hz')
    samples = None
    if schedule.exists() or hz == 5:
        samples = []
        with schedule.open() as f:
            for line in f:
                row = json.loads(line)
                i = len(samples)
                stamps = row['image_timestamps_ns']
                check(row['sample_index'] == i and row['slot_index'] == i and set(stamps) == set(names) and all(
                    i < len(streams[n]['t_ns']) and stamps[n] - origin == streams[n]['t_ns'][i] for n in names),
                    'Capture schedule disagrees with per-camera timestamps')
                samples.append({'slot': row['slot_index'], 'scheduled_t_ns': row['scheduled_timestamp_ns'] - origin,
                                'state_t_ns': row['state_timestamp_ns'] - origin, 'phase': row['phase']})
                if row.get('fpv_poses'):
                    samples[-1]['fpv_poses'] = {n: select(p, 'position_world_ned_m', 'quaternion_xyzw')
                                                for n, p in row['fpv_poses'].items() if n in names[:-1]}
        check(all(len(samples) == len(s['t_ns']) for s in streams.values()), 'Incomplete capture schedule')
    return {'nominal_hz': hz, 'streams': streams, 'samples': samples}


def read_actions(source, names, origin):
    actions, overview_commands = [], []
    with (source/'actions.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            t = row['simulation_timestamp_ns'] - origin
            cmds = row['velocity_commands_ned_mps']
            check(set(cmds) == set(names) and all(isinstance(v, list) and len(v) == 3 and
                  all(type(x) in (int, float) and math.isfinite(x) for x in v) for v in cmds.values()),
                  'Incomplete or invalid joint velocity command')
            check(not actions or t > actions[-1]['t_ns'], 'Non-monotonic action time')
            action = {'t_ns': t, 'phase': row['phase'], 'velocity_ned_mps': cmds}
            if row.get('velocity_commands_dispatched') is False:
                action['velocity_ned_mps'] = {}  # Already disarmed: no command was sent on this tick.
            cameras, camera_commands, yaw = {}, {}, {}
            for n, data in (row.get('landmark_framing') or {}).items():
                check(n in cmds, f'Unknown camera agent: {n}')
                pose = select(data, 'actual_camera_world_ned_m', 'actual_camera_quaternion_xyzw', 'horizontal_fov_degrees')
                if pose:
                    cameras[n] = pose
                if 'desired_camera_world_quaternion_xyzw' in data:
                    camera_commands[n] = data['desired_camera_world_quaternion_xyzw']
                if 'yaw_rate_deg_s' in data and action['velocity_ned_mps']:
                    yaw[n] = data['yaw_rate_deg_s']
            if yaw:
                action['yaw_rate_deg_s'] = yaw
            if cameras:
                action['measured_cameras'] = cameras
            if camera_commands:
                action['commanded_camera_quaternion_xyzw'] = camera_commands
            overview = select(row.get('overview') or {}, 'camera_world_ned_m', 'target_world_ned_m', 'horizontal_fov_degrees')
            if overview:
                overview_commands.append({'t_ns': t, **overview})
            actions.append(action)
    check(actions, 'No recorded controls')
    return actions, overview_commands


def site_landmark_reference(source, req, plan, qa, pilot):
    """Only the teacher/evaluator receives the selected target geometry."""
    from site_collection import validate_site, site_ref
    from site_landmark_live import check_probe, check_swept_legs, replay_views
    from selection_plugin import file_hash
    from site_landmark_audit import consistent_landmark_report, height_adjusted_pass, site_e_task, uses_no_preflight
    spec=req['atomic_spec']; site=validate_site(config(source,'site-group.json',required=True))
    c=plan['atomic_contract']['site_landmark']; summary=qa.get('site_type2') or {}
    check(site_ref(site)==spec['site_ref'] and c['task_id']==site_e_task(req) and
          c['reference_hit']==select(site['target']['hit_record'],'component_path','hit_item','impact_world_ned_m',
                                     'trace_start_world_ned_m','trace_end_world_ned_m') and
          (c['task_id']!='E03' or c.get('instance_bounds')==site['target'].get('instance_bounds')) and
          consistent_landmark_report(qa,req) and pilot==summary['trajectory'] and pilot.get('pass') is True,
          'Missing or inconsistent site Type 02 target or trajectory evidence')
    reference = {**select(c,'version','task_id','distance_metric','initial_distance_m','terminal_distance_m',
                          'instance_bounds','center','forward','right','near','far','side','side_edge',
                          'clearance_m','max_pass_clearance_m','height_alignment'),
                 **select(pilot,'path_qa'), 'site_ref':spec['site_ref'],
                 'selected_surface':select(c['reference_hit'],'component_path','hit_item','impact_world_ned_m')}
    if uses_no_preflight(qa,req):
        from atomic_pilot import bind
        frozen=bind(req,lambda _:site)
        check(c==frozen['atomic_contract']['site_landmark'] and plan['phases']==frozen['phases'],
              'Type 02 route disagrees with the selected site')
        if 'path_qa' in pilot:
            starts=[[p[k] for k in 'xyz'] for p in req['spawn_positions_ned_m']]
            check(height_adjusted_pass(plan,starts),'The E03 height-alignment route is required for the new path tolerance')
        return reference

    route=config(source,'site-paused-corridor-sweeps.json',required=True)
    views=config(source,'site-type2-initial-views.json',required=True)
    check(all(p.get('case_id')==spec['case_id'] and p.get('site_ref')==spec['site_ref'] and
              p.get('pass') is True and p.get('target_verified') is True for p in (route,views)) and
          views.get('conclusive') is True and views.get('measured_all') is True and
          views.get('visible_members')==summary.get('visible_members') and
          select(views,'visibility_policy')==select(summary,'visibility_policy'),
          'Missing or inconsistent site Type 02 target, visibility or trajectory evidence')
    for mode,evidence in [('route',route),('views',views)]:
        check(evidence['request']['mode']==mode,'Wrong Type 02 probe role')
        check_probe(evidence['observations'],evidence['request'],c)
    if c['task_id']=='E03':
        b=c['instance_bounds']; starts={p['vehicle_name']:[p[k] for k in ('x','y','z')] for p in req['spawn_positions_ned_m']}
        if 'height_alignment' in c or any(not b['min_world_ned_m'][2]<=p[2]<=b['max_world_ned_m'][2] for p in starts.values()):
            from airborne_start import POLICY
            from atomic_pilot import bind
            frozen=bind(req,lambda _:site,legacy_site_preflight=True); actual=route.get('paused_starts_world_ned_m') or {}
            goals={n:{'goals':[{'p':ph['targets'][n]} for ph in frozen['phases']]} for n in starts}
            check(c==frozen['atomic_contract']['site_landmark'] and plan['phases']==frozen['phases'] and
                  set(actual)==set(starts) and all(math.dist(p,actual[n])<=POLICY['position_tolerance_m'] for n,p in starts.items()) and
                  route['request']['vehicles']==goals,'Missing or inconsistent E03 height-alignment route')
            check(check_swept_legs(goals,route['observations']['vehicles'],actual,plan['phases']) is None,
                  'Archived E03 height-alignment route is blocked')
        if 'path_qa' in pilot:
            check(height_adjusted_pass(plan,[starts[n] for n in plan['atomic_contract']['slot_order']]),
                  'The E03 height-alignment route is required for the new path tolerance')
    cameras=views.get('cameras'); names={p['vehicle_name'] for p in req['spawn_positions_ned_m']}
    window=config(source,'atomic-window.json',required=True)
    check(isinstance(cameras,dict) and set(cameras)==names and type(views.get('stamp_ns')) is int and
          views['stamp_ns']==window.get('atomic_start_timestamp_ns'),'Incomplete Type 02 cameras at the atomic start')
    for name,cam in cameras.items():
        frame=cam.get('frame',{}); filename=name+'-type2-initial.mp4'; stamp=cam.get('image_stamp_ns')
        check(type(stamp) is int and stamp>0 and 0<=views['stamp_ns']-stamp<=33_333_334 and
              frame.get('file')==filename and frame.get('simulation_timestamp_ns')==stamp and frame.get('frames')==1 and
              (source/'config'/filename).is_file() and frame.get('sha256')==file_hash(source/'config'/filename),
              'Missing or inconsistent Type 02 onboard frame evidence')
    measured=replay_views(c,views,source/'config')
    check(measured==views.get('views') and sorted(n for n,v in measured.items() if v['pass'])==summary['visible_members'],
          'Published Type 02 visibility disagrees with archived camera rays')
    reference['initial_geometric_visibility'] = {
        'scope': ('onboard_initial_mesh_and_rendered_depth_not_rgb_recognition' if 'visibility_policy' in views
                  else 'onboard_geometric_proxy_not_rgb_recognition'),
        'visible_members':views['visible_members'], **select(views,'visibility_policy')}
    return reference


def site_motion_reference(source,req,plan,qa,pilot,window):
    from site_collection import validate_site, site_ref
    from site_landmark_live import check_rotation_probe, check_swept_legs
    from site_motion import ROTATION_PROBE, VERSION, task_of, consistent_report
    task=task_of(req);spec=req['atomic_spec'];c=plan['atomic_contract']['site_motion']
    site=validate_site(config(source,'site-group.json',required=True));route=config(source,'site-paused-corridor-sweeps.json',required=True)
    starts={r['vehicle_name']:[r[k] for k in 'xyz'] for r in req['spawn_positions_ned_m']}
    check(c['version']==VERSION and c['task_id']==task and c['fixed_initial_slots']==starts and
          site_ref(site)==route.get('site_ref')==spec['site_ref'] and route.get('case_id')==spec['case_id'] and route.get('pass') is True and
          qa['checks'].get('site_precontrol_corridor_verified') is True and pilot==qa.get('site_motion') and pilot.get('pass') is True and
          consistent_report(qa,req) and window.get('completed') is True and window.get('atomic_start_timestamp_ns')==pilot['first_stamp_ns'] and
          window.get('atomic_end_timestamp_ns')==pilot['last_stamp_ns'],'Missing verified motion, site or task-window evidence')
    result={'site_ref':spec['site_ref'],'contract':c,'measured':pilot}
    if task=='M03':
        q=route['request'];r=route['observations'];actual=route['paused_starts_world_ned_m']
        check(route['schema']==ROTATION_PROBE and qa['checks'].get('airborne_hold_terminal_verified') is True and
              c['signed_angle_deg']==pilot['target_angle_deg'] and set(actual)==set(starts) and all(math.dist(actual[n],p)<=.15 for n,p in starts.items()) and
              q['vehicles']=={n:{'goals':[{'p':ph['targets'][n]} for ph in plan['phases']]} for n in starts},'Wrong rotation probe or goals')
        check_rotation_probe(r,q);check(check_swept_legs(q['vehicles'],r['vehicles'],actual,plan['phases']) is None,'Archived rotation route is blocked')
    else:
        landing=config(source,'landing-adjustments.json',required=True);values=route['vehicles']
        check(route['schema']=='site-vertical-columns-v1' and set(values)==set(starts) and all(
              values[n]['label']=='landing_grid_v1:flat' and math.dist(values[n]['support'][:2],p[:2])<=.15 and
              abs(values[n]['support'][2]-pilot['support_world_ned_z_m'][n])<=.12 for n,p in starts.items()) and
              qa['checks'].get('safe_landing_verified') is True and qa['checks'].get('landed_and_disarmed') is True and
              landing.get('policy')=='physics_swept_fixed_vertical_slots_v1' and landing.get('stage')=='landed_and_disarmed' and
              landing.get('actual_touchdown_world_ned_m')=={n:v['position'] for n,v in qa['final_landing'].items()},'Missing fixed-column touchdown evidence')
        result['final_landing']=qa['final_landing']
    return result


def build_episode(source, manifest):
    check_tree(source)
    manifest = manifest_view(manifest)
    req, qa = manifest['request'], manifest['quality']
    check(qa and qa.get('pass') is True, 'A passing QA report is required')
    # Do not silently prefer one of two contradictory versions of the evidence.
    for file, expected in [('quality_report.json', qa), ('instruction.json', req)]:
        with (source/file).open(encoding='utf-8') as f:
            check(json.load(f) == expected, f'{file} disagrees with manifest')
    plan = config(source, 'resolved-execution-plan.json', required=True)
    names = channels(manifest)
    window = config(source, 'atomic-window.json')
    rgb = qa.get('rgb_sampling') or {}
    origin, states = read_states(source, names[:-1], window.get('atomic_start_timestamp_ns', rgb.get('origin_timestamp_ns')))
    frames = read_frames(source, manifest, names, origin)
    actions, overview = read_actions(source, names[:-1], origin)
    if overview:
        frames['streams']['overview']['command_track'] = overview
    ticks = {s[0] for s in states['by_agent'][names[0]]}
    check(all(a['t_ns'] in ticks for a in actions), 'Control references a missing measured state')
    if frames['samples'] is not None:
        check(all(s['state_t_ns'] in ticks for s in frames['samples']), 'RGB sample references a missing state')
    if 'control_samples' in rgb:
        check(all(len(track) == rgb['control_samples'] for track in states['by_agent'].values()) and
              max(ticks) == rgb['end_timestamp_ns'] - origin, 'Missing high-rate or terminal states')
    context, spec = req.get('collection_context') or {}, req.get('atomic_spec') or {}
    initial = req.get('initial_state') or {}
    resolution = plan.get('instruction_resolution') or {}
    contract = plan.get('atomic_contract') or {}
    terminal_file = config(source, 'terminal-report.json')
    terminal = terminal_file.get('terminal', terminal_file)
    if any(qa.get('checks', {}).get(k) for k in ('airborne_hold_terminal_verified', 'arrival_hold_terminal_verified')):
        check(terminal.get('pass') is True, 'Missing verified terminal condition')
    arrival = config(source, 'landmark-arrival-report.json')
    pilot = config(source, 'pilot-task-report.json')
    task = {**select(req, 'instruction', 'scene_id', 'drone_count'),
            **select(manifest, 'task_id', 'collection_type'),
            **select(context, 'profile_id', 'protocol_version', 'scenario_family_id', 'split', 'seed'),
            **select(spec, 'template_id', 'parameters', 'size_regime'),
            'initial_formation': initial.get('formation'), 'initial_heading_degrees': initial.get('heading_degrees'),
            'terminal_mode': plan.get('terminal_mode'),
            'completion': select(contract, 'position_tol_m', 'speed_tol_mps', 'neighbor_edges')}
    # Planned positions and target ground truth are teacher/evaluation data, not observations.
    reference = {'planned_phases': [select(p, 'kind', 'targets', 'hold_s') for p in plan.get('phases', [])]}
    from site_landmark_audit import site_e_task
    if site_e_task(req):
        reference['site_landmark']=site_landmark_reference(source,req,plan,qa,pilot)
    from site_motion import task_of
    if task_of(req):
        reference['site_motion']=site_motion_reference(source,req,plan,qa,pilot,window)
    if contract.get('formation_template'):
        reference['formation_template'] = {**select(contract['formation_template'], 'id', 'frame', 'slot_offsets_m'),
                                           'slot_order': contract['slot_order']}
    if contract.get('target_formation'):
        task['target_formation'] = contract['target_formation']
    if resolution.get('landmark_id'):
        task['landmark_id'] = resolution['landmark_id']
        record = config(source, 'manual-selection.json').get('landmark_record', {})
        if record.get('name_en'):
            task['landmark_name_en'] = record['name_en']
        reference['landmark'] = select(resolution, 'landmark_anchor_world_ned_m',
                                  'registered_approach_world_ned_m', 'goal_world_ned_m', 'goal_world_ned_xy_m',
                                  'selected_approach_heading_degrees')
        reference['landmark']['surface'] = select(resolution.get('landmark_geometry_3d') or {}, 'middle_world_ned_m',
                                                  'top_world_ned_z_m', 'bottom_world_ned_z_m', 'full_object_bounds_verified')
        task['completion'].update(select(arrival, 'goal_reference', 'completion_reference', 'contract'))
        task['completion'].update(select(terminal_file.get('contract') or {}, 'stop_confirmation_s'))
        if resolution.get('arrival_contract'):
            check(arrival.get('pass') is True and (arrival.get('last_observation') or {}).get('centroid_world_ned_m'),
                  'Missing verified fleet-centroid arrival evidence')
    if qa.get('checks', {}).get('pilot_task_semantics_verified'):
        check(pilot.get('pass') is True, 'Missing pilot completion evidence')
    settings = config(source, 'airsim-settings.json')
    mounts = config(source, 'target-framing-report.json').get('mount_calibration') or {}
    agents = []
    for row in req['spawn_positions_ned_m']:
        n = row['vehicle_name']
        camera = settings.get('Vehicles', {}).get(n, {}).get('Cameras', {}).get('0', {})
        captures = camera.get('CaptureSettings', settings.get('CameraDefaults', {}).get('CaptureSettings', []))
        rgb_config = next((c for c in captures if c.get('ImageType') == 0), {})
        agents.append({'id': n, 'slot': initial.get('slot_assignment', {}).get(n),
                       'spawn_world_ned_m': [row[k] for k in ('x', 'y', 'z')],
                       'camera_config': {**select(camera, 'X', 'Y', 'Z', 'Pitch', 'Roll', 'Yaw'),
                                         **select(rgb_config, 'FOV_Degrees')} or None})
        if n in mounts and 'physical_body_offset_m' in mounts[n]:
            agents[-1]['measured_camera_offset_body_m'] = mounts[n]['physical_body_offset_m']
    end = window.get('atomic_end_timestamp_ns')
    if qa.get('checks', {}).get('atomic_window_complete'):
        check(window.get('completed') is True and end is not None and end >= origin, 'Invalid atomic window')
    reason = terminal.get('mode') if terminal.get('pass') is True else (
        'landed_and_disarmed' if qa.get('checks', {}).get('landed_and_disarmed') else None)
    result = {'qa_pass': True, 'human_review': 'pass', 'end_reason': reason,
              'atomic_window_ns': [0, end - origin] if end is not None else None, 'reference': reference,
              'terminal': select(terminal, 'pass', 'paused', 'simulation_paused', 'completion_reference',
                                 'centroid_world_ned_m', 'expected_centroid_world_ned_m', 'centroid_xy_error_m',
                                 'centroid_xyz_error_m', 'maximum_slot_error_m', 'effective_slot_targets_world_ned_m',
                                 'speeds_mps', 'terminal_approach_course'),
              'task_metrics': select(pilot, 'samples', 'max_path_error_m', 'required_stable_s', 'terminal_stable_s', 'pass')}
    if 'site_landmark' in reference:
        result['task_metrics'].update(select(pilot,'initial_measured_distance_m','last_measured_distance_m',
                                            'minimum_member_to_anchor_m','terminal_motion','passed_members'))
    if arrival:
        result['arrival'] = select(arrival.get('last_observation') or {}, 'qualified', 'centroid_world_ned_m',
                                   'expected_centroid_world_ned_m', 'centroid_xy_error_m', 'centroid_xyz_error_m',
                                   'maximum_slot_error_m', 'maximum_speed_mps', 'minimum_peer_separation_m',
                                   'target_alignment_ok', 'stable_s')
    return {'schema_version': FORMAT, 'episode_id': manifest['id'], 'created_at': manifest['created_at'],
            'clock': {'basis': 'simulation', 'origin_ns': str(origin)}, 'coordinate_frame': 'world NED, metres',
            'task': task, 'agents': agents, 'frames': frames, 'states': states, 'actions': actions, 'result': result}


def write_episode_json(episode, path):
    with path.open('x', encoding='utf-8') as f:
        json.dump(episode, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def write_release(source, manifest, dest):
    """Write to an empty, caller-owned temporary directory, never to an existing sample."""
    episode = build_episode(source, manifest)
    write_episode_json(episode, dest/'episode.json')
    video = dest/'video'
    video.mkdir()
    for n in episode['frames']['streams']:
        os.link(source/'video'/n/'video.mp4', video/(n+'.mp4'), follow_symlinks=False)
    sync_directory(video)
    sync_directory(dest)
