"""Frozen flight definitions and offline scoring. All positions are world NED metres."""
from itertools import combinations
import json
import math

import numpy as np

from capture_schedule import CaptureSchedule
from landmark_framing import projection, wrap, yaw_degrees

NAMES = ('Drone1', 'Drone2', 'Drone3')
VIEWS = (*NAMES, 'overview')


def make_task(case, scene):
    task = dict(backend='cosys-airsim', case=case, scene_id=scene['id'], map=scene['map'],
                coordinates='world NED m; +X forward, +Y right, +Z down; yaw clockwise from +X',
                control='privileged SimpleFlight velocity feedback, no online avoidance',
                motion_start_s=0.6, slot_m=3., min_spacing_m=1.8, sweep_radius_m=0.8,
                max_error_m=0.5, max_shape_error_m=0.5, max_z_error_m=0.5,
                max_yaw_error_deg=10., max_speed_mps=0.25, hold_s=1., max_gap_s=0.06,
                landmark='Finial', landmark_xy_m=[54., -7.], z_m=-10.)
    if case == 'retreat':
        task.update(title='海岸灯塔 · 横队后撤', motion_s=7., initial_radius_m=18.,
                    retreat_m=8., max_cross_track_m=0.5,
                    instruction='间距 3 米横队，沿灯塔至起始质心的水平射线退 8 米，保持原航向，齐停至少 1 秒。')
    elif case == 'orbit':
        task.update(title='海岸灯塔 · 整队绕飞', motion_s=11., initial_radius_m=16.,
                    angle_deg=45., max_angle_error_deg=3., max_reverse_deg=2., max_radius_error_m=0.5,
                    instruction='保持东西向 3 米横队，质心绕灯塔半径 16 米俯视顺时针转 45°，机头随质心朝塔，齐停至少 1 秒。')
    elif case == 'expand':
        task.update(title='红岩峡谷 · 行进中纵转横', motion_s=18., ramp_s=3., landmark='StoneArch',
                    landmark_xy_m=[48., 2.], z_m=-6., distance_m=18., interval_x_m=[4., 14.],
                    min_forward_mps=0.8, max_cross_track_m=0.5,
                    instruction='面向石拱沿 +X 飞 18 米，纵队前中后 1/2/3 在质心 X=4 至 14 米段不停步展开成左中右 1/2/3 横队，间距 3 米，齐停至少 1 秒。')
    else:
        raise ValueError(case)
    task['deadline_s'] = task['motion_s'] + 5.
    start, yaw0 = reference(task, 0.)
    goal, yaw1 = reference(task, task['deadline_s'])
    task['agents'] = {name: dict(start_m=p.tolist(), goal_m=q.tolist(), start_yaw_deg=yaw0, goal_yaw_deg=yaw1)
                      for name, p, q in zip(NAMES, start, goal)}
    return task


def smooth(u):
    u = min(1., max(0., u))
    return u**3 * (10. - 15.*u + 6.*u*u)


def reference(task, t):
    """Demonstration only: never used to judge an observed manoeuvre."""
    u = smooth((t - task['motion_start_s']) / task['motion_s'])
    d = task['slot_m'] * np.array([-1., 0., 1.])
    if task['case'] == 'expand':
        # Integrate a smooth velocity ramp on either side of a constant-speed
        # corridor. A single quintic for X peaked during the slot change and
        # saturated the trailing drone in the first experiment.
        ramp, duration = task['ramp_s'], task['motion_s']
        elapsed = min(duration, max(0., t - task['motion_start_s']))
        edge = min(elapsed, duration - elapsed)
        q = edge / ramp
        integral = ramp * q**3 * (1. - .5*q) if edge < ramp else edge - ramp/2.
        x = task['distance_m'] * integral / (duration - ramp)
        if elapsed > duration/2:
            x = task['distance_m'] - x
        f = smooth((x - 4.25) / 7.75)
        return np.column_stack((x - (1. - f)*d, f*d, np.full(3, task['z_m']))), 0.
    angle = u * task.get('angle_deg', 0.)
    a = math.radians(angle)
    r = task['initial_radius_m'] + u * task.get('retreat_m', 0.)
    x, y = task['landmark_xy_m']
    return np.column_stack((np.full(3, x - r*math.cos(a)), y - r*math.sin(a) + d,
                            np.full(3, task['z_m']))), angle


def measured(task, rows):
    if len(rows) < 2 or set(task['agents']) != set(NAMES):
        raise ValueError('Missing joint observations')
    stamps, positions, velocities, yaws = [], [], [], []
    for i, row in enumerate(rows):
        ns, agents = row['simulation_timestamp_ns'], row['agents']
        if (type(ns) is not int or ns < 0 or row['step'] != i or set(agents) != set(NAMES)
                or (i and not 0 < ns - stamps[-1] <= task['max_gap_s'] * 1e9)):
            raise ValueError(f'Incomplete fleet or invalid control timeline at step {i}')
        for name, state in agents.items():
            q = state['quaternion_xyzw']
            if (state['collision'] is not False or len(q) != 4
                    or not 0.99 <= math.hypot(*q) <= 1.01):
                raise ValueError(f'Collision or invalid orientation: step {i}, {name}')
        stamps.append(ns)
        positions.append([agents[n]['position_world_ned_m'] for n in NAMES])
        velocities.append([agents[n]['velocity_world_ned_mps'] for n in NAMES])
        yaws.append([yaw_degrees(agents[n]['quaternion_xyzw']) for n in NAMES])
    for data in (positions, velocities):
        if np.shape(data) != (len(rows), 3, 3) or not np.isfinite(data).all():
            raise ValueError('Invalid measured 3-vectors')
    return (np.subtract(stamps, stamps[0]) / 1e9, np.array(positions), np.array(velocities), np.array(yaws))


def norm(vec):
    return np.linalg.norm(vec, axis=-1)


def evaluate(task, rows):
    t, p, v, yaw = measured(task, rows)
    start, goal, yaw0, yaw1 = [np.array([task['agents'][n][key] for n in NAMES])
                               for key in ('start_m', 'goal_m', 'start_yaw_deg', 'goal_yaw_deg')]
    speed = norm(v)
    spacing = np.min([norm(p[:, i] - p[:, j]) for i, j in combinations(range(3), 2)], axis=0)
    center = p.mean(axis=1)
    offsets = p - center[:, None, :]
    start_shape = norm(offsets - (start - start.mean(axis=0))).max(axis=1)
    end_shape = norm(offsets - (goal - goal.mean(axis=0))).max(axis=1)
    height = np.abs(p[:, :, 2] - task['z_m']).max(axis=1)
    tol, shape_tol = task['max_error_m'], task['max_shape_error_m']
    errors = norm(p - goal)
    angles = np.abs(wrap(yaw - yaw1))
    settled = ((errors <= tol) & (speed <= task['max_speed_mps']) & (angles <= task['max_yaw_error_deg'])).all(axis=1)
    suffix = np.flatnonzero(~settled)
    first = int(suffix[-1] + 1) if suffix.size else 0
    hold = t[-1] - t[first] if first < len(t) else 0.
    checks = dict(start=(norm(p[0] - start).max() <= tol and speed[0].max() <= task['max_speed_mps']
                         and np.abs(wrap(yaw[0] - yaw0)).max() <= task['max_yaw_error_deg']),
                  deadline=t[-1] <= task['deadline_s'], joint_hold=hold >= task['hold_s'])
    metrics = dict(min_sampled_spacing_m=spacing.min(), max_z_error_m=height.max(), hold_s=hold,
                   final_errors={n: dict(position_m=errors[-1, i], speed_mps=speed[-1, i], yaw_deg=angles[-1, i])
                                 for i, n in enumerate(NAMES)})
    masks = dict(spacing=spacing >= task['min_spacing_m'], height=height <= task['max_z_error_m'])
    if task['case'] == 'expand':
        x = center[:, 0]
        lo, hi = task['interval_x_m']
        entered = np.flatnonzero(x >= lo)
        exited = np.flatnonzero(x >= hi)
        checks['crossed_interval'] = bool(entered.size and exited.size and exited[0] > entered[0] + 1)
        if checks['crossed_interval']:
            before_exit = int(exited[0]) - 1
            active = (t >= t[entered[0]]) & (t <= t[exited[0]])
            forward = v[:, :, 0].mean(axis=1)
            masks['continuous_forward'] = ~active | (forward >= task['min_forward_mps'])
            masks['column_before'] = (x > lo) | (start_shape <= shape_tol)
            masks['line_before_exit'] = (t < t[before_exit]) | (end_shape <= shape_tol)
            metrics.update(min_forward_mps=forward[active].min(),
                           last_in_zone_x_m=x[before_exit], line_error_before_exit_m=end_shape[before_exit],
                           interval_s=[t[entered[0]], t[exited[0]]])
        cross = np.abs(center[:, 1])
    else:
        masks['fixed_slots'] = start_shape <= shape_tol
        metrics['max_slot_error_m'] = start_shape.max()
        radial = center[:, :2] - task['landmark_xy_m']
        radius = norm(radial)
        if task['case'] == 'orbit':
            theta = np.degrees(np.unwrap(np.arctan2(radial[:, 1], radial[:, 0])))
            delta = theta[-1] - theta[0]
            reverse = np.maximum(-np.diff(theta), 0.).sum()
            err = np.abs(radius - task['initial_radius_m'])
            masks['radius'] = err <= task['max_radius_error_m']
            checks['angle'] = abs(delta - task['angle_deg']) <= task['max_angle_error_deg']
            checks['direction'] = reverse <= task['max_reverse_deg']
            masks['heading'] = np.abs(wrap(yaw - theta[:, None] - 180.)).max(axis=1) <= task['max_yaw_error_deg']
            metrics.update(angle_deg=delta, reverse_deg=reverse, max_radius_error_m=err.max())
        else:
            axis = radial[0] / radius[0]
            cross = np.abs(radial[:, 0]*axis[1] - radial[:, 1]*axis[0])
            gain = radius[-1] - radius[0]
            checks['gain'] = abs(gain - task['retreat_m']) <= tol
            masks['outward_ray'] = radial @ axis > 0
            metrics['distance_gain_m'] = gain
    if task['case'] != 'orbit':
        masks['axis'] = cross <= task['max_cross_track_m']
        masks['heading'] = np.abs(wrap(yaw - yaw0)).max(axis=1) <= task['max_yaw_error_deg']
        metrics['max_cross_track_m'] = cross.max()
    checks.update({key: mask.all() for key, mask in masks.items()})
    checks = {k: bool(value) for k, value in checks.items()}
    failures = {k: int(np.flatnonzero(~mask)[0]) for k, mask in masks.items() if not checks[k]}
    return dict(success=all(checks.values()), checks=checks, first_bad_steps=failures,
                control_samples=len(rows), duration_s=t[-1], **metrics)


def check_probe(task, probe, count):
    if (probe['world'] != task['map'] + '.' + task['map'].rsplit('/', 1)[1]
            or not math.dist(probe['origin_ue_cm'], [0, 0, 100]) <= 15
            or probe['ground_hit'] != task['scene_id'].title() + 'Terrain'
            or probe['target_hit'] != task['landmark'] or probe['landmark']['label'] != task['landmark']
            or not math.dist(probe['landmark']['world_ned_m'][:2], task['landmark_xy_m']) <= 0.05
            or probe['radius_m'] != task['sweep_radius_m'] or probe['hits'] != []
            or set(probe['pawn_errors_m']) != set(NAMES) or probe['segments'] != 3 * (count - 1)
            or not all(0 <= e <= 0.15 for e in probe['pawn_errors_m'].values())):
        raise ValueError(f'Live UE map, target, body alignment or swept clearance failed: {probe}')


def check_framing(frame):
    # Normalized margin is for the aircraft centre, not an occlusion claim.
    camera = frame['overview']
    width, height = camera['size_px']
    for name, agent in frame['agents'].items():
        point = projection(agent['position_world_ned_m'], camera['position_world_ned_m'],
                           camera['quaternion_xyzw'], camera['hfov_deg'], width / height)
        if not point['in_frame'] or not all(.065 <= point[k] <= .935 for k in ('u', 'v')):
            raise ValueError(f"Overview margin below 6.5%: {name}, frame {frame['frame']}, {point}")


def score_recording(task, scene, frames, directory):
    with (directory / 'telemetry.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    check_probe(task, scene['planned'], scene['planned_points'])
    check_probe(task, scene['measured'], len(rows))
    schedule = CaptureSchedule(VIEWS)
    index = 0
    for row in rows:
        if not schedule.advance(row['simulation_timestamp_ns']):
            continue
        frame = frames[index]
        if frame['frame'] != index or frame['step'] != row['step'] or frame['simulation_timestamp_ns'] != schedule.last:
            raise ValueError(f'RGB sample {index} does not match the control timeline')
        check_framing(frame)
        stamps = {'overview': frame['overview']['simulation_timestamp_ns']}
        for n in NAMES:
            obs = dict(frame['agents'][n])
            stamps[n] = obs.pop('camera')['simulation_timestamp_ns']
            if obs != row['agents'][n]:
                raise ValueError(f'RGB and telemetry differ at {index}: {n}')
        if set(stamps.values()) != {schedule.last}:
            raise ValueError(f'Unsynchronized images at {index}')
        schedule.record(stamps, 'L1')
        index += 1
    report = schedule.report({n: [r['simulation_timestamp_ns'] for r in frames] for n in VIEWS})
    if not all(report['checks'].values()) or index != len(frames) or frames[-1]['step'] != len(rows) - 1:
        raise ValueError(f'Invalid capture schedule: {report}')
    return dict(evaluate(task, rows), frames=len(frames), max_rgb_lateness_ns=report['max_lateness_ns'],
                max_control_gap_ns=report['max_control_gap_ns'], swept_radius_m=scene['measured']['radius_m'])
