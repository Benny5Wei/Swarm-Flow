"""Coordinate-only formation-route checks. No simulator, image access or controls."""
import math


def segment_target_clearance(start, end, target):
    delta = [end[i] - start[i] for i in (0, 1)]
    den = sum(v * v for v in delta)
    t = max(0., min(1., sum((target[i] - start[i]) * delta[i] for i in (0, 1)) / den)) if den else 0.
    point = [start[i] + t * delta[i] for i in (0, 1)]
    return math.dist(point, target[:2]), t


def route_clearance(path, offsets, target):
    return min(segment_target_clearance([a[k]+o[k] for k in (0, 1)],
                                        [b[k]+o[k] for k in (0, 1)], target)[0]
               for a, b in zip(path, path[1:]) for o in offsets)


def choose_axis_route(start, goal, offsets, target):
    """Maximize minimum body-to-anchor XY distance; exact goal is never moved.

    This avoids known overhead bearing singularities where an x-first route
    crosses the target with one formation slot. It is not a clearance/framing
    certificate: runtime-ground-calibrated full-path preflight remains required.
    """
    candidates = {'xy': [start[:2], [goal[0], start[1]], goal[:2]],
                  'yx': [start[:2], [start[0], goal[1]], goal[:2]]}
    scores = {order: route_clearance(path, offsets, target) for order, path in candidates.items()}
    order = 'yx' if scores['yx'] > scores['xy'] + 1e-8 else 'xy'
    return candidates[order][1:], {
        'schema': 'coordinate-route-bearing-clearance-v1', 'axis_order': order,
        'candidate_minimum_body_anchor_xy_distance_m': scores,
        'reason': 'maximize_whole_formation_horizontal_bearing_clearance',
        'geometry_live_preflight_required': True, 'visual_processing_enabled': False}


def framing_corridor(plan, camera_offset_m=.46):
    """Conservative whole-segment nominal pitch screen after ground calibration.

    Uses closest horizontal body distance along each segment, subtracting the
    actual forward mount offset, and worst endpoint height difference. Scene
    geometry, actual yaw/pitch tracking and landing still have separate gates.
    """
    resolution = plan['instruction_resolution']
    policy = resolution['target_framing']
    target = policy['look_at_world_ned_m']
    rows = []
    for index in policy['active_phase_indices']:
        phase = plan['phases'][index]
        starts = plan['phases'][index-1]['targets']
        for name, end in phase['targets'].items():
            start = starts[name]
            distance, at = segment_target_clearance(start, end, target)
            camera_clearance = distance-camera_offset_m
            dz = max(abs(target[2]-start[2]), abs(target[2]-end[2]))
            pitch = math.degrees(math.atan2(dz, max(0., camera_clearance)))
            rows.append({'phase':index, 'vehicle':name, 'nearest_fraction':at,
                         'minimum_body_anchor_xy_distance_m':distance,
                         'minimum_nominal_camera_anchor_xy_distance_m':camera_clearance,
                         'upper_bound_required_pitch_degrees':pitch,
                         'pass': camera_clearance >= .1 and pitch <= policy['max_camera_pitch_degrees']})
    return {'schema':'whole-outbound-coordinate-framing-v1',
            'pass':bool(rows) and all(row['pass'] for row in rows), 'segments':rows,
            'rejected_segments':[row for row in rows if not row['pass']],
            'camera_forward_offset_m':camera_offset_m, 'visual_processing_enabled':False,
            'scope':'nominal coordinate corridor, not visual visibility or dynamic flight certification'}
