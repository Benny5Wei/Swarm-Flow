"""Deterministic no-return landmark departure policy. No vision, RPC or goal shift."""
import math

SCHEMA = 'continuous-3d-climb-v1'
CLEARANCE_HEIGHT_M = 2.0


def expand_departure(outbound, path, requested_height, *, bypass=False):
    """Keep the same XY phases; spread ascent over approach, not around the object.

    The explicit instruction height is the arrival/mission altitude, not a
    mandatory pre-translation hover height. Lower-altitude formation changes
    remain explicit and must pass live safety checks (not certified here).
    """
    from planner import finite, InputError
    height = finite(requested_height, '指令高度', 1, 60)
    if len(path) != len(outbound)+1 or not outbound:
        raise InputError('连续爬升缺少完整的出发段；不会补造目标或改变阶段索引')
    departure = min(height, CLEARANCE_HEIGHT_M)
    rise = height-departure
    # Bypass geometry has authored axis legs. Only the FIRST entry leg climbs;
    # every subsequent bypass/exit/landing-transfer leg retains mission height.
    count = 1 if bypass else len(outbound)
    lengths = [math.dist(a,b) for a,b in zip(path[:count],path[1:count+1])]
    if not all(math.isfinite(d) and d >= .2-1e-8 for d in lengths):
        raise InputError('连续爬升段水平长度无效')
    total = sum(lengths)
    result = list(outbound)
    rises = [0.]*len(outbound)
    if rise > 1e-8:
        accumulated = 0.
        for i in range(count):
            dz = rise-accumulated if i == count-1 else rise*lengths[i]/total
            accumulated += dz
            delta = [path[i+1][k]-path[i][k] for k in (0,1)]
            result[i] = f'三维爬升直飞(X={delta[0]:.12f}米,Y={delta[1]:.12f}米,爬升={dz:.12f}米)'
            rises[i] = dz
    policy = {'schema':SCHEMA, 'enabled':rise>1e-8,
        'departure_clearance_height_m':departure,
        'requested_arrival_height_m':height,
        'climb_height_m':rise, 'outbound_segment_rise_m':rises,
        'formation_transition_at_departure_height':True,
        'altitude_reference':'runtime_settled_home_ground_not_local_terrain_agl',
        'path_mode':'simultaneous_xyz_translation_after_clearance_and_formation',
        'physical_motion_guard_required':True,
        'nominal_maximum_vertical_speed_mps':.75,
        'nominal_maximum_path_speed_mps':1.5,
        'keep_registered_xy_goal':True, 'continuous_target_visibility_guaranteed':False}
    return result, departure, policy
