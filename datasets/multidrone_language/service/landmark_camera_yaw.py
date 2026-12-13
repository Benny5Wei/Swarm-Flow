"""Limit fast FPV turns without changing the normal motion-forward reference."""
import math

from landmark_framing import wrap

MODE = 'fleet_forward_with_frame_guard'
TURN_POLICY = {'max_rate_deg_s': 30., 'max_step_time_s': .1, 'frame_margin_fraction': .08,
               'max_edge_pitch_deg': 30., 'max_pitch_rate_deg_s': 15.}


def advance(previous, dt, motion_heading, policy):
    """Follow motion exactly when reachable; otherwise slew along the short arc."""
    if not math.isfinite(dt) or dt < 0:
        raise ValueError('Non-monotonic camera timestamp')
    if motion_heading is None:  # Hover/vertical motion: freeze the actual view, not a pending turn.
        return previous
    delta = wrap(motion_heading - previous)
    limit = policy['max_rate_deg_s'] * min(dt, policy['max_step_time_s'])
    return wrap(previous + max(-limit, min(delta, limit)))


def fleet_forward(velocities, minimum, mode, formation_heading):
    """Slot velocities are not camera references during an in-place formation turn."""
    if mode in ('aligning_formation', 'adjusting_formation', 'restoring_formation') and formation_heading is not None:
        return formation_heading, 'formation_turn'
    x, y = (sum(v[k] for v in velocities) / len(velocities) for k in (0, 1))
    if math.hypot(x, y) >= minimum:
        return math.degrees(math.atan2(y, x)), 'centroid_motion'
    return None, 'hold_last_view'


def guarded_headings(forward, previous, cameras, points, aspect, policy):
    """Nearest forward yaw which retains the registered surface in each horizontal FOV.

    Prefer the intersection for the whole fleet. If no common heading exists,
    use each vehicle's interval; a surface wider than a camera prioritizes its
    registered anchor (points[0]). Vertical edges are handled by guarded_pitch.
    """
    intervals = {}
    base = None
    for name, (position, hfov) in cameras.items():
        bearings = []
        for point in points:
            dx, dy = point[0]-position[0], point[1]-position[1]
            bearings.append(math.degrees(math.atan2(dy,dx)) if math.hypot(dx,dy)>1e-6 else previous[name])
        if base is None: base = bearings[0]
        center = base+wrap(bearings[0]-base)
        half = math.degrees(math.atan(math.tan(math.radians(hfov)/2)*(1-2*policy['frame_margin_fraction'])))
        offsets = [wrap(b-bearings[0]) for b in bearings]
        # Do not demand more tilt than the bounded pitch servo can provide.
        # Reserve a few degrees at the mechanical limit for rate-limited catch-up.
        vertical_half = math.atan(math.tan(math.radians(half))/aspect)
        max_slope = math.tan(vertical_half + math.radians(policy['max_edge_pitch_deg']-5.))
        widths = [min(half, math.degrees(math.acos(min(1., abs(pt[2]-position[2]) /
                      max(1e-9, math.dist(pt[:2],position[:2])*max_slope))))) for pt in points]
        low = center + max(off-w for off,w in zip(offsets,widths))
        high = center + min(off+w for off,w in zip(offsets,widths))
        intervals[name] = (low,high) if low<=high else (center,center)
    lo, hi = max(v[0] for v in intervals.values()), min(v[1] for v in intervals.values())
    def closest(preferred, low, high):
        middle = (low+high)/2
        return wrap(max(low,min(high,middle+wrap(preferred-middle))))
    choices = {}
    for name, interval in intervals.items():
        low, high = (lo, hi) if lo <= hi else interval
        choices[name] = closest(previous[name] if forward is None else forward, low, high)
    return choices


def guarded_pitch(previous, dt, yaw, camera, points, hfov, aspect, policy):
    """Prefer zero pitch; tilt only when measured surface points approach a vertical edge."""
    half = math.degrees(math.atan(math.tan(math.radians(hfov)/2) / aspect * (1-2*policy['frame_margin_fraction'])))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    elevations = []
    for x,y,z in points:
        forward = (x-camera[0])*c + (y-camera[1])*s
        if forward > 1e-6:
            elevations.append(-math.degrees(math.atan2(z-camera[2],forward)))
    desired = 0.
    if elevations:
        lo, hi = max(elevations)-half, min(elevations)+half
        desired = max(lo,min(0.,hi)) if lo<=hi else (lo+hi)/2
    bound = policy['max_edge_pitch_deg']; desired = max(-bound,min(desired,bound))
    limit = policy['max_pitch_rate_deg_s'] * min(dt,policy['max_step_time_s'])
    return previous + max(-limit,min(desired-previous,limit))
