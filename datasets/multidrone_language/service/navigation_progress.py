"""Conservative guard for repeated acceptance of the same short local route.

This observes plans, not executed loops. It does not prove that the original
goal is unreachable and never alters a route, goal, or clearance requirement.
"""
from dataclasses import dataclass
import math
from numbers import Integral


# Below the 0.22 m waypoint settling tolerance and 0.25 m map voxel size.
PATH_MATCH_TOLERANCE_M = 0.05
GOAL_MATCH_TOLERANCE_M = 1e-6
# Below the two-degree sampling interval used for formation rotation sweeps.
HEADING_MATCH_TOLERANCE_DEGREES = 1.0
# Two maximum six-metre waypoint legs: deliberately ignore larger detours.
MAX_LOCAL_ROUTE_LENGTH_M = 12.0
MATCHING_PLAN_LIMIT = 3


def _finite_float(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _xyz(value, name):
    try:
        values = tuple(value)
    except TypeError as exc:
        raise ValueError(f'{name} must contain three coordinates') from exc
    if len(values) != 3:
        raise ValueError(f'{name} must contain three coordinates')
    return tuple(_finite_float(item, name) for item in values)


def _heading_delta(first, second):
    return abs((first - second + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class _Observation:
    phase: int
    path: tuple
    goal: tuple
    heading: object
    stamp: float
    length: float
    goal_distance: float


class RepeatedRouteGuard:
    """Stop a third consecutive matching local plan with no goal progress.

    Call once per accepted complete route, before extending its time budget.
    Every waypoint is compared with the fixed first route in the current
    matching sequence, so successive small movements cannot accumulate into
    a false match. A changed phase, route, goal, heading, or long route clears
    that sequence. None headings match only other None headings.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._phase = None
        self._anchor = None
        self._matching_plan_count = 0
        self._last_stamp = None

    def observe(self, *, phase, path, goal, heading_degrees, simulation_time_s):
        if isinstance(phase, bool) or not isinstance(phase, Integral) or phase < 0:
            raise ValueError('phase must be a nonnegative integer')
        try:
            route = tuple(_xyz(point, 'path point') for point in path)
        except TypeError as exc:
            raise ValueError('path must contain XYZ points') from exc
        if not route:
            raise ValueError('path must contain at least one XYZ point')
        goal = _xyz(goal, 'goal')
        stamp = _finite_float(simulation_time_s, 'simulation_time_s')
        if stamp < 0:
            raise ValueError('simulation_time_s must be nonnegative')
        heading = (None if heading_degrees is None else
                   _finite_float(heading_degrees, 'heading_degrees') % 360.0)
        observation = _Observation(
            int(phase), route, goal, heading, stamp,
            sum(math.dist(a, b) for a, b in zip(route, route[1:])),
            math.dist(route[0], goal),
        )

        if not math.isfinite(observation.length) or not math.isfinite(observation.goal_distance):
            raise ValueError('route and goal distances must be finite')
        if observation.phase != self._phase:
            self.reset()
            self._phase = observation.phase
        anchor = self._anchor
        if self._last_stamp is not None and stamp < self._last_stamp:
            raise ValueError('simulation_time_s must not decrease within a phase')
        self._last_stamp = stamp

        if observation.length > MAX_LOCAL_ROUTE_LENGTH_M:
            self._anchor = None
            self._matching_plan_count = 0
            return None

        path_deviation = (max(math.dist(a, b) for a, b in zip(anchor.path, route))
                          if anchor is not None and len(anchor.path) == len(route)
                          else math.inf)
        heading_matches = (anchor is not None and
                           ((anchor.heading is None and heading is None) or
                            (anchor.heading is not None and heading is not None and
                             _heading_delta(anchor.heading, heading) <=
                             HEADING_MATCH_TOLERANCE_DEGREES)))
        progress = (anchor.goal_distance - observation.goal_distance
                    if anchor is not None else 0.0)
        matches = (anchor is not None and heading_matches and
                   math.dist(anchor.goal, goal) <= GOAL_MATCH_TOLERANCE_M and
                   path_deviation <= PATH_MATCH_TOLERANCE_M and
                   progress <= PATH_MATCH_TOLERANCE_M)
        if not matches:
            self._anchor = observation
            self._matching_plan_count = 1
            return None

        self._matching_plan_count += 1
        if self._matching_plan_count < MATCHING_PLAN_LIMIT:
            return None

        return {
            'reason': 'repeated_short_route_without_goal_progress',
            'scope': 'consecutive accepted full paths; not evidence of executed complete loops',
            'phase': observation.phase,
            'matching_plan_count': self._matching_plan_count,
            'same_path_retry_count': self._matching_plan_count - 1,
            'matching_plan_limit': MATCHING_PLAN_LIMIT,
            'original_goal_preserved': True,
            'global_impossibility_proven': False,
            'anchor_simulation_time_s': anchor.stamp,
            'simulation_time_s': observation.stamp,
            'matching_plan_span_simulation_s': observation.stamp - anchor.stamp,
            'anchor_center_route_world_ned_m': [list(point) for point in anchor.path],
            'center_route_world_ned_m': [list(point) for point in route],
            'goal_center_world_ned_m': list(goal),
            'anchor_goal_center_world_ned_m': list(anchor.goal),
            'anchor_heading_degrees': anchor.heading,
            'heading_degrees': heading,
            'anchor_goal_distance_m': anchor.goal_distance,
            'goal_distance_m': observation.goal_distance,
            'goal_distance_improvement_m': progress,
            'anchor_route_length_m': anchor.length,
            'route_length_m': observation.length,
            'maximum_waypoint_deviation_from_anchor_m': path_deviation,
            'path_match_tolerance_m': PATH_MATCH_TOLERANCE_M,
            'goal_match_tolerance_m': GOAL_MATCH_TOLERANCE_M,
            'heading_match_tolerance_degrees': HEADING_MATCH_TOLERANCE_DEGREES,
            'maximum_local_route_length_m': MAX_LOCAL_ROUTE_LENGTH_M,
        }
