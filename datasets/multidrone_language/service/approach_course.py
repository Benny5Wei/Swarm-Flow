"""Terminal course is the inbound fleet-centroid translation, not yaw at rest."""
import math
from avoidance import AvoidanceError


class UnverifiedApproachCourse(AvoidanceError):
    """Candidate search exhausted, not a proof of geometric impossibility."""


PLAN_TOLERANCE_DEG = 1.
MEASURED_TOLERANCE_DEG = 5.


def error(actual, selected):
    return abs((actual-selected+180.) % 360. - 180.)


def course(a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    return math.degrees(math.atan2(dy,dx)) if math.hypot(dx,dy)>1e-7 else None


def final_course(path):
    # Synchronized polynomial endpoints may contain repeated stationary samples.
    for a,b in zip(path[-2::-1],path[:0:-1]):
        value = course(a,b)
        if value is not None: return value
    return None


def suffix_matches(path, selected, tolerance=PLAN_TOLERANCE_DEG):
    """Check the last metre of moving centroid chords, not a single tiny final hop."""
    if selected is None: return True
    if path is None or len(path)<2: return False
    remaining = 1.
    for a,b in zip(path[-2::-1],path[:0:-1]):
        d = math.dist(a[:2],b[:2])
        if d <= 1e-7:
            if abs(b[2]-a[2])>.01: return False  # not a horizontal arrival from above
            continue
        if error(course(a,b),selected)>tolerance: return False
        remaining -= d
        if remaining <= 1e-6: return True
    return 1.-remaining >= .01  # Short replan: all remaining chords were aligned.
