"""Labelled fleet frame following safe route tangents.

Turns are flown about a stopped centroid. No teleportation, goal translation,
slot reassignment, or safety-margin relaxation is allowed.
"""
import math
import copy
from approach_course import suffix_matches
import numpy as np

# Identical to the live braking-envelope clearance; never plan a narrower route.
MAP_CLEARANCE_M = 1.45
ROUTE_OBJECTIVE = 'estimated_travel_and_turn_seconds_then_length'
# Planner policy for landmark transits, not a vehicle dynamics limit (1 m down / 3 m forward).
MAX_LANDMARK_DESCENT_GRADE = 1. / 3.
BOUNDED_ADJUSTMENT_POLICY = {
    'schema': 'bounded-uniform-horizontal-compression-v1',
    'candidate_scales': [.9, .8], 'maximum_slot_displacement_m': .6,
    'minimum_peer_separation_m': 2.1, 'maximum_slot_speed_mps': .2,
    'tracking_tolerance_m': .15, 'restore_nominal_at_phase_goal': True,
    'clip_candidates_to_safety_bounds': True,
}


def wrap(angle):
    return (float(angle)+180.) % 360.-180.


def heading(vector, fallback):
    return (math.degrees(math.atan2(vector[1], vector[0]))
            if math.hypot(*vector[:2]) > .01 else fallback)


def rotate_slots(slots, degrees):
    result = np.asarray(slots, dtype=float).copy()
    a = math.radians(degrees)
    result[:, :2] = result[:, :2] @ np.array([[math.cos(a), math.sin(a)],
                                            [-math.sin(a), math.cos(a)]])
    return result


def validate_rotated_targets(original, actual):
    """Accept only the same labelled rigid XY formation about the SAME centroid."""
    if set(original) != set(actual) or not original:
        raise ValueError('Motion targets must contain the complete registered fleet')
    names = list(original)
    a, b = (np.asarray([rows[n] for n in names], dtype=float) for rows in (original, actual))
    if a.shape != b.shape or a.shape != (len(names), 3) or not np.isfinite(b).all():
        raise ValueError('Invalid motion-frame targets')
    if not np.allclose(a.mean(axis=0), b.mean(axis=0), atol=1e-6, rtol=0):
        raise ValueError('Motion frame must not move the registered centroid')
    a, b = a-a.mean(axis=0), b-b.mean(axis=0)
    i = int(np.argmax(np.linalg.norm(a[:, :2], axis=1)))
    angle = heading(b[i], 0.)-heading(a[i], 0.)
    if not np.allclose(rotate_slots(a, angle), b, atol=1e-6, rtol=0):
        raise ValueError('Motion frame must preserve labelled slots, heights and spacing')
    return {n:list(map(float, actual[n])) for n in names}


class FormationMotion:
    MAX_RATE_DEG_S = 8.
    MAX_ACCEL_DEG_S2 = 16.
    TRACKING_TOLERANCE_M = .15
    TURN_SAMPLE_DEG = 2.

    def __init__(self, slots, reference_heading, current_heading=None, adjustment_policy=None):
        self.base = np.asarray(slots, dtype=float).copy()
        self.reference = float(reference_heading)
        self.heading = self.reference if current_heading is None else float(current_heading)
        self.turn_key = None
        self.turn_center = None
        self.last_time = None
        self.rate = 0.
        self.turns = 0
        self.scale = 1.
        self.planning_start_scale = 1.
        self.adjustment_policy = None
        self.configure_adjustment(adjustment_policy)
        self.adjustment_key = None
        self.adjustment_center = None
        self.adjustment_last_time = None
        self.adjustment_started = False
        self.scale_rate = 0.

    def configure_adjustment(self, policy):
        if policy is not None and policy != BOUNDED_ADJUSTMENT_POLICY:
            raise ValueError('Unknown bounded formation adjustment policy')
        self.adjustment_policy = copy.deepcopy(policy)

    def clone(self, scale=None):
        result = FormationMotion(self.base, self.reference, self.heading, self.adjustment_policy)
        result.scale = self.scale if scale is None else float(scale)
        result.planning_start_scale = self.scale
        if not result.valid_scale(result.scale):
            raise ValueError('Formation adjustment exceeds displacement or peer bounds')
        return result

    def nominal_slots_at(self, angle):
        return rotate_slots(self.base, angle-self.reference)

    def slots_at(self, angle, scale=None):
        result = self.nominal_slots_at(angle)
        result[:, :2] *= self.scale if scale is None else float(scale)
        return result

    def valid_scale(self, scale):
        if not math.isfinite(scale):
            return False
        if abs(scale-1.) <= 1e-10:
            return True
        policy = self.adjustment_policy
        if policy is None or not min(policy['candidate_scales'])-1e-10 <= scale <= 1.:
            return False
        if np.linalg.norm(self.base.mean(axis=0)) > 1e-6:
            return False
        displacement = np.linalg.norm(self.base[:, :2], axis=1)*(1.-scale)
        if float(np.max(displacement)) > policy['maximum_slot_displacement_m']+1e-9:
            return False
        slots = self.slots_at(self.heading, scale)
        return all(np.linalg.norm(a-b) >= policy['minimum_peer_separation_m']-1e-9
                   for i,a in enumerate(slots) for b in slots[:i])

    def candidate_scales(self):
        if not self.adjustment_policy:
            return []
        policy = self.adjustment_policy
        radius = max(float(np.max(np.linalg.norm(self.base[:,:2],axis=1))),1e-9)
        minimum = max(min(policy['candidate_scales']),1.-policy['maximum_slot_displacement_m']/radius)
        for i,a in enumerate(self.base):
            for b in self.base[:i]:
                d = a-b
                horizontal = float(d[:2]@d[:2])
                required = max(0.,policy['minimum_peer_separation_m']**2-d[2]**2)
                if horizontal < 1e-12 and required > 0:
                    return []
                if horizontal > 1e-12:
                    minimum = max(minimum,math.sqrt(required/horizontal))
        result = []
        for candidate in policy['candidate_scales']:
            scale = max(candidate,minimum)
            if scale < 1.-1e-10 and self.valid_scale(scale) and all(abs(scale-s)>1e-10 for s in result):
                result.append(float(scale))
        return result

    @staticmethod
    def peer_transition_clear(before, after, minimum):
        before, after = np.asarray(before), np.asarray(after)
        for i,a in enumerate(before):
            for j,b in enumerate(before[:i]):
                d = a-b
                v = (after[i]-after[j])-d
                t = float(np.clip(-d@v/max(float(v@v),1e-12),0.,1.))
                if float(np.linalg.norm(d+t*v)) < minimum-1e-9:
                    return False
        return True

    def transition_clear(self, center, angle, before_scale, after_scale, clear):
        if not self.valid_scale(before_scale) or not self.valid_scale(after_scale):
            return False
        if abs(before_scale-after_scale) < 1e-10:
            return True
        before = self.slots_at(angle, before_scale)
        after = self.slots_at(angle, after_scale)
        if not self.peer_transition_clear(before, after, self.adjustment_policy['minimum_peer_separation_m']):
            return False
        return all(clear(np.asarray(center)+a, np.asarray(center)+b,
                         slots=np.zeros((1,3)), radius=MAP_CLEARANCE_M)
                   for a,b in zip(before,after))

    def trajectory_clear(self, path, clear, start_scale=1., end_scale=1.):
        if len(path) < 1 or not self.valid_scale(self.scale):
            return False
        if not self.transition_clear(path[0], self.heading, start_scale, self.scale, clear):
            return False
        if not self.route_clear(path, clear):
            return False
        angle = self.heading
        for a,b in zip(path,path[1:]):
            angle = heading(np.asarray(b)-a, angle)
        return self.transition_clear(path[-1], angle, self.scale, end_scale, clear)

    def trajectory_segments(self, path, start_scale=1., end_scale=1.):
        """Exact ordered body segments shared by preview and execution evidence."""
        if not all(self.valid_scale(s) for s in (start_scale,self.scale,end_scale)):
            raise ValueError('Trajectory uses an invalid formation scale')
        points = np.asarray(path,dtype=float)
        if points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 1 or not np.isfinite(points).all():
            raise ValueError('Invalid formation trajectory')
        result = []
        def add(kind,a,b,before_angle,after_angle,before_scale,after_scale,radius=MAP_CLEARANCE_M):
            result.append({'kind':kind,
                'start_world_ned_m':(a+self.slots_at(before_angle,before_scale)).tolist(),
                'end_world_ned_m':(b+self.slots_at(after_angle,after_scale)).tolist(),
                'radius_m':radius, 'center_world_ned_m':np.asarray(a).tolist(),
                'heading_before_degrees':float(before_angle),'heading_after_degrees':float(after_angle),
                'scale_before':float(before_scale),'scale_after':float(after_scale)})
        angle = self.heading
        if abs(start_scale-self.scale) > 1e-10:
            add('formation_adjustment',points[0],points[0],angle,angle,start_scale,self.scale)
        for a,b in zip(points,points[1:]):
            following = heading(b-a,angle)
            delta = wrap(following-angle)
            steps = max(1,math.ceil(abs(delta)/self.TURN_SAMPLE_DEG))
            radius = float(np.max(np.linalg.norm(self.slots_at(angle)[:,:2],axis=1)))
            sagitta = radius*(1-math.cos(math.radians(abs(delta)/steps)/2))
            if abs(delta) > 1e-10:
                for t in range(steps):
                    add('rotation',a,a,angle+delta*t/steps,angle+delta*(t+1)/steps,
                        self.scale,self.scale,MAP_CLEARANCE_M+sagitta)
            add('translation',a,b,following,following,self.scale,self.scale)
            angle = following
        if abs(self.scale-end_scale) > 1e-10:
            add('formation_adjustment',points[-1],points[-1],angle,angle,self.scale,end_scale)
        if not result:
            add('translation',points[0],points[0],angle,angle,self.scale,self.scale)
        return result

    def adjustment_seconds(self, before_scale, after_scale):
        if abs(before_scale-after_scale) < 1e-10:
            return 0.
        radius = float(np.max(np.linalg.norm(self.base[:,:2],axis=1)))
        return radius*abs(before_scale-after_scale)/self.adjustment_policy['maximum_slot_speed_mps']+5.

    def trajectory_cost(self, path, start_scale=1., end_scale=1.):
        return (self.route_cost(path)+self.adjustment_seconds(start_scale,self.scale)
                +self.adjustment_seconds(self.scale,end_scale))

    def adjust_scale(self, key, center, desired, positions, speeds, stamp):
        """Advance bounded shape targets only as the measured fleet follows."""
        if not self.valid_scale(desired) or not self.valid_scale(self.scale):
            raise ValueError('Unsafe formation adjustment requested')
        if key != self.adjustment_key:
            self.adjustment_key = key
            self.adjustment_center = np.asarray(center,dtype=float).copy()
            self.adjustment_last_time = stamp
            self.scale_rate = self.rate = 0.
            self.adjustment_started = False
        dt = min(.1,max(0.,stamp-self.adjustment_last_time))
        self.adjustment_last_time = stamp
        actual = np.asarray(positions,dtype=float)
        errors = np.linalg.norm(actual-(self.adjustment_center+self.slots),axis=1)
        remaining = desired-self.scale
        self.scale_rate = 0.
        if not self.adjustment_started and max(speeds) < .15 and max(errors) < self.TRACKING_TOLERANCE_M:
            self.adjustment_started = True
        if self.adjustment_started and abs(remaining) > 1e-10 and max(errors) < self.TRACKING_TOLERANCE_M and dt > 0:
            radius = max(float(np.max(np.linalg.norm(self.base[:,:2],axis=1))),1e-9)
            step = math.copysign(min(abs(remaining),self.adjustment_policy['maximum_slot_speed_mps']*dt/radius),remaining)
            self.scale += step
            self.scale_rate = step/dt if abs(desired-self.scale) > 1e-10 else 0.
        goals = self.adjustment_center+self.slots
        settled = (abs(desired-self.scale) < 1e-10 and
                   max(np.linalg.norm(actual-goals,axis=1)) < self.TRACKING_TOLERANCE_M and max(speeds) < .15)
        return goals, settled

    @property
    def adjustment_velocities(self):
        result = self.nominal_slots_at(self.heading)
        result[:,:2] *= self.scale_rate
        result[:,2] = 0.
        return result

    @property
    def slots(self):
        return self.slots_at(self.heading)

    @property
    def slot_velocities(self):
        """Rigid-body angular feedforward; the fleet centroid has zero velocity."""
        result = np.zeros_like(self.slots)
        omega = math.radians(self.rate)
        result[:, 0] = -omega*self.slots[:, 1]
        result[:, 1] = omega*self.slots[:, 0]
        return result

    def turn_seconds(self, degrees):
        """Conservative cost including acceleration and physical settling."""
        if abs(degrees) < .1:
            return 0.
        radius = max(float(np.max(np.linalg.norm(self.slots[:, :2], axis=1))), .01)
        speed_limited_rate = math.degrees(1.5/radius)
        rate = min(self.MAX_RATE_DEG_S, speed_limited_rate)
        return abs(degrees)/(rate*.5)+2*rate/self.MAX_ACCEL_DEG_S2+5.

    def rotation_clear(self, center, before, after, clear):
        delta = wrap(after-before)
        steps = max(1, math.ceil(abs(delta)/self.TURN_SAMPLE_DEG))
        previous = self.slots_at(before)
        # Chords plus a bounded sagitta cover the true rotation arcs.
        radius = float(np.max(np.linalg.norm(self.slots[:, :2], axis=1)))
        sagitta = radius*(1-math.cos(math.radians(abs(delta)/steps)/2))
        for t in range(1, steps+1):
            slots = self.slots_at(before+delta*t/steps)
            for a, b in zip(previous, slots):
                if not clear(np.asarray(center)+a, np.asarray(center)+b,
                             slots=np.zeros((1, 3)), radius=MAP_CLEARANCE_M+sagitta):
                    return False
            previous = slots
        return True

    def route_clear(self, path, clear, initial_heading=None):
        angle = self.heading if initial_heading is None else initial_heading
        # Subdivision must not weaken a route-level constraint (in particular
        # final-zone descent). Check each maximal straight leg as one segment,
        # then retain the normal per-waypoint rotation and translation checks.
        points = [np.asarray(p, dtype=float) for p in path]
        begin = 0
        while begin < len(points)-1:
            end = begin+1
            direction = points[end]-points[begin]
            while end+1 < len(points):
                step = points[end+1]-points[end]
                product = float(np.linalg.norm(direction)*np.linalg.norm(step))
                if product < 1e-12 or float(direction@step) < product*(1.-1e-10):
                    break
                end += 1
            tangent = heading(points[end]-points[begin], angle)
            if not clear(points[begin], points[end], slots=self.slots_at(tangent)):
                return False
            angle = tangent
            begin = end
        angle = self.heading if initial_heading is None else initial_heading
        for a, b in zip(path, path[1:]):
            following = heading(np.asarray(b)-a, angle)
            if not self.rotation_clear(a, angle, following, clear):
                return False
            if not clear(a, b, slots=self.slots_at(following)):
                return False
            angle = following
        return True

    def align(self, key, center, tangent, positions, speeds, yaws, stamp):
        desired = heading(tangent, self.heading)
        if key != self.turn_key:
            self.turn_key = key
            self.turn_center = np.asarray(center, dtype=float).copy()
            self.last_time = stamp
            self.rate = 0.
            self.turns += int(abs(wrap(desired-self.heading)) > .1)
        dt = min(.1, max(0., stamp-self.last_time))
        self.last_time = stamp
        errors = np.linalg.norm(np.asarray(positions)-(self.turn_center+self.slots), axis=1)
        remaining = wrap(desired-self.heading)
        # Do not advance a virtual frame faster than real aircraft can track.
        if max(errors) < self.TRACKING_TOLERANCE_M:
            wanted = math.copysign(min(self.MAX_RATE_DEG_S,
                math.sqrt(2*self.MAX_ACCEL_DEG_S2*abs(remaining))), remaining)
            self.rate += float(np.clip(wanted-self.rate,
                -self.MAX_ACCEL_DEG_S2*dt, self.MAX_ACCEL_DEG_S2*dt))
            step = self.rate*dt
            if abs(step) >= abs(remaining):
                step, self.rate = remaining, 0.
            self.heading = wrap(self.heading+step)
        else:
            self.rate = 0.
        goals = self.turn_center+self.slots
        aligned = (abs(wrap(desired-self.heading)) < .01 and
                   max(np.linalg.norm(np.asarray(positions)-goals, axis=1)) < .15 and
                   max(speeds) < .15 and
                   all(abs(wrap(yaw-desired)) <= 5. for yaw in yaws))
        return goals, aligned

    @staticmethod
    def subdivide(path, maximum_leg_m=6.):
        """Keep the physical sweep horizon without introducing grid headings."""
        route = [np.asarray(path[0], dtype=float).copy()]
        for end in path[1:]:
            end = np.asarray(end, dtype=float)
            distance = float(np.linalg.norm(end-route[-1]))
            if distance > 1e-7:
                route.extend(np.linspace(route[-1], end,
                    max(1, math.ceil(distance/maximum_leg_m))+1)[1:])
        return np.asarray(route)

    def route_cost(self, path):
        """Length plus real turn/settling cost, not the first feasible grid path."""
        angle, cost = self.heading, 0.
        for a, b in zip(path, path[1:]):
            following = heading(np.asarray(b)-a, angle)
            delta = np.asarray(b)-a
            cost += max(float(np.linalg.norm(delta))/1.5, abs(float(delta[2]))/.75)
            cost += self.turn_seconds(wrap(following-angle))
            angle = following
        return cost

    def route_rank(self, path):
        """Compare candidate execution times, then 3-D lengths (not wall time)."""
        length = sum(float(np.linalg.norm(np.asarray(b)-a)) for a, b in zip(path, path[1:]))
        return (round(self.route_cost(path), 6), round(length, 6))

    def optimize_route(self, path, clear):
        """Remove avoidable doglegs using the full rotating fleet envelope.

        Exact endpoints and obstacle margins are immutable. This optimizes
        the observed safe route, not a claim of global optimality in unseen space.
        Prefer a direct 3-D segment; otherwise compare safe shortcuts and vertical
        escape at existing route altitudes before keeping an obstacle detour.
        """
        path = np.asarray(path, dtype=float)
        if len(path) < 2:
            return path.copy()
        direct = np.asarray([path[0], path[-1]])
        if self.trajectory_clear(direct, clear, start_scale=self.planning_start_scale):
            return self.subdivide(direct)
        best = path.copy() if self.trajectory_clear(path, clear, start_scale=self.planning_start_scale) else None
        candidates = []
        # A voxel connector must not force a 180-degree turnaround if ascent
        # at the same XY and a forward segment clear the unchanged envelope.
        for z in dict.fromkeys(float(p[2]) for p in path):
            high_start, high_goal = path[0].copy(), path[-1].copy()
            high_start[2] = high_goal[2] = z
            for points in ([path[0], high_start, path[-1]],
                           [path[0], high_start, high_goal, path[-1]]):
                candidate = self.subdivide(points)
                if self.trajectory_clear(candidate, clear, start_scale=self.planning_start_scale):
                    candidates.append(candidate)
        if best is not None:
            candidates.append(best)
        if candidates:
            best = min(candidates, key=self.route_rank)
        # Shortcut the original polyline even when its grid turns were unsafe;
        # the replacement must validate as a complete, rotation-aware route.
        source = path.copy()
        for _ in range(8):
            improved = best
            best_cost = (math.inf, math.inf) if best is None else self.route_rank(best)
            for i in range(len(source)-2):
                for j in range(len(source)-1, i+1, -1):
                    candidate = np.vstack((source[:i+1], source[j:]))
                    if self.route_rank(candidate) >= best_cost:
                        continue
                    if self.trajectory_clear(candidate, clear, start_scale=self.planning_start_scale):
                        improved, best_cost = candidate, self.route_rank(candidate)
            if improved is None:
                return None
            unchanged = best is not None and len(improved)==len(best) and np.allclose(improved,best)
            best = improved
            if unchanged:
                break
            source = best
        return self.subdivide(best) if best is not None else None

    def glide_detour(self, start, goal, angle, clear):
        """A center-only grid can miss an outer wing sweeping into geometry.
        Search small lateral offsets on a forward ramp; never shorten the pinned final leg.
        """
        start,goal=np.asarray(start),np.asarray(goal)
        a=math.radians(angle); direction=np.array([math.cos(a),math.sin(a),0.])
        candidates=[]
        if not clear(goal,goal,slots=self.slots_at(angle,1.)): return None
        for last in (1.5,3.5,6.,9.):
            stage=goal-last*direction
            if not clear(stage,goal,slots=self.slots_at(angle)): continue
            delta=stage-start; length=np.linalg.norm(delta[:2])
            if length < 2.: continue
            left=np.array([-delta[1],delta[0],0.])/length
            for frac in (.35,.7):
                for shift in (-1.5,1.5,-3.,3.,-6.,6.,-9.,9.):
                    mid=start+delta*frac+shift*left
                    for lead in (0.,5.):
                        vec=stage-mid; run=np.linalg.norm(vec[:2])
                        if run <= lead+.01: continue
                        level=stage-vec*(lead/run);level[2]=goal[2]
                        route=self.subdivide([start,mid,level,stage,goal])
                        candidates.append((self.route_rank(route),route))
        for _,route in sorted(candidates,key=lambda pair:pair[0]):
            if suffix_matches(route,angle) and self.trajectory_clear(route,clear,start_scale=self.planning_start_scale):
                return route
        return None

    def bounded_approach(self, start, goal, clear, max_climb, *, required_heading=None, smooth_descent=False):
        """Observed-geometry fallback with an exact endpoint and a safe final tangent.

        The ordinary native candidate is always tried first. If its turns sweep
        into geometry, reserve a final straight approach (and optional vertical
        descent) without translating the registered goal. Every turn and full
        fleet segment must clear the same map margin; live physical sweeps still
        guard execution. Candidates never exceed the existing ascent allowance.
        """
        start, goal = np.asarray(start), np.asarray(goal)
        best, best_rank, best_extra, best_angle = None, (math.inf, math.inf), None, None
        direct_heading = heading(goal-start, self.heading)
        coarse_heights = [h for h in (0., 2., 4., 8., 12., 20., 30.) if h <= max_climb]

        def search(heights, angles):
            nonlocal best, best_rank, best_extra, best_angle
            for extra in heights:
                for angle in dict.fromkeys(angles):
                    slots = self.slots_at(angle)
                    if (not clear(goal, goal, slots=slots) or
                            not self.transition_clear(goal, angle, self.scale, 1., clear)):
                        continue
                    a = math.radians(angle)
                    forward = np.array([math.cos(a), math.sin(a), 0.])
                    above = goal.copy(); above[2] -= extra
                    # The 3m candidate lies exactly on the protected final-zone
                    # boundary. Testing only 3/6m misses real approaches whose
                    # safe descent corridor is between them (advert replay).
                    for distance in ((1.5, 2., 3., 3.5, 4.5, 6., 9.) if required_heading is not None else (3., 3.5, 4.5, 6., 9.)):
                        staging = goal-forward*distance
                        high_staging = above-forward*distance
                        # Recover the observation plane OUTSIDE the final zone.
                        # A descent directly over the goal conflicts with the
                        # existing visibility/terminal approach contract.
                        high = start.copy(); high[2] = above[2]
                        variants = []
                        if smooth_descent:
                            # Finish the ramp upstream, not vertically above staging. Include
                            # short pinned inbound legs even when the protected zone is larger.
                            prefix = staging-start
                            run = np.linalg.norm(prefix[:2])
                            for lead in (0., 4., 8., 14.):
                                if run <= lead+.01: continue
                                level = staging-prefix*(lead/run); level[2] = staging[2]
                                if not extra:
                                    variants.append([start, level, staging, goal])
                                else:
                                    shoulder = (start+level)/2; shoulder[2] -= extra
                                    variants.append([start, shoulder, level, staging, goal])
                        else:
                            if (clear(high_staging, staging, slots=slots)
                                    and clear(staging, goal, slots=slots)):
                                variants.extend(([start, high_staging, staging, goal],
                                                 [start, high, high_staging, staging, goal]))
                            # Keep the previous candidate only when the task's
                            # clearance callback explicitly permits its descent.
                            if required_heading is None and clear(above, goal, slots=slots) and clear(high_staging, above, slots=slots):
                                variants.extend(([start, high_staging, above, goal],
                                                 [start, high, high_staging, above, goal]))
                        for stops in variants:
                            route = self.subdivide(stops)
                            rank = self.route_rank(route)
                            if rank < best_rank and suffix_matches(route,required_heading) and self.trajectory_clear(route, clear, start_scale=self.planning_start_scale):
                                best, best_rank = route, rank
                                best_extra, best_angle = extra, angle

        angles = (direct_heading, self.reference, self.heading, 0., 45., 90., -45., -90., 135., 180., -135.)
        if required_heading is not None:
            # Keep the mandatory inbound segment: a free endpoint shortcut would erase it.
            search(coarse_heights, [required_heading])
            return best
        search(coarse_heights, angles)
        if best is None:
            # A narrow but real final tangent can fall between all 45 degree
            # probes. Search a finite 11.25 degree lattice even when every
            # coarse candidate failed; refinement must not depend on a winner.
            finer = [float(a) for a in np.arange(-180.,180.,11.25)
                     if all(abs(wrap(a-coarse)) > 1e-6 for coarse in angles)]
            search(coarse_heights, finer)
            if best is None:
                return None
        # Refine the chosen coarse climb bracket instead of forcing an 8/12/20m
        # excursion when a lower, fully checked route exists. This is bounded
        # observed-map search, not proof of global optimality.
        lower = max((h for h in coarse_heights if h < best_extra), default=0.)
        heights = list(np.arange(lower, best_extra, .5)) + [best_extra]
        refined_angles = (*angles, *(wrap(best_angle+d) for d in (-22.5, -11.25, 11.25, 22.5)))
        search(heights, refined_angles)
        # Fallbacks must pass the same shortcut optimization as native routes.
        optimized = self.optimize_route(best, clear)
        return best if optimized is None else optimized

    def observation(self, positions, velocities, yaws):
        positions, velocities = np.asarray(positions), np.asarray(velocities)
        actual = positions-positions.mean(axis=0)
        intended = self.slots
        cross = float(np.sum(intended[:,0]*actual[:,1]-intended[:,1]*actual[:,0]))
        dot = float(np.sum(intended[:,:2]*actual[:,:2]))
        measured_heading = wrap(self.heading+math.degrees(math.atan2(cross,dot)))
        velocity = velocities.mean(axis=0)
        speed = float(np.linalg.norm(velocity[:2]))
        direction = heading(velocity, self.heading)
        return {'centroid_speed_xy_mps': speed, 'centroid_motion_heading_degrees': direction,
                'commanded_frame_heading_degrees': self.heading,
                'measured_frame_heading_degrees': measured_heading,
                'frame_motion_error_degrees': abs(wrap(measured_heading-direction)),
                'maximum_body_motion_error_degrees': max(abs(wrap(y-direction)) for y in yaws),
                'formation_scale':self.scale,
                'maximum_nominal_slot_adjustment_m':float(np.max(np.linalg.norm(
                    intended-self.nominal_slots_at(self.heading),axis=1))),
                'maximum_rigid_slot_error_m': float(np.max(np.linalg.norm(actual-intended,axis=1)))}
