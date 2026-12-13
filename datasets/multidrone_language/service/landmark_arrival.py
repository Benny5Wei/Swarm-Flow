"""Coordinate-only all-vehicle arrival gate. No RPC, images, or landing override."""
from __future__ import annotations
import copy
import math
from semantic_arrival import make_policy, validate_plan, observe as semantic_observe


class LandmarkArrival:
    def __init__(self, plan):
        resolution = plan.get('instruction_resolution', {})
        self.enabled = bool(resolution.get('arrival_contract'))
        self.samples = self.invalid_samples = self.qualified_samples = 0
        self.since = self.last_time = self.last_stamp = None
        self.best_stable_s = 0.0
        self.latest = None
        self.maximum_center_error_m = 0.0
        self.minimum_peer_distance_m = None
        if not self.enabled:
            return
        self.phase = resolution['arrival_hover_phase_index']
        self.goal = list(resolution['goal_world_ned_xy_m'])
        self.semantic_policy = make_policy(plan)
        validate_plan(plan, self.semantic_policy)
        self.targets = copy.deepcopy(plan['phases'][self.phase]['targets'])
        self.goal_xyz = [sum(p[i] for p in self.targets.values()) / len(self.targets) for i in range(3)]
        self.names = set(self.targets)
        self.contract = copy.deepcopy(resolution['arrival_contract'])
        self.hold = float(self.contract['required_stable_s'])
        if not self.names or len(self.names) != plan['request']['drone_count']:
            raise ValueError('Arrival requires the complete requested fleet')
        planned = [sum(p[i] for p in self.targets.values()) / len(self.names) for i in (0, 1)]
        if math.dist(planned, self.goal) > 1e-6:
            raise ValueError('Arrival target is not the centroid of all formation slots')
        if self.hold != float(plan['phases'][self.phase]['hold_s']):
            raise ValueError('Arrival hold differs from the semantic instruction')

    def active(self, phase):
        return self.enabled and phase == self.phase

    def observe(self, phase, elapsed_s, positions, speeds, timestamps, aligned=True, motion_targets=None):
        if not self.active(phase):
            return True
        self.samples += 1
        try:
            targets = self.targets
            if motion_targets is not None:
                from formation_motion import validate_rotated_targets
                targets = validate_rotated_targets(self.targets, motion_targets)
            if any(set(d) != self.names for d in (positions, speeds, timestamps)):
                raise ValueError('incomplete fleet')
            if len(set(timestamps.values())) != 1:
                raise ValueError('unsynchronized vehicle timestamps')
            stamp = next(iter(timestamps.values()))
            if type(stamp) is not int or stamp <= 0 or (self.last_stamp is not None and stamp <= self.last_stamp):
                raise ValueError('non-monotonic timestamp')
            if not math.isfinite(elapsed_s) or (self.last_time is not None and elapsed_s <= self.last_time):
                raise ValueError('non-monotonic elapsed time')
            if any(len(p) != 3 or not all(math.isfinite(x) for x in p) for p in positions.values()):
                raise ValueError('invalid vehicle position')
            if any(not math.isfinite(v) or v < 0 for v in speeds.values()):
                raise ValueError('invalid vehicle speed')
            dt = None if self.last_time is None else elapsed_s - self.last_time
            if self.last_stamp is not None and abs(dt - (stamp-self.last_stamp)/1e9) > 1e-5:
                raise ValueError('elapsed time disagrees with simulation timestamp')
        except (TypeError, ValueError) as exc:
            self.invalid_samples += 1
            self.since = None
            self.latest = {'qualified': False, 'reason': str(exc), 'elapsed_s': elapsed_s}
            return False
        self.last_stamp, self.last_time = stamp, elapsed_s
        center = [sum(p[i] for p in positions.values())/len(self.names) for i in range(3)]
        center_error = math.dist(center[:2], self.goal)
        center_xyz_error = math.dist(center, self.goal_xyz)
        slot_error = max(math.dist(positions[n], targets[n]) for n in self.names)
        speed = max(speeds.values())
        ps = list(positions.values())
        peer = min((math.dist(a, b) for i, a in enumerate(ps) for b in ps[i+1:]), default=None)
        semantic = semantic_observe(self.semantic_policy, positions, self.names)
        valid = (semantic['pass'] and center_error <= self.contract['centroid_xy_tolerance_m'] and
                 slot_error < self.contract['maximum_slot_error_m'] and
                 speed < self.contract['maximum_speed_mps'] and aligned and
                 (peer is None or peer >= self.contract['minimum_peer_separation_m']))
        if dt is not None and dt > self.contract['maximum_sample_gap_s']:
            valid = False
            self.since = None
        if valid:
            self.qualified_samples += 1
            if self.since is None:
                self.since = elapsed_s
            self.best_stable_s = max(self.best_stable_s, elapsed_s-self.since)
        else:
            self.since = None
        self.maximum_center_error_m = max(self.maximum_center_error_m, center_error)
        if peer is not None:
            self.minimum_peer_distance_m = peer if self.minimum_peer_distance_m is None else min(peer, self.minimum_peer_distance_m)
        self.latest = {'qualified': bool(valid), 'elapsed_s': elapsed_s, 'centroid_world_ned_m': center,
                       'centroid_xy_error_m': center_error, 'centroid_xyz_error_m': center_xyz_error,
                       'expected_centroid_world_ned_m': self.goal_xyz, 'maximum_slot_error_m': slot_error,
                       'maximum_speed_mps': speed, 'minimum_peer_separation_m': peer,
                       'effective_slot_targets_world_ned_m': targets,
                       'semantic_arrival': semantic, 'target_alignment_ok': bool(aligned),
                       'stable_s': 0.0 if self.since is None else elapsed_s-self.since}
        return bool(valid)

    def report(self):
        if not self.enabled:
            return {'enabled': False}
        return {'enabled': True, 'schema': 'formation-centroid-arrival-v1',
                'pass': bool(self.invalid_samples == 0 and self.latest and self.latest.get('qualified')
                             and self.latest.get('stable_s', 0.) >= max(.25, self.hold)),
                'goal_reference': 'formation_centroid_xy', 'goal_world_ned_xy_m': self.goal,
                'goal_world_ned_m': self.goal_xyz,
                'completion_reference': 'current_complete_fleet_centroid_and_stopped_slots',
                'arrival_phase_index': self.phase, 'contract': self.contract,
                'semantic_policy': self.semantic_policy,
                'samples': self.samples, 'invalid_samples': self.invalid_samples,
                'qualified_samples': self.qualified_samples, 'best_stable_s': self.best_stable_s,
                'maximum_centroid_xy_error_m': self.maximum_center_error_m,
                'minimum_peer_separation_m': self.minimum_peer_distance_m,
                'last_observation': self.latest, 'landing_used_as_arrival': False,
                'visual_processing_enabled': False}
