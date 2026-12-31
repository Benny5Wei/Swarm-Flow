"""Plan the airborne survey and reciprocal inspection of a surveyed facade sign."""
import math

import numpy as np


def heading(point, target):
    dx, dy = (b - a for a, b in zip(point[:2], target[:2]))
    return math.degrees(math.atan2(dy, dx))


def angle_delta(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def eased(u):
    u = max(0.0, min(1.0, u))
    return u**3 * (10.0 + u * (-15.0 + 6.0*u))


class FacadeMission:
    def __init__(self, scene, *, climb=0.0, setback=11.0, approach=95.0):
        self.center = np.asarray(scene["building"]["center"])
        self.extent = np.asarray(scene["building"]["extent"])
        self.sign = np.asarray(scene["sign"]["center"])
        self.normal = np.asarray(scene["outward_xy"])
        self.radius = math.hypot(*self.extent[:2]) + setback
        self.height = self.sign[2] - 1.0 - climb
        self.sign_az = heading([0.0, 0.0], self.normal)
        self.start_az = self.sign_az + approach
        self.aux_az = self.start_az + 12.0
        self.start = {
            "Drone1": self.ring(self.start_az, self.radius + 4.0, self.height),
            "Drone2": self.ring(self.aux_az, self.radius + 13.0, self.height),
        }
        self.orbit_begin = 5.0
        self.survey_end = self.orbit_begin + max(24.0, 1.875 * math.radians(364.0) * self.radius / 6.0)
        self.depart_s = self.survey_end + 1.0
        self.goal = self.sign.copy()
        self.goal[:2] += self.normal * 8.5
        self.goal[2] = self.sign[2] - 1.0
        verify_cruise = self.height - 4.0
        arc_delta = angle_delta(self.sign_az, self.aux_az)
        arc = [self.ring(self.aux_az + z * arc_delta, self.radius + 13.0, verify_cruise) for z in np.linspace(0.0, 1.0, 17)]
        outer_sign_side = self.ring(self.sign_az, self.radius + 6.0, verify_cruise)
        high_before_sign = np.array([*self.goal[:2], verify_cruise])
        self.verify_path = np.array([self.start["Drone2"], *arc, outer_sign_side, high_before_sign, self.goal])
        steps = np.linalg.norm(np.diff(self.verify_path, axis=0), axis=1)
        self.verify_distances = np.concatenate((np.array([0.0]), np.cumsum(steps)))
        self.verify_duration = max(8.0, 1.875 * self.verify_distances[-1] / 5.5)
        self.total_duration = self.depart_s + self.verify_duration + 3.0

    def ring(self, angle, radius, z):
        th = math.radians(angle)
        return np.array([self.center[0] + radius * math.cos(th), self.center[1] + radius * math.sin(th), z])

    def pose(self, name, t, sign_reported=True):
        if name == "Drone1":
            if t < self.orbit_begin:
                pos = self.ring(self.start_az, self.radius + 4.0 * (1.0 - eased(t / self.orbit_begin)), self.height)
            else:
                orbit = eased((t - self.orbit_begin) / (self.survey_end - self.orbit_begin))
                pos = self.ring(self.start_az + orbit * 364.0, self.radius, self.height)
            return pos, heading(pos, self.center)
        if not sign_reported or t <= self.depart_s:
            pos = self.start[name]
            return pos, heading(pos, self.center)
        travel = eased((t - self.depart_s) / self.verify_duration)
        dist = travel * self.verify_distances[-1]
        pos = np.array([np.interp(dist, self.verify_distances, self.verify_path[:, axis]) for axis in range(3)])
        turn = eased(3.0 * travel)
        original_yaw = heading(self.start[name], self.center)
        return pos, original_yaw + turn * angle_delta(heading(pos, self.sign), original_yaw)
