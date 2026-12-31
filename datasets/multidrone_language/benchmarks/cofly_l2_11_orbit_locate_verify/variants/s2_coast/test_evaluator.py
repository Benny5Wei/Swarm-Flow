"""Exercise the native sign search and independent verification contract offline."""
import copy
import json
import math
import unittest

import numpy as np

from controller import FacadeMission
from evaluator import TASK_SPEC_PATH, evaluate, project


class FacadeEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(TASK_SPEC_PATH.read_text())
        self.scene = {
            "building": {"center": [10.0, 22.0, -8.0], "extent": [6.0, 8.0, 10.0]},
            "sign": {"asset": "test-sign", "owner": "test-building", "component": "test-component",
                     "center": [16.0, 22.0, -6.0], "extent": [0.2, 1.2, 0.7]},
            "outward_xy": [1.0, 0.0],
        }
        mission = FacadeMission(self.scene)
        self.scene.update(orbit_radius_m=mission.radius, orbit_z_ned_m=mission.height,
                          verify_goal_ned_m=mission.goal.tolist(), starts_ned_m={n: p.tolist() for n, p in mission.start.items()})
        frames = []
        report = False
        step = 0.05
        sign = "test-sign#test-building/test-component"
        for i, t in enumerate(np.arange(0, mission.total_duration, step)):
            stamp = 1_000_000_000 + round(t * 1e9)
            rows = {}
            for n in self.spec["names"]:
                position, yaw = mission.pose(n, t, True)
                nxt, _ = mission.pose(n, t + step, True)
                half = math.radians(yaw)/2.0
                q = [0.0, 0.0, math.sin(half), math.cos(half)]
                camera = {"position_world_ned_m": position.tolist(), "quaternion_xyzw": q,
                          "size_px": [1280, 720], "hfov_deg": 90.0, "simulation_timestamp_ns": stamp}
                visible = bool(position[0] > 16.3 and project(camera, mission.sign) is not None)
                rows[n] = {"position_world_ned_m": position.tolist(), "velocity_world_ned_mps": ((nxt-position)/step).tolist(),
                           "quaternion_xyzw": q, "collision": False, "camera": camera, "visible_sign_id": sign if visible else None}
            row = {"simulation_timestamp_ns": stamp, "frame": i, "agents": rows}
            if not report and mission.orbit_begin <= t <= mission.survey_end and rows["Drone1"]["visible_sign_id"]:
                row["report"] = {"agent": "Drone1", "sign_id": sign}
                report = True
            frames.append(row)
        self.trajectory = {"surveyed_scene": self.scene, "frames": frames}

    def test_observed_report_and_same_sign_hold(self):
        self.assertTrue(evaluate(self.spec, self.trajectory)["success"])

    def test_wrong_sign_and_early_departure_are_rejected(self):
        bad = copy.deepcopy(self.trajectory)
        report = next(row["report"] for row in bad["frames"] if "report" in row)
        report["sign_id"] = "different-sign"
        self.assertFalse(evaluate(self.spec, bad)["checks"]["sign_reported_by_scout"])
        early = copy.deepcopy(self.trajectory)
        early["frames"][1]["agents"]["Drone2"]["position_world_ned_m"][0] += 1.0
        self.assertFalse(evaluate(self.spec, early)["checks"]["standby_until_sign_report_and_clearance"])


if __name__ == "__main__":
    unittest.main()
